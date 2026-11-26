import base64
import csv
import hashlib
import json
import os
import pickle
import tempfile
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from worker_model import batching_model, batching_heuristic
from worker_preprocessing import (
    preprocessing_function_batching,
    CageData,
    calculate_distance_all_batches,
)


CHECKPOINT_FIELDS = [
    "config_id", "instance_index", "num_orders", "max_orders_per_cage",
    "repetition", "result_sha256", "result_pickle_base64",
]


def build_tasks(
    num_orders_combs: list[int],
    max_orders_per_cage_combs: list[int],
    pick_data: pd.DataFrame,
    assignments: pd.DataFrame,
    single_assignments: pd.DataFrame,
    time_limit: int,
    num_repetitions: int,
):
    """Creates a set of tasks for each of the model under scattered assignment, 
    the heuristic and the model under single-assignment.

    Args:
        num_orders_combs: Combinations of number of orders.
        max_orders_per_cage_combs: Combinations of max orders per cage.
        pick_data: Data frame containing pick data.
        assignments: Data frame containing assignments data.
        single_assignments: Data frame containing single assignments data.
        time_limit: Time limit for each gurobi run.
        num_repetitions: Number of times to test each parameter combination.

    Returns:
        Inputs for model under single- and scattered-storage, and the heuristic.
    """

    for O, M in product(num_orders_combs, max_orders_per_cage_combs):
        for rep in range(num_repetitions):
            cage_data = CageData(max_orders_per_cage=M)

            instance = preprocessing_function_batching(
                pick_data=pick_data,
                assignments=assignments,
                num_samples=O,
                cage_data=cage_data,
                time_limit=time_limit,
                repetition=rep,
            )

            instance_single_assignment = preprocessing_function_batching(
                pick_data=pick_data,
                assignments=single_assignments,
                num_samples=O,
                cage_data=cage_data,
                time_limit=time_limit,
                repetition=rep,
            )

            batches, _, batch_contents = batching_heuristic(
                orders = instance["orders"],
                weights_dict = instance["weights_dict"],
                volumes_dict = instance["volumes_dict"],
                cage_data = instance["cage_data"],
                prod_assignments = instance["prod_assignments"],
                aisle_assignments=instance["aisle_assignments"]
            )

            _, dist_by_batch, batch_aisles = calculate_distance_all_batches(
                batches=batches,
                aisle_assignments=instance["aisle_assignments"],
                warehouse_data=instance["warehouse_data"]
            )

            model_inputs = (
                instance["orders"],
                instance["aisle_assignments"],
                instance["max_batches"],
                instance["weights_dict"],
                instance["volumes_dict"],
                instance["warehouse_data"],
                instance["cage_data"],
                instance["time_limit"],
                instance["cages_per_batch"],
                True,
                batch_contents,
                batch_aisles,
                dist_by_batch
            )

            heuristic_inputs = (
                instance["orders"],
                instance["weights_dict"],
                instance["volumes_dict"],
                instance["cage_data"],
                instance["prod_assignments"],
                instance["aisle_assignments"],
                instance["cages_per_batch"],
            )

            model_inputs_single_assignments = (
                instance_single_assignment["orders"],
                instance_single_assignment["aisle_assignments"],
                instance_single_assignment["max_batches"],
                instance_single_assignment["weights_dict"],
                instance_single_assignment["volumes_dict"],
                instance_single_assignment["warehouse_data"],
                instance_single_assignment["cage_data"],
                instance_single_assignment["time_limit"],
                instance_single_assignment["cages_per_batch"],
                True,
                batch_contents,
                batch_aisles,
                dist_by_batch
            )

            yield model_inputs, heuristic_inputs, model_inputs_single_assignments


def _file_digest(
    path: str
) -> str:
    """Hashes the file stored at path

    Args:
        path: The path the file is stored at.

    Returns:
        The hash as a 64-bit hexidecimal string.
    """

    # initialise the empty hash
    h = hashlib.sha256()

    # open the file at the path for binary reading
    with open(path, "rb") as f:

        # iterate through the file in 1MiB chunks
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            # incorporate each chunk into the hash calculation
            h.update(chunk)

    # return the hash as a 64-bit hexadecimal string
    return h.hexdigest()


def _config_id(
    num_orders_combs: list[int],
    max_orders_per_cage_combs: list[int],
    time_limit: int,
    num_repetitions: int,
) -> str:
    """Reject checkpoints made with different settings or input data.
    
    Args:
        num_orders_combs: Combinations of number of orders.
        max_orders_per_cage_combs: Combinations of max orders per cage.
        time_limit: Time limit for each gurobi run.
        num_repetitions: Number of times to test each parameter combination.
    
    Returns:
        A hash of the instance as a 64-character hexidecimal string to ensure 
            uniqueness.
    """

    config = {
        "checkpoint_format": 1,
        "num_orders_combs": num_orders_combs,
        "max_orders_per_cage_combs": max_orders_per_cage_combs,
        "time_limit": time_limit,
        "num_repetitions": num_repetitions,
        "pick_data_sha256": _file_digest("pick_data.csv"),
        "assignments_sha256": _file_digest("assignments.csv"),
        "single_assignments_sha256": _file_digest("single_assignments.csv"),
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def _encode_result(
    result
):
    """Converts a Python result into bytes, and returns its base64 representation and 
    its sha256 hash.

    Args:
        result: Python object for pickling.

    Returns:
        The pickled results, as Base-64 representation, and as its hash represented 
        using hexadecimal characters.
    """

    # pickle the result using the most recent protocol available
    data = pickle.dumps(
        result, 
        protocol=pickle.HIGHEST_PROTOCOL
    )

    return base64.b64encode(data).decode("ascii"), hashlib.sha256(data).hexdigest()


def _decode_result(
        encoded: str, 
        digest: str
):
    """Takes the Base-64 encoded string and decodes it.

    Args:
        encoded: The pickled result, in Base-64 representation.
        digest: The picked result, as a hash in hexadecimal characters.
    
    Returns:
        The object input.
    """

    # decode the base-64 representation
    data = base64.b64decode(encoded, validate=True)

    # check that the hash of the data is the same as our stored hash (to confirm that 
    # the data is the same that was used to create the hash)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Result checksum mismatch")
    
    return pickle.loads(data)


def _write_checkpoint_atomic(
    path: Path, 
    rows: list[dict]
):
    """Replace a damaged checkpoint without ever writing over it in place.
    
    Args:
        path: Path to the file.
        rows: Rows for the csv.

    Returns:
        Nothing. If successful, checkpoint is updated and temp files deleted.
    """

    # make a temporary file at the designated path, returning file descriptor and path
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    # try to open the file using the file descriptor
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            # create a writer that converts dictionaries into csv rows
            writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDS)
            # writes the column names
            writer.writeheader()
            # writes all the dictionaries as rows
            writer.writerows(rows)
            # writes the data to a file
            f.flush()
            # synchronise
            os.fsync(f.fileno())
        # replace the old checkpoint with the temporary file
        os.replace(tmp_name, path)
    
    # delete the temporary file if it still exists
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _load_checkpoint(
    path: Path, 
    config_id: str, 
    metadata: list[tuple]
):
    """Recover valid rows; repair a truncated final row after a crash.
    
    """
    if not path.exists():
        return {}

    good_rows = []
    completed = {}
    damaged = False

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != CHECKPOINT_FIELDS:
            raise ValueError(f"Unexpected checkpoint format: {path}")

        for row in reader:
            try:
                if any(row.get(field) in (None, "") for field in CHECKPOINT_FIELDS):
                    damaged = True
                    continue
                if row["config_id"] != config_id:
                    raise ValueError(
                        f"Checkpoint {path} belongs to different experiment settings "
                        "or input CSVs. Use a different checkpoint directory."
                    )
                i = int(row["instance_index"])
                if not (0 <= i < len(metadata)):
                    raise ValueError("Invalid instance index")
                expected = metadata[i]
                actual = (
                    int(row["num_orders"]),
                    int(row["max_orders_per_cage"]),
                    int(row["repetition"]),
                )
                if actual != expected:
                    raise ValueError(
                        f"Checkpoint metadata mismatch for index {i}: "
                        f"{actual} != {expected}"
                    )
                result = _decode_result(
                    row["result_pickle_base64"], row["result_sha256"]
                )
                if i in completed:
                    raise ValueError("Duplicate instance index")
            except ValueError as exc:
                # A changed experiment must never silently use old results.
                if "different experiment" in str(exc) or "metadata mismatch" in str(exc):
                    raise
                damaged = True
                continue
            except (KeyError, TypeError, AttributeError, IndexError, EOFError,
                    pickle.UnpicklingError, ImportError) as exc:
                damaged = True
                continue

            completed[i] = result
            good_rows.append(row)

    if damaged:
        print(f"Warning: repairing damaged/incomplete rows in {path}", flush=True)
        # Preserve the original file for forensic recovery.
        backup = path.with_suffix(path.suffix + ".damaged")
        if backup.exists():
            raise FileExistsError(
                f"Cannot repair {path}: backup already exists at {backup}"
            )
        os.replace(path, backup)
        _write_checkpoint_atomic(path, good_rows)

    return completed


def _run_indexed_task(
    task
):
    index, label, func, args, num_orders, max_orders, repetition = task
    print(
        f"RUNNING {label}: num_orders={num_orders}, "
        f"max_orders_per_cage={max_orders}, repetition={repetition}",
        flush=True,
    )
    result = func(*args)
    return index, result


def execute_tasks(
    pool,
    func,
    tasks: tuple,
    metadata: list[tuple],
    label: str,
    checkpoint_path: Path,
    config_id: str,
):
    """Append each completed result, then skip it on subsequent runs.
    
    """
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    completed = _load_checkpoint(checkpoint_path, config_id, metadata)
    results = [completed.get(i) for i in range(len(tasks))]

    pending = (
        (i, label, func, tasks[i], *metadata[i])
        for i in range(len(tasks)) if i not in completed
    )
    num_pending = len(tasks) - len(completed)
    print(
        f"{label}: recovered {len(completed)}/{len(tasks)} completed; "
        f"{num_pending} remaining.",
        flush=True,
    )
    if num_pending == 0:
        return results

    is_new = not checkpoint_path.exists()
    with open(checkpoint_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDS)
        if is_new:
            writer.writeheader()
            f.flush()
            os.fsync(f.fileno())

        for index, result in pool.imap_unordered(
            _run_indexed_task, pending, chunksize=1
        ):
            encoded, digest = _encode_result(result)
            O, M, repetition = metadata[index]
            writer.writerow({
                "config_id": config_id,
                "instance_index": index,
                "num_orders": O,
                "max_orders_per_cage": M,
                "repetition": repetition,
                "result_sha256": digest,
                "result_pickle_base64": encoded,
            })
            f.flush()
            os.fsync(f.fileno())
            results[index] = result
            completed[index] = result
            print(
                f"FINISHED {label}: num_orders={O}, "
                f"max_orders_per_cage={M}, repetition={repetition} "
                f"({len(completed)}/{len(tasks)})",
                flush=True,
            )

    return results


def _save_final_csv_atomic(
    df: pd.DataFrame, 
    destination: str
):
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            df.to_csv(f, index=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def run(
    num_orders_combs: list[int],
    max_orders_per_cage_combs: list[int],
    num_workers: int,
    time_limit: int,
    num_repetitions: int,
    checkpoint_dir: str = "/beegfs/client/default/holcrofm/Batching/results/checkpoints",
):
    pick_data = pd.read_csv("data/pick_data.csv")
    assignments = pd.read_csv("data/assignments.csv")
    single_assignments = pd.read_csv("data/single_assignments.csv")

    config_id = _config_id(
        num_orders_combs, max_orders_per_cage_combs, time_limit, num_repetitions
    )

    model_tasks, heuristic_tasks, model_single_assignment_tasks = zip(
        *build_tasks(
            num_orders_combs=num_orders_combs,
            max_orders_per_cage_combs=max_orders_per_cage_combs,
            pick_data=pick_data,
            assignments=assignments,
            single_assignments=single_assignments,
            time_limit=time_limit,
            num_repetitions=num_repetitions,
        )
    )

    # The repetition number printed/saved is 1-based for readability.
    metadata = [
        (O, M, rep + 1)
        for O, M in product(num_orders_combs, max_orders_per_cage_combs)
        for rep in range(num_repetitions)
    ]
    checkpoints = Path(checkpoint_dir)

    with Pool(processes=num_workers) as p:
        rows = execute_tasks(
            p, batching_model, model_tasks, metadata, "model",
            checkpoints / "model.csv", config_id,
        )
        rows1 = execute_tasks(
            p, batching_model, model_single_assignment_tasks, metadata,
            "single_assignment_model", checkpoints / "single_assignment_model.csv",
            config_id,
        )
        # note this is duplicated and will be fixed at some point - it is very quick 
        # though so has very little impact computationally
        rows2 = execute_tasks(
            p, batching_heuristic, heuristic_tasks, metadata, "heuristic",
            checkpoints / "heuristic.csv", config_id,
        )

    orders = [task[0] for task in model_tasks]
    columns = [
        "repetition", "num_orders", "max_orders_per_cage",
        "m_status", "m_runtime", "m_optgap", "m_distance", "m_batches",
        "m_aisles", "ms_status", "ms_runtime", "ms_optgap", "ms_distance",
        "ms_batches", "ms_aisles", "h_distance", "h_batches", "h_aisles", "h_contents",
        "orders",
    ]
    instances = [(rep, O, M) for O, M, rep in metadata]
    distances = []
    for task, (batches, batch_aisles, batch_contents) in zip(model_tasks, rows2):
        distance = calculate_distance_all_batches(
            batches=batches,
            aisle_assignments=task[1],
            warehouse_data=task[5],
        )
        distances.append(distance)

    df_full = pd.DataFrame(
        [
            (*instance, *row, *row1, dist[0], *row2, orders_i)
            for instance, row, row1, dist, row2, orders_i
            in zip(instances, rows, rows1, distances, rows2, orders)
        ],
        columns=columns,
    )
    return df_full


def main(
    num_orders_combs: list[int],
    max_orders_per_cage_combs: list[int],
    num_workers: int,
    time_limit: int,
    num_repetitions: int,
    file_destination: str,
    checkpoint_dir: str = "/beegfs/client/default/holcrofm/Batching/results/checkpoints_warm_start",
):
    df = run(
        num_orders_combs=num_orders_combs,
        max_orders_per_cage_combs=max_orders_per_cage_combs,
        num_workers=num_workers,
        time_limit=time_limit,
        num_repetitions=num_repetitions,
        checkpoint_dir=checkpoint_dir,
    )
    _save_final_csv_atomic(df, file_destination)
    print(f"Saved final results: {file_destination}", flush=True)
    return df


if __name__ == "__main__":
    main(
        num_orders_combs=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        max_orders_per_cage_combs=[2],
        num_workers=10,
        time_limit=10800,
        num_repetitions=10,
        file_destination=(
            "/beegfs/client/default/holcrofm/Batching/results/"
            "warm_start_results.csv"
        )
    )