import pandas as pd
from typing import Any
import math
import random
from dataclasses import dataclass

@dataclass
class WarehouseData:
    """Warehouse-related input data.

    Attributes:
        num_aisles: Number of aisles in the warehouse
        num_bays: Number of bays in the warehouse
        slot_capacity: Number of unique products that can fit into each (aisle,bay) pair
        between_aisle_dist: Distance between consecutive aisles
        between_bay_dist: Distance between consecutive bays
    """
    num_aisles:int
    num_bays:int
    slot_capacity:int=2
    between_aisle_dist:int=1
    between_bay_dist:int=1
    num_zones:int=3

@dataclass
class OrdersData:
    """Orders-related data.

    Attributes:
        num_orders: Number of orders.
        min_order_size: Minimum number of units per order.
        max_order_size: Maximum number of units per order
    """
    num_orders:int
    min_order_size:int
    max_order_size:int


@dataclass
class CageData:
    """Cage-related data.
    
    Attributes:
        cage_weight_capacity: Weight capacity of each cage.
        cage_volume_capacity: Volume capacity of each cage.
        fill_frac: the liquid-fill assumption.
    """
    max_orders_per_cage:int=1
    cage_weight_capacity:float=400.0
    cage_volume_capacity:float=45.0
    fill_frac:float=0.85


def weights_and_volumes(
    assignments:pd.DataFrame, 
    prod_subset:list[int]
) -> tuple[dict[int,float], dict[int,float]]:
    """Constructs a weights dictionary and a volumes dictionary from the dataframe.

    Args:
        assignments: Dataframe containing the weights and volumes.
        prod_subset: Products remaining after we have filtered for time and a chosen 
            product subset.

    Returns:
        The dictionaries of weights and volumes.
    """

    # construct the weights and volumes dictionaries
    df = (
        assignments[
            assignments["tpnd"].isin(prod_subset)
        ]
        .drop_duplicates(subset="tpnd")
        .set_index("tpnd")
    )

    weight_dict = df["weight"].to_dict()
    volume_dict = df["volume"].to_dict()
    
    return weight_dict, volume_dict

def get_prod_assignments(
        assignments:pd.DataFrame
) -> dict[int,tuple[int,int]]:
    """Gets product assignments from assignments data frame, for single-placement.

    Args:
        assignments: The Assignments data frame.

    Returns:
        A dictionary containing products and their respective slots.
    """

    assignments = assignments.dropna(subset="tpnd")
    prod_assignments = {
        k:(a,b) 
        for k,a,b in zip(
            assignments["tpnd"].to_list(),
            assignments["aisle"].to_list(),
            assignments["bay"].to_list()
        )
    }
    return prod_assignments

def sample_orders(
    pick_data:pd.DataFrame,
    num_samples:int,
    seed:int
) -> dict[tuple[str,int],list[int]] :
    """Samples orders to be used in the instance.

    Args:
        pick_data: Dataframe containing orders data.
        num_samples: Number of orders sampled.
        seed: Seed for controlling randomness.

    Returns:
        Sampled orders dictionary.
    """
    
    groups_df = pick_data.groupby(
        ["time","store_id"],
        as_index=False
    ).agg(
        qty = ("qty_to_pick",sum)
    )

    orders_dict = {(t,s):q for t,s,q in zip(groups_df["time"].to_list(),groups_df["store_id"].to_list(),groups_df["qty"].to_list())}

    random.seed(seed)

    sample = random.sample(
        [k for k in orders_dict.keys()],
        counts = orders_dict.values(),
        k = num_samples
    )

    orders_dict = {}

    for s in sample:

        # the dataframe for just that order
        new_df = pick_data[(pick_data["time"]==s[0]) & (pick_data["store_id"] == s[1])]

        prods = new_df["tpnd"].to_list()
        qtys = new_df["qty_to_pick"].to_list()

        qty_dict = {k:q for k,q in zip(prods,qtys)}

        for k in prods:
            orders_dict.setdefault((s[0],s[1]),[]).extend([k for _ in range(qty_dict[k])])

    return orders_dict


def create_max_batches(
    weights_dict:dict[int,float], 
    volumes_dict:dict[int,float], 
    orders:list[list[int]], 
    cage_data:CageData, 
    buffer:float=0.25, 
    cages_per_batch:int=5
) -> int:
    """Finds a maximum number of batches the model is permitted to use.

    Args:
        weights_dict: Product weights.
        volumes_dict: Product volumes.
        orders: Orders used for the instance.
        cage_data: Cage-related data.
        buffer: Percentage above minimum number of cages offered.
        cages_per_batch: Number of cages comprising each batch.
    
    Returns:
        The maximum allowed number of batches.
    """

    num_cages, current_weight, current_volume, current_orders = 1, 0, 0, 0

    for order in orders:
        current_orders += 1

        for prod in orders[order]:
            w, v = weights_dict[prod], volumes_dict[prod]
            if (
                current_weight + w <= cage_data.cage_weight_capacity
                and current_volume + v <= cage_data.cage_volume_capacity
                and current_orders <= cage_data.max_orders_per_cage
            ):
                current_weight += w
                current_volume += v
            else:
                num_cages += 1
                current_weight = w
                current_volume = v
                current_orders = 1

    # offer more cages than required - the model may find a better solution with more than the minimum
    max_batches = math.floor((1+buffer)*math.ceil(num_cages / cages_per_batch) + 1)

    return max_batches


def calculate_distance_one_batch(
    aisle_assignments: dict[int, list[int]],
    batch: dict[Any, list[int]],
    warehouse_data: WarehouseData
) -> tuple[float, set[int]]:
    """
    Calculate the minimum picking distance for one batch.

    Uses dynamic programming over occupied aisle subsets,
    avoiding enumeration of all product-to-aisle assignments.

    Returns:
        tuple[float, set[int]]:
            - Minimum picking distance.
            - Set of aisles visited in the minimum-distance solution.
    """

    # Identify the distinct products in the batch
    products = {
        prod
        for cage in batch.values()
        for prod in cage
    }

    if not products:
        return 0.0, set()

    # Preserve the original aisle ordering
    aisles = list(aisle_assignments)

    # Map each product to a bitmask of its possible aisles
    product_masks = {prod: 0 for prod in products}

    for i, aisle in enumerate(aisles):
        bit = 1 << i

        for prod in aisle_assignments[aisle]:
            if prod in product_masks:
                product_masks[prod] |= bit

    # Check that every product has at least one location
    missing = [
        prod
        for prod, mask in product_masks.items()
        if mask == 0
    ]

    if missing:
        raise ValueError(
            f"Products without aisle assignments: {missing}"
        )

    # Dynamic programming:
    # Each state represents a feasible set of occupied aisles
    reachable = {0}

    for options in product_masks.values():

        new_reachable = set()

        for mask in reachable:

            remaining = options

            while remaining:
                bit = remaining & -remaining

                new_reachable.add(mask | bit)

                remaining ^= bit

        reachable = new_reachable

    # Warehouse distances
    M = warehouse_data.between_aisle_dist
    N = warehouse_data.between_bay_dist

    L = (warehouse_data.num_bays + 1) * N

    min_dist = float("inf")
    best_visited = set()

    # Evaluate each distinct occupied-aisle set
    for mask in reachable:

        visited = [
            aisle
            for i, aisle in enumerate(aisles)
            if mask & (1 << i)
        ]

        if not visited:
            continue

        num_occupied_aisles = len(visited)

        # Consecutive aisle direction mismatches
        mismatch = sum(
            (abs(a - b) + 1) % 2
            for a, b in zip(visited, visited[1:])
        )

        F_down = min(visited) % 2
        L_up = (max(visited) + 1) % 2

        H = max(visited) * M

        distance = (
            L * (
                num_occupied_aisles
                + mismatch
                + F_down
                + L_up
            )
            + 2 * max(M, H)
        )

        # Update minimum distance and corresponding aisles
        if distance < min_dist:
            min_dist = distance
            best_visited = list(set(visited))


    return min_dist, sorted(best_visited)
    

def calculate_distance_all_batches(
    batches:dict[Any,dict[Any,list[int]]], 
    aisle_assignments:dict[int,list[int]], 
    warehouse_data:WarehouseData
) -> tuple[int, dict[Any,int]]:
    """Calculates the distance for all batches.

    Args:
        batches: Set of batches returned by the optimisation.
        aisle_assignments: Set of aisle assignments, including scattered storage.
        warehouse_data: Warehouse-related data.

    Returns:
        The total distance and distance by batch.
    """
    
    dist_by_batch = {}
    aisles_by_batch = {}

    for i, batch in batches.items():
        distance, aisles_visited = calculate_distance_one_batch(aisle_assignments=aisle_assignments,
                                               batch=batch,
                                               warehouse_data=warehouse_data)
        dist_by_batch[i] = distance
        aisles_by_batch[i] = list(aisles_visited)

    total_distance = sum(dist_by_batch.values())

    return total_distance, dist_by_batch, aisles_by_batch


def preprocessing_function_batching(
    pick_data:pd.DataFrame, 
    assignments:pd.DataFrame, 
    num_samples:int,  
    cage_data:CageData,
    time_limit:int,
    repetition:int,
    cages_per_batch:int=5, 
    buffer:float=0.25,
    **unused:Any
) -> tuple[list[list[int]], dict[int,list[int]], int, dict[int,float], dict[int,float], int, int, int, int, float, int, int, int]:

    all_products = assignments["tpnd"].unique()

    # get the product weights and volumes
    weights_dict, volumes_dict = weights_and_volumes(
        assignments=assignments,
        prod_subset=all_products
    )

    orders = sample_orders(
        pick_data=pick_data,
        num_samples=num_samples,
        seed=repetition
    )

    max_batches = create_max_batches(
        weights_dict=weights_dict,
        volumes_dict=volumes_dict,
        orders=orders,
        cage_data=cage_data,
        buffer=buffer,
        cages_per_batch=cages_per_batch
    )
    grouped = assignments.groupby("aisle",as_index=False)

    aisle_assignments_df = (
        grouped.agg(
            products_list = ("tpnd",list)
        )
    )

    aisle_assignments = dict(zip(aisle_assignments_df["aisle"],aisle_assignments_df["products_list"]))

    warehouse_data = WarehouseData(
        num_aisles=70,
        num_bays=60
    )

    prod_assignments = get_prod_assignments(
        assignments=assignments
    )

    instance = {
        "orders":orders,
        "aisle_assignments":aisle_assignments,
        "max_batches":max_batches,
        "weights_dict":weights_dict,
        "volumes_dict":volumes_dict,
        "warehouse_data":warehouse_data,
        "cage_data":cage_data,
        "time_limit":time_limit,
        "cages_per_batch":cages_per_batch,
        "prod_assignments":prod_assignments
    }

    return instance