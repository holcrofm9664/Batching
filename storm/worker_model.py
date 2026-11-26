import math
import time
from collections import deque, Counter
from itertools import product
import gurobipy as gp
from gurobipy import GRB
from typing import Any
from worker_preprocessing import (
    WarehouseData,
    CageData,
    calculate_distance_all_batches
)

warehouse_data = WarehouseData(
    num_aisles=70,
    num_bays=60
)
 
def batching_model(
    orders:dict[int,list[int]], 
    aisle_assignments:dict[int,list[int]], 
    max_batches:int, 
    weights_dict:dict[int,int], 
    volumes_dict:dict[int,int], 
    warehouse_data:WarehouseData, 
    cage_data:CageData, 
    time_limit:int,
    cages_per_batch:int=5,
    warm_start=False, 
    batch_contents:dict=False, 
    batch_aisles:dict=False,
    dist_by_batch:dict=False,
    **unused:Any
    ) -> tuple[float, dict[Any,dict[Any,list[int]]]]:
    """Constructs a set of batches from a set of orders to minimise distance.
    
    Args:
        orders: Orders constituting items which cannot be picked in different batches.
        aisle_assignments: Current assignment of products to aisles.
        max_batches: Maximum permitted number of batches.
        weights_dict: Product weights.
        volumes_dict: Product volumes.
        warehouse_data: Warehouse-related data.
        cage_data: Cage-related data.
        time_limit: Model time limit.
        cages_per_batch: Number of cages each split can be split into.
        warm_start: Heuristic batch solution.
    
    Returns:
        The solve status, time and gap, and final batches and corresponding total distance.
    """

    W, V = weights_dict, volumes_dict

    # adjust for prudential liquid-fill
    cage_weight_capacity = cage_data.fill_frac*cage_data.cage_weight_capacity
    cage_volume_capacity = cage_data.fill_frac*cage_data.cage_volume_capacity
    
    # orders need to be in a dictionary such that we can access the keys
    if type(orders) == list:
        orders = {i+1:order for i,order in enumerate(orders)}

    # filter out empty orders
    orders = {k:v for k,v in orders.items() if len(v) > 0}

    # create the demands dict (number of each product in each order)
    dem_dict = {}
    for order_num, order in orders.items():
        all_prods = set(order)
        for prod in all_prods:
            dem_dict[(order_num,prod)] = len([p for p in order if p == prod])

    # create the m dict (max of each product from each order that can be assigned to one cage)
    m_dict = {}

    for (o,k) in dem_dict.keys():
        m = min(dem_dict[(o,k)], cage_weight_capacity//W[k], cage_volume_capacity//V[k])
        m_dict[(o,k)] = m
    
    # the sets
    P = set(prod for aisle in aisle_assignments for prod in aisle_assignments[aisle]) # the set of products
    T = range(1, max_batches + 1) # set of batches
    O = orders.keys() # set of orders (unbreakable groups of orders)
    A = range(warehouse_data.num_aisles) # set of aisles
    C = range(1, cages_per_batch + 1) # the set of cages

    # create the order constituents dictionary 
    order_const_dict = {}
    for o in O:
        prods = [k for k in P if (o,k) in dem_dict]
        order_const_dict[o] = prods

    # if aisle a contains product k
    A_dict = {
        (k, a): int(k in aisle_assignments[a])
        for k in P
        for a in A
    }

    # create R_k, the set of aisles k is stored in
    R = {}
    for k in P:
        aisles = [a for a in A if A_dict[(k,a)] == 1]
        R[k] = aisles

    # if order o contains product k
    B_dict = {
        (o, k): int(k in orders[o])
        for o in orders
        for k in P
    }

    # calculating remaining parameters
    L = warehouse_data.between_bay_dist*(warehouse_data.num_bays + 1) 
    M = warehouse_data.between_aisle_dist

    # our model
    model = gp.Model("batching_strict_s")

    model.setParam("TimeLimit", time_limit)
    
    zp_combs = [
        (k,t,a)
        for k in P
        for t in T
        for a in A 
        if A_dict[(k,a)]==1
    ]
    
    p_combs = [
        (t,a,b) 
        for t in T 
        for a in A 
        for b in A 
        if b > a
    ]

    yp_combs = [
        (o,k,t,c)
        for o in O
        for k in order_const_dict[o]
        for t in T
        for c in C
    ]

    y_combs = [
        (o,k,t,c)
        for o in O
        for k in order_const_dict[o]
        for t in T
        for c in C
    ]

    A_even = [
        a 
        for a in A 
        if a%2 == 0
    ]

    A_odd = [
        a 
        for a in A
        if a%2 == 1
    ]

    # the variables
    y = model.addVars(y_combs, vtype=GRB.INTEGER, name="y") # the quantity of product k from order o assigned to cage c of batch t
    yp = model.addVars(yp_combs, vtype = GRB.BINARY, name = "yp") # if any products of type k from order o are assigned to cage c of batch t
    Y = {
        (o, t, c): model.addVar(vtype=GRB.BINARY)
        for o in O
        for t in T
        for c in C
    } # if any products from order o are assigned to cage c of trip t
    YP = model.addVars(P, T, vtype=GRB.BINARY, name = "YP") # if any of product k assigned to batch t
    z = model.addVars(T, A, vtype = GRB.BINARY, name = "z") # if batch t visits aisle a
    zp = model.addVars(zp_combs, vtype = GRB.BINARY, name="zp") # if products of type k are picked from aisle a for order o
    f = model.addVars(T, A, vtype = GRB.BINARY, name = "f") # if aisle a is the first aisle with a pick for batch t
    q = model.addVars(T, A, vtype = GRB.BINARY, name = "q") # if aisle a is the last aisle with a pick for batch t
    q_idx = model.addVars(T, lb=0, ub = warehouse_data.num_aisles, vtype = GRB.INTEGER, name = "q_index") # the index of the last picked-from aisle for batch t
    F = model.addVars(T, vtype = GRB.BINARY, name = "F") # if the index of the first picked-from aisle is odd (down)
    Q = model.addVars(T, vtype = GRB.BINARY, name = "Q") # if the index of the last aisle picked-from aisle is even (up)
    w = model.addVars(T, vtype = GRB.BINARY, name = "w") # auxiliary variable which takes the value 1 if fewer than two aisles are picked from for batch t
    Pen = model.addVars(T, vtype = GRB.BINARY, name = "First_aisle_only_penalty") # an indicator for whether only the first aisle contains a pick (and a horizontal penalty of the 2M needs to be applied)
    p = model.addVars(p_combs, vtype = GRB.BINARY, name = "p") # if aisles a and b share a direction and form a consecutive pair of picked-from aisles for batch t
    E = model.addVars(T, vtype = GRB.BINARY, name = "E") # if batch t is non-empty
    dist = model.addVars(T, vtype=GRB.CONTINUOUS, name="dist") # the distance travelled for batch T


    if warm_start == True:

        batch_contents = {
            batch_id: {
                i: contents
                for i, contents in enumerate(batch.values(), start=1)
            }
            for batch_id, batch in batch_contents.items()
        }

        model.update()
        
        # Initialise all variables to zero
        for var in model.getVars():
            var.Start = 0

        for t,cages in batch_contents.items():
            for c,contents in cages.items():
                for (k,o), quantity in contents.items():
                    y[o,k,t,c].Start = quantity
                    yp[o,k,t,c].Start = 1
                    Y[o,t,c].Start = 1
                    YP[k,t].Start = 1

        for t in batch_contents.keys():
            if not any(batch_contents[t].values()):
                E[t].Start = 1

        for t, distance in dist_by_batch.items():
            dist[t].Start = distance

        for t, aisles in batch_aisles.items():
            for a in aisles:
                z[t,a].Start = 1

            if len(aisles) > 0:
                first_aisle = min(aisles)
                f[t,first_aisle].Start = 1
                if first_aisle % 2 == 1:
                    F[t].Start = 1
            
                last_aisle = max(aisles)
                q[t,last_aisle].Start = 1
                q_idx[t].Start = last_aisle

                if last_aisle % 2 == 0:
                    Q[t].Start = 1

            elif len(aisles) == 0:
                Q[t].Start = 1

            if len(aisles) <= 1:
                w[t].Start = 1
                if 0 in aisles:
                    Pen[t].Start = 1

            for pair in zip(aisles,aisles[1:]):
                if (pair[1]-pair[0]) % 2 == 0:
                    p[t,pair[0],pair[1]].Start = 1
            
            for t, batch in batch_contents.items():
                for c, cage in batch.items():
                    prods = [k for (k,(a,b)) in cage.keys()]
                    for k in prods:
                        aisle = next((i for i, values in aisle_assignments.items() if k in values), None)
                        zp[k,t,aisle].Start = 1
                        
        remaining_batches = [
            t 
            for t in T
            if t not in batch_contents
        ]

        for t in remaining_batches:
            E[t].Start = 1
            w[t].Start = 1
            
    model.update()

    #for var in model.getVars():
    #    if var.Start != 0:
    #        print(var.VarName, var.Start)

    # the constraints
    for o in O:
        for k in order_const_dict[o]:
            model.addConstr(
                gp.quicksum(y[o,k,t,c] for c in C for t in T) == dem_dict[(o,k)],
                name = f"assign_all_units_of_SKU_{k}_from_order_{o}"
            )
    
    for o, k, t, c in yp_combs:
        model.addConstr(
            Y[o,t,c] >= yp[o,k,t,c],
            name = f"define_Y"
        )

        m = m_dict[(o,k)]
        model.addConstr(
            y[o,k,t,c] <= m*yp[o,k,t,c],
            name = f"flag_yp_when_product_{k}_from_order_{o}_assigned_to_cage_{c}_of_batch_{t}"
        )

    for t in T:
        model.addConstr(
            q_idx[t] == gp.quicksum(a*q[t,a] for a in A),
            name = f"retrieving_the_index_of_the_last_aisle_with_a_pick_for_batch_{t}"
        )

        model.addConstr(
            F[t] == gp.quicksum(f[t,a] for a in A_odd),
            name = f"if_the_first_aisle_with_a_pick_in_batch_{t}_is_odd_indexed"
        )

        model.addConstr(
            Q[t] == gp.quicksum(q[t,a] for a in A_even),
            name = f"if_the_last_aisle_with_a_pick_for_batch_{t}_is_even_indexed"
        )

        model.addConstr(
            gp.quicksum(z[t,a] for a in A) >= 2*(1-w[t]),
            name = f"if_fewer_than_two_aisles_visited_then_w_forced_to_one_batch_{t}"
        )

        model.addGenConstrAnd(
            Pen[t], [w[t],z[t,0]],
            name = f"enforce_first_aisle_penalty_batch_{t}_if_fewer_than_two_aisles_contain_picks_and_first_aisle_contains_a_pick"
        )

        model.addConstr(
            gp.quicksum(f[t,a] for a in A) + E[t] == 1,
            name = f"exactly_one_aisle_is_the_first_aisle_with_a_pick_for_batch_{t}_if_the_batch_is_non_empty"
        )

        model.addConstr(
            gp.quicksum(q[t,a] for a in A) + E[t] == 1,
            name = f"exactly_one_aisle_is_the_last_aisle_with_a_pick_for_batch_{t}_if_the_batch_is_non_empty"
        )

        model.addConstr(
            gp.quicksum(Y[o,t,c] for o in O for c in C) + E[t] >= 1,
            name = f"if_no_products_assigned_to_batch_{t}_then_E_{t}_equals_1"
        )

        model.addConstr(
            dist[t] == L * (
                gp.quicksum(
                    z[t,a] for a in A
                ) + gp.quicksum(
                    p[t,a,b] 
                    for a in A 
                    for b in A 
                    if b > a if (t,a,b) in p
                ) + F[t] + Q[t]
            ) 
                + 2 * M * q_idx[t]
                + 2 * M * Pen[t],
            name = f"the_distance_for_batch_{t}"
        )
        
    for o in O:
        for t in T:    
            for c in C:
                model.addConstr(
                    E[t] <= 1 - Y[o,t,c],
                    name = f"set_E_to_0_if_batch_{t}_is_non-empty"
                )

    for t in T:
        for c in C:
            model.addConstr(
                gp.quicksum(y[o,k,t,c]*W[k] for o in O for k in order_const_dict[o]) <= cage_weight_capacity,
                name = f"cage_weight_capacity"
            )

            model.addConstr(
                gp.quicksum(y[o,k,t,c]*V[k] for o in O for k in order_const_dict[o]) <= cage_volume_capacity,
                name = f"cage_volume_capacity"
            )

            model.addConstr(
                gp.quicksum(Y[o,t,c] for o in O) <= cage_data.max_orders_per_cage,
                name = f"permit_up_to_{cage_data.max_orders_per_cage}_orders_assigned_to_cage_{c}_of_batch_{t}"
            )

    for t, a, b in p_combs:
        if (b-a)%2 == 0:
            model.addConstr(
                p[t,a,b] >= z[t,a] + z[t,b] - gp.quicksum(z[t,k] for k in range(a+1,b)) - 1,
                name = f"enforce_p_{t}_{a}_{b}"
            )
        
    for t in T:
        for a in A:
            model.addConstr(
                f[t,a] <= z[t,a],
                name = f"aisle_{a}_can_only_be_the_first_aisle_with_a_pick_for_batch_{t}_if_it_contains_a_pick"
            )

            model.addConstr(
                q[t,a] <= z[t,a],
                name = f"aisle_{a}_can_only_be_the_last_aisle_with_a_pick_for_batch_{t}_if_it_contains_a_pick"
            )

            model.addGenConstrIndicator(
                f[t,a], 1, gp.quicksum(z[t,k] for k in range(a)) == 0,
                name = f"if_aisle_{a}_is_the_first_aisle_to be_visited_for_batch_{t}_then_no_previous_aisles_have_been_visited_in_that_batch"
            )

            model.addGenConstrIndicator(
                q[t,a], 1, gp.quicksum(z[t,k] for k in range(a+1, warehouse_data.num_aisles)) == 0,
                name = f"if_aisle_{a}_is_the_last_aisle_to_be_visited_for_batch_{t}_then_no_further_aisles_will_be_visited_in_that_batch"
            )

    for o in O:
        for c in C:
            for k,t,a in zp_combs:
                if B_dict[(o,k)] == 1:
                    model.addConstr(
                        z[t,a] >= yp[o,k,t,c] + zp[k,t,a] - 1,
                        name = f"if_product_{k}_from_order_{o}_assigned_to_cage_{c}_of_batch_{t}_and_we_pick_that_product_from_aisle_{a}_then_that_batch_must_enter_that_aisle"
                    )
    for k in P:
        for t in T:
            model.addConstr(
                YP[k,t] == gp.quicksum(zp[k,t,a] for a in R[k]),
                name = f"if_product_{k}_assigned_to_batch_{t}_then_that_batch_must_pick_that_product"
            )
    
    for t in T:
        for c in C:
            for o in O:
                for k in order_const_dict[o]:
                    model.addConstr(
                        YP[k,t] >= yp[o,k,t,c],
                        name = f"flag_YP_if_batch_{t}_contains_any_units_of_product_{k}"
                    )
        if t > 1:
            model.addConstr(
                dist[t] <= dist[t-1],
                name = f"batch_symmetry_breaking_batch_{t}"
            )

        for c in C:
            if c > 1:
                model.addConstr(
                    gp.quicksum(W[k]*y[o,k,t,c] for o in O for k in order_const_dict[o]) <= gp.quicksum(W[k]*y[o,k,t,c-1] for o in O for k in order_const_dict[o]),
                    name = f"cage_symmetry_breaking_cage_{c}_batch_{t}"
                )

    model.setObjective(
        gp.quicksum(dist[t] for t in T), GRB.MINIMIZE
    )

    model.optimize()

    if model.status == GRB.INFEASIBLE:
        model.computeIIS()
        model.write("infeasible.ilp")
        return None, None
    
    else:
        batches = set(t for _, _, t, _ in y_combs)
        cages = set(c for _, _, _, c in y_combs)

        distance = model.ObjVal
        batches_dict = {}

        for t in batches:
            batch_dict = {}

            for c in cages:
                products = []

                for o in O:
                    for k in P:
                        if (o,k,t,c) in y_combs:
                            if y[o,k,t,c].X > 0:
                                products.extend([k] * int(y[o,k,t,c].X))

                batch_dict[f"cage {c}"] = products

            batches_dict[f"batch {t}"] = batch_dict
    
    batch_aisles = {
        t:[
            a 
            for a in A
            if z[t,a].X > 0.5
        ] for t in T
    }

    return model.Status, model.Runtime, model.MIPGap, distance, batches_dict, batch_aisles

from collections import deque, Counter
from itertools import product
import math
import time
from typing import Any

warehouse_data = WarehouseData(
    num_aisles=70,
    num_bays=60
)

def batching_heuristic(
        orders: dict[int, list[int]],
        weights_dict: dict[int, float],
        volumes_dict: dict[int, float],
        cage_data: CageData,
        prod_assignments: dict[int, tuple[int, int]],
        aisle_assignments:dict[int,list[int]],
        cages_per_batch: int = 5,
        verbose: bool = False,
        **unused: Any
):

    start_time = time.perf_counter()

    def debug(message):
        if verbose:
            elapsed = time.perf_counter() - start_time
            print(
                f"[{elapsed:.3f}s] {message}",
                flush=True
            )

    debug("Starting batching heuristic.")

    # --------------------------------------------------
    # 1. Initialise capacities
    # --------------------------------------------------

    cage_weight_capacity = (
        cage_data.cage_weight_capacity * cage_data.fill_frac
    )

    cage_volume_capacity = (
        cage_data.cage_volume_capacity * cage_data.fill_frac
    )

    if cages_per_batch <= 0:
        raise ValueError("cages_per_batch must be positive.")

    if cage_data.max_orders_per_cage < 1:
        raise ValueError("max_orders_per_cage must be positive.")

    debug(
        f"Cage capacities: "
        f"weight={cage_weight_capacity:.2f}, "
        f"volume={cage_volume_capacity:.2f}"
    )

    # --------------------------------------------------
    # 2. Construct storage location indices
    # --------------------------------------------------

    sol_prods = set(prod_assignments.keys())

    aisles = list(range(70))
    bays = list(range(1, 61))

    slot_idx = {}

    for aisle, bay in product(aisles, bays):

        slot_idx[(aisle, bay)] = (
            60 * aisle + bay
            if aisle % 2 == 0
            else 60 * aisle + (61 - bay)
        )

    prod_idx = {
        k: slot_idx[prod_assignments[k]]
        for k in sol_prods
    }

    debug("Storage location indices constructed.")

    # --------------------------------------------------
    # 3. Create product-order pairs
    # --------------------------------------------------

    # Each occurrence is represented separately.
    # For example, if order 1 contains [5, 5, 8],
    # we create [(5, 1), (5, 1), (8, 1)].

    prods_in_orders = [
        (prod, order_id)
        for order_id, products in orders.items()
        for prod in products
    ]

    num_prods = len(prods_in_orders)

    debug(
        f"Number of orders: {len(orders)}"
    )

    debug(
        f"Number of product occurrences: {num_prods}"
    )

    debug(
        f"Number of distinct products: "
        f"{len(set(prod for prod, _ in prods_in_orders))}"
    )

    # --------------------------------------------------
    # 4. Sort products by storage location
    # --------------------------------------------------

    prods_sorted = deque(
        sorted(
            prods_in_orders,
            key=lambda x: prod_idx[x[0]]
        )
    )

    debug("Products sorted by storage location.")

    # --------------------------------------------------
    # 5. Initialise cages
    # --------------------------------------------------

    cage_idx = 1

    cages = {cage_idx: []}
    cage_orders = {cage_idx: []}

    cage_weights = {cage_idx: 0}
    cage_volumes = {cage_idx: 0}

    # NEW: Track product-order occurrences in each cage.
    cage_contents = {cage_idx: []}

    # Used only to validate the solution.
    assigned_occurrences = Counter()

    num_placed = 0

    debug("Entering main placement loop.")

    # --------------------------------------------------
    # 6. Main placement loop
    # --------------------------------------------------

    while prods_sorted:

        # Each iteration handles exactly one occurrence.
        prod, order = prods_sorted.popleft()

        placed = False

        prod_weight = weights_dict[prod]
        prod_volume = volumes_dict[prod]

        # A product that exceeds cage capacity
        # cannot be assigned to any feasible cage.

        if (
            prod_weight > cage_weight_capacity
            or prod_volume > cage_volume_capacity
        ):
            raise ValueError(
                f"Product {prod} from order {order} "
                f"exceeds cage capacity."
            )

        # Search existing cages.

        for cage in cages:

            weight_feasible = (
                cage_weights[cage] + prod_weight
                <= cage_weight_capacity
            )

            volume_feasible = (
                cage_volumes[cage] + prod_volume
                <= cage_volume_capacity
            )

            if not (weight_feasible and volume_feasible):
                continue

            # Case 1: Order already present in cage.

            if order in cage_orders[cage]:

                cages[cage].append(prod)

                # NEW: Record originating order.
                cage_contents[cage].append((prod, order))

                cage_weights[cage] += prod_weight
                cage_volumes[cage] += prod_volume

                placed = True
                break

            # Case 2: New order can be added to cage.

            elif (
                len(cage_orders[cage])
                < cage_data.max_orders_per_cage
            ):

                cage_orders[cage].append(order)

                cages[cage].append(prod)

                # NEW: Record originating order.
                cage_contents[cage].append((prod, order))

                cage_weights[cage] += prod_weight
                cage_volumes[cage] += prod_volume

                placed = True
                break

        # Case 3: No existing cage is suitable.

        if not placed:

            cage_idx += 1

            cages[cage_idx] = [prod]
            cage_orders[cage_idx] = [order]

            # NEW: Initialise product-order contents.
            cage_contents[cage_idx] = [(prod, order)]

            cage_weights[cage_idx] = prod_weight
            cage_volumes[cage_idx] = prod_volume

            placed = True

            debug(
                f"Created cage {cage_idx} "
                f"for product {prod}, order {order}."
            )

        # Record successful placement.

        assigned_occurrences[(prod, order)] += 1

        num_placed += 1

        # Periodic progress reporting.

        if num_placed % 100 == 0 or num_placed == num_prods:

            debug(
                f"Progress: {num_placed}/{num_prods} "
                f"occurrences placed "
                f"({100 * num_placed / num_prods:.1f}%). "
                f"Cages: {len(cages)}. "
                f"Remaining: {len(prods_sorted)}."
            )

    debug("Main placement loop completed.")

    # --------------------------------------------------
    # 7. Validate product assignments
    # --------------------------------------------------

    debug("Validating product assignments.")

    original_occurrences = Counter(prods_in_orders)

    assert assigned_occurrences == original_occurrences, (
        "Product-order occurrences do not match "
        "the original orders."
    )

    assert (
        sum(len(cage) for cage in cages.values())
        == num_prods
    ), "Incorrect total number of placed products."

    # NEW: Validate recorded cage contents.
    recorded_occurrences = Counter(
        occurrence
        for contents in cage_contents.values()
        for occurrence in contents
    )

    assert recorded_occurrences == original_occurrences, (
        "Recorded cage contents do not match "
        "the original product-order occurrences."
    )

    # Validate cage capacities and order limits.

    for cage in cages:

        assert (
            cage_weights[cage]
            <= cage_weight_capacity + 1e-9
        ), f"Cage {cage} exceeds weight capacity."

        assert (
            cage_volumes[cage]
            <= cage_volume_capacity + 1e-9
        ), f"Cage {cage} exceeds volume capacity."

        assert (
            len(cage_orders[cage])
            <= cage_data.max_orders_per_cage
        ), f"Cage {cage} exceeds maximum orders."

    debug("All validation checks passed.")

    # --------------------------------------------------
    # 8. Create batches
    # --------------------------------------------------

    num_batches = math.ceil(
        len(cages) / cages_per_batch
    )

    batches = {}

    for b in range(num_batches):

        batches[b+1] = {
            k: v
            for k, v in cages.items()
            if k in range(
                b * cages_per_batch + 1,
                (b + 1) * cages_per_batch + 1
            )
        }

    # --------------------------------------------------
    # 9. Calculate picking distances for the original batches
    # --------------------------------------------------

    _, batch_distances, _ = calculate_distance_all_batches(
        batches=batches,
        aisle_assignments=aisle_assignments,
        warehouse_data=warehouse_data
    )

    # Sort batches in decreasing order of picking distance.
    # Keep their original batch IDs.
    batches_sorted = sorted(
        batches.items(),
        key=lambda item: batch_distances[item[0]],
        reverse=True
    )

    batches_sorted = {
        new_id: batch
        for new_id, (_, batch) in enumerate(batches_sorted, start=1)
    }

    # --------------------------------------------------
    # 10. Sort and renumber cages, keeping contents aligned
    # --------------------------------------------------

    batches_cage_sorted = {}
    batch_contents = {}
    aisles_visited = {}

    for batch_id, batch in batches_sorted.items():
        # Retain original cage IDs until the contents have been copied.
        sorted_cages = sorted(
            batch.items(),
            key=lambda item: cage_weights[item[0]],
            reverse=True
        )

        batches_cage_sorted[batch_id] = {}
        batch_contents[batch_id] = {}

        for new_cage_id, (old_cage_id, products) in enumerate(
            sorted_cages, start=1
        ):
            batches_cage_sorted[batch_id][new_cage_id] = products
            batch_contents[batch_id][new_cage_id] = dict(
                Counter(cage_contents[old_cage_id])
            )

        # Aisles are properties of batches, not cage indices.
        aisles_visited[batch_id] = list({
            prod_assignments[prod][0]
            for products in batch.values()
            for prod in products
        })

    # Check the renumbering has preserved every product-order occurrence.
    reordered_occurrences = Counter()
    for batch in batch_contents.values():
        for cage in batch.values():
            reordered_occurrences.update(cage)
    assert reordered_occurrences == original_occurrences, (
        "Renumbered cage contents do not match original orders."
    )

    # --------------------------------------------------
    # 11. Final summary
    # --------------------------------------------------

    elapsed = time.perf_counter() - start_time
    debug(
        f"HEURISTIC COMPLETE: "
        f"{num_prods} occurrences, "
        f"{len(cages)} cages, "
        f"{num_batches} batches, "
        f"{elapsed:.4f} seconds."
    )

    return batches_cage_sorted, aisles_visited, batch_contents