"""
optimise.py
-----------
Where should new health facilities go?

Maximal Covering Location Problem (Church & ReVelle, 1974):

    maximise    sum_i  w_i * y_i                 (people newly covered)
    subject to  y_i <= sum_{j in N_i} x_j        (settlement i is covered only if a chosen
                                                  site j lies within the coverage time)
                sum_j x_j <= p                   (at most p new facilities)
                x_j, y_i in {0, 1}

w_i is the population of settlement i that is currently beyond the coverage time,
N_i is the set of candidate sites that can reach i within that time, and x_j = 1
if a facility is built at candidate site j. Solved exactly with the open-source CBC solver through PuLP.
"""
import numpy as np
import pandas as pd
import pulp

from .access import travel_time


def coverage_sets(cost, candidates, demand, minutes):
    """For each candidate site, which unserved settlements can it reach within `minutes`?

    Each search runs on a window around the candidate. Nothing outside the window can be
    reached in time: even along the fastest cells, a path of `radius` cells already costs
    at least `minutes`. The result is therefore identical to searching the whole grid,
    only much faster."""
    dem_rc = demand[["row", "col"]].to_numpy()
    radius = int(np.ceil(minutes / float(cost.min()))) + 2
    H, W = cost.shape
    sets = {}
    for j, cand in candidates.iterrows():
        r, c = int(cand["row"]), int(cand["col"])
        r0, r1 = max(r - radius, 0), min(r + radius + 1, H)
        c0, c1 = max(c - radius, 0), min(c + radius + 1, W)
        tt = travel_time(cost[r0:r1, c0:c1], [(r - r0, c - c0)], max_minutes=minutes)
        inside = (dem_rc[:, 0] >= r0) & (dem_rc[:, 0] < r1) & (dem_rc[:, 1] >= c0) & (dem_rc[:, 1] < c1)
        reach = np.zeros(len(dem_rc), bool)
        reach[inside] = tt[dem_rc[inside, 0] - r0, dem_rc[inside, 1] - c0] <= minutes
        sets[j] = set(demand.index[reach])
    return sets


def solve_mclp(demand, candidates, sets, p):
    prob = pulp.LpProblem("MCLP", pulp.LpMaximize)
    x = {j: pulp.LpVariable(f"x_{j}", cat="Binary") for j in candidates.index}
    y = {i: pulp.LpVariable(f"y_{i}", cat="Binary") for i in demand.index}
    covers = {i: [] for i in demand.index}
    for j, s in sets.items():
        for i in s:
            covers[i].append(j)
    prob += pulp.lpSum(demand.loc[i, "population"] * y[i] for i in demand.index)
    for i in demand.index:
        prob += y[i] <= pulp.lpSum(x[j] for j in covers[i])
    prob += pulp.lpSum(x.values()) <= p
    prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=300))
    chosen = [j for j in candidates.index if x[j].value() > 0.5]
    covered = [i for i in demand.index if y[i].value() > 0.5]
    return chosen, covered, pulp.LpStatus[prob.status]


def greedy_curve(demand, sets, p_max):
    """Population newly covered as facilities are added one at a time (greedy).
    Used only to draw the diminishing-returns curve; the reported sites come from
    the exact MCLP solution."""
    remaining = dict(sets)
    covered, gains = set(), []
    pop = demand["population"]
    for _ in range(p_max):
        best, best_gain = None, 0.0
        for j, s in remaining.items():
            g = pop[list(s - covered)].sum() if s - covered else 0.0
            if g > best_gain:
                best, best_gain = j, g
        if best is None:
            gains.append(0.0)
            continue
        covered |= remaining.pop(best)
        gains.append(best_gain)
    return np.cumsum(gains)
