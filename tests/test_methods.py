"""Checks of the core methods on small examples with known answers.
Run with:  python -m pytest -q   (or  python tests/test_methods.py)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import access as ac  # noqa: E402
from src import optimise as op  # noqa: E402
from src import settlements as se  # noqa: E402


def test_cost_raster_walking():
    # 100 m at 5 km/h takes 1.2 minutes
    assert abs(ac.cost_raster(np.array([[5.0]]), 100)[0, 0] - 1.2) < 1e-12


def test_travel_time_straight_line():
    cost = np.full((1, 11), 1.2)            # 1 km strip of 100 m walking cells
    tt = ac.travel_time(cost, [(0, 0)])
    # MCP averages the two cell costs per step: 10 steps x 1.2 min = 12 min
    assert abs(tt[0, 10] - 12.0) < 1e-9


def test_windowed_coverage_matches_full_grid():
    rng = np.random.default_rng(1)
    cost = rng.uniform(0.8, 3.0, size=(120, 120))
    demand = pd.DataFrame({"row": rng.integers(0, 120, 200), "col": rng.integers(0, 120, 200),
                           "population": rng.integers(1, 500, 200)})
    cand = demand.sample(15, random_state=2)
    fast = op.coverage_sets(cost, cand, demand, 20)
    for j, row in cand.iterrows():
        tt = ac.travel_time(cost, [(int(row["row"]), int(row["col"]))])
        full = set(demand.index[tt[demand["row"], demand["col"]] <= 20])
        assert fast[j] == full


def test_mclp_hand_example():
    demand = pd.DataFrame({"population": [100, 50, 80, 10]}, index=[10, 11, 12, 13])
    cand = pd.DataFrame({"population": [1, 1, 1]}, index=[0, 1, 2])
    sets = {0: {10, 11}, 1: {12}, 2: {11, 12, 13}}
    chosen, covered, status = op.solve_mclp(demand, cand, sets, 1)
    assert status == "Optimal" and chosen == [0]            # 150 people beats 140 and 80
    chosen, covered, status = op.solve_mclp(demand, cand, sets, 2)
    assert sorted(chosen) == [0, 2] and sorted(covered) == [10, 11, 12, 13]


def test_degree_of_urbanisation():
    pop = np.zeros((60, 60))
    pop[0:30, 0:30] = 25.0                  # 2,500 people/km², 9 km² -> 22,500: too small for a centre
    pop[30:60, 30:60] = 25.0
    big = np.zeros((100, 100))
    big[0:50, 0:50] = 25.0                  # 25 km² at 2,500/km² = 62,500 people -> urban centre
    cls, _, _ = se.degree_of_urbanisation(big, factor=10)
    assert (cls[0:50, 0:50] == 3).all() and (cls[60:, 60:] == 1).all()
    cls, _, _ = se.degree_of_urbanisation(pop, factor=10)
    assert (cls[0:30, 0:30] == 2).all()     # dense but under 50,000 -> urban cluster


def test_dbscan_separates_villages():
    pop = np.zeros((50, 50))
    pop[5:8, 5:8] = 10                      # village A
    pop[30:33, 30:34] = 20                  # village B, far away
    s, _ = se.delineate(pop, from_origin(0, 5000, 100, 100), eps_m=200)
    assert len(s) == 2
    assert sorted(s["population"].round().tolist()) == [90, 240]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
