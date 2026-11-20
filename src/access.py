"""
access.py
---------
Travel-time model.

The study area is a grid of 100 m cells. Each cell gets a crossing time:

    t_cell (minutes) = (cell size in km) / speed (km/h) * 60

where the speed is that of the fastest road in the cell, or walking speed off-road.
The travel time from every cell to the nearest facility is the least-cost path
through this grid (Dijkstra-type accumulated cost, diagonal moves weighted by sqrt 2),
computed with scikit-image's MCP_Geometric.
"""
import warnings

import numpy as np
from rasterio import features
from skimage.graph import MCP_Geometric


def speed_raster(roads, cfg, transform, shape, mode="motorised"):
    tr = cfg["travel"]
    speed = np.full(shape, tr["off_road_kmh"], dtype="float64")
    if mode == "walking":
        table = {k: tr["walking_on_road_kmh"] for k in tr["motorised"]}
    else:
        table = tr["motorised"]
    # burn slowest first so faster roads overwrite them
    for hw, kmh in sorted(table.items(), key=lambda kv: kv[1]):
        sel = roads[roads["highway"] == hw]
        if sel.empty:
            continue
        burned = features.rasterize(((g, 1) for g in sel.geometry), out_shape=shape,
                                    transform=transform, fill=0, all_touched=True, dtype="uint8")
        speed = np.where(burned == 1, np.maximum(speed, kmh), speed)
    return speed


def cost_raster(speed, cell_m):
    return (cell_m / 1000.0) / speed * 60.0          # minutes to cross one cell


def points_to_cells(gdf, transform, shape):
    rows, cols = [], []
    inv = ~transform
    for p in gdf.geometry:
        c, r = inv * (p.x, p.y)
        r, c = int(np.floor(r)), int(np.floor(c))
        if 0 <= r < shape[0] and 0 <= c < shape[1]:
            rows.append(r)
            cols.append(c)
    return list(zip(rows, cols))


def travel_time(cost, start_cells, max_minutes=None):
    """Minutes from every cell to the nearest start cell (np.inf beyond max_minutes)."""
    mcp = MCP_Geometric(cost, fully_connected=True)
    with warnings.catch_warnings():
        # max_cumulative_cost is deprecated in scikit-image 0.26 but still supported;
        # requirements.txt pins 0.26 so results stay reproducible
        warnings.simplefilter("ignore", FutureWarning)
        cum, _ = mcp.find_costs(start_cells, max_cumulative_cost=max_minutes)
    return cum


def coverage_stats(tt, pop, thresholds):
    total = pop.sum()
    out = {}
    for t in thresholds:
        out[t] = 100.0 * pop[tt <= t].sum() / total
    return out


def population_weighted_mean(tt, pop):
    ok = np.isfinite(tt) & (pop > 0)
    return float((tt[ok] * pop[ok]).sum() / pop[ok].sum())


def rural_access_index(roads, cfg, pop, transform, shape, rural_mask):
    """SDG 9.1.1: share of the rural population living within 2 km of an all-season road.
    OpenStreetMap does not record seasonality reliably, so tertiary and higher roads are
    used as the all-season proxy (stated as a limitation)."""
    allseason = roads[roads["highway"].isin(cfg["access"]["all_season_roads"])]
    buf = allseason.buffer(cfg["access"]["rural_access_buffer_km"] * 1000)
    near = features.rasterize(((g, 1) for g in buf.geometry), out_shape=shape,
                              transform=transform, fill=0, dtype="uint8") == 1
    rural_pop = pop[rural_mask].sum()
    return 100.0 * pop[rural_mask & near].sum() / rural_pop if rural_pop else np.nan
