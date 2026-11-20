"""
settlements.py
--------------
Where do people live, and which places are rural?

1. Degree of Urbanisation (UN Statistical Commission, 2020; Dijkstra et al., 2021).
   Population is summed on a 1 km grid. Contiguous cells (4-connected) with at least
   1,500 people/km² and 50,000 people in total form an *urban centre*; contiguous cells
   (8-connected) with at least 300 people/km² and 5,000 people form an *urban cluster*
   (towns and semi-dense areas). Everything else is *rural*.

2. Rural settlement delineation with DBSCAN (machine learning, unsupervised).
   Populated 100 m cells in rural areas that lie closer than `eps` metres are grouped
   into one settlement, so every hamlet and village becomes an object with a population,
   area and centre.

3. Rural settlement typology with k-means (machine learning, unsupervised).
   Settlements are clustered on log population, log area and log density, and the
   clusters are named from smallest to largest.
"""
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler

TYPE_NAMES = {2: ["Hamlet", "Village"],
              3: ["Hamlet", "Village", "Large village"],
              4: ["Homestead cluster", "Hamlet", "Village", "Large village"]}
DOU_NAMES = {3: "Urban centre", 2: "Urban cluster", 1: "Rural"}


def _clusters(mask, pop1k, min_total, connectivity):
    structure = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    lab, n = ndimage.label(mask, structure=structure)
    if n == 0:
        return np.zeros_like(mask, bool)
    totals = ndimage.sum(pop1k, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = totals >= min_total
    return keep[lab]


def degree_of_urbanisation(pop, factor, centre=(1500, 50000), cluster=(300, 5000)):
    """Classify every 100 m cell as urban centre (3), urban cluster (2) or rural (1),
    using the 1 km Degree of Urbanisation grid. `factor` = 1 km / cell size."""
    h, w = pop.shape
    H, W = int(np.ceil(h / factor)), int(np.ceil(w / factor))
    padded = np.zeros((H * factor, W * factor))
    padded[:h, :w] = pop
    pop1k = padded.reshape(H, factor, W, factor).sum(axis=(1, 3))     # people per km²
    uc = _clusters(pop1k >= centre[0], pop1k, centre[1], 4)
    ucl = _clusters(pop1k >= cluster[0], pop1k, cluster[1], 8) & ~uc
    cls1k = np.where(uc, 3, np.where(ucl, 2, 1))
    cls = np.repeat(np.repeat(cls1k, factor, axis=0), factor, axis=1)[:h, :w]
    return cls, cls1k, pop1k


def delineate(pop, transform, eps_m, min_samples=1, mask=None):
    sel = pop > 0 if mask is None else (pop > 0) & mask
    r, c = np.nonzero(sel)
    xs = transform.c + (c + 0.5) * transform.a
    ys = transform.f + (r + 0.5) * transform.e
    labels = DBSCAN(eps=eps_m, min_samples=min_samples, algorithm="ball_tree").fit_predict(
        np.column_stack([xs, ys]))
    cells = pd.DataFrame({"row": r, "col": c, "x": xs, "y": ys, "pop": pop[r, c], "sid": labels})
    cell_area_km2 = abs(transform.a * transform.e) / 1e6
    g = cells.groupby("sid")
    s = pd.DataFrame({"population": g["pop"].sum(), "n_cells": g.size()})
    s["area_km2"] = s["n_cells"] * cell_area_km2
    s["density_per_km2"] = s["population"] / s["area_km2"]
    # centre = the most populous cell of the settlement (a place where people actually live)
    idx = g["pop"].idxmax()
    for k in ("row", "col", "x", "y"):
        s[k] = cells.loc[idx, k].values
    return s.reset_index(), cells


def typology(s, n_types=3, seed=42):
    X = np.log10(s[["population", "area_km2", "density_per_km2"]].clip(lower=1e-3))
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=n_types, n_init=20, random_state=seed).fit(Xs)
    s = s.copy()
    s["cluster"] = km.labels_
    order = s.groupby("cluster")["population"].median().sort_values().index
    names = TYPE_NAMES.get(n_types, [f"Type {i + 1}" for i in range(n_types)])
    s["settlement_type"] = s["cluster"].map({c: names[i] for i, c in enumerate(order)})
    return s, km
