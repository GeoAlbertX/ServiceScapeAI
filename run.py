"""
ServiceScape AI: run the full analysis.

    python run.py

Steps
  1. Load boundaries, population, facilities and roads (downloaded once, cached in data/raw/)
  2. Classify the state into urban centres, urban clusters and rural areas
     (Degree of Urbanisation) and delineate rural settlements (DBSCAN + k-means)
  3. Build walking and motorised travel-time surfaces
  4. Measure access to public health facilities and public primary schools,
     by area type, settlement type and LGA
  5. Choose sites for new public health facilities (Maximal Covering Location Problem)
  6. Write figures, tables and results/RESULTS.md
"""
import time
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
from rasterio import features

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

from src import access as ac  # noqa: E402
from src import data as dt  # noqa: E402
from src import optimise as op  # noqa: E402
from src import settlements as se  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIG, TAB = OUT / "figures", OUT / "tables"
for d in (FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "font.size": 9.5,
                     "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False})
TYPE_COLOURS = {"Hamlet": "#fdae61", "Village": "#a6d96a", "Large village": "#1a9641"}
DOU_COLOURS = {"Urban centre": "#5e3c99", "Urban cluster": "#b2abd2", "Rural": "#f7f7f7"}
SRC = ("Data: WorldPop 2020 (constrained), GRID3 Nigeria health facilities v4.0 and schools, "
       "OpenStreetMap contributors, geoBoundaries/GRID3")


def step(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save(fig, name):
    fig.text(0.01, 0.005, SRC, fontsize=6.5, color="#6b7280", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def pct(pop, mask, sub=None):
    base = pop[sub].sum() if sub is not None else pop.sum()
    num = pop[mask & sub].sum() if sub is not None else pop[mask].sum()
    return 100.0 * num / base if base else np.nan


def main():
    cfg = dt.load_config()
    st_name = cfg["study_area"]["state"]
    cell = cfg["study_area"]["cell_size_m"]
    hthr = cfg["access"]["health_thresholds_min"]
    sthr = cfg["access"]["school_threshold_min"]

    # ------------------------------------------------------------------ 1. data
    step("Loading boundaries")
    state, lgas = dt.boundaries(cfg)
    step("Loading population grid")
    pop_all, transform, shape, wp_total = dt.population_grid(cfg, state)
    in_state = features.rasterize(((g, 1) for g in state.geometry), out_shape=shape,
                                  transform=transform, fill=0, dtype="uint8") == 1
    pop = np.where(in_state, pop_all, 0.0)
    total_pop = pop.sum()
    step(f"  population in {st_name}: {total_pop:,.0f}")
    step("Loading facilities")
    fac = dt.facilities(cfg, state)
    state_geom = state.iloc[0].geometry
    n_in = {k: int(v.within(state_geom).sum()) for k, v in fac.items()}
    step(f"  inside the state: {n_in}")
    step("Loading roads")
    roads = dt.roads(cfg, state).to_crs(cfg["study_area"]["crs"])

    # ------------------------------------------------------------------ 2. urbanisation + settlements
    step("Degree of Urbanisation")
    u = cfg["urbanisation"]
    dou, dou1k, _ = se.degree_of_urbanisation(
        pop, int(1000 / cell), (u["urban_centre"]["density"], u["urban_centre"]["population"]),
        (u["urban_cluster"]["density"], u["urban_cluster"]["population"]))
    rural = (dou == 1) & (pop > 0)
    dou_tab = pd.DataFrame({"area_type": [se.DOU_NAMES[k] for k in (3, 2, 1)],
                            "population": [pop[dou == k].sum() for k in (3, 2, 1)]})
    dou_tab["share_%"] = 100 * dou_tab["population"] / total_pop
    dou_tab.round(1).to_csv(TAB / "degree_of_urbanisation.csv", index=False)

    step("Rural settlements: DBSCAN delineation + k-means typology")
    sets, cells = se.delineate(pop, transform, cfg["settlements"]["dbscan_eps_m"],
                               cfg["settlements"]["dbscan_min_samples"], mask=rural)
    sets, _ = se.typology(sets, cfg["settlements"]["n_types"])
    typ = sets.groupby("settlement_type").agg(
        settlements=("sid", "size"), population=("population", "sum"),
        median_population=("population", "median"), median_area_km2=("area_km2", "median"),
        median_density=("density_per_km2", "median")).sort_values("median_population")
    typ["share_of_rural_%"] = 100 * typ["population"] / typ["population"].sum()
    typ.round(2).to_csv(TAB / "rural_settlement_typology.csv")

    # ------------------------------------------------------------------ 3. travel time
    step("Travel-time surfaces")
    cost_w = ac.cost_raster(ac.speed_raster(roads, cfg, transform, shape, "walking"), cell)
    cost_m = ac.cost_raster(ac.speed_raster(roads, cfg, transform, shape, "motorised"), cell)
    cells_of = {k: ac.points_to_cells(v, transform, shape) for k, v in fac.items()}
    tt = {
        "public_health_walk": ac.travel_time(cost_w, cells_of["health_public"]),
        "any_health_walk": ac.travel_time(cost_w, cells_of["health_all"]),
        "public_health_motor": ac.travel_time(cost_m, cells_of["health_public"]),
        "public_school_walk": ac.travel_time(cost_w, cells_of["schools_public"]),
        "any_school_walk": ac.travel_time(cost_w, cells_of["schools_all"]),
    }
    TH = tt["public_health_walk"]
    TS = tt["public_school_walk"]

    # ------------------------------------------------------------------ 4. who is served
    step("Access statistics")
    labels = {"public_health_walk": "Public health facility, walking",
              "any_health_walk": "Any health facility (incl. private), walking",
              "public_health_motor": "Public health facility, motorised",
              "public_school_walk": "Public primary school, walking",
              "any_school_walk": "Any primary school (incl. private), walking"}
    rows = []
    for key, lab in labels.items():
        for t in (hthr if "health" in key else [sthr]):
            m = tt[key] <= t
            rows.append({"service": lab, "threshold_min": t,
                         "all_%": pct(pop, m), "urban_centre_%": pct(pop, m, dou == 3),
                         "urban_cluster_%": pct(pop, m, dou == 2), "rural_%": pct(pop, m, dou == 1),
                         "rural_people_beyond": pop[(~m) & (dou == 1)].sum()})
    acc = pd.DataFrame(rows)
    acc.round(2).to_csv(TAB / "access_summary.csv", index=False)

    mean_rural = float((TH[rural] * pop[rural]).sum() / pop[rural].sum())
    mean_urban = float((TH[dou == 3] * pop[dou == 3]).sum() / pop[dou == 3].sum())
    rai = ac.rural_access_index(roads, cfg, pop, transform, shape, dou == 1)

    r, c = cells["row"].to_numpy(), cells["col"].to_numpy()
    cells["tt_health"] = TH[r, c]
    cells["tt_school"] = TS[r, c]
    agg = cells.assign(wh=cells["pop"] * cells["tt_health"], ws=cells["pop"] * cells["tt_school"]) \
        .groupby("sid")[["wh", "ws", "pop"]].sum()
    sets = sets.set_index("sid")
    sets["tt_health_min"] = agg["wh"] / agg["pop"]
    sets["tt_school_min"] = agg["ws"] / agg["pop"]
    sets = sets.reset_index()
    cells = cells.merge(sets[["sid", "settlement_type"]], on="sid", how="left")

    by_type = []
    for tname in typ.index:
        g = cells[cells["settlement_type"] == tname]
        by_type.append({"settlement_type": tname, "population": g["pop"].sum(),
                        f"health_within_{hthr[0]}min_%": 100 * g.loc[g["tt_health"] <= hthr[0], "pop"].sum() / g["pop"].sum(),
                        f"health_within_{hthr[1]}min_%": 100 * g.loc[g["tt_health"] <= hthr[1], "pop"].sum() / g["pop"].sum(),
                        f"school_within_{sthr}min_%": 100 * g.loc[g["tt_school"] <= sthr, "pop"].sum() / g["pop"].sum(),
                        "mean_walk_min_to_health": (g["tt_health"] * g["pop"]).sum() / g["pop"].sum()})
    by_type = pd.DataFrame(by_type).set_index("settlement_type")
    by_type.round(2).to_csv(TAB / "access_by_rural_settlement_type.csv")

    lga_id = features.rasterize(((g, i + 1) for i, g in enumerate(lgas.geometry)), out_shape=shape,
                                transform=transform, fill=0, dtype="int32")
    lga_rows = []
    for i, name in enumerate(lgas["lga"], start=1):
        m = (lga_id == i) & (pop > 0)
        p = pop[m].sum()
        if p == 0:
            continue
        lga_rows.append({"lga": name, "population": p,
                         "rural_share_%": pct(pop, m & (dou == 1)) * total_pop / p,
                         f"health_within_{hthr[1]}min_walk_%": 100 * pop[m & (TH <= hthr[1])].sum() / p,
                         f"school_within_{sthr}min_walk_%": 100 * pop[m & (TS <= sthr)].sum() / p,
                         "mean_walk_min_to_health": float((TH[m] * pop[m]).sum() / p),
                         "rural_people_beyond_60min_health": pop[m & (dou == 1) & (TH > hthr[1])].sum()})
    lga_tab = pd.DataFrame(lga_rows).sort_values(f"health_within_{hthr[1]}min_walk_%")
    lga_tab.round(2).to_csv(TAB / "access_by_lga.csv", index=False)

    # ------------------------------------------------------------------ 5. optimisation
    oc = cfg["optimisation"]
    T = oc["coverage_min"]
    step(f"Siting new public health facilities (MCLP, {T}-minute walking coverage)")
    beyond = cells[cells["tt_health"] > T].groupby("sid")["pop"].sum()
    demand = sets.set_index("sid")
    demand["population"] = beyond.reindex(demand.index).fillna(0)
    demand = demand[demand["population"] > 0]
    cand = (demand[demand["population"] >= oc["candidate_min_population"]]
            .sort_values("population", ascending=False).head(oc["max_candidates"]))
    step(f"  rural settlements with people beyond {T} min: {len(demand):,} "
         f"({demand['population'].sum():,.0f} people); candidate sites: {len(cand)}")
    cov_sets = op.coverage_sets(cost_w, cand, demand, T)
    p_max = max(oc["p_values"])
    curve = op.greedy_curve(demand, cov_sets, p_max)
    opt_rows, chosen_by_p = [], {}
    for p in oc["p_values"]:
        chosen, covered, status = op.solve_mclp(demand, cand, cov_sets, p)
        chosen_by_p[p] = chosen
        newly = demand.loc[covered, "population"].sum()
        opt_rows.append({"new_facilities": len(chosen), "budget_p": p, "solver_status": status,
                         "people_newly_covered": newly,
                         "share_of_unserved_rural_%": 100 * newly / demand["population"].sum(),
                         "people_per_facility": newly / max(len(chosen), 1)})
    opt = pd.DataFrame(opt_rows)
    opt.round(1).to_csv(TAB / "optimisation_summary.csv", index=False)

    p_main = 20 if 20 in chosen_by_p else oc["p_values"][-1]
    new_sites = cand.loc[chosen_by_p[p_main]]
    new_cells = list(zip(new_sites["row"].astype(int), new_sites["col"].astype(int)))
    TH_after = ac.travel_time(cost_w, cells_of["health_public"] + new_cells)
    check = {"rural_within_T_before": pct(pop, TH <= T, dou == 1),
             "rural_within_T_after": pct(pop, TH_after <= T, dou == 1),
             "all_within_T_before": pct(pop, TH <= T),
             "all_within_T_after": pct(pop, TH_after <= T),
             "rural_people_newly_covered": pop[(TH > T) & (TH_after <= T) & (dou == 1)].sum()}

    xs_ = transform.c + (new_sites["col"] + 0.5) * transform.a
    ys_ = transform.f + (new_sites["row"] + 0.5) * transform.e
    sites = gpd.GeoDataFrame(
        {"settlement_id": new_sites.index, "settlement_type": new_sites["settlement_type"].values,
         "unserved_people_in_settlement": new_sites["population"].values,
         "current_walk_min_to_public_health": new_sites["tt_health_min"].values,
         "people_covered_if_built": [demand.loc[list(cov_sets[j]), "population"].sum() for j in new_sites.index]},
        geometry=gpd.points_from_xy(xs_, ys_), crs=cfg["study_area"]["crs"])
    sites = gpd.sjoin(sites, lgas, how="left", predicate="within").drop(columns="index_right")
    sites = sites.sort_values("people_covered_if_built", ascending=False)
    so = sites.to_crs(4326)
    so["longitude"], so["latitude"] = so.geometry.x, so.geometry.y
    for col in ("unserved_people_in_settlement", "people_covered_if_built", "current_walk_min_to_public_health"):
        so[col] = so[col].round(0).astype(int)
    so.drop(columns="geometry").round(5).to_csv(TAB / f"proposed_health_sites_p{p_main}.csv", index=False)

    worst = sets.sort_values("tt_health_min", ascending=False).head(50)
    ws = gpd.GeoDataFrame(worst, geometry=gpd.points_from_xy(worst["x"], worst["y"]), crs=cfg["study_area"]["crs"])
    ws = gpd.sjoin(ws, lgas, how="left", predicate="within").to_crs(4326)
    ws["longitude"], ws["latitude"] = ws.geometry.x, ws.geometry.y
    ws[["lga", "settlement_type", "population", "tt_health_min", "tt_school_min", "longitude", "latitude"]] \
        .round(4).to_csv(TAB / "least_served_rural_settlements.csv", index=False)

    # ------------------------------------------------------------------ 6. figures
    step("Figures")
    ext = (transform.c, transform.c + shape[1] * cell, transform.f - shape[0] * cell, transform.f)
    bnds = [0, 15, 30, 45, 60, 90, 120, 1e9]
    cmap = ListedColormap(["#1a9850", "#91cf60", "#d9ef8b", "#fee08b", "#fc8d59", "#d73027", "#7f0000"])
    norm = BoundaryNorm(bnds, cmap.N)

    def access_map(t, title, fname, pts, lab):
        fig, ax = plt.subplots(figsize=(7.5, 7.5))
        im = ax.imshow(np.where(in_state, t, np.nan), extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
        state.boundary.plot(ax=ax, color="black", lw=0.8)
        lgas.boundary.plot(ax=ax, color="white", lw=0.3, alpha=0.7)
        inside = pts[pts.within(state_geom)]
        ax.scatter(inside.geometry.x, inside.geometry.y, s=1.5, c="black", label=f"{lab} ({len(inside):,})")
        cb = fig.colorbar(im, ax=ax, shrink=0.7, ticks=bnds[:-1])
        cb.set_label("Walking time (minutes)")
        ax.set_title(title)
        ax.set_axis_off()
        ax.legend(loc="lower left", fontsize=8, markerscale=4, frameon=False)
        save(fig, fname)

    access_map(TH, f"Walking time to the nearest public health facility, {st_name} State",
               "01_walking_time_public_health.png", fac["health_public"], "Public health facility")
    access_map(TS, f"Walking time to the nearest public primary school, {st_name} State",
               "02_walking_time_public_school.png", fac["schools_public"], "Public primary school")

    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    dmap = np.where(in_state, dou, np.nan)
    ax.imshow(dmap, extent=ext, cmap=ListedColormap([DOU_COLOURS["Rural"], DOU_COLOURS["Urban cluster"],
                                                     DOU_COLOURS["Urban centre"]]),
              vmin=0.5, vmax=3.5, interpolation="nearest")
    for tname in typ.index:
        g = sets[sets["settlement_type"] == tname]
        ax.scatter(g["x"], g["y"], s=np.clip(g["population"] / 30, 1, 60), c=TYPE_COLOURS.get(tname, "grey"),
                   alpha=0.8, lw=0, label=f"{tname} ({len(g):,})")
    state.boundary.plot(ax=ax, color="black", lw=0.8)
    from matplotlib.patches import Patch
    h_, l_ = ax.get_legend_handles_labels()
    h_ += [Patch(color=DOU_COLOURS["Urban centre"]), Patch(color=DOU_COLOURS["Urban cluster"])]
    l_ += ["Urban centre", "Urban cluster"]
    ax.legend(h_, l_, loc="lower left", fontsize=8, frameon=False)
    ax.set_title(f"Urban areas and rural settlements (DBSCAN + k-means), {st_name}")
    ax.set_axis_off()
    save(fig, "03_urbanisation_and_rural_settlements.png")

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6))
    a = acc[acc["service"].isin([labels["public_health_walk"], labels["public_school_walk"]])]
    groups = ["urban_centre_%", "urban_cluster_%", "rural_%"]
    names = ["Urban centre", "Urban cluster", "Rural"]
    x = np.arange(len(groups))
    bars = [(labels["public_health_walk"], hthr[0], "#9ecae1", f"Public health ≤{hthr[0]} min"),
            (labels["public_health_walk"], hthr[1], "#2b83ba", f"Public health ≤{hthr[1]} min"),
            (labels["public_school_walk"], sthr, "#fdae61", f"Public primary school ≤{sthr} min")]
    for k, (svc, t, col, lab) in enumerate(bars):
        vals = a[(a["service"] == svc) & (a["threshold_min"] == t)][groups].iloc[0].values
        axs[0].bar(x + (k - 1) * 0.27, vals, 0.27, color=col, label=lab)
    axs[0].set_xticks(x, names)
    axs[0].set(ylabel="% of population within walking time", ylim=(0, 105), title="The urban–rural access gap")
    axs[0].legend(fontsize=7.5, frameon=False, loc="lower left")
    lt = lga_tab.sort_values(f"health_within_{hthr[1]}min_walk_%")
    axs[1].barh(lt["lga"], lt[f"health_within_{hthr[1]}min_walk_%"], color="#2b83ba")
    axs[1].set(xlabel=f"% within {hthr[1]} min walk of a public health facility", title="Access by LGA", xlim=(0, 100))
    axs[1].tick_params(axis="y", labelsize=7.5)
    save(fig, "04_access_gap_by_area_and_lga.png")

    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.8), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    lgas.boundary.plot(ax=ax, color="#9ca3af", lw=0.3)
    state.boundary.plot(ax=ax, color="black", lw=0.8)
    ax.scatter(demand["x"], demand["y"], s=np.clip(demand["population"] / 25, 1, 80), c="#d73027", alpha=0.45, lw=0,
               label=f"Rural settlements beyond {T} min walk")
    hp = fac["health_public"][fac["health_public"].within(state_geom)]
    ax.scatter(hp.geometry.x, hp.geometry.y, s=2, c="#374151", label="Existing public health facility")
    ax.scatter(sites.geometry.x, sites.geometry.y, s=110, marker="*", c="#1a9850", edgecolor="black", lw=0.5,
               label=f"Proposed new facility ({len(sites)})", zorder=5)
    ax.set_title(f"Where {len(sites)} new public health facilities would help most")
    ax.legend(loc="lower left", fontsize=7.5, frameon=False)
    ax.set_axis_off()
    ax = axs[1]
    ax.plot(np.arange(1, p_max + 1), curve / 1000, color="#2b83ba", lw=2, label="Adding one site at a time")
    ax.scatter(opt["new_facilities"], opt["people_newly_covered"] / 1000, color="#1a9850", zorder=3,
               label="Optimal solution (MCLP)")
    ax.set(xlabel="Number of new public health facilities",
           ylabel=f"Rural people newly within {T} min walk (thousands)", title="Diminishing returns")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    save(fig, "05_optimal_new_health_sites.png")

    # ------------------------------------------------------------------ 7. RESULTS.md
    step("Writing RESULTS.md")
    A = acc.set_index(["service", "threshold_min"])

    def g(svc, t, col):
        return A.loc[(labels[svc], t), col]

    rural_pop = pop[dou == 1].sum()
    L = [f"# ServiceScape AI results: {st_name} State, Nigeria", "",
         "*Produced by `run.py`. Population: WorldPop 2020 constrained. Facilities: GRID3 Nigeria health "
         "facilities v4.0 (excluding those recorded as not functional) and GRID3 schools. Roads: OpenStreetMap. "
         f"Walking times on a 100 m grid ({cfg['travel']['walking_on_road_kmh']} km/h on roads and paths, "
         f"{cfg['travel']['off_road_kmh']} km/h off-road). Facilities up to {cfg['study_area']['buffer_km']} km "
         "outside the state are included so border areas are not treated as unserved.*", "",
         "## 1. Headline numbers", "",
         "| Measure | Value |", "|---|---|",
         f"| Population | {total_pop:,.0f} |",
         f"| Living in rural areas (Degree of Urbanisation) | {rural_pop:,.0f} ({100 * rural_pop / total_pop:.1f} %) |",
         f"| Rural settlements found (DBSCAN) | {len(sets):,} |",
         f"| Public health facilities in the state | {n_in['health_public']:,} (of {n_in['health_all']:,} functional or unknown) |",
         f"| Public primary schools in the state | {n_in['schools_public']:,} |",
         f"| Rural population within {hthr[1]} min walk of a public health facility | {g('public_health_walk', hthr[1], 'rural_%'):.1f} % |",
         f"| Urban-centre population within {hthr[1]} min walk of a public health facility | {g('public_health_walk', hthr[1], 'urban_centre_%'):.1f} % |",
         f"| Mean walking time to a public health facility (rural / urban centre) | {mean_rural:.0f} / {mean_urban:.0f} min |",
         f"| Rural population within {sthr} min walk of a public primary school | {g('public_school_walk', sthr, 'rural_%'):.1f} % |",
         f"| Rural Access Index (rural people within 2 km of a tertiary-or-better road) | {rai:.1f} % |",
         "",
         "## 2. Access by area type", "",
         "| Service | Threshold | All | Urban centre | Urban cluster | Rural | Rural people beyond |",
         "|---|---|---|---|---|---|---|"]
    for rr in acc.to_dict("records"):
        L.append(f"| {rr['service']} | {rr['threshold_min']} min | {rr['all_%']:.1f} % | {rr['urban_centre_%']:.1f} % | "
                 f"{rr['urban_cluster_%']:.1f} % | {rr['rural_%']:.1f} % | {rr['rural_people_beyond']:,.0f} |")
    L += ["", "The motorised row assumes everyone can use the fastest vehicle on every road, so it is an upper bound.", "",
          "## 3. Degree of Urbanisation", "",
          "| Area type | Population | Share |", "|---|---|---|"]
    for rr in dou_tab.to_dict("records"):
        L.append(f"| {rr['area_type']} | {rr['population']:,.0f} | {rr['share_%']:.1f} % |")
    L += ["", "## 4. Rural settlements (DBSCAN + k-means)", "",
          "| Type | Settlements | Population | Share of rural population | Median size (people) | Median area (km²) |",
          "|---|---|---|---|---|---|"]
    for tname, rr in typ.iterrows():
        L.append(f"| {tname} | {int(rr['settlements']):,} | {rr['population']:,.0f} | {rr['share_of_rural_%']:.1f} % | "
                 f"{rr['median_population']:,.0f} | {rr['median_area_km2']:.2f} |")
    L += ["", f"| Type | Public health ≤{hthr[0]} min | Public health ≤{hthr[1]} min | Public primary school ≤{sthr} min | Mean walk to health (min) |",
          "|---|---|---|---|---|"]
    for tname, rr in by_type.iterrows():
        L.append(f"| {tname} | {rr[f'health_within_{hthr[0]}min_%']:.1f} % | {rr[f'health_within_{hthr[1]}min_%']:.1f} % | "
                 f"{rr[f'school_within_{sthr}min_%']:.1f} % | {rr['mean_walk_min_to_health']:.0f} |")
    L += ["", "## 5. LGAs with the weakest access", "",
          f"| LGA | Population | Rural share | Public health ≤{hthr[1]} min walk | Public primary school ≤{sthr} min walk | Rural people beyond {hthr[1]} min |",
          "|---|---|---|---|---|---|"]
    for rr in lga_tab.head(8).to_dict("records"):
        L.append(f"| {rr['lga']} | {rr['population']:,.0f} | {rr['rural_share_%']:.1f} % | "
                 f"{rr[f'health_within_{hthr[1]}min_walk_%']:.1f} % | {rr[f'school_within_{sthr}min_walk_%']:.1f} % | "
                 f"{rr['rural_people_beyond_60min_health']:,.0f} |")
    L += ["", "Full table: `tables/access_by_lga.csv`.", "",
          f"## 6. Where new public health facilities would help most (MCLP, {T}-minute walk)", "",
          f"{len(demand):,} rural settlements have people living more than {T} minutes' walk from a public health "
          f"facility, {demand['population'].sum():,.0f} people in total. {len(cand)} of these settlements were "
          f"tested as possible sites.", "",
          "| Budget (new facilities) | People newly within reach | Share of those currently beyond reach | People per facility | Solver |",
          "|---|---|---|---|---|"]
    for rr in opt.to_dict("records"):
        L.append(f"| {rr['budget_p']} | {rr['people_newly_covered']:,.0f} | {rr['share_of_unserved_rural_%']:.1f} % | "
                 f"{rr['people_per_facility']:,.0f} | {rr['solver_status']} |")
    L += ["", f"Checked on the full 100 m grid, the {len(sites)} sites chosen for a budget of {p_main} would bring "
          f"{check['rural_people_newly_covered']:,.0f} more rural residents within {T} minutes' walk of a public "
          f"health facility, raising rural coverage from **{check['rural_within_T_before']:.1f} %** to "
          f"**{check['rural_within_T_after']:.1f} %**. Site coordinates and the LGA of each site are in "
          f"`tables/proposed_health_sites_p{p_main}.csv`.", "",
          "## Figures", ""]
    for f in sorted(FIG.glob("*.png")):
        L += [f"![{f.stem}](figures/{f.name})", ""]
    (OUT / "RESULTS.md").write_text("\n".join(L), encoding="utf-8")
    step("Done")


if __name__ == "__main__":
    main()
