"""
data.py
-------
Downloads and caches the open data used in the study:

  * state and LGA boundaries      geoBoundaries (source: GRID3), CC BY 4.0
  * population per 100 m cell     WorldPop 2020 constrained (Random Forest dasymetric model
                                  built on AI-derived building footprints), CC BY 4.0
  * health facilities, schools    GRID3 Nigeria, CC BY 4.0
  * roads                         OpenStreetMap via the Overpass API, ODbL

Everything is cached in data/raw/ so the analysis can be rerun offline.
"""
import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
import yaml
from rasterio.mask import mask
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely.geometry import LineString, mapping

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
HEADERS = {"User-Agent": "servicescape-ai research script"}


def load_config(path=None):
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _download(url, dest, timeout=600):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url.split('/')[-1]} ...")
    with requests.get(url, stream=True, timeout=timeout, headers=HEADERS) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.replace(dest)
    return dest


# ---------------------------------------------------------------------------
# Boundaries
# ---------------------------------------------------------------------------
def boundaries(cfg):
    st = cfg["study_area"]["state"]
    adm1 = gpd.read_file(_download(cfg["data"]["boundaries_adm1_url"], RAW / "nga_adm1.geojson"))
    adm2 = gpd.read_file(_download(cfg["data"]["boundaries_adm2_url"], RAW / "nga_adm2.geojson"))
    state = adm1[adm1["shapeName"].str.lower() == st.lower()]
    if state.empty:
        raise ValueError(f"State '{st}' not found. Options: {sorted(adm1['shapeName'])}")
    state = state[["shapeName", "geometry"]].rename(columns={"shapeName": "state"})
    # LGAs whose centre lies in the state
    pts = adm2.copy()
    pts["geometry"] = adm2.representative_point()
    inside = gpd.sjoin(pts, state, predicate="within").index
    lgas = adm2.loc[inside, ["shapeName", "geometry"]].rename(columns={"shapeName": "lga"})
    return state.to_crs(cfg["study_area"]["crs"]), lgas.to_crs(cfg["study_area"]["crs"])


# ---------------------------------------------------------------------------
# Facilities (GRID3 ArcGIS feature services)
# ---------------------------------------------------------------------------
def _arcgis_points(service, envelope, cache, where="1=1"):
    if Path(cache).exists():
        return gpd.read_file(cache)
    xmin, ymin, xmax, ymax = envelope
    feats, offset = [], 0
    while True:
        params = {
            "where": where, "outFields": "*", "f": "geojson", "outSR": 4326,
            "geometry": f"{xmin},{ymin},{xmax},{ymax}", "geometryType": "esriGeometryEnvelope",
            "inSR": 4326, "spatialRel": "esriSpatialRelIntersects",
            "resultOffset": offset, "resultRecordCount": 2000,
        }
        r = requests.get(f"{service}/query", params=params, timeout=120, headers=HEADERS)
        r.raise_for_status()
        batch = r.json().get("features", [])
        feats += batch
        if len(batch) < 2000:
            break
        offset += 2000
    gdf = gpd.GeoDataFrame.from_features(feats, crs=4326)
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(cache, driver="GeoJSON")
    return gdf


def facilities(cfg, state):
    buf = state.buffer(cfg["study_area"]["buffer_km"] * 1000).to_crs(4326)
    env = tuple(buf.total_bounds)
    st = cfg["study_area"]["state"].lower()
    health = _arcgis_points(cfg["data"]["health_service"], env, RAW / f"health_{st}.geojson")
    schools = _arcgis_points(cfg["data"]["schools_service"], env, RAW / f"schools_{st}.geojson")
    crs = cfg["study_area"]["crs"]
    area = gpd.GeoDataFrame(geometry=buf.to_crs(crs))
    health = gpd.clip(health.to_crs(crs), area)
    schools = gpd.clip(schools.to_crs(crs), area)
    # health: everything except facilities recorded as not functional
    health = health[health["functional"].fillna("") != "Not-Functional"].copy()
    # public health facilities (all levels offer primary care) are the ones government plans
    health_public = health[health["facility_ownership"].fillna("") == "Public"].copy()
    # schools: publicly funded primary schools (the ones government plans and pays for)
    sch_primary = schools[schools["category"].isin(["Primary", "Mixed"])].copy()
    public = sch_primary[~sch_primary["management"].fillna("").str.strip().eq("Private")].copy()
    return {"health_all": health, "health_public": health_public,
            "schools_public": public, "schools_all": sch_primary}


# ---------------------------------------------------------------------------
# Roads (OpenStreetMap)
# ---------------------------------------------------------------------------
def roads(cfg, state):
    st = cfg["study_area"]["state"].lower()
    cache = RAW / f"roads_{st}.geojson"
    if cache.exists():
        return gpd.read_file(cache)
    poly = state.buffer(cfg["study_area"]["buffer_km"] * 1000).simplify(1500).to_crs(4326).iloc[0]
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    coords = " ".join(f"{y:.5f} {x:.5f}" for x, y in poly.exterior.coords)
    classes = "|".join(cfg["travel"]["motorised"].keys())
    q = f"""[out:json][timeout:900];
way["highway"~"^({classes})(_link)?$"](poly:"{coords}");
out tags geom;"""
    last = None
    for url in cfg["data"]["overpass_urls"]:
        try:
            print(f"  requesting roads from {url.split('/')[2]} ...")
            r = requests.post(url, data={"data": q}, timeout=1200, headers=HEADERS)
            r.raise_for_status()
            elements = r.json()["elements"]
            break
        except Exception as e:  # try the next mirror
            last = e
            time.sleep(5)
    else:
        raise RuntimeError(f"All Overpass servers failed: {last}")
    rows = []
    for el in elements:
        g = el.get("geometry")
        if not g or len(g) < 2:
            continue
        hw = el["tags"].get("highway", "").replace("_link", "")
        rows.append({"highway": hw, "surface": el["tags"].get("surface", ""),
                     "geometry": LineString([(p["lon"], p["lat"]) for p in g])})
    gdf = gpd.GeoDataFrame(rows, crs=4326)
    gdf.to_file(cache, driver="GeoJSON")
    return gdf


# ---------------------------------------------------------------------------
# Population raster on the analysis grid
# ---------------------------------------------------------------------------
def population_grid(cfg, state):
    """Return (pop array, transform, shape) on a UTM grid covering the buffered state.
    Population outside the state is set to 0 (demand is counted only inside the state),
    but the grid extends into the buffer so travel across the border is possible."""
    src_path = _download(cfg["data"]["population_url"], RAW / "nga_ppp_2020_constrained.tif")
    crs = cfg["study_area"]["crs"]
    res = cfg["study_area"]["cell_size_m"]
    buf = state.buffer(cfg["study_area"]["buffer_km"] * 1000)
    xmin, ymin, xmax, ymax = buf.total_bounds
    xmin, ymin = np.floor(xmin / res) * res, np.floor(ymin / res) * res
    xmax, ymax = np.ceil(xmax / res) * res, np.ceil(ymax / res) * res
    width, height = int((xmax - xmin) / res), int((ymax - ymin) / res)
    transform = rasterio.transform.from_origin(xmin, ymax, res, res)

    with rasterio.open(src_path) as src:
        geom = [mapping(state.to_crs(src.crs).iloc[0].geometry)]
        clipped, ctrans = mask(src, geom, crop=True, nodata=0, filled=True)
        clipped = np.where(clipped[0] > 0, clipped[0], 0).astype("float64")
        dst = np.zeros((height, width), "float64")
        reproject(clipped, dst, src_transform=ctrans, src_crs=src.crs,
                  dst_transform=transform, dst_crs=crs, resampling=Resampling.sum,
                  src_nodata=0, dst_nodata=0)
        source_total = float(clipped.sum())
    # keep the state total exactly as in WorldPop (resampling can shift it slightly)
    if dst.sum() > 0:
        dst *= source_total / dst.sum()
    return dst, transform, (height, width), source_total
