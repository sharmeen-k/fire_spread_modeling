"""Independent check against incident perimeters (GeoMAC), `firespread independent`.

The models are trained and scored on VIIRS perimeters (Chen et al., 2022). Here they are also scored
against perimeters mapped by the incident teams and archived by GeoMAC (2000-2018): airborne infrared
(NIROPS), GPS and hand-drawn perimeters, each with its own time stamp (`perimeterdatetime`).

For every sample step whose end time t_k+1 has a GeoMAC perimeter within `tol_hours`, the nearest one
replaces the VIIRS target, rasterized to the same 360 m blocks (fraction of each block inside, from a
10x finer raster). The step's start (burned area at t_k) stays the VIIRS perimeter, because that is what
the models were given. Two things are reported:

* label agreement: the VIIRS target itself scored as a "model" against GeoMAC ("VIIRS labels"), the
  ceiling a model trained on VIIRS can reach against an independent source;
* every trained model, physics only and persistence, with exactly the scores of `firespread evaluate`
  (new-burn IoU, tolerant F1, FSS), written as outputs/training/<run>/independent_*.csv.

Strict variant (independent_strict_*.csv): only steps that also have an earlier GeoMAC perimeter (before
the matched one, no later than t_k + tol_hours), and new burn counted only outside both the starting VIIRS
perimeter and that earlier incident perimeter. Area GeoMAC had mapped as burned but VIIRS had not then
earns no credit, which separates forecast skill from the two sources' different mapping. The models'
inputs are unchanged; only what counts as "already burned" when scoring changes.

Source file: the GeoMAC "Historic Perimeters, all years 2000-2018" file geodatabase from NIFC Open Data
(downloaded once to data/raw/geomac/, logged in the manifest), or any vector file given with --source
(zip, .gdb, .gpkg, .shp) that has the GeoMAC fields.
"""

from __future__ import annotations

import logging
import zipfile
from dataclasses import replace
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from . import manifest
from .config import Config
from .perimeters import load_records

log = logging.getLogger(__name__)

TIME_FIELDS = ("perimeterdatetime", "datecurrent", "date_")
NAME_FIELDS = ("incidentname", "fire_name", "firename")


# ------------------------------------------------------------------ download / open
def fetch(cfg: Config, source: Path | None = None, logf=log.info) -> Path:
    """Path of the GeoMAC vector source: `source` if given, else data/raw/geomac/<file>, downloaded once."""
    if source is not None:
        source = Path(source)
        if not source.exists():
            raise FileNotFoundError(source)
        return source
    ic = cfg.independent
    out = cfg.raw_dir / "geomac" / ic.file_name
    if out.exists() and out.stat().st_size > 0:
        return out
    from . import http

    out.parent.mkdir(parents=True, exist_ok=True)
    logf(f"downloading GeoMAC perimeters from {ic.url} (once; a few hundred MB)")
    tmp = out.with_suffix(out.suffix + ".part")
    with http.session().get(ic.url, stream=True, timeout=600) as r:
        if r.status_code >= 400:
            raise RuntimeError(
                f"HTTP {r.status_code} from {ic.url}. Download 'Historic Geomac Perimeters All Years 2000-2018 gdb' "
                "from https://data-nifc.opendata.arcgis.com/datasets/nifc::historic-geomac-perimeters-all-years-2000-2018-gdb "
                f"and pass it with --source, or save it as {out}"
            )
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(out)
    manifest.record(
        cfg.data_dir, source="GeoMAC historic perimeters (NIFC)", url=ic.url, path=out, step="independent"
    )
    return out


def vsi_path(path: Path) -> str:
    """GDAL path of a vector source; a .gdb inside a zip is opened in place via /vsizip/."""
    path = Path(path)
    if path.suffix.lower() != ".zip":
        return str(path)
    with zipfile.ZipFile(path) as z:
        gdbs = sorted({n.split(".gdb/")[0] + ".gdb" for n in z.namelist() if ".gdb/" in n})
    if gdbs:
        return f"/vsizip/{path.as_posix()}/{gdbs[0]}"
    return f"/vsizip/{path.as_posix()}"


def _col(df: pd.DataFrame, names) -> str | None:
    low = {c.lower(): c for c in df.columns}
    return next((low[n] for n in names if n in low), None)


def read_fire_perimeters(
    src: str,
    final_geom,
    crs: str,
    t0: pd.Timestamp,
    t1: pd.Timestamp,
    min_overlap: float,
    offset_h: float = 0.0,
) -> gpd.GeoDataFrame:
    """GeoMAC perimeters of one fire: in the fire's years, inside its final VIIRS extent (+2 km), at least
    `min_overlap` of their area within it, timed t0 - 1 day .. t1 + 1 day. One row per time (union)."""
    import pyogrio

    years = set(range(t0.year, t1.year + 1))
    layers = [str(n) for n, g in pyogrio.list_layers(src) if g is None or "Polygon" in str(g)]
    pick = [n for n in layers if any(str(y) in n for y in years)] or layers
    area = gpd.GeoSeries([final_geom.buffer(2000)], crs=crs)
    parts = []
    for lyr in pick:
        info = pyogrio.read_info(src, layer=lyr)
        bbox = tuple(area.to_crs(info["crs"] or "EPSG:4269").total_bounds)
        g = pyogrio.read_dataframe(src, layer=lyr, bbox=bbox)
        if len(g):
            parts.append(g.to_crs(crs))
    if not parts:
        return _empty(crs)
    g = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=crs)
    tcs = [c for c in (_col(g, [n]) for n in TIME_FIELDS) if c]
    if not tcs:
        raise ValueError(f"no time field ({', '.join(TIME_FIELDS)}) in {src}")
    t = pd.Series(pd.NaT, index=g.index, dtype="datetime64[ns]")
    for c in tcs:  # perimeterdatetime, falling back to datecurrent where it is empty
        t = t.fillna(pd.to_datetime(g[c], errors="coerce", utc=True).dt.tz_convert(None))
    g["time"] = t + pd.Timedelta(hours=offset_h)
    g = g[g["time"].notna() & g.geometry.notna() & ~g.geometry.is_empty].copy()
    g["geometry"] = g.geometry.make_valid()
    inside = g.geometry.intersection(area.iloc[0]).area / g.geometry.area.clip(lower=1)
    g = g[(inside >= min_overlap) & g["time"].between(t0 - pd.Timedelta(days=1), t1 + pd.Timedelta(days=1))]
    nc, mc = _col(g, NAME_FIELDS), _col(g, ("mapmethod",))
    rows = []
    for tt, grp in g.groupby("time"):
        rows.append(
            dict(
                time=tt,
                name="; ".join(sorted(set(grp[nc].dropna().astype(str)))) if nc else "",
                mapmethod="; ".join(sorted(set(grp[mc].dropna().astype(str)))) if mc else "",
                geometry=grp.geometry.union_all(),
            )
        )
    if not rows:  # nothing of this fire in the archive (or none inside its extent and time)
        return _empty(crs)
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=crs).sort_values("time").reset_index(drop=True)


def _empty(crs) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "time": pd.Series(dtype="datetime64[ns]"),
            "name": pd.Series(dtype=str),
            "mapmethod": pd.Series(dtype=str),
        },
        geometry=gpd.GeoSeries([], crs=crs),
        crs=crs,
    )


def rasterize_blocks(geom, xs: np.ndarray, ys: np.ndarray, block_m: float, sub: int = 10) -> np.ndarray:
    """Fraction of each 360 m block (centres xs, ys) inside geom, from a raster `sub` times finer."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    H, W = len(ys), len(xs)
    desc = ys[0] > ys[-1] if H > 1 else True  # north-up rows (y decreasing) is the usual layout
    top = ys.max() + block_m / 2
    fine = rasterize(
        [(geom, 1)],
        out_shape=(H * sub, W * sub),
        transform=from_origin(xs.min() - block_m / 2, top, block_m / sub, block_m / sub),
        fill=0,
        dtype="uint8",
    )
    frac = fine.reshape(H, sub, W, sub).mean(axis=(1, 3)).astype("float32")
    return frac if desc else frac[::-1]


def match_steps(t_end: np.ndarray, times: pd.Series, tol_h: float) -> list[tuple[int, int, float]]:
    """(step, perimeter index, hours from t_end) for each step with a perimeter within tol_h (nearest)."""
    out = []
    tv = pd.to_datetime(times).values
    for k, te in enumerate(pd.to_datetime(t_end).values):
        if not len(tv):
            break
        d = (tv - te) / np.timedelta64(1, "h")
        i = int(np.argmin(np.abs(d)))
        if abs(d[i]) <= tol_h:
            out.append((k, i, float(d[i])))
    return out


# ------------------------------------------------------------------ driver
def run(
    cfg: Config,
    run: str = "run_02",
    fire_ids: list[int] | None = None,
    source: Path | None = None,
    sample_dir: Path | None = None,
    device=None,
    logf=log.info,
) -> pd.DataFrame:
    import xarray as xr

    from . import ml, spatial_eval

    ic = cfg.independent
    sample_dir = Path(sample_dir or cfg.processed_dir / "fires")
    split_csv = cfg.outputs_dir / "split.csv"
    fires = ml.load_shards(sample_dir, split_csv, splits=("val", "test"))
    if fire_ids:
        fires = [f for f in fires if f.fire_id in set(fire_ids)]
    elif ic.fires:
        fires = [f for f in fires if f.fire_id in set(ic.fires)]
    if not fires:
        raise RuntimeError("no samples for the requested fires")
    src = vsi_path(fetch(cfg, source, logf))
    run_dir = cfg.outputs_dir / "training" / run
    run_dir.mkdir(parents=True, exist_ok=True)

    sub_fires, strict_fires, labels = [], [], []
    for f in fires:
        zp = sample_dir / str(f.fire_id) / "samples" / "samples.zarr"
        if not zp.exists():
            zp = sample_dir / f"{f.fire_id}.zarr"
        ds = xr.open_zarr(zp, zarr_format=3, consolidated=False)
        xs, ys = ds["x"].values, ds["y"].values
        crs, block = ds.attrs["crs"], float(ds.attrs["block_m"])
        t_start, t_end = pd.to_datetime(ds["t_start"].values), pd.to_datetime(ds["t_end"].values)
        recs = load_records(cfg.socal_perimeters, f.fire_id).to_crs(crs)
        per = read_fire_perimeters(
            src, recs.geometry.iloc[-1], crs, t_start.min(), t_end.max(), ic.min_overlap, ic.time_offset_hours
        )
        out = cfg.fire_dir(f.fire_id) / "perimeters" / "geomac.gpkg"
        out.parent.mkdir(parents=True, exist_ok=True)
        if len(per):
            per.assign(time=per["time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")).to_file(
                out, layer="geomac", driver="GPKG"
            )
        pairs = match_steps(t_end.values, per["time"], ic.tol_hours)
        logf(f"fire {f.fire_id}: {len(per)} GeoMAC perimeters, {len(pairs)} of {len(t_end)} steps matched")
        if not pairs:
            continue
        idx = [k for k, _, _ in pairs]
        g = np.stack([rasterize_blocks(per.geometry.iloc[i], xs, ys, block) for _, i, _ in pairs])
        g[:, ~f.valid] = np.nan
        sf = replace(f, x=f.x[idx], y=g, t_start=None if f.t_start is None else f.t_start[idx])
        sf.viirs = f.y[idx]  # the VIIRS target of the same steps
        sub_fires.append(sf)
        bt = np.nan_to_num(f.x[idx, f.channels.index("burned_t")])
        # strict: steps with an earlier incident perimeter; it joins the start area when scoring
        prev = []
        for j, (k, i, _) in enumerate(pairs):
            ok = (per["time"] < per["time"].iloc[i]) & (
                per["time"] <= t_start[k] + pd.Timedelta(hours=ic.tol_hours)
            )
            if ok.any():
                prev.append((j, int(np.flatnonzero(ok.values)[-1])))
        if prev:
            js = [j for j, _ in prev]
            st = replace(sf, x=sf.x[js], y=sf.y[js], t_start=None if sf.t_start is None else sf.t_start[js])
            st.viirs = sf.viirs[js]
            st.score_bt = np.stack(
                [np.maximum(bt[j], rasterize_blocks(per.geometry.iloc[q], xs, ys, block)) for j, q in prev]
            )
            strict_fires.append(st)
        logf(
            f"fire {f.fire_id}: {len(prev)} matched steps also have an earlier GeoMAC perimeter (strict check)"
        )
        for j, (k, i, dh) in enumerate(pairs):
            v = f.valid
            vi, ge = (np.nan_to_num(f.y[k]) >= 0.5) & v, (np.nan_to_num(g[j]) >= 0.5) & v
            vn, gn = vi & ~(bt[j] >= 0.5), ge & ~(bt[j] >= 0.5)
            labels.append(
                dict(
                    fire=f.fire_id,
                    split=f.split,
                    step=k,
                    t_end=t_end[k],
                    geomac_time=per["time"].iloc[i],
                    hours_from_t_end=round(dh, 2),
                    mapmethod=per["mapmethod"].iloc[i],
                    viirs_blocks=int(vi.sum()),
                    geomac_blocks=int(ge.sum()),
                    total_iou=float((vi & ge).sum() / max((vi | ge).sum(), 1)),
                    viirs_new=int(vn.sum()),
                    geomac_new=int(gn.sum()),
                    new_tp=int((vn & gn).sum()),
                    new_union=int((vn | gn).sum()),
                )
            )
    if not sub_fires:
        raise RuntimeError(f"no step had a GeoMAC perimeter within {ic.tol_hours} h")
    lab = pd.DataFrame(labels)
    lab.to_csv(run_dir / "independent_labels.csv", index=False)
    agg = lab.groupby("fire").agg(
        steps=("step", "size"),
        median_abs_hours=("hours_from_t_end", lambda s: float(np.median(np.abs(s)))),
        total_iou_median=("total_iou", "median"),
        new_tp=("new_tp", "sum"),
        new_union=("new_union", "sum"),
        viirs_new=("viirs_new", "sum"),
        geomac_new=("geomac_new", "sum"),
    )
    agg["new_iou_pooled"] = agg["new_tp"] / agg["new_union"].clip(lower=1)
    agg["geomac_over_viirs_new_area"] = agg["geomac_new"] / agg["viirs_new"].clip(lower=1)
    agg.round(3).to_csv(run_dir / "independent_label_agreement.csv")
    logf("VIIRS vs GeoMAC, per fire:\n" + agg.round(3).to_string())

    extra = {"VIIRS labels": (lambda sf: np.nan_to_num(sf.viirs), 0.5)}
    steps = spatial_eval.score_all(sub_fires, run_dir, device=device, log=logf, extra=extra)
    table = spatial_eval.write_tables(steps, sub_fires, run_dir, prefix="independent")
    if strict_fires:
        steps_s = spatial_eval.score_all(strict_fires, run_dir, device=device, log=logf, extra=extra)
        strict = spatial_eval.write_tables(steps_s, strict_fires, run_dir, prefix="independent_strict")
        logf("strict check (new burn outside the earlier incident perimeter too):\n" + strict.to_string())
    return table
