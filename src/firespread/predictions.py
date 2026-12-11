"""Predicted perimeters as polygons, for maps and ArcGIS Online (`firespread predict-perimeters`).

For each 12-hour step of a fire, each chosen model's forecast of the burned area at the step's end time
is turned into polygons: blocks at or above the model's decision threshold (its validation-tuned value;
0.5 for physics only), dissolved per step. Every feature carries the forecast's start time, the time it is
valid for and until when it is shown (the next observation), the predicted and observed area, and the
step's new-burn IoU, so a time slider in ArcGIS Online plays the forecasts next to the observed layer.

Output: data/processed/fires/<id>/publish/fire_<id>_predicted_<run>.gpkg (layer "prediction", EPSG:4326)
and outputs/fire_<id>_predicted_<run>.csv. Needs the `ml` extra (torch) for the trained models; upload
with `firespread publish --predicted` from ArcGIS Pro's Python, which needs no torch.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from .config import Config

log = logging.getLogger(__name__)

MODEL_LABELS = {
    "physics": "Physics only",
    "ml": "ML only",
    "physics_features": "Physics features",
    "hybrid": "Hybrid",
}


def out_path(cfg: Config, fire_id: int, run: str) -> Path:
    return cfg.fire_dir(fire_id) / "publish" / f"fire_{fire_id}_predicted_{run}.gpkg"


def mask_polygons(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray, block_m: float):
    """Dissolved polygon (or None) of the True blocks; xs, ys are block centres."""
    from rasterio.features import shapes
    from rasterio.transform import from_origin
    from shapely.geometry import shape
    from shapely.ops import unary_union

    if not mask.any():
        return None
    m = mask if ys[0] > ys[-1] else mask[::-1]  # rows north to south
    tr = from_origin(xs.min() - block_m / 2, ys.max() + block_m / 2, block_m, block_m)
    polys = [shape(g) for g, v in shapes(m.astype("uint8"), mask=m, transform=tr) if v == 1]
    return unary_union(polys)


def model_probs(fire, run_dir: Path, mode: str, seed: int, device) -> tuple[np.ndarray, float]:
    """(S, H, W) burn probability of one trained model on all steps of a fire, and its threshold."""
    import torch

    from . import ml

    d = run_dir / f"{mode}_s{seed}"
    ck = torch.load(d / f"{mode}.pt", map_location=device, weights_only=False)
    nj = ck["normalizer"]
    model = ml.FireModel(nj["channels"], mode, base=ck["config"]["base"]).to(device)
    model.load_state_dict(ck["state_dict"])
    norm = ml.Normalizer(nj["channels"], np.array(nj["mean"], "float32"), np.array(nj["std"], "float32"))
    thr = float(json.loads((d / f"{mode}_results.json").read_text()).get("threshold", 0.5))
    return ml.predict_fire(model, fire, norm.apply(fire), device), thr


def run(
    cfg: Config,
    fire_id: int,
    run: str = "run_02",
    seed: int = 42,
    models: list[str] | None = None,
    sample_dir: Path | None = None,
    device=None,
    logf=log.info,
) -> gpd.GeoDataFrame:
    import xarray as xr

    from . import ml

    models = models or ["physics", "ml", "hybrid"]
    sample_dir = Path(sample_dir or cfg.processed_dir / "fires")
    zp = sample_dir / str(fire_id) / "samples" / "samples.zarr"
    if not zp.exists():
        zp = sample_dir / f"{fire_id}.zarr"
    ds = xr.open_zarr(zp, zarr_format=3, consolidated=False)
    xs, ys = ds["x"].values, ds["y"].values
    crs, block = ds.attrs["crs"], float(ds.attrs["block_m"])
    t_start, t_end = pd.to_datetime(ds["t_start"].values), pd.to_datetime(ds["t_end"].values)
    shown_until = [*t_end[1:], t_end[-1] + pd.Timedelta(hours=12)]

    fires = [
        f
        for f in ml.load_shards(sample_dir, cfg.outputs_dir / "split.csv", splits=("train", "val", "test"))
        if f.fire_id == fire_id
    ]
    if not fires:
        raise RuntimeError(f"no samples for fire {fire_id} (is it in split.csv?)")
    f = fires[0]
    bt = np.nan_to_num(f.x[:, f.channels.index("burned_t")])
    y = np.nan_to_num(f.y)
    run_dir = cfg.outputs_dir / "training" / run
    if device is None and any(m != "physics" for m in models):
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"

    cell_km2 = (block / 1000) ** 2
    rows = []
    for m in models:
        if m == "physics":
            if ml.PHYS_PROB not in f.channels:
                logf("no phys_prob in the samples; physics left out")
                continue
            p, thr, s = np.nan_to_num(f.x[:, f.channels.index(ml.PHYS_PROB)]), 0.5, 0
        else:
            try:
                p, thr = model_probs(f, run_dir, m, seed, device)
            except FileNotFoundError:
                logf(f"no {m}_s{seed} checkpoint in {run_dir}; left out")
                continue
            s = seed
        for k in range(len(t_end)):
            v = f.valid
            pm = ((p[k] >= thr) | (bt[k] >= 0.5)) & v  # a burned block stays burned
            om = (y[k] >= 0.5) & v
            b0 = (bt[k] >= 0.5) & v
            pn, on = pm & ~b0, om & ~b0
            geom = mask_polygons(pm, xs, ys, block)
            if geom is None:
                continue
            rows.append(
                dict(
                    fireID=fire_id,
                    model=MODEL_LABELS.get(m, m),
                    run=run,
                    seed=s,
                    step=k,
                    forecast_from=t_start[k],
                    valid_time=t_end[k],
                    end_time=shown_until[k],
                    threshold=round(thr, 3),
                    area_km2=round(pm.sum() * cell_km2, 2),
                    new_area_km2=round(pn.sum() * cell_km2, 2),
                    observed_area_km2=round(om.sum() * cell_km2, 2),
                    observed_new_km2=round(on.sum() * cell_km2, 2),
                    new_burn_iou=round(float((pn & on).sum() / max((pn | on).sum(), 1)), 3)
                    if on.any()
                    else None,
                    geometry=geom,
                )
            )
        logf(
            f"fire {fire_id}: {m} -> {sum(r['model'] == MODEL_LABELS.get(m, m) for r in rows)} step polygons"
        )
    if not rows:
        raise RuntimeError("no predictions to write")
    g = gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)
    out = out_path(cfg, fire_id, run)
    out.parent.mkdir(parents=True, exist_ok=True)
    g.to_crs(4326).to_file(out, layer="prediction", driver="GPKG")
    g.drop(columns="geometry").to_csv(cfg.outputs_dir / f"fire_{fire_id}_predicted_{run}.csv", index=False)
    logf(f"wrote {out}")
    return g
