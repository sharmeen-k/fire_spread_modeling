"""Physics-only spread: minimum travel time on a raster driven by hourly Rothermel ellipses.

For each 12-hour perimeter step the fire is grown from the observed perimeter at t_k:

1. Rothermel (behave port) runs every hour on every `rothermel_stride`-th 30 m cell (the same inputs as the
   sample builder: LANDFIRE fuels/canopy, terrain, HRRR wind, Nelson dead and NFDRS4 live moisture).
2. Cell values are averaged onto an engine grid of `engine_block` x 30 m cells (default 6 -> 180 m;
   two engine cells per ML block side). Non-burnable cells count as zero spread, so partly non-burnable
   cells spread slower. The block ellipse uses the mean head and backing rates and the mean spread vector.
3. Minimum travel time (Finney 2002, as in FlamMap MTT): arrival times over a 16-neighbour stencil, with the
   spread rate along each ray taken from the source cell's ellipse as seen from its ignition point
   (behave FromIgnitionPoint). Rates change every hour; within an hour arrival times are relaxed to
   convergence and only arrivals before the end of the hour are kept.
4. Spread rates are multiplied by one calibration factor (`ros_factor`), the classic Rothermel/FARSITE
   rate-of-spread adjustment, fitted on training fires only (`calibrate-physics`).

Output: the fraction of each 360 m ML block burned at t_k+1 is written as `phys_prob` into the fire's
samples.zarr (the hybrid's physics input), and per-step scores to outputs/fire_<id>_physics_steps.csv.
Not modelled: spotting, suppression, crown fire.
"""

from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
import rasterio.features
import xarray as xr

from . import io, logs
from .config import Config
from .perimeters import load_records
from .samples import block_mean, out_path, sample_geometry
from .surface_spread import SpreadInputs

log = logging.getLogger(__name__)

OFFSETS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1),
           (-2, -1), (-2, 1), (2, -1), (2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2)]  # fmt: skip
KEYS = ("ros_m_min", "backing_m_min", "direction")


def _slices(dy, dx, h, w):
    """(target, source) slices for neighbour offset (dy, dx): target = source + offset."""
    t = (slice(max(dy, 0), h + min(dy, 0)), slice(max(dx, 0), w + min(dx, 0)))
    s = (slice(max(-dy, 0), h - max(dy, 0)), slice(max(-dx, 0), w - max(dx, 0)))
    return t, s


def travel_times(fwd, back, direction_deg, res_m, factor=1.0) -> np.ndarray:
    """Minutes to cross from each cell to each of its 16 neighbours: (16, H, W); inf where no spread."""
    fwd = np.asarray(fwd, float) * factor
    back = np.asarray(back, float) * factor
    with np.errstate(divide="ignore", invalid="ignore"):
        ecc = np.where(fwd > 0, np.clip((fwd - back) / (fwd + back), 0, 0.999), 0.0)
    d = np.deg2rad(direction_deg)
    out = np.empty((len(OFFSETS), *fwd.shape), "float32")
    for k, (dy, dx) in enumerate(OFFSETS):
        az = np.arctan2(dx, -dy)  # rows increase southwards
        dist = res_m * np.hypot(dy, dx)
        r = fwd * (1 - ecc) / (1 - ecc * np.cos(az - d))
        with np.errstate(divide="ignore"):
            out[k] = np.where(r > 1e-6, dist / np.maximum(r, 1e-6), np.inf)
    return out


def arrival_times(burned0: np.ndarray, tt_hourly: list, minutes: list, max_iter: int = 500) -> np.ndarray:
    """Minimum travel time with hourly-changing rates; arrival in minutes from the step start (inf = unburned)."""
    h, w = burned0.shape
    T = np.where(burned0, 0.0, np.inf)
    sl = [_slices(dy, dx, h, w) for dy, dx in OFFSETS]
    t0 = 0.0
    for tt, dur in zip(tt_hourly, minutes):
        t1 = t0 + dur
        for _ in range(max_iter):
            changed = False
            for k, (tgt, src) in enumerate(sl):
                ts = T[src]
                cand = ts + tt[k][src]
                cur = T[tgt]
                upd = (ts < t1) & (cand < cur) & (cand < t1)
                if upd.any():
                    cur[upd] = cand[upd]
                    changed = True
            if not changed:
                break
        t0 = t1
    return T


class StepPhysics:
    """Hourly block-mean Rothermel ellipses for one fire on the engine grid (cached per step)."""

    def __init__(self, cfg: Config, fire_id: int):
        sc = cfg.samples
        self.cfg, self.fire_id = cfg, fire_id
        self.grid = io.Grid.from_json(cfg.fire_dir(fire_id) / "grid.json")
        self.g = sample_geometry(cfg, fire_id, self.grid)
        self.eb = sc.block // 2 if cfg.physics.engine_block is None else cfg.physics.engine_block
        if sc.block % self.eb:
            raise ValueError("samples.block must be a multiple of physics.engine_block")
        self.ny, self.nx = self.g.H // self.eb, self.g.W // self.eb
        self.res = self.eb * self.grid.res
        self.spread = SpreadInputs(cfg, fire_id, self.g.inside, stride=sc.rothermel_stride)
        rows, cols = np.nonzero(self.spread.cells)
        self.bid = (rows // self.eb) * self.nx + cols // self.eb
        # number of sampled 30 m positions per engine cell (inside the grid), burnable or not
        st = sc.rothermel_stride
        sampled = np.zeros((self.g.H, self.g.W), bool)
        sampled[st // 2 : self.g.hh : st, st // 2 : self.g.ww : st] = True
        self.n = sampled.reshape(self.ny, self.eb, self.nx, self.eb).sum((1, 3)).ravel().astype(float)

    def ellipse(self, t):
        f = self.spread.fire(t, keys=KEYS)
        n = np.maximum(self.n, 1)
        agg = lambda v: (np.bincount(self.bid, v, self.ny * self.nx) / n).reshape(self.ny, self.nx)  # noqa: E731
        d = np.deg2rad(f["direction"])
        fwd, back = agg(f["ros_m_min"]), agg(f["backing_m_min"])
        vx, vy = agg(f["ros_m_min"] * np.sin(d)), agg(f["ros_m_min"] * np.cos(d))
        return fwd, back, np.rad2deg(np.arctan2(vx, vy)) % 360

    def burned(self, geom) -> np.ndarray:
        m = rasterio.features.rasterize(
            [(geom, 1)], out_shape=(self.g.H, self.g.W), transform=self.g.transform, dtype="uint8"
        )
        return block_mean(m.astype(float), self.eb) >= 0.5


def _steps(cfg, fire_id, grid):
    recs = load_records(cfg.socal_perimeters, fire_id).to_crs(grid.crs)
    return recs, io.utc_naive(recs["obs_time_utc"])


def step_hours(sp: StepPhysics, ta, tb, every: int):
    hrs = pd.DatetimeIndex(sp.spread.dead["time"].values)
    h = hrs[(hrs > ta) & (hrs <= tb)][::every]
    return h


def forecast_step(sp: StepPhysics, burned0, ellipses, minutes, factor) -> np.ndarray:
    tts = [travel_times(f, b, d, sp.res, factor) for f, b, d in ellipses]
    return arrival_times(burned0, tts, minutes) < sum(minutes)


def _minutes(hours, ta, tb, every):
    """Duration (min) each hourly ellipse applies, covering exactly (ta, tb]."""
    edges = [pd.Timestamp(ta)] + [pd.Timestamp(h) for h in hours[1:]] + [pd.Timestamp(tb)]
    return [max((edges[i + 1] - edges[i]).total_seconds() / 60, 0.0) for i in range(len(hours))]


def run(cfg: Config, fire_id: int, factor: float | None = None) -> pd.DataFrame:
    """Physics forecast for every step of one fire; writes phys_prob into the fire's samples.zarr."""
    from .ml import step_metrics

    log_ = logs.setup(cfg.outputs_dir / "logs", "physics", fire_id)
    factor = resolve_factor(cfg) if factor is None else factor
    sp = StepPhysics(cfg, fire_id)
    recs, t_obs = _steps(cfg, fire_id, sp.grid)
    path = out_path(cfg, fire_id)
    sm = xr.open_zarr(path, zarr_format=3, consolidated=False)
    bt360 = sm["inputs"].sel(channel="burned_t").values
    y360 = sm["target"].values
    valid = sm["valid"].values
    n = len(recs) - 1
    prob = np.zeros((n, sp.g.nby, sp.g.nbx), "float32")
    rows, t0 = [], time.time()
    for k in range(n):
        ta, tb = t_obs[k], t_obs[k + 1]
        hrs = step_hours(sp, ta, tb, cfg.physics.hours_every)
        b0 = sp.burned(recs.geometry.iloc[k])
        if len(hrs):
            ell = [sp.ellipse(t) for t in hrs]
            b1 = forecast_step(sp, b0, ell, _minutes(hrs, ta, tb, cfg.physics.hours_every), factor)
        else:
            b1 = b0
        p = block_mean(b1.astype(float), cfg.samples.block // sp.eb)
        prob[k] = np.maximum(p, np.nan_to_num(bt360[k]))
        rows.append(
            dict(fire=fire_id, step=k, **step_metrics(prob[k], np.nan_to_num(bt360[k]), y360[k], valid))
        )
        log_.info("  step %d/%d: %d h, %.0f s elapsed", k + 1, n, len(hrs), time.time() - t0)
    prob[:, ~valid] = np.nan
    attrs = dict(sm.attrs)  # appending a variable must not drop the shard's metadata (fireID, crs, ...)
    attrs.update(phys_ros_factor=factor, phys_engine_m=sp.res)
    xr.Dataset({"phys_prob": (("sample", "y", "x"), prob)}, attrs=attrs).to_zarr(
        path, mode="a", zarr_format=3, consolidated=False
    )
    df = pd.DataFrame(rows)
    io.write_table(df, cfg.outputs_dir / f"fire_{fire_id}_physics_steps.csv")
    g = df[df["new_obs"] > 0]
    log_.info(
        "Fire %d physics (ROS factor %.3g): IoU %.3f, new-burn IoU (pooled) %.3f, %.0f s",
        fire_id,
        factor,
        df["iou"].mean(),
        g["tp_new"].sum() / max(g["union_new"].sum(), 1),
        time.time() - t0,
    )
    return df


# ------------------------------------------------------------------ calibration
def calib_path(cfg: Config):
    return cfg.outputs_dir / "physics_calibration.json"


def resolve_factor(cfg: Config) -> float:
    f = cfg.physics.ros_factor
    if f != "auto":
        return float(f)
    p = calib_path(cfg)
    if not p.exists():
        raise RuntimeError(
            "physics.ros_factor is 'auto' but no calibration yet: run `firespread calibrate-physics`"
        )
    return float(json.loads(p.read_text())["ros_factor"])


def calibrate(cfg: Config) -> float:
    """Pick the ROS adjustment factor that maximises the pooled new-burn IoU on sampled training steps."""
    from .ml import step_metrics, summarize

    log_ = logs.setup(cfg.outputs_dir / "logs", "calibrate_physics")
    pc = cfg.physics
    split = pd.read_csv(cfg.outputs_dir / "split.csv")
    train = [int(f) for f in split.loc[split["split"] == "train", "fireID"]]
    rng = np.random.default_rng(pc.calib_seed)
    cand = []
    for fid in train:
        sm = out_path(cfg, fid)
        if (sm / "zarr.json").exists():
            n = xr.open_zarr(sm, zarr_format=3, consolidated=False).sizes["sample"]
            cand += [(fid, k) for k in range(n)]
    n_pick = len(cand) if pc.calib_steps <= 0 else min(pc.calib_steps, len(cand))
    pick = [cand[i] for i in sorted(rng.choice(len(cand), n_pick, replace=False))]
    log_.info(
        "Calibrating on %d of %d training steps from %d fires; factors %s",
        len(pick),
        len(cand),
        len({f for f, _ in pick}),
        pc.calib_factors,
    )
    rows = {f: [] for f in pc.calib_factors}
    t0 = time.time()
    for fid in sorted({f for f, _ in pick}):
        sp = StepPhysics(cfg, fid)
        recs, t_obs = _steps(cfg, fid, sp.grid)
        sm = xr.open_zarr(out_path(cfg, fid), zarr_format=3, consolidated=False)
        bt360, y360, valid = (
            sm["inputs"].sel(channel="burned_t").values,
            sm["target"].values,
            sm["valid"].values,
        )
        for _, k in [p for p in pick if p[0] == fid]:
            ta, tb = t_obs[k], t_obs[k + 1]
            hrs = step_hours(sp, ta, tb, pc.hours_every)
            if not len(hrs):
                continue
            b0 = sp.burned(recs.geometry.iloc[k])
            ell = [sp.ellipse(t) for t in hrs]  # Rothermel once, reused for every factor
            mins = _minutes(hrs, ta, tb, pc.hours_every)
            for f in pc.calib_factors:
                b1 = forecast_step(sp, b0, ell, mins, f)
                p = block_mean(b1.astype(float), cfg.samples.block // sp.eb)
                p = np.maximum(p, np.nan_to_num(bt360[k]))
                rows[f].append(
                    dict(fire=fid, step=k, **step_metrics(p, np.nan_to_num(bt360[k]), y360[k], valid))
                )
        log_.info("  fire %d done, %.0f s", fid, time.time() - t0)
    table = pd.DataFrame([dict(ros_factor=f, **summarize(pd.DataFrame(r))) for f, r in rows.items()])
    best = float(table.loc[table["iou_new_pooled"].idxmax(), "ros_factor"])
    io.write_table(table, cfg.outputs_dir / "physics_calibration.csv")
    calib_path(cfg).write_text(
        json.dumps(
            {
                "ros_factor": best,
                "steps": len(pick),
                "fires": len({f for f, _ in pick}),
                "criterion": "pooled new-burn IoU on training steps",
            },
            indent=2,
        )
    )
    rep = logs.Report(log_)
    rep("Physics calibration (rate-of-spread adjustment factor, training fires only)")
    rep("=" * 60)
    rep.block(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    rep(f"\nChosen factor: {best} (written to {calib_path(cfg).name})")
    rep.save(cfg.outputs_dir / "physics_calibration_summary.txt")
    return best
