"""Terrain-adjusted surface winds from WindNinja (USFS Missoula Fire Sciences Lab).

HRRR's 3 km winds do not see ridges and canyons. WindNinja's mass-conserving solver (Forthofer et al.
2014) redistributes a coarse wind field over the terrain. For every fire:

1. A DEM of the sample window (+ margin) is written at the WindNinja mesh resolution.
2. Every `every_hours` hours of the fire, the HRRR 10 m wind (rotated to grid north) is written as speed
   and direction grids, and WindNinja runs with *gridded initialization* (the HRRR spatial pattern is
   kept, no single domain-average wind), 10 m in and out, vegetation `brush`.
3. Each run is stored as the WindNinja wind and the HRRR wind it started from, on WindNinja's grid
   (``weather/windninja.zarr``).

Hourly winds then use the **speed-up ratio and direction deflection** of the nearest WindNinja run,
applied to that hour's HRRR wind (:class:`WindAdjust`). This keeps HRRR's hourly timing and adds the
terrain effect, without a WindNinja run for every hour. With ``windninja.enabled: true`` the Rothermel
inputs (:class:`firespread.surface_spread.SpreadInputs`) and the wind channels of the samples use these
winds.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pyproj import CRS, Transformer
from rasterio.transform import from_origin

from . import io, logs
from .config import Config
from .perimeters import load_records
from .surface_spread import Bilinear, fill, nearest_land_index, true_north_azimuth
from .weather import cube_path as weather_path


def cube_path(cfg: Config, fire_id: int) -> Path:
    return cfg.fire_dir(fire_id) / "weather" / "windninja.zarr"


def runs_dir(cfg: Config, fire_id: int) -> Path:
    return cfg.fire_dir(fire_id) / "weather" / "windninja_runs"


# ------------------------------------------------------------------ geometry
def to_grid_uv(u, v, north_deg):
    """Earth-relative u/v -> grid-axis u/v (true north lies at grid azimuth `north_deg`)."""
    n = np.deg2rad(north_deg)
    return u * np.cos(n) + v * np.sin(n), -u * np.sin(n) + v * np.cos(n)


def uv_to_speed_from(u, v):
    return np.hypot(u, v), np.mod(np.rad2deg(np.arctan2(-u, -v)), 360.0)


def speed_from_to_uv(spd, frm):
    r = np.deg2rad(frm)
    return -spd * np.sin(r), -spd * np.cos(r)


def write_ascii_grid(path: Path, a: np.ndarray, x0: float, y_top: float, res: float, crs, nodata=-9999.0):
    """ESRI ASCII grid (lower-left corner header) plus a .prj with the CRS in ESRI WKT."""
    a = np.where(np.isfinite(a), a, nodata)
    h, w = a.shape
    with open(path, "w") as f:
        f.write(f"ncols {w}\nnrows {h}\nxllcorner {x0:.3f}\nyllcorner {y_top - h * res:.3f}\n")
        f.write(f"cellsize {res:.3f}\nNODATA_value {nodata}\n")
        np.savetxt(f, a, fmt="%.4f")
    path.with_suffix(".prj").write_text(CRS.from_user_input(crs).to_wkt("WKT1_ESRI"))
    return path


def read_ascii_grid(path: Path):
    """(array, x centres, y centres) of an ESRI ASCII grid, NaN for nodata."""
    with rasterio.open(path) as src:
        a = src.read(1).astype("float64")
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
        t = src.transform
        xs = t.c + (np.arange(src.width) + 0.5) * t.a
        ys = t.f + (np.arange(src.height) + 0.5) * t.e
    return a, xs, ys


def domain(cfg: Config, fire_id: int):
    """DEM of the sample window + margin at the mesh resolution: (dem, transform, res, crs)."""
    from .samples import sample_geometry

    wc = cfg.windninja
    grid = io.Grid.from_json(cfg.fire_dir(fire_id) / "grid.json")
    g = sample_geometry(cfg, fire_id, grid)
    f = max(1, int(round(wc.mesh_m / grid.res)))
    m = int(np.ceil(wc.margin_m / grid.res))
    r0, r1 = max(g.r0 - m, 0), min(g.inside[0].stop + m, grid.height)
    c0, c1 = max(g.c0 - m, 0), min(g.inside[1].stop + m, grid.width)
    r1, c1 = r0 + (r1 - r0) // f * f, c0 + (c1 - c0) // f * f
    dem, _ = io.read_raster(cfg.fire_dir(fire_id) / "static" / "dem.tif")
    d = dem[r0:r1, c0:c1]
    d = np.nanmean(d.reshape(d.shape[0] // f, f, d.shape[1] // f, f), axis=(1, 3))
    d = np.where(np.isfinite(d), d, 0.0)  # ocean / gaps at sea level
    res = f * grid.res
    tr = from_origin(grid.bounds[0] + c0 * grid.res, grid.bounds[3] - r0 * grid.res, res, res)
    return d.astype("float32"), tr, res, grid.crs


class HrrrWind:
    """HRRR 10 m wind of one fire at arbitrary UTM points, rotated to grid axes."""

    def __init__(self, cfg: Config, fire_id: int, x: np.ndarray, y: np.ndarray, crs):
        self.wx = io.read_cube(weather_path(cfg, fire_id))
        lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
        hx, hy = Transformer.from_crs(
            "EPSG:4326", CRS.from_cf(io.HRRR_GRID_MAPPING), always_xy=True
        ).transform(lon, lat)
        self.interp = Bilinear(self.wx["x"].values, self.wx["y"].values, hx, hy)
        self.nearest = nearest_land_index(self.wx["land"].values.astype(bool)) if "land" in self.wx else None
        self.north = true_north_azimuth(lon, lat, crs)
        self.times = pd.DatetimeIndex(self.wx["time"].values)

    def at(self, t) -> tuple[np.ndarray, np.ndarray]:
        i = self.times.get_loc(pd.Timestamp(t))
        u = self.interp(fill(np.asarray(self.wx["u10"].isel(time=i).values, float), self.nearest))
        v = self.interp(fill(np.asarray(self.wx["v10"].isel(time=i).values, float), self.nearest))
        return to_grid_uv(u, v, self.north)


def run_times(cfg: Config, fire_id: int) -> pd.DatetimeIndex:
    """Hours of the fire's perimeter steps with a WindNinja run (every `every_hours`)."""
    from .fuel_moisture import surface_dead_moisture

    grid = io.Grid.from_json(cfg.fire_dir(fire_id) / "grid.json")
    recs = load_records(cfg.socal_perimeters, fire_id).to_crs(grid.crs)
    t_obs = io.utc_naive(recs["obs_time_utc"])
    hrs = pd.DatetimeIndex(surface_dead_moisture(cfg, fire_id)["time"].values)
    wx_t = pd.DatetimeIndex(io.read_cube(weather_path(cfg, fire_id))["time"].values)
    hrs = hrs[(hrs > t_obs[0] - pd.Timedelta(hours=1)) & (hrs <= t_obs[-1]) & hrs.isin(wx_t)]
    return hrs[:: cfg.windninja.every_hours]


# ----------------------------------------------------------------------- run
def _command(cfg: Config, dem: Path, spd: Path, drn: Path, out: Path) -> list[str]:
    wc = cfg.windninja
    exe = [sys.executable, wc.exe] if wc.exe.endswith(".py") else [wc.exe]  # .py: test stand-in
    return [
        *exe,
        "--initialization_method", "griddedInitialization",
        "--elevation_file", str(dem),
        "--input_speed_grid", str(spd),
        "--input_speed_units", "mps",
        "--input_dir_grid", str(drn),
        "--input_wind_height", "10",
        "--units_input_wind_height", "m",
        "--output_wind_height", "10",
        "--units_output_wind_height", "m",
        "--vegetation", wc.vegetation,
        "--mesh_resolution", f"{wc.mesh_m:g}",
        "--units_mesh_resolution", "m",
        "--num_threads", str(wc.threads),
        "--output_speed_units", "mps",
        "--write_ascii_output", "true",
        "--output_path", str(out),
    ]  # fmt: skip


def _one(cfg, fire_id, t, dem_path, inp, hrrr_out, out_xy) -> Path:
    """One WindNinja run at hour t; returns the saved .npz (wn_u, wn_v, in_u, in_v on WindNinja's grid)."""
    rd = runs_dir(cfg, fire_id)
    npz = rd / f"{pd.Timestamp(t):%Y%m%dT%H%M}.npz"
    if npz.exists():
        return npz
    work = rd / f"work_{pd.Timestamp(t):%Y%m%dT%H%M}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    (x0, y_top, res, shape, crs) = inp["geo"]
    ug, vg = inp["hrrr"].at(t)
    spd, frm = uv_to_speed_from(ug.reshape(shape), vg.reshape(shape))
    s_path = write_ascii_grid(work / "speed.asc", spd, x0, y_top, res, crs)
    d_path = write_ascii_grid(work / "dir.asc", frm, x0, y_top, res, crs)
    out = work / "out"
    out.mkdir()
    cmd = _command(cfg, dem_path, s_path, d_path, out)
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg.windninja.timeout_s, cwd=work)
    vel, ang = sorted(out.glob("*_vel.asc")), sorted(out.glob("*_ang.asc"))
    if p.returncode != 0 or len(vel) != 1 or len(ang) != 1:
        tail = "\n".join((p.stdout + p.stderr).strip().splitlines()[-15:])
        raise RuntimeError(f"WindNinja failed for fire {fire_id} at {t} (exit {p.returncode}):\n{tail}")
    s, xs, ys = read_ascii_grid(vel[0])
    a, _, _ = read_ascii_grid(ang[0])
    if out_xy.get("xs") is None:
        out_xy.update(xs=xs, ys=ys)
    if len(xs) != len(out_xy["xs"]) or len(ys) != len(out_xy["ys"]):
        raise RuntimeError(f"WindNinja output grid changed between runs for fire {fire_id} at {t}")
    wu, wv = speed_from_to_uv(s, a)
    if hrrr_out.get(len(xs)) is None:
        X, Y = np.meshgrid(xs, ys)
        hrrr_out[len(xs)] = HrrrWind(cfg, fire_id, X.ravel(), Y.ravel(), crs)
    iu, iv = hrrr_out[len(xs)].at(t)
    np.savez_compressed(
        npz,
        wn_u=wu.astype("float32"),
        wn_v=wv.astype("float32"),
        in_u=iu.reshape(s.shape).astype("float32"),
        in_v=iv.reshape(s.shape).astype("float32"),
        x=xs,
        y=ys,
    )
    shutil.rmtree(work, ignore_errors=True)
    return npz


def run(cfg: Config, fire_id: int, max_times: int | None = None, workers: int | None = None) -> Path | None:
    """WindNinja for every run time of one fire (resumable); assembles windninja.zarr when complete."""
    log_ = logs.setup(cfg.outputs_dir / "logs", "windninja", fire_id)
    wc = cfg.windninja
    if not Path(wc.exe).exists() and shutil.which(wc.exe) is None:
        raise FileNotFoundError(f"WindNinja CLI not found: {wc.exe} (set windninja.exe in the config)")
    rd = runs_dir(cfg, fire_id)
    rd.mkdir(parents=True, exist_ok=True)
    dem, tr, res, crs = domain(cfg, fire_id)
    dem_path = rd / "dem.tif"
    with rasterio.open(
        dem_path, "w", driver="GTiff", width=dem.shape[1], height=dem.shape[0], count=1, dtype="float32",
        crs=crs, transform=tr,
    ) as dst:  # fmt: skip
        dst.write(dem, 1)

    # input grid: covers the DEM plus two input cells on every side
    ir = wc.input_res_m
    x0, y_top = tr.c - 2 * ir, tr.f + 2 * ir
    nx = int(np.ceil((dem.shape[1] * res + 4 * ir) / ir))
    ny = int(np.ceil((dem.shape[0] * res + 4 * ir) / ir))
    X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * ir, y_top - (np.arange(ny) + 0.5) * ir)
    inp = {"geo": (x0, y_top, ir, (ny, nx), crs), "hrrr": HrrrWind(cfg, fire_id, X.ravel(), Y.ravel(), crs)}

    times = run_times(cfg, fire_id)
    todo = [t for t in times if not (rd / f"{t:%Y%m%dT%H%M}.npz").exists()]
    log_.info(
        "Fire %d: DEM %d x %d at %g m; %d run times every %d h, %d to do; %d workers x %d threads",
        fire_id, dem.shape[1], dem.shape[0], res, len(times), wc.every_hours, len(todo),
        workers or wc.workers, wc.threads,
    )  # fmt: skip
    if max_times is not None:
        todo = todo[:max_times]
    hrrr_out, out_xy, t0 = {}, {}, time.time()
    if todo:  # the first run alone fixes the output grid and its HRRR interpolation
        _one(cfg, fire_id, todo[0], dem_path, inp, hrrr_out, out_xy)
        log_.info("  first run %s: %.0f s", todo[0], time.time() - t0)
    with ThreadPoolExecutor(max_workers=workers or wc.workers) as pool:
        futs = {pool.submit(_one, cfg, fire_id, t, dem_path, inp, hrrr_out, out_xy): t for t in todo[1:]}
        for i, fu in enumerate(as_completed(futs), 2):
            fu.result()
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                log_.info("  %d / %d runs, %.0f s (%.1f s per run)", i, len(todo), el, el / i)
    done = [t for t in times if (rd / f"{t:%Y%m%dT%H%M}.npz").exists()]
    if len(done) < len(times):
        log_.info("%d of %d run times done; run again to continue", len(done), len(times))
        return None
    return assemble(cfg, fire_id, times)


def assemble(cfg: Config, fire_id: int, times: pd.DatetimeIndex) -> Path:
    rd = runs_dir(cfg, fire_id)
    arrs = {k: [] for k in ("wn_u", "wn_v", "in_u", "in_v")}
    for t in times:
        z = np.load(rd / f"{t:%Y%m%dT%H%M}.npz")
        for k in arrs:
            arrs[k].append(z[k])
        xs, ys = z["x"], z["y"]
    wc = cfg.windninja
    ds = xr.Dataset(
        {k: (("time", "y", "x"), np.stack(v)) for k, v in arrs.items()},
        coords={"time": times.values, "x": xs, "y": ys},
        attrs=dict(
            fireID=fire_id,
            source="WindNinja gridded initialization from HRRR 10 m wind (grid-axis u/v, m/s)",
            mesh_m=wc.mesh_m,
            vegetation=wc.vegetation,
            every_hours=wc.every_hours,
            crs=io.Grid.from_json(cfg.fire_dir(fire_id) / "grid.json").crs,
        ),
    )
    for k, d in (("wn", "WindNinja 10 m wind"), ("in", "HRRR 10 m wind it started from")):
        ds[f"{k}_u"].attrs.update(units="m s-1", long_name=f"{d}, grid x component")
        ds[f"{k}_v"].attrs.update(units="m s-1", long_name=f"{d}, grid y component")
    path = cube_path(cfg, fire_id)
    if path.exists():
        shutil.rmtree(path)
    ds.to_zarr(path, mode="w", zarr_format=3, consolidated=False)
    logs.setup(cfg.outputs_dir / "logs", "windninja", fire_id).info(
        "Wrote %s (%d times, %d x %d)", path, len(times), len(xs), len(ys)
    )
    return path


# ---------------------------------------------------------------- adjustment
class WindAdjust:
    """Speed-up ratio and direction deflection of the nearest WindNinja run, at fixed UTM points."""

    def __init__(self, cfg: Config, fire_id: int, x: np.ndarray, y: np.ndarray):
        p = cube_path(cfg, fire_id)
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run `firespread windninja --fire-id {fire_id}` first")
        self.ds = xr.open_zarr(p, zarr_format=3, consolidated=False)
        self.times = pd.DatetimeIndex(self.ds["time"].values)
        xs, ys = self.ds["x"].values, self.ds["y"].values
        x, y = np.asarray(x, float), np.asarray(y, float)
        self.interp = Bilinear(xs, ys, x, y)
        half = abs(xs[1] - xs[0]) / 2 if len(xs) > 1 else 0
        self.inside = (
            (x >= xs.min() - half) & (x <= xs.max() + half) & (y >= ys.min() - half) & (y <= ys.max() + half)
        )
        wc = cfg.windninja
        self.max_gap = pd.Timedelta(hours=wc.every_hours)
        self.min_speed, self.clip = wc.min_speed, tuple(wc.ratio_clip)
        self._cache: dict = {}

    def factors(self, t) -> tuple[np.ndarray, np.ndarray]:
        """(ratio, deflection in radians, counter-clockwise) at the points for hour t."""
        t = pd.Timestamp(t)
        i = int(np.argmin(np.abs(self.times - t)))
        n = self.inside.shape[0]
        if abs(self.times[i] - t) > self.max_gap:
            return np.ones(n), np.zeros(n)
        if i not in self._cache:
            if len(self._cache) > 8:
                self._cache.clear()
            f = {k: self.interp(np.asarray(self.ds[k].isel(time=i).values, float)) for k in self.ds.data_vars}
            si, sw = np.hypot(f["in_u"], f["in_v"]), np.hypot(f["wn_u"], f["wn_v"])
            ok = self.inside & (si >= self.min_speed) & np.isfinite(sw)
            ratio = np.where(ok, np.clip(sw / np.where(ok, si, 1), *self.clip), 1.0)
            dfl = np.arctan2(
                f["in_u"] * f["wn_v"] - f["in_v"] * f["wn_u"], f["in_u"] * f["wn_u"] + f["in_v"] * f["wn_v"]
            )
            self._cache[i] = (ratio, np.where(ok, dfl, 0.0))
        return self._cache[i]

    def apply(self, t, ug: np.ndarray, vg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Hour-t grid-axis wind scaled and turned like the nearest WindNinja run."""
        r, d = self.factors(t)
        c, s = np.cos(d), np.sin(d)
        return r * (ug * c - vg * s), r * (ug * s + vg * c)
