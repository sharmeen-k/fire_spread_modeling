import numpy as np, pandas as pd
from firespread.config import load
from firespread import io, rothermel
from firespread.surface_spread import SpreadInputs, window
from firespread.perimeters import load_records
cfg = load()
for fid in (3391, 1969):
    print(f"===== fire {fid}")
    fdir = cfg.fire_dir(fid)
    grid = io.Grid.from_json(fdir / "grid.json")
    fb, _ = io.read_raster(fdir / "static" / "fbfm40.tif", physical=False)
    vals, cnt = np.unique(fb, return_counts=True)
    print("fbfm40 dtype", fb.dtype, "top codes", dict(zip(vals[np.argsort(-cnt)][:8].tolist(), np.sort(cnt)[::-1][:8].tolist())))
    sl, _ = io.read_raster(fdir / "static" / "slope.tif")
    print("slope finite share", np.isfinite(sl).mean().round(3))
    union, _ = io.read_raster(fdir / "perimeters" / "perim_union.tif", physical=False)
    win = window(union > 0, 200)
    sp = SpreadInputs(cfg, fid, win, stride=3)
    print("computed cells", int(sp.cells.sum()))
    recs = load_records(cfg.socal_perimeters, fid)
    t0 = io.utc_naive(recs["obs_time_utc"])[0]
    hrs = pd.DatetimeIndex(sp.dead["time"].values)
    t = hrs[hrs > t0][3]
    x = sp.at(t)
    for k, v in x.items():
        v = np.asarray(v, float)
        print(f"  {k:16s} nan {np.isnan(v).mean():.3f}  min {np.nanmin(v):9.3f}  med {np.nanmedian(v):9.3f}  max {np.nanmax(v):9.3f}")
    f = sp.fire(t)
    r = f["ros_m_min"]
    print("  ros: nan share", np.isnan(r).mean().round(3), " max", np.nanmax(r), " share>0", (r > 0).mean().round(3))
