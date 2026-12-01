import glob, numpy as np, pandas as pd, xarray as xr
from firespread.config import load as load_config
from firespread import io
from firespread.fuel_moisture import surface_dead_moisture
cfg = load_config()
sp = pd.read_csv("outputs/split.csv").set_index("fireID")["split"]
rows = []
for p in sorted(glob.glob("data/processed/fires/*/samples/samples.zarr")):
    fid = int(p.replace("\\", "/").split("/")[3])
    s = xr.open_zarr(p, zarr_format=3, consolidated=False)
    v = s["valid"].values
    ros = s["inputs"].sel(channel="ros_mean").values[:, v]
    row = dict(fire=fid, split=sp.get(fid), samples=s.sizes["sample"], ros_max=float(np.nanmax(ros)))
    try:
        d = surface_dead_moisture(cfg, fid)
        land = io.read_cube(cfg.fire_dir(fid) / "weather" / "hrrr_hourly.zarr")["land"].values.astype(bool)
        fm1 = d["fm1"].values[:, land]
        row.update(fm1_nan=float(np.isnan(fm1).mean()), fm1_med=float(np.nanmedian(fm1)))
    except Exception as e:
        row["err"] = str(e)[:60]
    rows.append(row)
df = pd.DataFrame(rows)
print(df.to_string(index=False))
print("\nfires with zero physics:", (df.ros_max == 0).sum(), "of", len(df))
done = set(df.fire)
print("non-excluded fires without samples:", sorted(f for f, s in sp.items() if s != "excluded" and f not in done))
