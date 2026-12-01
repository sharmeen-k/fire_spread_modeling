"""Stand-in for WindNinja_cli used by the tests: reads the gridded-initialization inputs and writes
*_vel.asc / *_ang.asc on the DEM at the mesh resolution, with the input wind sped up 1.5x and turned
20 degrees clockwise (a known transformation the tests can check)."""

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio

ap = argparse.ArgumentParser()
for k in (
    "elevation_file",
    "input_speed_grid",
    "input_dir_grid",
    "output_path",
    "mesh_resolution",
    "initialization_method",
    "vegetation",
):
    ap.add_argument(f"--{k}")
args, _ = ap.parse_known_args()
if args.initialization_method != "griddedInitialization" or args.vegetation not in (
    "grass",
    "brush",
    "trees",
):
    sys.exit("bad options")

with rasterio.open(args.elevation_file) as d:
    b, crs = d.bounds, d.crs
res = float(args.mesh_resolution)
nx, ny = int(round((b.right - b.left) / res)), int(round((b.top - b.bottom) / res))
with rasterio.open(args.input_speed_grid) as s, rasterio.open(args.input_dir_grid) as a:
    spd, ang, t = s.read(1), a.read(1), s.transform
xs = b.left + (np.arange(nx) + 0.5) * res
ys = b.top - (np.arange(ny) + 0.5) * res
X, Y = np.meshgrid(xs, ys)
col = np.clip(((X - t.c) / t.a).astype(int), 0, spd.shape[1] - 1)
row = np.clip(((Y - t.f) / t.e).astype(int), 0, spd.shape[0] - 1)
vel, dirn = 1.5 * spd[row, col], np.mod(ang[row, col] + 20.0, 360.0)
out = Path(args.output_path)
for name, arr in (("dem_gridded_240m_vel.asc", vel), ("dem_gridded_240m_ang.asc", dirn)):
    with open(out / name, "w") as f:
        f.write(f"ncols {nx}\nnrows {ny}\nxllcorner {b.left}\nyllcorner {b.top - ny * res}\n")
        f.write(f"cellsize {res}\nNODATA_value -9999\n")
        np.savetxt(f, arr, fmt="%.4f")
    (out / name).with_suffix(".prj").write_text(crs.to_wkt())
print("Run finished")
