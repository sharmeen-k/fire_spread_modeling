"""Pieces of the independent check and of the prediction polygons."""

import zipfile

import numpy as np
import pandas as pd
from shapely.geometry import box

from firespread import independent, predictions


def test_rasterize_blocks_fractions_and_orientation():
    xs = np.array([180.0, 540.0, 900.0])  # 360 m blocks
    ys_desc = np.array([900.0, 540.0, 180.0])
    g = box(0, 720, 540, 1080)  # top-left block and half of the next one
    f = independent.rasterize_blocks(g, xs, ys_desc, 360.0)
    assert f[0, 0] == 1.0 and abs(f[0, 1] - 0.5) < 1e-6 and f[1:, :].sum() == 0
    f_up = independent.rasterize_blocks(g, xs, ys_desc[::-1], 360.0)
    assert np.array_equal(f_up, f[::-1])


def test_match_steps_nearest_within_tolerance():
    t_end = pd.to_datetime(["2017-12-05T09:00", "2017-12-05T21:00", "2017-12-06T09:00"]).values
    times = pd.Series(pd.to_datetime(["2017-12-05T07:00", "2017-12-05T17:30", "2017-12-06T20:00"]))
    m = independent.match_steps(t_end, times, 6.0)
    assert [(k, i) for k, i, _ in m] == [(0, 0), (1, 1)] and m[0][2] == -2.0


def test_vsi_path_finds_gdb_in_zip(tmp_path):
    z = tmp_path / "g.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("folder/Perims.gdb/a0000001.gdbtable", b"x")
    assert independent.vsi_path(z).endswith("/g.zip/folder/Perims.gdb")
    assert independent.vsi_path(tmp_path / "x.gpkg") == str(tmp_path / "x.gpkg")


def test_mask_polygons_area_and_orientation():
    xs = np.array([180.0, 540.0])
    ys = np.array([540.0, 180.0])
    m = np.array([[True, False], [True, True]])
    g = predictions.mask_polygons(m, xs, ys, 360.0)
    assert abs(g.area - 3 * 360.0**2) < 1e-6 and g.contains(box(10, 370, 350, 710).centroid)
    g_up = predictions.mask_polygons(m[::-1], xs, ys[::-1], 360.0)
    assert g_up.equals(g)
    assert predictions.mask_polygons(np.zeros((2, 2), bool), xs, ys, 360.0) is None
