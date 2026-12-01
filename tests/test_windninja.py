"""WindNinja helpers: ASCII grids, wind conversions, and the speed-up/deflection adjustment."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from firespread import windninja as WN


def test_wind_conversions_round_trip():
    spd, frm = np.array([5.0, 3.0]), np.array([270.0, 45.0])
    u, v = WN.speed_from_to_uv(spd, frm)
    assert u[0] == pytest.approx(5) and abs(v[0]) < 1e-9  # wind from the west blows east
    s2, f2 = WN.uv_to_speed_from(u, v)
    assert np.allclose(s2, spd) and np.allclose(f2, frm)
    ug, vg = WN.to_grid_uv(np.array([0.0]), np.array([1.0]), np.array([2.0]))  # northward, grid turned 2 deg
    assert np.rad2deg(np.arctan2(ug, vg))[0] == pytest.approx(2.0)


def test_ascii_grid_round_trip(tmp_path):
    a = np.arange(12, dtype=float).reshape(3, 4)
    a[0, 0] = np.nan
    p = WN.write_ascii_grid(tmp_path / "g.asc", a, 500000.0, 3800000.0, 100.0, "EPSG:32611")
    b, xs, ys = WN.read_ascii_grid(p)
    assert np.isnan(b[0, 0]) and np.allclose(b[1:], a[1:])
    assert xs[0] == pytest.approx(500050) and ys[0] == pytest.approx(3799950)
    assert p.with_suffix(".prj").exists()


def test_wind_adjust_ratio_and_deflection(tmp_path, cfg, monkeypatch):
    xs, ys = np.array([0.0, 100.0, 200.0]), np.array([200.0, 100.0, 0.0])
    times = pd.date_range("2017-12-05", periods=2, freq="3h")
    shape = (2, 3, 3)
    in_u, in_v = np.full(shape, 4.0), np.zeros(shape)  # HRRR: 4 m/s towards +x
    wn_u, wn_v = np.zeros(shape), np.full(shape, 8.0)  # WindNinja: 8 m/s towards +y (turned 90 deg ccw)
    in_u[:, 0, 0] = 0.5  # too weak to adjust
    ds = xr.Dataset(
        {k: (("time", "y", "x"), a) for k, a in dict(in_u=in_u, in_v=in_v, wn_u=wn_u, wn_v=wn_v).items()},
        coords={"time": times, "x": xs, "y": ys},
    )
    path = tmp_path / "wn.zarr"
    ds.to_zarr(path, zarr_format=3, consolidated=False)
    monkeypatch.setattr(WN, "cube_path", lambda c, f: path)
    adj = WN.WindAdjust(cfg, 1, np.array([100.0, 0.0, 5000.0]), np.array([100.0, 200.0, 100.0]))
    u, v = adj.apply(times[0] + pd.Timedelta(hours=1), np.array([1.0, 1.0, 1.0]), np.zeros(3))
    assert u[0] == pytest.approx(0, abs=1e-9) and v[0] == pytest.approx(2.0)  # x2, turned 90 deg
    assert (u[1], v[1]) == (1.0, 0.0)  # weak HRRR wind: unchanged
    assert (u[2], v[2]) == (1.0, 0.0)  # outside the WindNinja grid: unchanged
    far = adj.apply(times[-1] + pd.Timedelta(hours=10), np.ones(3), np.zeros(3))
    assert np.allclose(far[0], 1) and np.allclose(far[1], 0)  # no run nearby: unchanged
