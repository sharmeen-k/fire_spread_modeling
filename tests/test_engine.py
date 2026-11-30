"""Minimum-travel-time spread engine: geometry of the solver."""

import numpy as np
import pytest

from firespread import spread_engine as E


def test_uniform_spread_grows_a_circle():
    n = 61
    b0 = np.zeros((n, n), bool)
    b0[30, 30] = True
    fwd = np.full((n, n), 10.0)  # m/min, no wind: circle
    tt = E.travel_times(fwd, fwd, np.zeros((n, n)), 100.0)
    T = E.arrival_times(b0, [tt] * 2, [60.0, 60.0])  # 2 h at 10 m/min -> radius 1200 m = 12 cells
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(yy - 30, xx - 30) * 100
    burned = T <= 120
    assert burned[r <= 1050].all() and not burned[r >= 1350].any()  # 16-neighbour stencil: ~5% shape error
    assert T[30, 41] == pytest.approx(110, rel=0.02)  # 11 cells east at 10 m/min


def test_wind_elongates_downwind_and_respects_hours():
    n = 81
    b0 = np.zeros((n, n), bool)
    b0[40, 40] = True
    fwd = np.full((n, n), 20.0)
    back = np.full((n, n), 2.0)
    east = np.full((n, n), 90.0)  # head fire spreads towards the east
    T = E.arrival_times(b0, [E.travel_times(fwd, back, east, 100.0)], [60.0])
    reach_e = (np.isfinite(T[40, 40:])).sum()
    reach_w = (np.isfinite(T[40, :41])).sum()
    assert reach_e > 3 * reach_w
    # a second hour with the wind reversed spreads westwards from the burned area
    T2 = E.arrival_times(
        b0, [E.travel_times(fwd, back, east, 100.0), E.travel_times(fwd, back, east * 3, 100.0)], [60.0, 60.0]
    )
    assert (np.isfinite(T2[40, :41])).sum() > reach_w + 3
    assert np.nanmax(np.where(np.isfinite(T2), T2, np.nan)) <= 120


def test_no_spread_through_nonburnable():
    b0 = np.zeros((20, 20), bool)
    b0[10, 2] = True
    fwd = np.full((20, 20), 50.0)
    fwd[:, 8:11] = 0.0  # a 3-cell firebreak (wider than the 2-cell stencil reach)
    T = E.arrival_times(b0, [E.travel_times(fwd, fwd, np.zeros_like(fwd), 30.0)], [600.0])
    assert np.isfinite(T[:, :8]).any() and not np.isfinite(T[:, 11:]).any()
