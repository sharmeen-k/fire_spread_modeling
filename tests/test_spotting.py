"""Ember spotting: behave reference values and the spot-fire step of the spread engine."""

import numpy as np
import pytest

from firespread import spotting as S
from firespread import spread_engine as E

from .test_rothermel import gs4


def test_surface_fire_spotting_matches_behave():
    # behave testSpotModule: GS4 low-moisture scenario, 5 mi/h 20-ft wind, WAF 1, 30 ft closed canopy
    fl = float(gs4(waf=1.0)["flame_length"])
    flat, z = S.surface_fire_spotting(fl, 5.0, 30.0)
    assert float(flat) == pytest.approx(0.22005, abs=1e-5)
    ridge = S.mountain_distance_mi(flat, 3, 1.0, 2000.0)  # ridge top, 1 mi, 2000 ft
    assert float(ridge) == pytest.approx(0.267467, abs=1e-6)
    assert float(z) > 0


def test_firebrand_ignition_probability_matches_behave():
    assert S.firebrand_ignition_probability(0.06, 80.0, 0.50) == pytest.approx(0.54831705, abs=1e-7)
    assert S.firebrand_ignition_probability(0.07, 90.0, 0.25) == pytest.approx(0.50717573, abs=1e-7)
    assert S.firebrand_ignition_probability(0.30, 50.0, 1.0) < 0.01  # wet, cool, shaded fuel


def test_si_wrapper_grows_with_wind_and_flame():
    d = S.surface_spotting_si([0.0, 2.0, 2.0, 6.0], [10.0, 0.0, 10.0, 25.0], 0.0, 0.0)
    assert d[0] == 0 and d[1] == 0 and 0 < d[2] < d[3]
    assert 200 < d[3] < 5000  # metres: a 6 m flame in a 25 m/s 10-m wind spots a few hundred m to km


def test_spot_fire_jumps_a_fuel_break():
    n = 41
    b0 = np.zeros((n, n), bool)
    b0[18:23, 2:5] = True
    fwd = np.full((n, n), 5.0)
    fwd[:, 15:18] = 0.0  # 300 m non-burnable break
    tt = E.travel_times(fwd, fwd * 0.2, np.full((n, n), 90.0), 100.0)
    no_spot = E.arrival_times(b0, [tt] * 3, [60.0] * 3)
    assert not np.isfinite(no_spot[:, 18:]).any()
    oy, ox = np.zeros((n, n), int), np.full((n, n), 15)  # embers land 15 cells (1.5 km) east
    rec = fwd > 0
    stats = {}
    T = E.arrival_times(b0, [tt] * 3, [60.0] * 3, spots=[(oy, ox, rec)] * 3, stats=stats)
    assert np.isfinite(T[:, 18:]).any() and stats["spot_ignitions"] > 0
    assert (T <= no_spot).all()  # spotting only adds fire
    T_wet = E.arrival_times(b0, [tt] * 3, [60.0] * 3, spots=[(oy, ox, np.zeros((n, n), bool))] * 3)
    assert not np.isfinite(T_wet[:, 18:]).any()  # no receptive fuel: no spot fires
    # the burned-out interior launches no embers: only the perimeter and newly reached cells do
    inner = np.zeros((n, n), bool)
    inner[10:31, 1:12] = True
    T_in = E.arrival_times(inner, [tt], [0.5], spots=[(oy, ox, np.ones((n, n), bool))])
    assert np.isfinite(T_in[10, 16:27]).all() and np.isfinite(T_in[10:31, 26]).all()  # from the edge
    assert not np.isfinite(T_in[11:30, 17:26]).any()  # nothing from the interior


def test_ellipse_offsets():
    e = E.Ellipse(np.ones((3, 3)), np.ones((3, 3)), np.zeros((3, 3)))
    assert e.spot_offsets(1.0, 100.0) is None  # spotting off
    e.spot_dist_m = np.full((3, 3), 1000.0)
    e.spot_to_deg = np.full((3, 3), 90.0)
    e.receptive = np.ones((3, 3), bool)
    oy, ox, rec = e.spot_offsets(0.5, 100.0)
    assert (oy == 0).all() and (ox == 5).all() and rec.all()
    fwd, _back, _d = e  # tuple unpacking still works
    assert fwd.shape == (3, 3)
