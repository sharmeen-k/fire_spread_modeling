"""Ember spotting: Albini's maximum spotting distance from a wind-driven surface fire and Schroeder's
firebrand ignition probability, ported line by line from the Fire Lab `behave` library
(src/behave/spot.cpp `calculateSpottingDistanceFromSurfaceFire`, src/behave/ignite.cpp
`calculateFirebrandIgnitionProbability`; public domain). Units as in behave: ft, mi/h, miles, deg F.

References: Albini (1979, 1983) spot-fire distance models; Chase (1984) BehavePlus implementation;
Schroeder (1969) probability of ignition. The tests reproduce behave's own test values.
"""

from __future__ import annotations

import numpy as np

FT_PER_M = 1 / 0.3048
M_PER_MI = 1609.344
MPH_PER_MPS = 2.2369362920544
TWENTY_FT_PER_TEN_M = 1 / 1.15  # 10 m wind -> 20 ft wind (as for Rothermel inputs)


def critical_cover_height(firebrand_height_ft, cover_height_ft):
    """Cover height used in the flat-terrain distance: at least 2.2 z^0.337 - 4 (behave)."""
    z = np.asarray(firebrand_height_ft, float)
    crit = np.where(z < 1e-7, 0.0, 2.2 * np.power(np.maximum(z, 1e-12), 0.337) - 4.0)
    return np.maximum(np.asarray(cover_height_ft, float), crit)


def flat_distance_mi(firebrand_height_ft, cover_height_ft, wind20_mph):
    """Albini flat-terrain spotting distance (mi), before firebrand drift."""
    z, h, u = (np.asarray(a, float) for a in (firebrand_height_ft, cover_height_ft, wind20_mph))
    ok = h > 1e-7
    hs = np.where(ok, h, 1.0)
    r = np.where(ok, z / hs, 1.0)
    d = 0.000718 * u * np.sqrt(hs) * (0.362 + np.sqrt(r) / 2.0 * np.log(np.maximum(r, 1e-12)))
    return np.where(ok, d, 0.0)


def mountain_distance_mi(flat_mi, location, ridge_to_valley_mi, ridge_to_valley_elev_ft):
    """Albini's mountainous-terrain correction (behave spotDistanceMountainTerrain).

    location: 0 midslope windward, 1 valley bottom, 2 midslope leeward, 3 ridge top."""
    flat = np.asarray(flat_mi, float)
    if ridge_to_valley_elev_ft <= 1e-7 or ridge_to_valley_mi <= 1e-7:
        return flat
    a1 = flat / ridge_to_valley_mi
    b1 = ridge_to_valley_elev_ft / (10.0 * np.pi) / 1000.0
    x = a1
    for _ in range(6):
        x = a1 - b1 * (np.cos(np.pi * x - location * np.pi / 2.0) - np.cos(location * np.pi / 2.0))
    return x * ridge_to_valley_mi


def surface_fire_spotting(flame_length_ft, wind20_mph, cover_height_ft, open_canopy=False):
    """Maximum flat-terrain spotting distance (mi) from a surface fire, and the firebrand height (ft).

    open_canopy halves the downwind cover height (behave SpotDownWindCanopyMode::OPEN)."""
    fl = np.asarray(flame_length_ft, float)
    u = np.asarray(wind20_mph, float)
    cover = np.asarray(cover_height_ft, float) * np.where(open_canopy, 0.5, 1.0)
    ok = (u > 1e-7) & (fl > 1e-7)
    us, fls = np.where(ok, u, 1.0), np.where(ok, fl, 1.0)
    f = 322.0 * np.power(0.474 * us, -1.01)  # thermal energy vs wind speed
    byrams = np.power(fls / 0.45, 1.0 / 0.46)  # Byram's intensity back-calculated from flame length
    fb = f * byrams
    z = np.where(ok & (fb >= 1e-7), 1.055 * np.sqrt(np.maximum(fb, 0.0)), 0.0)
    h = critical_cover_height(z, cover)
    drift = 0.000278 * u * np.power(np.maximum(z, 0.0), 0.643)
    d = flat_distance_mi(z, h, u) + drift
    return np.where(ok & (h > 1e-7), d, 0.0), z


def firebrand_ignition_probability(m1, air_temp_f, sun_shade):
    """Probability (0-1) that a firebrand ignites the fine fuel (Schroeder 1969, behave Ignite).

    m1: 1-h dead fuel moisture (fraction); sun_shade: fraction of the fuel shaded."""
    m = np.asarray(m1, float)
    fuel_t_c = (np.asarray(air_temp_f, float) + 25.0 - 20.0 * np.asarray(sun_shade, float) - 32.0) * 5.0 / 9.0
    q = (
        144.51
        - 0.26600 * fuel_t_c
        - 0.00058 * fuel_t_c**2
        - fuel_t_c * m
        + 18.5400 * (1.0 - np.exp(-15.1 * m))
        + 640.000 * m
    )
    x = 0.1 * (400.0 - np.minimum(q, 400.0))
    return np.clip(0.000048 * np.power(x, 4.3) / 50.0, 0.0, 1.0)


def surface_spotting_si(flame_length_m, wind_10m_ms, canopy_height_m, canopy_cover):
    """SI wrapper: maximum spotting distance (m) from 10 m wind (m/s), flame length and canopy height (m).

    The downwind cover is the canopy height, treated as open (halved) where canopy cover < 50 %."""
    d_mi, _ = surface_fire_spotting(
        np.asarray(flame_length_m, float) * FT_PER_M,
        np.asarray(wind_10m_ms, float) * TWENTY_FT_PER_TEN_M * MPH_PER_MPS,
        np.nan_to_num(np.asarray(canopy_height_m, float)) * FT_PER_M,
        open_canopy=np.nan_to_num(np.asarray(canopy_cover, float)) < 0.5,
    )
    return d_mi * M_PER_MI
