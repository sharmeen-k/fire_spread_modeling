"""End-to-end run of the whole pipeline on the synthetic study area (offline)."""

import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from firespread import cli, io, manifest
from firespread.fuel_moisture import cube_path as fm_path
from firespread.weather import cube_path as wx_path

from . import fakes


def run(*args):
    assert cli.main(list(args)) == 0, f"firespread {' '.join(args)} failed"


@pytest.fixture
def catalog(cfg, web):
    run("inspect")
    run("socal")
    run("test-fires")
    run("split")
    return cfg


def test_catalog_and_split(catalog):
    cfg = catalog
    out = cfg.outputs_dir
    assert "perimeter" in (out / "largefire_schema.txt").read_text()
    assert "firep25_1" in (out / "boundaries_schema.txt").read_text()
    fires = io.read_table(out / "socal_fires.csv", ["start_utc"])
    assert 5104 not in set(fires.fireID)  # Fresno fire filtered out
    assert str(fires["start_utc"].dt.tz) == "UTC"
    cand = pd.read_csv(out / "test_fire_candidates.csv")
    best = cand.sort_values("iou", ascending=False).groupby("target").head(1).set_index("target")
    assert best.loc["THOMAS", "fireID"] == 4299 and best.loc["THOMAS", "iou"] > 0.8
    assert best.loc["WOOLSEY", "fireID"] == 3922
    split = pd.read_csv(out / "split.csv").set_index("fireID")
    assert split.loc[4299, "split"] == "test" and split.loc[3922, "split"] == "test"
    assert split.loc[5101, "reason"] == "single_record"
    assert split.loc[5102, "reason"] == "pre_HRRR"
    assert split.loc[5103, "reason"] == "concurrent_with_test"
    assert split.loc[5105, "reason"] == "long_duration"
    assert (split["split"] == "val").sum() == 3


def test_fire_pipeline(catalog, web, fake_herbie, fake_nfdrs4):
    cfg = catalog
    fid = 4299
    run("stack", "--fire-id", str(fid))
    fdir = cfg.fire_dir(fid)
    import rasterio

    for name in ["dem", "slope", "aspect", "fbfm40", "cc", "ch", "cbh", "cbd"]:
        with rasterio.open(fdir / "static" / f"{name}.tif") as src:
            assert src.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
    ch, meta = io.read_raster(fdir / "static" / "ch.tif")
    assert meta["scale"] == pytest.approx(0.1) and np.nanmax(ch) < 20.0  # metres, not m x 10
    fb, _ = io.read_raster(fdir / "static" / "fbfm40.tif", physical=False)
    assert (fb == -9999).any() and not (fb == -10000).any()  # ocean fill masked
    obs = io.read_table(fdir / "perimeters" / "obs_times.csv", ["obs_time_utc"])
    assert obs["obs_time_utc"].iloc[0] == pd.Timestamp("2017-12-05 09:26", tz="UTC").round("min") or abs(
        obs["obs_time_utc"].iloc[0] - pd.Timestamp("2017-12-05 09:26", tz="UTC")
    ) < pd.Timedelta(minutes=2)

    # weather: all hours, spin-up, rotation, gap filling and QC flags
    run("weather", "--fire-id", str(fid))
    wx = io.read_cube(wx_path(cfg, fid))
    assert wx.attrs["Conventions"] == "CF-1.10"
    t = pd.DatetimeIndex(wx["time"].values)
    assert (t[1:] - t[:-1] == pd.Timedelta(hours=1)).all()  # continuous
    assert pd.Timestamp(wx.attrs["spinup_start_utc"]) < pd.Timestamp(wx.attrs["analysis_start_utc"])
    filled00 = {str(x)[:16].replace("T", " ") for x in t[wx["qc_filled_f00"].values == 1]}
    assert filled00 == fakes.MISSING_F00
    assert int(wx["qc_filled_f01"].sum()) == len(fakes.MISSING_F01)
    off = wx.sel(time="2017-12-06 12:00")
    assert float(np.median(off["wdir10"])) == pytest.approx(45.0, abs=0.5)  # rotated back to NE
    for v in ["u10", "v10", "t2m", "rh2", "dswrf", "apcp"]:
        assert np.isfinite(wx[v].values).all(), v
    assert float(wx["apcp"].sum()) > 0 and int(wx["land"].sum()) > 0

    # stations: ASOS + RAWS, filled hours excluded
    import os

    os.environ["SYNOPTIC_TOKEN"] = "test-token"
    try:
        run("stations", "--fire-id", str(fid))
    finally:
        del os.environ["SYNOPTIC_TOKEN"]
    met = pd.read_csv(cfg.outputs_dir / f"fire_{fid}_hrrr_station_metrics.csv")
    assert {"ASOS", "RAWS"} <= set(met.network)
    pairs = io.read_table(cfg.outputs_dir / f"fire_{fid}_hrrr_station_pairs.csv", ["time"])
    assert pd.Timestamp("2017-12-05 20:00", tz="UTC") not in set(pairs["time"])
    st = pd.read_csv(cfg.outputs_dir / f"fire_{fid}_stations.csv").set_index("stid")
    assert "LAX" not in st.index or st.loc["LAX", "n_hours"] == 0
    assert st.loc["WLYC1", "elev_m"] == pytest.approx(2700 * 0.3048)
    assert set(st["terrain_src"].dropna()) <= {"grid", "3dep", ""}
    srcs = {m["source"] for m in manifest.read(cfg.data_dir)}
    assert {"NOAA HRRR (Herbie)", "IEM ASOS", "Synoptic RAWS", "USGS 3DEP ImageServer"} <= srcs
    assert all("test-token" not in m["url"] for m in manifest.read(cfg.data_dir))  # secret redacted

    # fuel moisture (fake NFDRS4 physics; the wiring is what is tested here)
    run("fuel-moisture", "--fire-id", str(fid))
    fm = io.read_cube(fm_path(cfg, fid))
    assert pd.Timestamp(fm["time"].values[0]) == pd.Timestamp(wx.attrs["analysis_start_utc"]).tz_convert(None)
    land = wx["land"].values.astype(bool)
    for c in (1, 10, 100, 1000):
        v = fm[f"fm{c}"].values
        assert np.isfinite(v[:, land]).all() and np.isnan(v[:, ~land]).all()
    dry = float(np.nanmedian(fm["fm1"].sel(time="2017-12-05 21:00").values))
    assert dry < 6.0
    assert "fm100_gridmet" in fm and fm["fm100_gridmet"].dims == ("day", "y", "x")
    assert (
        "Rejected NFDRS4 updates: 0"
        in (cfg.outputs_dir / f"fire_{fid}_fuel_moisture_summary.txt").read_text()
    )
    assert any("reacchpna" in c for c in web.calls) and any("northwestknowledge" in c for c in web.calls)

    # the spread model's 100-h source is a config switch
    from firespread.fuel_moisture import surface_dead_moisture

    nel = surface_dead_moisture(cfg, fid)
    assert set(nel.data_vars) == {"fm1", "fm10", "fm100"} and nel.attrs["fm100_source"] == "nelson"
    np.testing.assert_array_equal(nel["fm100"].values, fm["fm100"].values)
    cfg.fuel_moisture.fm100_source = "gridmet"
    try:
        gm = surface_dead_moisture(cfg, fid)
    finally:
        cfg.fuel_moisture.fm100_source = "nelson"
    assert gm.attrs["fm100_source"] == "gridmet"
    np.testing.assert_array_equal(gm["fm1"].values, nel["fm1"].values)
    t = pd.Timestamp("2017-12-06 05:00")  # 21:00 PST on Dec 5 -> gridMET day Dec 5
    day_val = fm["fm100_gridmet"].sel(day="2017-12-05").values
    np.testing.assert_allclose(gm["fm100"].sel(time=t).values, day_val)

    # live fuel moisture (fake NFDRS4 physics; the wiring is tested)
    run("live-fuel-moisture", "--fire-id", str(fid))
    from firespread.live_fuel_moisture import cube_path as lfm_path

    lf = io.read_cube(lfm_path(cfg, fid))
    lt = pd.DatetimeIndex(lf["time"].values)
    assert (lt.hour == 21).all() and (lt[1:] - lt[:-1] == pd.Timedelta(days=1)).all()
    assert len(lt) >= 366 and lt[-1] >= pd.Timestamp("2017-12-06")
    herb, wood = lf["lfm_herb"].values[:, land], lf["lfm_woody"].values[:, land]
    assert np.isfinite(herb).all() and np.isfinite(wood).all()
    assert herb.min() >= 30 and wood.min() >= 60 and np.isnan(lf["lfm_herb"].values[:, ~land]).all()
    # wet winter > dry autumn in the synthetic climate
    assert (
        lf["lfm_woody"].sel(time="2017-02-15").values[0][land].mean()
        > lf["lfm_woody"].sel(time="2017-11-15").values[0][land].mean()
    )
    assert (
        "On the first fire day"
        in (cfg.outputs_dir / f"fire_{fid}_live_fuel_moisture_summary.txt").read_text()
    )

    # live fuel moisture vs (synthetic) Globe-LFMC chamise samples
    run("lfmc-check", "--fire-id", str(fid))
    chk = io.read_table(cfg.outputs_dir / f"fire_{fid}_lfmc_check.csv", ["date"])
    assert set(chk["site"]) == {"Ventura Hills", "Ojai Valley"}  # far, wrong-species and foreign rows dropped
    assert (chk["n_samples"] == 2).all() and chk["model_woody"].notna().all()
    assert (cfg.processed_dir / "lfmc" / "globe_lfmc_us.csv").exists()
    txt = (cfg.outputs_dir / f"fire_{fid}_lfmc_check_summary.txt").read_text()
    assert "By site" in txt and "Mar-May" in txt

    # Rothermel on the grid, per perimeter step
    run("surface-spread", "--fire-id", str(fid))
    sp = io.read_cube(cfg.fire_dir(fid) / "spread" / "rothermel_steps.zarr").load()
    steps = io.read_table(cfg.outputs_dir / f"fire_{fid}_surface_spread_steps.csv", ["t_end_utc"])
    nrec = len(io.read_table(cfg.fire_dir(fid) / "perimeters" / "obs_times.csv"))
    assert sp.sizes["time"] == len(steps) == nrec - 1
    ros = sp["ros_mean"].values
    assert np.nanmin(ros) >= 0 and np.nanmax(ros) > 0
    assert (sp["ros_max"].values >= np.nan_to_num(ros) - 1e-4)[np.isfinite(ros)].all()
    assert pd.DatetimeIndex(sp["time"].values).equals(
        pd.DatetimeIndex(steps["t_end_utc"].dt.tz_convert(None).dt.round("min"))
    )
    assert (steps["obs_p90_m_min"] > 0).all() and steps["pred_p90_m_min"].notna().all()
    txt = (cfg.outputs_dir / f"fire_{fid}_surface_spread_summary.txt").read_text()
    assert "MAPE" in txt and (cfg.outputs_dir / f"fire_{fid}_surface_spread.png").exists()

    # training samples
    run("build-samples", "--fire-id", str(fid))
    from firespread import samples as S

    sm = xr.open_zarr(S.out_path(cfg, fid), zarr_format=3, consolidated=False).load()
    assert sm.sizes["sample"] == nrec - 1 and list(sm["channel"].values) == S.CHANNELS
    v = sm["valid"].values
    x, y = sm["inputs"].values[:, :, v], sm["target"].values[:, v]
    bt = x[:, S.CHANNELS.index("burned_t")]
    assert np.nanmin(y) >= 0 and np.nanmax(y) <= 1 and (y >= bt - 1e-6).all()  # cumulative perimeters
    assert np.allclose(bt[1:], y[:-1])  # target of step k = burned_t of step k+1
    assert np.isfinite(x).all() and np.nanmax(x[:, S.CHANNELS.index("ros_mean")]) > 0
    fuels = (
        x[:, [S.CHANNELS.index(f"fuel_{g}") for g in S.FUEL_GROUPS]].sum(1) + x[:, S.CHANNELS.index("nodata")]
    )
    assert np.allclose(fuels, 1, atol=1e-5)

    # physics-only forecast written into the samples (fixed factor: no training fires to calibrate on here)
    from firespread import spread_engine

    df = spread_engine.run(cfg, fid, factor=0.5)
    sm2 = xr.open_zarr(S.out_path(cfg, fid), zarr_format=3, consolidated=False).load()
    pp = sm2["phys_prob"].values[:, v]
    assert len(df) == nrec - 1 and np.nanmin(pp) >= 0 and np.nanmax(pp) <= 1
    assert (pp >= sm2["inputs"].sel(channel="burned_t").values[:, v] - 1e-6).all()  # never un-burns
    assert (pp > bt + 1e-6).any()  # and it does spread
    assert (cfg.outputs_dir / f"fire_{fid}_physics_steps.csv").exists()
    assert sm2.attrs["fireID"] == fid and sm2.attrs["phys_ros_factor"] == 0.5  # metadata kept

    # ember spotting: only adds fire; the spot count is logged per step
    scfg = cfg.model_copy(deep=True)
    scfg.physics.spotting = True
    sp = spread_engine.StepPhysics(scfg, fid)
    hrs = pd.DatetimeIndex(sp.spread.dead["time"].values)
    e = sp.ellipse(hrs[len(hrs) // 2])
    assert e.spot_dist_m.shape == e.fwd.shape and (e.spot_dist_m >= 0).all() and e.receptive.dtype == bool
    dfs = spread_engine.run(scfg, fid, factor=0.5, spot_frac=1.0)
    sm_s = xr.open_zarr(S.out_path(cfg, fid), zarr_format=3, consolidated=False).load()
    assert (np.nan_to_num(sm_s["phys_prob"].values) >= np.nan_to_num(sm2["phys_prob"].values) - 1e-6).all()
    assert "spot_ignitions" in dfs and sm_s.attrs["phys_spot_frac"] == 1.0
    # joint calibration of the ROS factor and the ember landing fraction (this fire as the training set)
    import json

    split_p = cfg.outputs_dir / "split.csv"
    saved = split_p.read_text() if split_p.exists() else None
    pd.DataFrame({"fireID": [fid], "split": ["train"]}).to_csv(split_p, index=False)
    scfg.physics.calib_steps, scfg.physics.calib_factors, scfg.physics.calib_spot_fracs = (
        0,
        [0.3, 0.5],
        [0.0, 1.0],
    )
    spread_engine.calibrate(scfg)
    js = json.loads(spread_engine.calib_path(cfg).read_text())
    assert "spot_frac" in js and len(pd.read_csv(cfg.outputs_dir / "physics_calibration.csv")) == 4
    assert (
        spread_engine.resolve_spot_frac(scfg) == js["spot_frac"] and spread_engine.resolve_spot_frac(cfg) == 0
    )
    if saved is None:
        split_p.unlink()
    else:
        split_p.write_text(saved)
    spread_engine.run(cfg, fid, factor=0.5)  # back to the no-spotting forecast for the checks below

    # forecasts at several uniform factors (for hybrid_fuel): same phys_prob, more spread with more factor
    stcfg = cfg.model_copy(deep=True)
    stcfg.physics.stack_factors = [0.5, 0.1, 1.0]
    spread_engine.run(stcfg, fid, factor=0.5, factor_stack=True)
    sm_st = xr.open_zarr(S.out_path(cfg, fid), zarr_format=3, consolidated=False).load()
    stk = sm_st["phys_stack"]
    assert list(stk["ros_factor"].values) == [0.1, 0.5, 1.0]
    assert np.allclose(stk.sel(ros_factor=0.5).values[:, v], sm_st["phys_prob"].values[:, v])
    assert np.allclose(sm_st["phys_prob"].values[:, v], sm2["phys_prob"].values[:, v])  # unchanged
    s = np.nan_to_num(stk.values[:, :, v])
    assert (np.diff(s, axis=1) >= -1e-6).all() and (s[:, 2] > s[:, 0] + 1e-6).any()

    # independent check: GeoMAC-style perimeters = the VIIRS records one hour later, plus a decoy fire
    import geopandas as gpd
    from shapely.geometry import box

    from firespread import independent
    from firespread.perimeters import load_records

    recs = load_records(cfg.socal_perimeters, fid)
    gm = gpd.GeoDataFrame(
        {
            "incidentname": "THOMAS",
            "mapmethod": "Infrared Image",
            "perimeterdatetime": pd.to_datetime(recs["obs_time_utc"]).dt.tz_localize(None)
            + pd.Timedelta(hours=1),
        },
        geometry=recs.geometry.values,
        crs=recs.crs,
    ).to_crs(4269)
    decoy = gpd.GeoDataFrame(
        {
            "incidentname": ["OTHER"],
            "mapmethod": ["GPS"],
            "perimeterdatetime": [gm["perimeterdatetime"].iloc[1]],
        },
        geometry=[box(-100, 40, -99.9, 40.1)],
        crs=4269,
    )
    src = cfg.raw_dir / "geomac" / "test_geomac.gpkg"
    src.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([gm, decoy]).to_file(src, layer="US_HIST_FIRE_PERIM_2017_DD83", driver="GPKG")
    tab = independent.run(
        cfg, run="run_independent_test", fire_ids=[fid], source=src, device="cpu", logf=lambda *_: None
    )
    rdir = cfg.outputs_dir / "training" / "run_independent_test"
    agree = pd.read_csv(rdir / "independent_label_agreement.csv").set_index("fire")
    assert agree.loc[fid, "steps"] == nrec - 1 and agree.loc[fid, "median_abs_hours"] == 1.0
    assert agree.loc[fid, "new_iou_pooled"] > 0.8 and agree.loc[fid, "total_iou_median"] > 0.9
    assert {"VIIRS labels", "physics only", "persistence"} <= set(tab.index.get_level_values("model"))
    assert (cfg.fire_dir(fid) / "perimeters" / "geomac.gpkg").exists()
    strict = pd.read_csv(rdir / "independent_strict_summary.csv", header=[0, 1], index_col=[0, 1])
    assert ("test", "VIIRS labels") in strict.index  # earlier perimeters exist for all but the first step
    assert (
        independent.match_steps(
            np.array(["2017-12-05T10:00"], "datetime64[ns]"),
            pd.Series(pd.to_datetime(["2017-12-05T17:00"])),
            6,
        )
        == []
    )

    # predicted perimeters as polygons (physics only here: no trained checkpoints in this test)
    from firespread import predictions, publish

    pg = predictions.run(
        cfg, fid, run="run_independent_test", models=["physics", "hybrid"], logf=lambda *_: None
    )
    assert set(pg["model"]) == {"Physics only"} and pg["step"].nunique() == nrec - 1
    assert (pg["area_km2"] >= pg["new_area_km2"]).all() and pg.geometry.is_valid.all()
    assert (pg["end_time"] > pg["valid_time"]).all() and pg["new_burn_iou"].dropna().between(0, 1).all()
    gp, path = publish.prepare_predicted(cfg, fid, "run_independent_test")
    assert len(gp) == len(pg) and gp.crs.to_epsg() == 4326 and path.exists()
    assert publish.run(cfg, fid, dry_run=True, predicted=True, run_name="run_independent_test") is None

    # WindNinja-adjusted winds (stand-in CLI: 1.5x speed-up, turned 20 degrees clockwise)
    from pathlib import Path

    from firespread import windninja as WN
    from firespread.surface_spread import SpreadInputs

    wcfg = cfg.model_copy(deep=True)
    wcfg.windninja.exe = str(Path(__file__).parent / "fake_windninja.py")
    wcfg.windninja.every_hours, wcfg.windninja.workers = 6, 2
    assert WN.run(wcfg, fid, max_times=2) is None  # partial run: resumable, no cube yet
    assert WN.run(wcfg, fid) == WN.cube_path(cfg, fid)
    wn = xr.open_zarr(WN.cube_path(cfg, fid), zarr_format=3, consolidated=False).load()
    assert np.isfinite(wn["wn_u"].values).all() and wn.sizes["time"] >= 3
    s_in = np.hypot(wn["in_u"], wn["in_v"]).values
    s_wn = np.hypot(wn["wn_u"], wn["wn_v"]).values
    assert 1.3 < np.median(s_wn[s_in > 1] / s_in[s_in > 1]) < 1.7

    t = pd.Timestamp(wn["time"].values[1])
    win = S.sample_geometry(cfg, fid, io.Grid.from_json(fdir / "grid.json")).inside
    a0 = SpreadInputs(cfg, fid, win, stride=3).at(t)
    wcfg.windninja.enabled = True
    a1 = SpreadInputs(wcfg, fid, win, stride=3).at(t)
    fast = a0["wind_10m_ms"] > 1
    assert 1.3 < np.median(a1["wind_10m_ms"][fast] / a0["wind_10m_ms"][fast]) < 1.7
    turn = np.mod(a1["wind_from_deg"] - a0["wind_from_deg"] + 180, 360) - 180
    assert 15 < np.median(turn[fast]) < 25  # from-direction turned clockwise

    S.run(wcfg, fid)  # samples with WindNinja winds
    sm3 = xr.open_zarr(S.out_path(cfg, fid), zarr_format=3, consolidated=False).load()
    w0 = sm2["inputs"].sel(channel="wspd_max").values[:, v]
    w1 = sm3["inputs"].sel(channel="wspd_max").values[:, v]
    assert 1.3 < np.median(w1[w0 > 1] / w0[w0 > 1]) < 1.7
    assert np.isfinite(sm3["inputs"].values[:, :, v]).all()
    spread_engine.run(wcfg, fid, factor=0.5)  # the physics forecast runs on the adjusted winds too

    # validation report: the processed fire has no problems
    from firespread import validate

    probs = validate.run(cfg)
    assert not [p for p in probs if p.startswith(f"{fid}:")], probs
    assert (cfg.outputs_dir / "validation_report.json").exists()

    # re-running weather is fully cached (no new HRRR requests)
    fakes.FakeHerbie.calls.clear()
    run("weather", "--fire-id", str(fid))
    assert fakes.FakeHerbie.calls == []

    # publishing prepares real UTC times (no ArcGIS sign-in in tests)
    run("publish", "--fire-id", str(fid), "--dry-run")
    import geopandas as gpd

    pub = gpd.read_file(fdir / "publish" / f"fire_{fid}_observed.gpkg")
    assert (pd.to_datetime(pub["end_time"]) > pd.to_datetime(pub["obs_time"])).all()


def test_raws_bad_token_is_skipped(catalog, web, fake_herbie, cfg, monkeypatch):
    from firespread import stack, stations, weather

    fid = 4299
    if not (cfg.fire_dir(fid) / "weather" / "hrrr_hourly.zarr").exists():
        stack.run(cfg, fid)
        weather.run(cfg, fid)
    web.synoptic_status = 401
    monkeypatch.setenv("SYNOPTIC_TOKEN", "bad")
    met = stations.run(cfg, fid, networks=("asos", "raws"), refresh=True)
    assert set(met.network) == {"ASOS"}


def test_legacy_caches_are_reused(cfg, fake_herbie, tmp_path):
    """A script-08 hourly cache file (old layout) is read without re-downloading."""
    from firespread.weather import HrrrCache

    box = (-119.6, 34.0, -118.6, 34.8)
    c = HrrrCache(cfg, 9999, box)
    t = pd.Timestamp("2017-12-05 12:00")
    f, st = c.get("f00", t)
    assert st == "downloaded" and f.name == "2017120512.nc"
    f2, st2 = c.get("f00", t)
    assert st2 == "cached" and f2 == f


@pytest.mark.skipif(sys.platform == "win32", reason="worker processes can't see the fake Herbie on Windows")
def test_parallel_downloads(cfg, fake_herbie):
    """The process-pool path fetches every hour and the parent writes the manifest."""
    from firespread.weather import HrrrCache, download

    cfg.hrrr.workers = 3
    box = (-119.6, 34.0, -118.6, 34.8)
    hours = pd.date_range("2017-12-05 00:00", periods=8, freq="h")
    cache = HrrrCache(cfg, 9998, box, record=False)
    before = len(manifest.read(cfg.data_dir))
    got, status = download(cfg, 9998, box, cache, hours, retry_missing=False)
    assert len(got["f00"]) == 8 and len(got["f01"]) == 8
    assert all(v == "downloaded" for v in status["f00"].values())
    assert len(manifest.read(cfg.data_dir)) - before == 16
    _, status2 = download(cfg, 9998, box, cache, hours, retry_missing=False)
    assert all(v == "cached" for v in status2["f01"].values())


def test_cli_help(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "fuel-moisture" in capsys.readouterr().out


def test_hrrr_v1_dewpoint_gives_rh(cfg, fake_herbie):
    """HRRR v1 files (before 2016-08-23) carry 2 m dew point, not RH: RH is derived and matches."""
    import xarray as xr

    from firespread.weather import HrrrCache, rh_from_dewpoint

    assert rh_from_dewpoint(303.15, 303.15) == pytest.approx(100.0)
    assert rh_from_dewpoint(303.15, 283.15) == pytest.approx(28.5, abs=0.5)  # 30 C, Td 10 C
    box = (-119.5, 34.0, -118.8, 34.6)
    t = pd.Timestamp("2015-06-10 12:00")
    ref = xr.open_dataset(HrrrCache(cfg, 9001, box).get("f00", t)[0]).load()
    fakes.FakeHerbie.hrrr_v1 = True
    try:
        f, status = HrrrCache(cfg, 9002, box).get("f00", t)
    finally:
        fakes.FakeHerbie.hrrr_v1 = False
    assert status == "downloaded", status
    v1 = xr.open_dataset(f).load()
    assert "d2m" not in v1 and np.allclose(v1["rh2"], ref["rh2"], atol=0.05)
    assert "dew point" in v1.attrs["rh_source"]
