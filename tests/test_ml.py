"""ML module: augmentation geometry, metrics, a tiny training run, and the hybrid's physics start."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from firespread import ml  # noqa: E402
from firespread.channels import CHANNELS  # noqa: E402

STACK = (0.1, 0.2, 0.4)


def synthetic_fires(n_fires=4, S=3, H=24, W=28, phys=False, seed=0, stack=False):
    """Growing circles. phys: phys_prob = truth. stack: phys_stack channels too, where factor 0.2 is the
    truth, 0.1 no growth and 0.4 one ring too far; blocks are grass (GR) on the left, shrub (SH) on the right."""
    rng = np.random.default_rng(seed)
    phys = phys or stack
    chans = list(CHANNELS) + ([ml.PHYS_PROB] if phys else [])
    chans += [ml.stack_channel(f) for f in STACK] if stack else []
    fires = []
    for i in range(n_fires):
        x = rng.normal(size=(S, len(chans), H, W)).astype("float32")
        yy, xx = np.mgrid[0:H, 0:W]
        y = np.zeros((S, H, W), "float32")
        for s in range(S):
            r0 = 3 + 2 * s
            bt = ((yy - H / 2) ** 2 + (xx - W / 2) ** 2 <= r0**2).astype("float32")
            x[s, chans.index("burned_t")] = bt
            y[s] = ((yy - H / 2) ** 2 + (xx - W / 2 - 1) ** 2 <= (r0 + 2) ** 2) | (bt > 0)
            if phys:
                x[s, chans.index(ml.PHYS_PROB)] = y[s]
            if stack:
                for g in ml.FUEL_GROUPS:
                    x[s, chans.index(f"fuel_{g}")] = 0
                x[s, chans.index("fuel_GR"), :, : W // 2] = 1
                x[s, chans.index("fuel_SH"), :, W // 2 :] = 1
                far = ((yy - H / 2) ** 2 + (xx - W / 2 - 1) ** 2 <= (r0 + 3) ** 2) | (bt > 0)
                for f, v in zip(STACK, (bt, y[s], far)):
                    x[s, chans.index(ml.stack_channel(f))] = v
        split = ["train", "train", "val", "test"][i % 4]
        fires.append(ml.Fire(1000 + i, split, x, y, np.ones((H, W), bool), chans))
    return fires


def test_augment_rotates_vectors_with_the_picture():
    chans = list(CHANNELS)
    iu, iv = chans.index("u10_mean"), chans.index("v10_mean")
    x = np.zeros((len(chans), 4, 4), "float32")
    x[iu] = 1.0  # wind towards the east
    x[chans.index("burned_t"), 0, 3] = 1  # a burned cell in the north-east corner
    y, m = x[chans.index("burned_t")].copy(), np.ones((4, 4), "float32")
    xr_, yr_, _ = ml.augment(x.copy(), y, m, 1, False, chans)  # 90 deg counter-clockwise
    assert np.allclose(xr_[iu], 0) and np.allclose(xr_[iv], 1)  # east -> north
    assert yr_[0, 0] == 1  # north-east corner -> north-west corner
    xf, yf, _ = ml.augment(x.copy(), y, m, 0, True, chans)  # left-right flip
    assert np.allclose(xf[iu], -1) and yf[0, 0] == 1


def test_step_metrics():
    bt = np.zeros((4, 4))
    bt[0, 0] = 1
    y = bt.copy()
    y[0, 1] = y[1, 0] = 1
    p = bt.copy()
    p[0, 1] = 1
    m = ml.step_metrics(p, bt, y, np.ones((4, 4), bool))
    assert m["iou"] == pytest.approx(2 / 3) and m["iou_new"] == pytest.approx(1 / 2)
    assert ml.step_metrics(bt, bt, y, np.ones((4, 4), bool))["iou_new"] == 0  # persistence


def test_mode_channels():
    assert not set(ml.mode_channels("ml", CHANNELS)) & set(ml.PHYSICS)
    assert set(ml.PHYSICS) <= set(ml.mode_channels("physics_features", CHANNELS))
    with pytest.raises(ValueError):
        ml.mode_channels("hybrid", CHANNELS)


def test_tiny_training_run(tmp_path):
    fires = synthetic_fires()
    cfg = ml.TrainConfig(mode="physics_features", epochs=2, batch=4, tile=32, base=8, samples_per_epoch=8)
    res = ml.train(fires, cfg, tmp_path, device="cpu", log=lambda *_: None)
    assert {"val", "test", "val_persistence"} <= set(res) and len(res["history"]) == 2
    assert (tmp_path / "physics_features.pt").exists()
    assert res["val_persistence"]["iou_new_pooled"] == 0
    assert 0.05 <= res["threshold"] <= 0.95 and "test_cal" in res


def test_hybrid_starts_at_the_physics_forecast():
    fires = synthetic_fires(phys=True)
    chans = ml.mode_channels("hybrid", fires[0].channels)
    norm = ml.Normalizer.fit(fires, chans)
    model = ml.FireModel(chans, "hybrid", base=8)
    rows = ml.evaluate(model, fires, [norm.apply(f) for f in fires], "cpu", "val")
    assert ml.summarize(rows)["iou_new_pooled"] == pytest.approx(1.0)  # physics = truth here


def test_mode_channels_keep_the_stack_out_of_the_other_modes():
    chans = synthetic_fires(n_fires=1, stack=True)[0].channels
    for m in ("ml", "physics_features", "hybrid"):
        assert not any(ml.is_stack(c) for c in ml.mode_channels(m, chans))
    hf = ml.mode_channels("hybrid_fuel", chans)
    assert [c for c in hf if ml.is_stack(c)] == [ml.stack_channel(f) for f in STACK]
    assert ml.mode_channels("hybrid", chans) == [c for c in hf if not ml.is_stack(c)]
    with pytest.raises(ValueError):
        ml.mode_channels("hybrid_fuel", synthetic_fires(n_fires=1, phys=True)[0].channels)


def test_hybrid_fuel_starts_at_the_physics_forecast():
    fires = synthetic_fires(stack=True)
    chans = ml.mode_channels("hybrid_fuel", fires[0].channels)
    norm = ml.Normalizer.fit(fires, chans)
    model = ml.FireModel(chans, "hybrid_fuel", factor_init=0.2, base=8)
    rows = ml.evaluate(model, fires, [norm.apply(f) for f in fires], "cpu", "val")
    assert ml.summarize(rows)["iou_new_pooled"] == pytest.approx(1.0)  # factor 0.2 = truth here


def test_physics_prob_interpolates_per_fuel_group():
    import math

    f = synthetic_fires(n_fires=1, stack=True)[0]
    chans = ml.mode_channels("hybrid_fuel", f.channels)
    norm = ml.Normalizer.fit([f.__class__(**{**f.__dict__, "split": "train"})], chans)
    x = norm.apply(f)
    model = ml.FireModel(chans, "hybrid_fuel", factor_init=0.2, base=8)
    lf = dict(zip(ml.BURNABLE_GROUPS, model.log_factor.detach().numpy()))
    lf["GR"] = math.log(0.1)
    lf["SH"] = (math.log(0.2) + math.log(0.4)) / 2  # halfway between two stack levels (in log factor)
    with torch.no_grad():
        model.log_factor.copy_(torch.tensor([lf[g] for g in ml.BURNABLE_GROUPS]))
        pp = model.physics_prob(torch.from_numpy(x)).numpy()[:, 0]
    W = f.valid.shape[1]
    st = {v: f.x[:, f.channels.index(ml.stack_channel(v))] for v in STACK}
    assert np.allclose(pp[:, :, : W // 2], st[0.1][:, :, : W // 2], atol=1e-6)
    assert np.allclose(pp[:, :, W // 2 :], (st[0.2] + st[0.4])[:, :, W // 2 :] / 2, atol=1e-6)
    x[:, [chans.index(f"fuel_{g}") for g in ml.FUEL_GROUPS]] = 0  # no burnable fuel: the starting factor
    with torch.no_grad():
        pp0 = model.physics_prob(torch.from_numpy(x)).numpy()[:, 0]
    assert np.allclose(pp0, st[0.2], atol=1e-6)


def test_hybrid_fuel_learns_factors_and_reports_them(tmp_path):
    from firespread import spatial_eval as se

    fires = synthetic_fires(stack=True)
    kw = dict(epochs=2, batch=4, tile=16, samples_per_epoch=16, base=8, factor_init=0.3, factor_lr=0.05)
    res = ml.run_experiments(fires, tmp_path, ["hybrid", "hybrid_fuel"], [1], log=lambda *_: None, **kw)
    r = res["hybrid_fuel_s1"]
    assert set(r["fuel_factors"]) == set(ml.BURNABLE_GROUPS)
    assert r["fuel_factors"]["GR"] != pytest.approx(0.3)  # moved (grass blocks exist in the training tiles)
    assert {"test_physics_fuel", "val_physics_fuel"} <= set(r)
    table = ml.summarize_runs(res, fires, tmp_path)
    assert ("test", "physics per-fuel") in table.index and (tmp_path / "fuel_factors.csv").exists()
    sp = se.run(fires, tmp_path, device="cpu", log=lambda *_: None)
    for m in ("hybrid", "hybrid_fuel", "physics per-fuel"):
        assert ("test", m) in sp.index
    assert "hybrid_fuel_s1" not in ml.run_experiments(
        synthetic_fires(phys=True), tmp_path / "b", ["hybrid_fuel"], [1], log=lambda *_: None, **kw
    )


def test_threshold_calibration_picks_the_best_cut():
    f = synthetic_fires(n_fires=1)[0]
    bt = f.x[:, f.channels.index("burned_t")]
    p = bt + (1 - bt) * np.where(f.y > bt, 0.3, 0.1)  # new burn gets 0.3, the rest 0.1
    preds = [(f, p.astype("float32"), bt)]
    assert ml.summarize(ml.metrics_at(preds, 0.5))["iou_new_pooled"] == 0
    thr = ml.calibrate_threshold(preds)
    assert 0.1 < thr <= 0.3 and ml.summarize(ml.metrics_at(preds, thr))["iou_new_pooled"] == pytest.approx(1)


def test_autocast_dtype_cpu_is_float32():
    from firespread.ml import autocast_dtype

    assert autocast_dtype("cpu") is None


def test_run_experiments_resumes_and_summarizes(tmp_path):
    fires = synthetic_fires(phys=True)
    kw = dict(epochs=1, batch=4, tile=16, samples_per_epoch=8, base=8)
    res = ml.run_experiments(fires, tmp_path, ["ml", "hybrid"], [1], log=lambda *_: None, **kw)
    assert set(res) == {"ml_s1", "hybrid_s1"}
    again = ml.run_experiments(fires, tmp_path, ["ml", "hybrid"], [1], log=lambda *_: None, **kw)
    assert again["ml_s1"]["threshold"] == res["ml_s1"]["threshold"]  # loaded, not retrained
    table = ml.summarize_runs(res, fires, tmp_path)
    assert ("test", "physics only") in table.index
    for f in ("runs.csv", "summary.csv", "per_test_fire.csv", "training_curves.png", "all_results.json"):
        assert (tmp_path / f).exists()
    no_phys = synthetic_fires()
    assert "hybrid_s1" not in ml.run_experiments(
        no_phys, tmp_path / "b", ["hybrid"], [1], log=lambda *_: None, **kw
    )


def test_load_shards_drops_partial_phys_prob(tmp_path):
    import pandas as pd
    import xarray as xr

    S, H, W = 2, 5, 6
    for i, fid in enumerate((1, 2)):
        ds = xr.Dataset(
            {
                "inputs": (("sample", "channel", "y", "x"), np.zeros((S, len(CHANNELS), H, W), "float32")),
                "target": (("sample", "y", "x"), np.zeros((S, H, W), "float32")),
                "valid": (("y", "x"), np.ones((H, W), bool)),
                "t_start": (("sample",), np.arange(S)),
            },
            coords={"channel": list(CHANNELS)},
            attrs={"fireID": fid},
        )
        if i == 0:
            ds[ml.PHYS_PROB] = (("sample", "y", "x"), np.ones((S, H, W), "float32"))
            ds[ml.PHYS_STACK] = (("sample", "ros_factor", "y", "x"), np.ones((S, 2, H, W), "float32"))
            ds = ds.assign_coords(ros_factor=[0.1, 0.2])
        ds.to_zarr(tmp_path / f"{fid}.zarr", zarr_format=3, consolidated=False)
    pd.DataFrame({"fireID": [1, 2], "split": ["train", "val"]}).to_csv(tmp_path / "split.csv", index=False)
    fires = ml.load_shards(tmp_path, tmp_path / "split.csv")
    assert all(ml.PHYS_PROB not in f.channels and f.x.shape[1] == len(CHANNELS) for f in fires)


def test_load_shards_reads_phys_stack(tmp_path):
    import pandas as pd
    import xarray as xr

    S, H, W = 2, 5, 6
    for fid in (1, 2):
        ds = xr.Dataset(
            {
                "inputs": (("sample", "channel", "y", "x"), np.zeros((S, len(CHANNELS), H, W), "float32")),
                "target": (("sample", "y", "x"), np.zeros((S, H, W), "float32")),
                "valid": (("y", "x"), np.ones((H, W), bool)),
                "t_start": (("sample",), np.arange(S)),
                ml.PHYS_PROB: (("sample", "y", "x"), np.ones((S, H, W), "float32")),
                ml.PHYS_STACK: (
                    ("sample", "ros_factor", "y", "x"),
                    np.stack([np.full((S, H, W), v, "float32") for v in (0.1, 0.2)], 1),
                ),
            },
            coords={"channel": list(CHANNELS), "ros_factor": [0.05, 0.2]},
            attrs={"fireID": fid},
        )
        ds.to_zarr(tmp_path / f"{fid}.zarr", zarr_format=3, consolidated=False)
    pd.DataFrame({"fireID": [1, 2], "split": ["train", "val"]}).to_csv(tmp_path / "split.csv", index=False)
    f = ml.load_shards(tmp_path, tmp_path / "split.csv")[0]
    assert f.channels[-2:] == ["phys_f0.05", "phys_f0.2"] and f.x.shape[1] == len(CHANNELS) + 3
    assert np.allclose(f.x[:, -1], 0.2)
