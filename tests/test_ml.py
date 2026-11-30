"""ML module: augmentation geometry, metrics, a tiny training run, and the hybrid's physics start."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from firespread import ml  # noqa: E402
from firespread.channels import CHANNELS  # noqa: E402


def synthetic_fires(n_fires=4, S=3, H=24, W=28, phys=False, seed=0):
    rng = np.random.default_rng(seed)
    chans = list(CHANNELS) + ([ml.PHYS_PROB] if phys else [])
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
        ds.to_zarr(tmp_path / f"{fid}.zarr", zarr_format=3, consolidated=False)
    pd.DataFrame({"fireID": [1, 2], "split": ["train", "val"]}).to_csv(tmp_path / "split.csv", index=False)
    fires = ml.load_shards(tmp_path, tmp_path / "split.csv")
    assert all(ml.PHYS_PROB not in f.channels and f.x.shape[1] == len(CHANNELS) for f in fires)
