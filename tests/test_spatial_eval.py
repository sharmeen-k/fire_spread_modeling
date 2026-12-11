"""Displacement-tolerant scores: tolerance F1 and Fractions Skill Score."""

import numpy as np
import pandas as pd
import pytest

from firespread import spatial_eval as se


def _masks(shift):
    yn = np.zeros((20, 20), bool)
    yn[8:12, 5:7] = True
    return np.roll(yn, shift, axis=1), yn


def test_dilate_and_window_mean():
    a = np.zeros((5, 5), bool)
    a[2, 2] = True
    assert se.dilate(a, 1).sum() == 9 and se.dilate(a, 0).sum() == 1
    m = se.window_mean(a.astype(float), 3)
    assert m[2, 2] == pytest.approx(1 / 9) and m[1, 1] == pytest.approx(1 / 9) and m[0, 0] == 0
    assert se.window_mean(np.ones((4, 6)), 1).sum() == 24


def test_one_block_shift_scores_zero_iou_but_full_tolerance_f1():
    pn, yn = _masks(2)  # two-column band moved two blocks east: no overlap at all
    r = se.pool(pd.DataFrame([se.step_counts(pn, yn)]))
    assert r["f1_k0"] == 0 and r["f1_k2"] == pytest.approx(1.0)
    assert r["fss_n1"] == pytest.approx(0.0) and r["fss_n5"] > r["fss_n3"] > r["fss_n1"]


def test_perfect_and_empty_forecasts():
    pn, yn = _masks(0)
    r = se.pool(pd.DataFrame([se.step_counts(pn, yn)]))
    assert r["f1_k0"] == pytest.approx(1) and r["fss_n9"] == pytest.approx(1)
    r0 = se.pool(pd.DataFrame([se.step_counts(np.zeros_like(yn), yn)]))  # persistence
    assert r0["f1_k2"] == 0 and r0["fss_n9"] == pytest.approx(0) and np.isnan(r0["precision_k0"])


def test_run_scores_checkpoints(tmp_path):
    pytest.importorskip("torch")
    from firespread import ml

    from .test_ml import synthetic_fires

    fires = synthetic_fires(phys=True)
    kw = dict(epochs=1, batch=4, tile=16, samples_per_epoch=8, base=8)
    ml.run_experiments(fires, tmp_path, ["ml", "hybrid"], [1], log=lambda *_: None, **kw)
    table = se.run(fires, tmp_path, device="cpu", log=lambda *_: None)
    for m in ("ml", "hybrid", "persistence", "physics only"):
        assert ("test", m) in table.index
    assert table.loc[("test", "physics only"), ("fss_n1", "mean")] == pytest.approx(
        1
    )  # phys_prob = truth here
    for f in ("spatial_steps.csv", "spatial_summary.csv", "spatial_per_test_fire.csv", "fss_scales.png"):
        assert (tmp_path / f).exists()


def test_score_bt_changes_only_what_counts_as_new():
    from tests.test_ml import synthetic_fires

    f = synthetic_fires(n_fires=1, phys=True)[0]
    rows = se.score_steps(f, f.y, 0.5)  # perfect forecast
    assert all(r["n_pred"] == r["n_obs"] for r in rows)
    f.score_bt = np.maximum(
        np.nan_to_num(f.x[:, f.channels.index("burned_t")]), f.y
    )  # everything already burned
    assert all(r["n_obs"] == 0 and r["n_pred"] == 0 for r in se.score_steps(f, f.y, 0.5))
