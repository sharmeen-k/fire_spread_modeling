"""`firespread figures`: every figure is drawn from a small synthetic set of finished runs."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
xr = pytest.importorskip("xarray")

from firespread import figures, ml, spatial_eval  # noqa: E402

from .test_ml import synthetic_fires  # noqa: E402


def write_shards(fires, d):
    d.mkdir(parents=True)
    for f in fires:
        n = len(f.channels) - 1  # last channel = phys_prob
        ds = xr.Dataset(
            {
                "inputs": (("sample", "channel", "y", "x"), f.x[:, :n]),
                "target": (("sample", "y", "x"), f.y),
                "valid": (("y", "x"), f.valid),
                ml.PHYS_PROB: (("sample", "y", "x"), f.x[:, n]),
            },
            coords={
                "channel": f.channels[:n],
                "t_start": ("sample", pd.date_range("2017-12-05", periods=f.y.shape[0], freq="12h")),
            },
            attrs={"fireID": f.fire_id},
        )
        ds.to_zarr(d / f"{f.fire_id}.zarr", zarr_format=3, consolidated=False)


@pytest.fixture()
def outputs(tmp_path):
    out = tmp_path / "outputs"
    fires = synthetic_fires(phys=True)
    for f in fires:  # an imperfect physics forecast: the truth plus one ring
        bt = f.x[:, f.channels.index("burned_t")]
        f.x[:, f.channels.index(ml.PHYS_PROB)] = np.maximum(f.y, np.roll(f.y, 1, axis=2))
        assert (f.x[:, f.channels.index(ml.PHYS_PROB)] >= bt).all()
    out.mkdir()
    pd.DataFrame({"fireID": [f.fire_id for f in fires], "split": [f.split for f in fires]}).to_csv(
        out / "split.csv", index=False
    )
    write_shards(fires, tmp_path / "samples")
    run = out / "training" / "run_02"
    kw = dict(epochs=2, batch=4, tile=16, samples_per_epoch=8, base=8)
    ml.run_experiments(fires, run, ["ml", "physics_features", "hybrid"], [1, 2], log=lambda *_: None, **kw)
    res = {p.parent.name: json.loads(p.read_text()) for p in run.glob("*_s*/*_results.json")}
    ml.summarize_runs(res, fires, run)
    spatial_eval.run(fires, run, device="cpu", log=lambda *_: None)
    shutil.copytree(run, out / "training" / "run_03")
    for f in fires:
        if f.split == "test":
            ml.physics_only([f], "test").to_csv(out / f"fire_{f.fire_id}_physics_steps.csv", index=False)
    cal = [
        dict(
            ros_factor=r,
            spot_frac=s,
            iou_new_pooled=0.1 - abs(np.log(r / 0.2)) / 20 - s / 30,
            area_ratio_median=r * 20 + s,
        )
        for r in (0.05, 0.1, 0.2, 0.3)
        for s in (0.0, 0.5, 1.0)
    ]
    pd.DataFrame(cal).to_csv(out / "physics_calibration.csv", index=False)
    (out / "physics_calibration_summary_hrrr.txt").write_text(
        "Physics calibration\n=====\n ros_factor  steps  iou_new_pooled  area_ratio_median\n"
        "      0.050    10   0.067   0.951\n      0.200    10   0.102   4.250\n      1.000    10   0.049  29.667\n\n"
        "Chosen factor: 0.2\n"
    )
    return out, tmp_path / "samples", fires


def test_read_calibration_summary(outputs):
    out, _, _ = outputs
    t = figures.read_calibration_summary(out / "physics_calibration_summary_hrrr.txt")
    assert list(t["ros_factor"]) == [0.05, 0.2, 1.0] and t["iou_new_pooled"].max() == pytest.approx(0.102)


def test_all_figures(outputs):
    out, samples, fires = outputs
    test_id = next(f.fire_id for f in fires if f.split == "test")
    made = figures.run(
        out,
        ablation=["run_02:hybrid:HRRR winds", "run_03:hybrid:WindNinja winds", "run_09:hybrid:missing"],
        maps=[f"{test_id}:1", "999:0"],
        seed=1,
        sample_dir=samples,
        device="cpu",
        log=lambda *_: None,
    )
    names = {p.name for p in made}
    assert names == {
        "test_fire_iou.png",
        "calibration.png",
        "ablation.png",
        "growth_by_step.png",
        "training_curves.png",
        "fss.png",
        "surge_maps.png",
    }
    for p in made:
        assert p.stat().st_size > 10_000
    t = pd.read_csv(out / "figures" / "test_fire_iou.csv")
    assert {"physics only", "ml", "hybrid"} <= set(t["model"])
    m = pd.read_csv(out / "figures" / "surge_maps.csv")
    assert set(m["model"]) == {"physics only", "ml", "hybrid"}
    assert (m["hit"] + m["miss"] == m["observed"]).all() and (
        m["hit"] + m["false_alarm"] == m["predicted"]
    ).all()
    phys = m[m["model"] == "physics only"].iloc[0]
    assert phys["miss"] == 0  # synthetic physics covers all of the truth
    a = pd.read_csv(out / "figures" / "ablation.csv", index_col=0)
    assert list(a.index) == ["HRRR winds", "WindNinja winds"]


def test_figures_skip_missing_inputs(tmp_path):
    msgs = []
    made = figures.run(tmp_path, maps=[], log=msgs.append)
    assert made == [] and any("calibration" in s for s in msgs)
