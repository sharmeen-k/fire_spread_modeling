"""Displacement-tolerant verification of the newly burned area.

IoU gives no credit to a forecast that puts the right growth one block to the side. Two standard
neighbourhood scores fix that:

* **Tolerance precision / recall / F1** (as in the boundary F-score, Csurka et al. 2013): a predicted
  new-burn block counts as correct if an observed new-burn block lies within k blocks (Chebyshev
  distance), and vice versa for recall. k = 0 is the plain cell-by-cell F1 (Dice).
* **Fractions Skill Score** (Roberts & Lean 2008), the forecast-verification standard for displaced
  fields: compare the fraction of new burn in n x n windows. FSS = 1 is perfect, 0 no skill; a
  forecast is "useful" at the scale where FSS >= 0.5 + f0/2 (f0 = observed new-burn fraction).

All scores are on the newly burned blocks only (blocks burned at t are removed from both fields), pooled
over every step with observed growth, the same convention as ``iou_new_pooled`` in :mod:`firespread.ml`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TOLERANCES = (0, 1, 2)  # blocks: 0, 360, 720 m
FSS_WINDOWS = (1, 3, 5, 9, 15)  # blocks: 0.36 ... 5.4 km


def dilate(a: np.ndarray, k: int) -> np.ndarray:
    """Binary dilation with a (2k+1) x (2k+1) square (Chebyshev distance <= k)."""
    if k == 0:
        return a.copy()
    h, w = a.shape
    p = np.pad(a, k)
    out = np.zeros_like(a)
    for dy in range(2 * k + 1):
        for dx in range(2 * k + 1):
            out |= p[dy : dy + h, dx : dx + w]
    return out


def window_mean(a: np.ndarray, n: int) -> np.ndarray:
    """Mean of a over centred n x n windows (n odd), zero outside the grid (integral image)."""
    r = n // 2
    h, w = a.shape
    p = np.pad(a.astype("float64"), ((r + 1, r), (r + 1, r)))
    c = p.cumsum(0).cumsum(1)
    s = c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]
    return s[:h, :w] / (n * n)


def new_burn_masks(p, bt, y, valid, thr):
    """Predicted and observed newly burned blocks, same rules as ml.step_metrics."""
    v = valid & np.isfinite(y)
    bb = (bt >= 0.5) & v
    pn = ((np.nan_to_num(p) >= thr) & v) & ~bb
    yn = ((y >= 0.5) & v) & ~bb
    return pn, yn


def step_counts(pn: np.ndarray, yn: np.ndarray) -> dict:
    """Additive per-step counts; pooled scores are ratios of their sums (see pool)."""
    d = dict(n_pred=int(pn.sum()), n_obs=int(yn.sum()))
    for k in TOLERANCES:
        d[f"hit_pred_k{k}"] = int((pn & dilate(yn, k)).sum())  # predicted blocks near an observed one
        d[f"hit_obs_k{k}"] = int((yn & dilate(pn, k)).sum())  # observed blocks near a predicted one
    fp, fo = pn.astype(float), yn.astype(float)
    for n in FSS_WINDOWS:
        a, b = window_mean(fp, n), window_mean(fo, n)
        d[f"fss_num_n{n}"] = float(((a - b) ** 2).sum())
        d[f"fss_den_n{n}"] = float((a**2).sum() + (b**2).sum())
    return d


def pool(rows: pd.DataFrame) -> dict:
    """Pooled scores over the steps with observed growth."""
    g = rows[rows["n_obs"] > 0]
    out = dict(steps_growing=len(g))
    if not len(g):
        return out
    s = g.sum(numeric_only=True)
    tp = s["hit_pred_k0"]  # exact hits: the same count from either side
    out["iou_new"] = tp / max(s["n_pred"] + s["n_obs"] - tp, 1)
    for k in TOLERANCES:
        prec = s[f"hit_pred_k{k}"] / s["n_pred"] if s["n_pred"] else np.nan
        rec = s[f"hit_obs_k{k}"] / s["n_obs"]
        out[f"precision_k{k}"] = prec
        out[f"recall_k{k}"] = rec
        out[f"f1_k{k}"] = 0.0 if not prec or not rec or np.isnan(prec) else 2 * prec * rec / (prec + rec)
    for n in FSS_WINDOWS:
        den = s[f"fss_den_n{n}"]
        out[f"fss_n{n}"] = 1 - s[f"fss_num_n{n}"] / den if den else np.nan
    return out


def _start(fire) -> np.ndarray:
    """Area counted as already burned when scoring: burned_t, or the fire's `score_bt` if it has one
    (e.g. burned_t plus an independent earlier perimeter); the model inputs are not changed."""
    sb = getattr(fire, "score_bt", None)
    return np.nan_to_num(sb if sb is not None else fire.x[:, fire.channels.index("burned_t")])


def score_steps(fire, prob: np.ndarray, thr: float) -> list[dict]:
    """Per-step counts for one fire; prob is (S, H, W) cumulative burn probability (or a 0/1 mask)."""
    bt = _start(fire)
    rows = []
    for s in range(bt.shape[0]):
        pn, yn = new_burn_masks(prob[s], bt[s], fire.y[s], fire.valid, thr)
        rows.append(dict(fire=fire.fire_id, step=s, **step_counts(pn, yn)))
    return rows


def useful_fss(fires, split) -> float:
    """FSS 'useful skill' level 0.5 + f0/2, f0 = observed new-burn share of the eligible blocks."""
    new = eligible = 0
    for f in fires:
        if f.split != split:
            continue
        bt = _start(f)
        for s in range(bt.shape[0]):
            _, yn = new_burn_masks(bt[s], bt[s], f.y[s], f.valid, 0.5)
            if yn.any():
                new += yn.sum()
                eligible += (f.valid & ~(bt[s] >= 0.5)).sum()
    return 0.5 + 0.5 * new / max(eligible, 1)


def run(fires, run_dir, device=None, log=print) -> pd.DataFrame:
    """Score every trained run in run_dir plus persistence and physics-only on val and test.

    Models use their own decision threshold (tuned on the validation fires); physics-only uses 0.5.
    Writes spatial_steps.csv, spatial_summary.csv, spatial_per_test_fire.csv and fss_scales.png.
    """
    steps = score_all(fires, run_dir, device=device, log=log)
    return write_tables(steps, fires, run_dir, prefix="spatial")


def score_all(fires, run_dir, device=None, log=print, extra=None) -> pd.DataFrame:
    """Per-step counts of persistence, physics only, every checkpoint in run_dir and, optionally,
    `extra` = {name: (function(fire) -> (S, H, W) probability, threshold)}, on the val and test fires."""
    import json
    from pathlib import Path

    import torch

    from . import ml

    run_dir = Path(run_dir)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for split in ("val", "test"):
        for f in fires:
            if f.split != split:
                continue
            bt = np.nan_to_num(f.x[:, f.channels.index("burned_t")])
            rows += [dict(model="persistence", seed=0, split=split, **r) for r in score_steps(f, bt, 0.5)]
            for name, (fn, thr) in (extra or {}).items():
                rows += [dict(model=name, seed=0, split=split, **r) for r in score_steps(f, fn(f), thr)]
            if ml.PHYS_PROB in f.channels:
                pp = np.nan_to_num(f.x[:, f.channels.index(ml.PHYS_PROB)])
                rows += [
                    dict(model="physics only", seed=0, split=split, **r) for r in score_steps(f, pp, 0.5)
                ]
    for ck_path in sorted(run_dir.glob("*_s*/*.pt")):
        tag = ck_path.parent.name
        mode, seed = tag.rsplit("_s", 1)
        res_path = ck_path.parent / f"{mode}_results.json"
        if not res_path.exists():
            continue
        if mode.startswith("hybrid") and ml.PHYS_PROB not in fires[0].channels:
            log(f"skipping {tag}: no phys_prob in the samples")
            continue
        if mode == "hybrid_fuel" and not any(ml.is_stack(c) for c in fires[0].channels):
            log(f"skipping {tag}: no phys_stack in the samples")
            continue
        thr = float(json.loads(res_path.read_text()).get("threshold", 0.5))
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        nj = ck["normalizer"]
        model = ml.FireModel(nj["channels"], mode, base=ck["config"]["base"]).to(device)
        model.load_state_dict(ck["state_dict"])
        norm = ml.Normalizer(nj["channels"], np.array(nj["mean"], "float32"), np.array(nj["std"], "float32"))
        for split in ("val", "test"):
            for f in fires:
                if f.split == split:
                    xf = norm.apply(f)
                    p = ml.predict_fire(model, f, xf, device)
                    rows += [
                        dict(model=mode, seed=int(seed), split=split, **r) for r in score_steps(f, p, thr)
                    ]
                    if model.fuel:  # its physics alone, at the learned per-fuel factors (threshold 0.5)
                        with torch.no_grad():
                            pp = model.physics_prob(torch.from_numpy(xf).to(device)).float().cpu().numpy()
                        rows += [
                            dict(model="physics per-fuel", seed=int(seed), split=split, **r)
                            for r in score_steps(f, pp[:, 0], 0.5)
                        ]
        log(f"scored {tag} (threshold {thr:.2f})")
    return pd.DataFrame(rows)


def write_tables(steps: pd.DataFrame, fires, run_dir, prefix: str = "spatial") -> pd.DataFrame:
    """<prefix>_steps.csv, _runs.csv, _summary.csv, _per_test_fire.csv, the FSS useful-skill levels and plot.
    prefix "spatial" keeps the original names (fss_useful.json, fss_scales.png)."""
    import json
    from pathlib import Path

    run_dir = Path(run_dir)
    pre = "" if prefix == "spatial" else f"{prefix}_"
    steps.to_csv(run_dir / f"{prefix}_steps.csv", index=False)

    per_run = pd.DataFrame(
        [
            dict(split=sp, model=m, seed=s, **pool(g))
            for (sp, m, s), g in steps.groupby(["split", "model", "seed"])
        ]
    )
    per_run.to_csv(run_dir / f"{prefix}_runs.csv", index=False)
    cols = [c for c in per_run.columns if c.startswith(("iou_", "f1_", "precision_", "recall_", "fss_"))]
    table = per_run.groupby(["split", "model"])[cols].agg(["mean", "std"]).round(3)
    table.to_csv(run_dir / f"{prefix}_summary.csv")
    useful = {sp: useful_fss(fires, sp) for sp in ("val", "test") if any(f.split == sp for f in fires)}
    (run_dir / f"{pre}fss_useful.json").write_text(json.dumps(useful, indent=2))

    per_fire = pd.DataFrame(
        [
            dict(fire=fid, model=m, seed=s, **pool(g))
            for (fid, m, s), g in steps[steps.split == "test"].groupby(["fire", "model", "seed"])
        ]
    )
    if len(per_fire):
        keep = ["iou_new", "f1_k0", "f1_k1", "f1_k2", "fss_n3", "fss_n5", "fss_n9"]
        per_fire.groupby(["fire", "model"])[[c for c in keep if c in per_fire]].mean().round(3).to_csv(
            run_dir / f"{prefix}_per_test_fire.csv"
        )

    _plot_fss(per_run, run_dir, useful, f"{pre}fss_scales.png")
    return table


def _plot_fss(per_run: pd.DataFrame, run_dir, useful: dict, name: str = "fss_scales.png") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    km = [n * 0.36 for n in FSS_WINDOWS]
    for ax, split in zip(axes, ("val", "test")):
        d = per_run[per_run.split == split]
        for m, g in d.groupby("model"):
            vals = g[[f"fss_n{n}" for n in FSS_WINDOWS]]
            ax.errorbar(km, vals.mean(), yerr=vals.std().fillna(0), marker="o", capsize=3, label=m)
        if split in useful:
            ax.axhline(useful[split], color="grey", ls="--", lw=0.8, label="useful skill")
        ax.set_title(f"{split}: Fractions Skill Score of newly burned area")
        ax.set_xlabel("neighbourhood width (km)")
    axes[0].set_ylabel("FSS (pooled over growing steps)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run_dir / name, dpi=150)
    plt.close(fig)
