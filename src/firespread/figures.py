"""Report figures from finished runs (`firespread figures`).

Every figure is built from files the pipeline already wrote, so it can be redrawn at any time without
retraining; a figure whose inputs are missing is skipped with a log line. Output goes to
outputs/figures/ as PNG (200 dpi) plus the numbers behind each figure as CSV.

1. test_fire_iou.png        new-burn IoU (pooled) by model and test fire, mean +- SD over seeds
2. calibration.png          ROS-factor calibration curve (pooled IoU, area ratio) + spotting heatmap
3. ablation.png             hybrid variants (HRRR / WindNinja winds / per-fuel factors) on four scores
4. growth_by_step.png       observed vs predicted newly burned blocks per 12-h step, each test fire
5. surge_maps.png           hit / miss / false-alarm maps for chosen steps (default: the two surges)
6. training_curves.png      validation new-burn IoU per epoch, mean +- SD over seeds
7. fss.png                  Fractions Skill Score vs neighbourhood width, val and test

Colours: one fixed colour per model in every figure (validated categorical palette, colour-blind
safe for adjacent pairs); maps use blue = hit, orange = miss, aqua = false alarm (validated on all pairs).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TEXT, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"
MODEL_COLORS = {
    "hybrid": "#257de0",
    "ml": "#f47230",
    "physics only": "#00b894",
    "physics_features": "#f2a600",
    "hybrid_fuel": "#ee7fac",
    "persistence": "#9c9c9c",
}
MODEL_LABELS = {
    "hybrid": "Hybrid",
    "ml": "ML only",
    "physics only": "Physics only",
    "physics_features": "Physics features",
    "hybrid_fuel": "Hybrid, per-fuel factors",
    "physics per-fuel": "Physics, per-fuel factors",
    "persistence": "Persistence",
}
MAIN_MODELS = ["physics only", "ml", "physics_features", "hybrid"]
FIRE_NAMES = {4299: "Thomas (2017)", 3922: "Woolsey (2018)"}
MAP_COLORS = {"burned": "#d9d9d9", "hit": "#257de0", "miss": "#f47230", "false": "#00b894", "obs": "#444444"}
DEFAULT_ABLATION = [
    "run_02:hybrid:HRRR winds (main)",
    "run_03:hybrid:WindNinja winds",
    "run_05:hybrid_fuel:Per-fuel ROS factors",
]
DEFAULT_MAPS = ["4299:9", "3922:0"]
DPI = 200


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "lines.linewidth": 2,
        }
    )
    return plt


def fire_name(fid) -> str:
    return FIRE_NAMES.get(int(fid), f"fire {fid}")


def pooled(df: pd.DataFrame) -> float:
    g = df[df["new_obs"] > 0]
    return g["tp_new"].sum() / max(g["union_new"].sum(), 1)


def _seed_dirs(run_dir: Path, mode: str):
    for d in sorted(run_dir.glob(f"{mode}_s*")):
        if d.is_dir() and d.name.rsplit("_s", 1)[0] == mode and d.name.rsplit("_s", 1)[1].isdigit():
            yield int(d.name.rsplit("_s", 1)[1]), d


# ------------------------------------------------------------- 1. per-fire IoU
def test_fire_table(outputs_dir: Path, run_dir: Path, models=MAIN_MODELS) -> pd.DataFrame:
    """Pooled new-burn IoU per (model, seed, test fire) and over both fires, decision threshold 0.5 (as in
    summary.csv). Physics only comes from outputs/fire_<id>_physics_steps.csv."""
    rows, fires = [], set()
    for mode in models:
        if mode == "physics only":
            continue
        for seed, d in _seed_dirs(run_dir, mode):
            p = d / f"{mode}_test_steps.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            fires |= set(df["fire"])
            for fid, g in df.groupby("fire"):
                rows.append(dict(model=mode, seed=seed, fire=int(fid), iou_new_pooled=pooled(g)))
            rows.append(dict(model=mode, seed=seed, fire="all", iou_new_pooled=pooled(df)))
    if "physics only" in models and fires:
        parts = []
        for fid in sorted(fires):
            p = outputs_dir / f"fire_{fid}_physics_steps.csv"
            if p.exists():
                g = pd.read_csv(p)
                parts.append(g)
                rows.append(dict(model="physics only", seed=0, fire=int(fid), iou_new_pooled=pooled(g)))
        if len(parts) == len(fires):
            rows.append(
                dict(model="physics only", seed=0, fire="all", iou_new_pooled=pooled(pd.concat(parts)))
            )
    return pd.DataFrame(rows)


def fig_test_fire_iou(table: pd.DataFrame, out: Path) -> pd.DataFrame:
    plt = _plt()
    s = (
        table.groupby(["fire", "model"], sort=False)["iou_new_pooled"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    groups = [f for f in s["fire"].unique() if f != "all"] + (["all"] if "all" in set(s["fire"]) else [])
    models = [m for m in MAIN_MODELS if m in set(s["model"])]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    w = 0.8 / len(models)
    for j, m in enumerate(models):
        xs, ys, es = [], [], []
        for i, g in enumerate(groups):
            r = s[(s["fire"] == g) & (s["model"] == m)]
            if len(r):
                xs.append(i - 0.4 + w * (j + 0.5))
                ys.append(r["mean"].iloc[0])
                es.append(np.nan_to_num(r["std"].iloc[0]))
        ax.bar(xs, ys, w * 0.9, color=MODEL_COLORS[m], label=MODEL_LABELS[m], edgecolor="white", lw=1)
        if any(es):  # physics only is deterministic: no error bar
            ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
        for x, y, e in zip(xs, ys, es):
            ax.text(x, y + e + 0.003, f"{y:.3f}", ha="center", va="bottom", fontsize=6.5, color=TEXT)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([fire_name(g) if g != "all" else "Both test fires" for g in groups])
    ax.set_ylabel("New-burn IoU (pooled)")
    ax.set_title("Newly burned area per 12-h step, test fires (persistence = 0)", loc="left")
    ax.legend(ncol=len(models), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return s


# ------------------------------------------------------------- 2. calibration
def read_calibration_summary(path: Path) -> pd.DataFrame:
    """The table in a physics_calibration_summary*.txt (kept when a later calibration overwrote the CSV)."""
    lines = Path(path).read_text().splitlines()
    i = next(i for i, ln in enumerate(lines) if ln.strip().startswith("ros_factor"))
    rows = []
    for ln in lines[i + 1 :]:
        if not ln.strip() or not ln.strip()[0].isdigit():
            break
        rows.append([float(v) for v in ln.split()])
    return pd.DataFrame(rows, columns=lines[i].split())


def fig_calibration(calib: pd.DataFrame, out: Path, curve: pd.DataFrame | None = None) -> None:
    """Calibration curve (from `curve` if given, e.g. the full no-spotting factor grid, else the
    spot_frac = 0 rows of calib) and, when calib varies spot_frac, the factor x spot fraction heatmap."""
    plt = _plt()
    spot = "spot_frac" in calib and calib["spot_frac"].nunique() > 1
    base = curve if curve is not None else calib
    base = base[base["spot_frac"] == 0] if "spot_frac" in base else base
    base = base.sort_values("ros_factor").reset_index(drop=True)
    best = base.loc[base["iou_new_pooled"].idxmax()]
    fig, axes = plt.subplots(1, 3 if spot else 2, figsize=(9.5 if spot else 6.5, 3.0))
    ax = axes[0]
    ax.plot(base["ros_factor"], base["iou_new_pooled"], marker="o", ms=5, color=MODEL_COLORS["physics only"])
    ax.axvline(best["ros_factor"], color=MUTED, ls="--", lw=0.8)
    ax.annotate(
        f"chosen: {best['ros_factor']:g}",
        (best["ros_factor"], best["iou_new_pooled"]),
        xytext=(8, 4),
        textcoords="offset points",
        fontsize=8,
        color=MUTED,
    )
    ax.set_xscale("log")
    ax.set_xlabel("ROS adjustment factor")
    ax.set_ylabel("New-burn IoU (pooled)")
    ax.set_title("Physics skill, training fires", loc="left")
    ax = axes[1]
    ax.plot(
        base["ros_factor"], base["area_ratio_median"], marker="o", ms=5, color=MODEL_COLORS["physics only"]
    )
    ax.axhline(1, color=MUTED, lw=0.8)
    ax.axvline(best["ros_factor"], color=MUTED, ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("ROS adjustment factor")
    ax.set_ylabel("Predicted / observed new area (median)")
    ax.set_title("Over-prediction", loc="left")
    from matplotlib.ticker import FuncFormatter

    ticks = [
        v
        for v in (0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
        if base["ros_factor"].min() <= v <= base["ros_factor"].max()
    ]
    for a in axes[:2]:
        a.set_xticks(ticks)
        a.set_xticklabels([f"{v:g}" for v in ticks])
        a.minorticks_off()
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    if spot:
        from matplotlib.colors import LinearSegmentedColormap

        ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
        cmap = LinearSegmentedColormap.from_list("blue", ramp)
        pv = calib.pivot(index="ros_factor", columns="spot_frac", values="iou_new_pooled").sort_index()
        ax = axes[2]
        im = ax.imshow(pv.values, cmap=cmap, aspect="auto", origin="lower")
        vmid = np.nanmean([np.nanmin(pv.values), np.nanmax(pv.values)])
        for i in range(pv.shape[0]):
            for j in range(pv.shape[1]):
                v = pv.values[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.3f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if v > vmid else TEXT,
                )
        ax.set_xticks(range(pv.shape[1]))
        ax.set_xticklabels([f"{v:g}" for v in pv.columns])
        ax.set_yticks(range(pv.shape[0]))
        ax.set_yticklabels([f"{v:g}" for v in pv.index])
        ax.set_xlabel("Ember landing fraction (of Albini maximum)")
        ax.set_ylabel("ROS factor")
        ax.set_title("With ember spotting", loc="left")
        ax.grid(False)
        fig.colorbar(im, ax=ax, label="New-burn IoU (pooled)", shrink=0.85)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# --------------------------------------------------------------- 3. ablation
ABLATION_METRICS = [
    ("iou_new_pooled", "New-burn IoU"),
    ("f1_k0", "F1, exact"),
    ("f1_k2", "F1 within 720 m"),
    ("fss_n15", "FSS at 5.4 km"),
]


def ablation_table(outputs_dir: Path, specs: list[str]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        run, mode, label = spec.split(":", 2)
        d = outputs_dir / "training" / run
        if not (d / "runs.csv").exists():
            continue
        r = pd.read_csv(d / "runs.csv")
        r = r[(r["split"] == "test") & (r["model"] == mode)][["seed", "iou_new_pooled"]]
        if (d / "spatial_runs.csv").exists():
            sp = pd.read_csv(d / "spatial_runs.csv")
            sp = sp[(sp["split"] == "test") & (sp["model"] == mode)][["seed", "f1_k0", "f1_k2", "fss_n15"]]
            r = r.merge(sp, on="seed", how="left")
        for _, x in r.iterrows():
            rows.append(dict(variant=label, run=run, model=mode, **x.to_dict()))
    return pd.DataFrame(rows)


def fig_ablation(table: pd.DataFrame, out: Path, reference: pd.DataFrame | None = None) -> pd.DataFrame:
    plt = _plt()
    variants = list(dict.fromkeys(table["variant"]))
    metrics = [(k, n) for k, n in ABLATION_METRICS if k in table]
    s = table.groupby("variant", sort=False)[[k for k, _ in metrics]].agg(["mean", "std"])
    shades = ["#257de0", "#84b9f3", "#ee7fac", "#f2a600", "#00b894"]  # main variant = hybrid blue
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.0 * len(metrics) + 0.6, 3.0))
    for ax, (k, name) in zip(np.atleast_1d(axes), metrics):
        ys = [s.loc[v, (k, "mean")] for v in variants]
        es = [np.nan_to_num(s.loc[v, (k, "std")]) for v in variants]
        ax.bar(range(len(variants)), ys, 0.7, color=shades[: len(variants)], edgecolor="white", lw=1)
        ax.errorbar(range(len(variants)), ys, yerr=es, fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
        for i, (y, e) in enumerate(zip(ys, es)):
            ax.text(i, y + e + max(ys) * 0.02, f"{y:.3f}", ha="center", va="bottom", fontsize=7)
        if reference is not None and k in reference:
            ax.axhline(reference[k].mean(), color=MODEL_COLORS["ml"], lw=1.2, ls="--")
        ax.set_xticks([])
        ax.set_title(name, loc="left")
    np.atleast_1d(axes)[0].set_ylabel("Test fires, mean ± SD over seeds")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Patch(color=c, label=v) for c, v in zip(shades, variants)]
    if reference is not None:
        handles.append(Line2D([], [], color=MODEL_COLORS["ml"], ls="--", lw=1.2, label="ML only (reference)"))
    fig.legend(handles=handles, ncol=len(handles), loc="lower center", fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return s


# --------------------------------------------------------- 4. growth by step
def fig_growth(steps: pd.DataFrame, out: Path, models=("physics only", "ml", "hybrid")) -> pd.DataFrame:
    """Observed vs predicted newly burned blocks per step for each test fire (spatial_steps.csv)."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    plt = _plt()
    t = steps[steps["split"] == "test"]
    fires = sorted(t["fire"].unique())
    obs = t.groupby(["fire", "step"])["n_obs"].first()
    pred = t[t["model"].isin(models)].groupby(["fire", "model", "step"])["n_pred"].mean()
    fig, axes = plt.subplots(len(fires), 1, figsize=(6.5, 2.4 * len(fires)), squeeze=False)
    for ax, fid in zip(axes[:, 0], fires):
        o = obs.loc[fid]
        ax.bar(
            o.index, o.values, 0.8, color=MAP_COLORS["burned"], label="Observed", edgecolor="white", lw=0.5
        )
        for m in models:
            if (fid, m) in pred.index.droplevel(2):
                p = pred.loc[(fid, m)]
                ax.plot(
                    p.index, p.values, color=MODEL_COLORS[m], lw=1.6, marker="o", ms=3, label=MODEL_LABELS[m]
                )
        ax.set_yscale("symlog", linthresh=10)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(fire_name(fid), loc="left")
        ax.set_ylabel("New blocks (360 m)")
    axes[-1, 0].set_xlabel("12-h step")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, fontsize=8, loc="lower center")
    fig.tight_layout(rect=(0, 0.06 / len(fires) * 2, 1, 1))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return pd.concat(
        {"observed": obs, **{m: pred.xs(m, level=1) for m in models if m in set(t["model"])}}, axis=1
    )


# ------------------------------------------------------------- 5. surge maps
def _load_model(run_dir: Path, mode: str, seed: int, device):
    import torch

    from . import ml

    d = run_dir / f"{mode}_s{seed}"
    ck = torch.load(d / f"{mode}.pt", map_location=device, weights_only=False)
    nj = ck["normalizer"]
    model = ml.FireModel(nj["channels"], mode, base=ck["config"]["base"]).to(device)
    model.load_state_dict(ck["state_dict"])
    norm = ml.Normalizer(nj["channels"], np.array(nj["mean"], "float32"), np.array(nj["std"], "float32"))
    thr = float(json.loads((d / f"{mode}_results.json").read_text()).get("threshold", 0.5))
    return model, norm, thr


def fig_maps(
    fires, run_dir: Path, specs: list[str], seed: int, out: Path, device=None, log=print
) -> pd.DataFrame:
    """One row per (fire, step): observed new burn, then hit/miss/false-alarm maps of physics only, ML only
    and the hybrid (models of one seed, each at its validation-tuned threshold; physics at 0.5)."""
    import torch
    from matplotlib.colors import ListedColormap

    from . import ml
    from .spatial_eval import new_burn_masks

    plt = _plt()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    byid = {f.fire_id: f for f in fires}
    want = [(int(a), int(b)) for a, b in (s.split(":") for s in specs)]
    want = [(f, k) for f, k in want if f in byid and k < byid[f].x.shape[0]]
    if not want:
        log("surge maps: none of the requested fire:step pairs are in the samples")
        return pd.DataFrame()
    models = {}
    for m in ("ml", "hybrid"):
        try:
            models[m] = _load_model(run_dir, m, seed, device)
        except FileNotFoundError:
            log(f"surge maps: no {m}_s{seed} checkpoint, column left out")
    cols = ["observed", "physics only", *models]
    cmap = ListedColormap(
        [
            "white",
            MAP_COLORS["burned"],
            MAP_COLORS["hit"],
            MAP_COLORS["miss"],
            MAP_COLORS["false"],
            MAP_COLORS["obs"],
        ]
    )
    fig, axes = plt.subplots(len(want), len(cols), figsize=(2.3 * len(cols), 2.5 * len(want)), squeeze=False)
    rows = []
    for r, (fid, k) in enumerate(want):
        f = byid[fid]
        bt = np.nan_to_num(f.x[k, f.channels.index("burned_t")])
        probs = {"physics only": (np.nan_to_num(f.x[k, f.channels.index(ml.PHYS_PROB)]), 0.5)}
        for m, (model, norm, thr) in models.items():
            probs[m] = (ml.predict_fire(model, f, norm.apply(f)[k : k + 1], device)[0], thr)
        _, yn = new_burn_masks(bt, bt, f.y[k], f.valid, 0.5)
        bb = (bt >= 0.5) & f.valid
        masks = {m: new_burn_masks(p, bt, f.y[k], f.valid, thr)[0] for m, (p, thr) in probs.items()}
        anyp = yn | bb | np.logical_or.reduce(list(masks.values()))
        rr, cc = np.nonzero(anyp)
        pad = 4
        r0, r1 = max(rr.min() - pad, 0), min(rr.max() + pad + 1, bt.shape[0])
        c0, c1 = max(cc.min() - pad, 0), min(cc.max() + pad + 1, bt.shape[1])
        ext = [0, (c1 - c0) * 0.36, 0, (r1 - r0) * 0.36]  # km
        for c, name in enumerate(cols):
            img = np.where(f.valid, 0, 0).astype(int)
            img[bb] = 1
            if name == "observed":
                img[yn] = 5
                title = f"Observed: {int(yn.sum())} new blocks"
            else:
                pn = masks[name]
                img[pn & yn], img[~pn & yn], img[pn & ~yn] = 2, 3, 4
                title = f"{MODEL_LABELS[name]}: {int((pn & yn).sum())} hit"
                rows.append(
                    dict(
                        fire=fid,
                        step=k,
                        model=name,
                        observed=int(yn.sum()),
                        predicted=int(pn.sum()),
                        hit=int((pn & yn).sum()),
                        miss=int((~pn & yn).sum()),
                        false_alarm=int((pn & ~yn).sum()),
                    )
                )
            ax = axes[r, c]
            ax.imshow(img[r0:r1, c0:c1], cmap=cmap, vmin=0, vmax=5, interpolation="nearest", extent=ext)
            ax.set_title(title, fontsize=8, loc="left")
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        t0 = pd.Timestamp(f.t_start[k]).strftime("%Y-%m-%d %H:%M UTC") if f.t_start is not None else ""
        axes[r, 0].set_ylabel(f"{fire_name(fid)}\nstep {k}, {t0}", fontsize=8)
        axes[r, 0].text(
            0.02, 0.02, f"{ext[1]:.0f} km wide", transform=axes[r, 0].transAxes, fontsize=7, color=MUTED
        )
    from matplotlib.patches import Patch

    handles = [
        Patch(color=MAP_COLORS["burned"], label="Burned at step start"),
        Patch(color=MAP_COLORS["obs"], label="Observed new burn"),
        Patch(color=MAP_COLORS["hit"], label="Hit"),
        Patch(color=MAP_COLORS["miss"], label="Miss (observed, not predicted)"),
        Patch(color=MAP_COLORS["false"], label="False alarm"),
    ]
    fig.legend(handles=handles, ncol=5, loc="lower center", fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return pd.DataFrame(rows)


# ----------------------------------------------------------- 6. training curves
def fig_training(run_dir: Path, out: Path, models=("ml", "physics_features", "hybrid")) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    drawn = False
    for m in models:
        curves = []
        for _, d in _seed_dirs(run_dir, m):
            p = d / f"{m}_results.json"
            if p.exists():
                h = pd.DataFrame(json.loads(p.read_text())["history"])
                curves.append(h.set_index("epoch")["val_iou_new_pooled"])
        if not curves:
            continue
        c = pd.concat(curves, axis=1)
        mu, sd = c.mean(axis=1), c.std(axis=1).fillna(0)
        ax.plot(mu.index, mu.values, color=MODEL_COLORS[m], label=f"{MODEL_LABELS[m]} ({c.shape[1]} seeds)")
        ax.fill_between(mu.index, mu - sd, mu + sd, color=MODEL_COLORS[m], alpha=0.15, lw=0)
        drawn = True
    if not drawn:
        plt.close(fig)
        return
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation new-burn IoU (pooled)")
    ax.set_title("Training: validation fires, mean ± SD over seeds", loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# --------------------------------------------------------------------- 7. FSS
def fig_fss(
    per_run: pd.DataFrame,
    useful: dict,
    out: Path,
    models=("physics only", "ml", "physics_features", "hybrid"),
) -> None:
    from .spatial_eval import FSS_WINDOWS

    plt = _plt()
    km = [n * 0.36 for n in FSS_WINDOWS]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
    for ax, split in zip(axes, ("val", "test")):
        d = per_run[per_run["split"] == split]
        for m in models:
            g = d[d["model"] == m]
            if not len(g):
                continue
            v = g[[f"fss_n{n}" for n in FSS_WINDOWS]]
            ax.errorbar(
                km,
                v.mean(),
                yerr=v.std().fillna(0),
                marker="o",
                ms=4,
                capsize=2,
                color=MODEL_COLORS[m],
                label=MODEL_LABELS[m],
            )
        if split in useful:
            ax.axhline(useful[split], color=MUTED, ls="--", lw=0.8)
            ax.text(km[0], useful[split] + 0.01, "useful skill", fontsize=7, color=MUTED)
        ax.set_title(f"{'Validation' if split == 'val' else 'Test'} fires", loc="left")
        ax.set_xlabel("Neighbourhood width (km)")
    axes[0].set_ylabel("Fractions Skill Score, new burn")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), fontsize=8, loc="lower center")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------------- driver
def run(
    outputs_dir: Path,
    run: str = "run_02",
    ablation: list[str] | None = None,
    maps: list[str] | None = None,
    seed: int = 42,
    sample_dir: Path | None = None,
    out_dir: Path | None = None,
    device=None,
    log=print,
) -> list[Path]:
    outputs_dir = Path(outputs_dir)
    run_dir = outputs_dir / "training" / run
    out_dir = Path(out_dir or outputs_dir / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []

    def done(name, table=None):
        if table is not None and len(table):
            table.to_csv(out_dir / name.replace(".png", ".csv"))
        made.append(out_dir / name)
        log(f"wrote {out_dir / name}")

    t = test_fire_table(outputs_dir, run_dir)
    if len(t):
        done("test_fire_iou.png", fig_test_fire_iou(t, out_dir / "test_fire_iou.png"))
    else:
        log(f"test_fire_iou: no test step files in {run_dir}")

    cp = outputs_dir / "physics_calibration.csv"
    if cp.exists():
        c = pd.read_csv(cp)
        curve = None  # the full no-spotting factor grid, if a later calibration overwrote the CSV
        hrrr = outputs_dir / "physics_calibration_summary_hrrr.txt"
        if hrrr.exists():
            curve = read_calibration_summary(hrrr)
            curve.to_csv(out_dir / "calibration_curve.csv", index=False)
        fig_calibration(c, out_dir / "calibration.png", curve)
        done("calibration.png", c.set_index("ros_factor"))
    else:
        log("calibration: no outputs/physics_calibration.csv")

    a = ablation_table(outputs_dir, ablation or DEFAULT_ABLATION)
    if len(a):
        ref = None
        if (run_dir / "spatial_runs.csv").exists() and (run_dir / "runs.csv").exists():
            r = pd.read_csv(run_dir / "runs.csv")
            sp = pd.read_csv(run_dir / "spatial_runs.csv")
            ref = r[(r["split"] == "test") & (r["model"] == "ml")][["seed", "iou_new_pooled"]].merge(
                sp[(sp["split"] == "test") & (sp["model"] == "ml")], on="seed"
            )
        s = fig_ablation(a, out_dir / "ablation.png", ref)
        s.columns = [f"{k}_{v}" for k, v in s.columns]
        done("ablation.png", s.round(4))
    else:
        log("ablation: none of the listed runs have runs.csv")

    sp_steps = run_dir / "spatial_steps.csv"
    if sp_steps.exists():
        done("growth_by_step.png", fig_growth(pd.read_csv(sp_steps), out_dir / "growth_by_step.png"))
    else:
        log(f"growth_by_step: run `firespread evaluate --run {run}` first")

    fig_training(run_dir, out_dir / "training_curves.png")
    if (out_dir / "training_curves.png").exists():
        done("training_curves.png")

    if (run_dir / "spatial_runs.csv").exists():
        uf = run_dir / "fss_useful.json"
        useful = json.loads(uf.read_text()) if uf.exists() else {}
        fig_fss(pd.read_csv(run_dir / "spatial_runs.csv"), useful, out_dir / "fss.png")
        done("fss.png")

    if maps != []:
        from . import ml

        sdir = sample_dir or outputs_dir.parent / "data" / "processed" / "fires"
        split_csv = outputs_dir / "split.csv"
        if split_csv.exists() and Path(sdir).exists():
            fires = ml.load_shards(sdir, split_csv, splits=("test",))
            fires = [f for f in fires if ml.PHYS_PROB in f.channels]
            tbl = fig_maps(
                fires, run_dir, maps or DEFAULT_MAPS, seed, out_dir / "surge_maps.png", device, log
            )
            if len(tbl):
                tbl.to_csv(out_dir / "surge_maps.csv", index=False)
                made.append(out_dir / "surge_maps.png")
                log(f"wrote {out_dir / 'surge_maps.png'}")
        else:
            log(f"surge maps: no samples in {sdir} or no split.csv")
    return made
