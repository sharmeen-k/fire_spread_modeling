"""ML-only and hybrid next-step perimeter models (PyTorch), trained on the sample shards.

Three configurations share one U-Net and one training loop, differing only in inputs/output:
- "ml": no physics inputs (the ML-only baseline);
- "physics_features": the Rothermel channels added as inputs;
- "hybrid": residual on the calibrated physics forecast: logit(p) = logit(p_phys) + U-Net(x), with the last
  layer zero-initialised so training starts from the physics forecast (requires the `phys_prob` channel
  written by the spread engine).
- "hybrid_fuel": the hybrid with one learned ROS factor per Scott & Burgan fuel group instead of the single
  calibrated factor. Each block's log factor is the fuel-fraction-weighted mean of the group log factors;
  its physics forecast is interpolated (linearly in log factor) in `phys_stack`, the forecasts at several
  uniform factors (`firespread physics --factor-stack`). The factors start at the calibrated value and are
  trained jointly with the U-Net, so training again starts exactly at the physics forecast. Approximation:
  a block takes the forecast of a uniform-factor run, so spread across fuel boundaries is not re-simulated.

The model predicts the probability that each still-unburned block burns during the step; burned blocks
stay burned (perimeters are cumulative): p_t1 = b_t + (1 - b_t) * p_new.

Data: one Zarr shard per fire (`firespread build-samples`), plus outputs/split.csv. Training uses random
tiles centred on the fire front with dihedral augmentation that rotates/flips vector channels (wind, spread
direction, aspect) consistently. Evaluation runs on whole fires.

Metrics (blocks with >= 50 % burned counted as burned): IoU of the burned area at t+1, IoU of the newly
burned area (the hard part; persistence scores 0), and the predicted/observed new-area ratio.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - torch is an optional dependency (extra "ml")
    torch = None

from .channels import FUEL_GROUPS, PHYSICS

PHYS_PROB = "phys_prob"
PHYS_STACK = "phys_stack"
STACK_PREFIX = "phys_f"  # stack channels: phys_f0.05, phys_f0.1, ...
BURNABLE_GROUPS = [g for g in FUEL_GROUPS if g != "NB"]
VECTORS = [("u10_mean", "v10_mean"), ("ros_x", "ros_y"), ("aspect_sin", "aspect_cos")]  # (x east, y north)
NO_NORM = {"burned_t", "nodata", PHYS_PROB, *[f"fuel_{g}" for g in FUEL_GROUPS]}
MODES = ("ml", "physics_features", "hybrid", "hybrid_fuel")


def is_stack(c: str) -> bool:
    return c.startswith(STACK_PREFIX)


def stack_channel(f: float) -> str:
    return f"{STACK_PREFIX}{f:g}"


def stack_factor(c: str) -> float:
    return float(c[len(STACK_PREFIX) :])


def mode_channels(mode: str, available: list[str]) -> list[str]:
    base = [c for c in available if not is_stack(c)]  # stack channels only feed hybrid_fuel's physics
    if mode == "ml":
        return [c for c in base if c not in PHYSICS and c != PHYS_PROB]
    if mode == "physics_features":
        return [c for c in base if c != PHYS_PROB]
    if mode in ("hybrid", "hybrid_fuel"):
        if PHYS_PROB not in available:
            raise ValueError(f"{mode} mode needs the phys_prob channel (run the spread engine first)")
        if mode == "hybrid":
            return base
        stack = [c for c in available if is_stack(c)]
        if len(stack) < 2:
            raise ValueError("hybrid_fuel needs phys_stack (run `firespread physics --factor-stack`)")
        return base + sorted(stack, key=stack_factor)
    raise ValueError(f"mode must be one of {MODES}")


# ------------------------------------------------------------------------- data
@dataclass
class Fire:
    fire_id: int
    split: str
    x: np.ndarray  # (S, C, H, W) float32, NaN outside the grid
    y: np.ndarray  # (S, H, W)
    valid: np.ndarray  # (H, W) bool
    channels: list[str]
    t_start: np.ndarray = field(default=None)


def load_shards(sample_dir: Path, split_csv: Path, splits=("train", "val", "test")) -> list[Fire]:
    """Load every <fireID>.zarr (or fires/<id>/samples/samples.zarr) under sample_dir."""
    import xarray as xr

    sp = pd.read_csv(split_csv).set_index("fireID")["split"]
    paths = sorted(Path(sample_dir).glob("*.zarr")) or sorted(Path(sample_dir).glob("*/samples/samples.zarr"))
    fires = []
    for p in paths:
        ds = xr.open_zarr(p, zarr_format=3, consolidated=False)
        fid = int(ds.attrs["fireID"])
        s = sp.get(fid, "excluded")
        if s not in splits:
            continue
        ds = ds.load()  # only the fires of the requested splits are read
        chans = list(ds["channel"].values)
        x = ds["inputs"].values.astype("float32")
        if PHYS_PROB in ds:
            x = np.concatenate([x, ds[PHYS_PROB].values[:, None].astype("float32")], 1)
            chans = [*chans, PHYS_PROB]
        if PHYS_STACK in ds:
            x = np.concatenate([x, ds[PHYS_STACK].values.astype("float32")], 1)
            chans = [*chans, *[stack_channel(float(f)) for f in ds["ros_factor"].values]]
        fires.append(
            Fire(
                fid,
                s,
                x,
                ds["target"].values.astype("float32"),
                ds["valid"].values.astype(bool),
                chans,
                ds["t_start"].values,
            )
        )
    have = [PHYS_PROB in f.channels for f in fires]
    if any(have) and not all(have):  # half-finished `firespread physics`: use no physics forecast at all
        missing = [f.fire_id for f, h in zip(fires, have) if not h]
        logging.getLogger(__name__).warning(
            "phys_prob missing for %d fires (e.g. %s); ignoring it for all fires", len(missing), missing[:5]
        )
        for f in fires:
            keep = [i for i, c in enumerate(f.channels) if c != PHYS_PROB and not is_stack(c)]
            f.x, f.channels = f.x[:, keep], [f.channels[i] for i in keep]
    stacks = [tuple(c for c in f.channels if is_stack(c)) for f in fires]
    if len(set(stacks)) > 1:  # half-finished `physics --factor-stack`: drop the stack everywhere
        logging.getLogger(__name__).warning("phys_stack missing or different for some fires; ignoring it")
        for f in fires:
            keep = [i for i, c in enumerate(f.channels) if not is_stack(c)]
            f.x, f.channels = f.x[:, keep], [f.channels[i] for i in keep]
    return fires


@dataclass
class Normalizer:
    channels: list[str]
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, fires: list[Fire], channels: list[str]) -> Normalizer:
        idx = [fires[0].channels.index(c) for c in channels]
        vals = [
            f.x[:, idx][:, :, f.valid].transpose(1, 0, 2).reshape(len(idx), -1)
            for f in fires
            if f.split == "train"
        ]
        v = np.concatenate(vals, 1).astype("float64")
        mean, std = np.nanmean(v, 1), np.nanstd(v, 1)
        for i, c in enumerate(channels):
            if c in NO_NORM or is_stack(c) or std[i] < 1e-6:
                mean[i], std[i] = 0.0, 1.0
            if any(c in pair for pair in VECTORS):  # keep vectors centred at 0 so rotations stay valid
                mean[i] = 0.0
        # vector pairs share one scale
        for a, b in VECTORS:
            if a in channels and b in channels:
                ia, ib = channels.index(a), channels.index(b)
                s = math.sqrt((std[ia] ** 2 + std[ib] ** 2) / 2)
                std[ia] = std[ib] = s
        return cls(channels, mean.astype("float32"), std.astype("float32"))

    def apply(self, fire: Fire) -> np.ndarray:
        idx = [fire.channels.index(c) for c in self.channels]
        x = (fire.x[:, idx] - self.mean[None, :, None, None]) / self.std[None, :, None, None]
        return np.nan_to_num(x, nan=0.0).astype("float32")

    def to_json(self) -> dict:
        return {"channels": self.channels, "mean": self.mean.tolist(), "std": self.std.tolist()}


def augment(x: np.ndarray, y: np.ndarray, m: np.ndarray, k: int, flip: bool, channels: list[str]):
    """Dihedral transform of (C,H,W) inputs, (H,W) target and mask; vector channels rotated consistently.

    Arrays are north-up (row 0 = north). np.rot90 turns the picture counter-clockwise, which maps a vector
    (x, y) to (-y, x); a left-right flip maps (x, y) to (-x, y).
    """
    pairs = [(channels.index(a), channels.index(b)) for a, b in VECTORS if a in channels and b in channels]
    if flip:
        x, y, m = x[:, :, ::-1], y[:, ::-1], m[:, ::-1]
        for ia, _ in pairs:
            x[ia] = -x[ia]
    for _ in range(k % 4):
        x, y, m = np.rot90(x, 1, (1, 2)), np.rot90(y), np.rot90(m)
        for ia, ib in pairs:
            xa, xb = x[ia].copy(), x[ib].copy()
            x[ia], x[ib] = -xb, xa
    return np.ascontiguousarray(x), np.ascontiguousarray(y), np.ascontiguousarray(m)


class TileDataset:
    """Random training tiles, centred on the fire front with probability `p_front`."""

    def __init__(
        self, fires, xs, channels, tile=64, p_front=0.8, augment_=True, samples_per_epoch=2000, seed=0
    ):
        self.fires, self.xs, self.tile, self.p_front, self.aug = fires, xs, tile, p_front, augment_
        self.channels = list(channels)
        self.n = samples_per_epoch
        self.rng = np.random.default_rng(seed)
        self.index = []  # (fire i, sample s, front cells)
        for i, f in enumerate(fires):
            bt = f.x[:, f.channels.index("burned_t")]
            for s in range(f.x.shape[0]):
                new = (f.y[s] - bt[s] > 0.05) & f.valid
                edge = (bt[s] > 0.02) & (bt[s] < 0.98) & f.valid
                front = np.argwhere(new | edge)
                self.index.append((i, s, front))

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        i, s, front = self.index[self.rng.integers(len(self.index))]
        f, x = self.fires[i], self.xs[i][s]
        h, w = f.valid.shape
        if len(front) and self.rng.random() < self.p_front:
            cy, cx = front[self.rng.integers(len(front))]
        else:
            vy, vx = np.nonzero(f.valid)
            j = self.rng.integers(len(vy))
            cy, cx = vy[j], vx[j]
        t = self.tile
        y0, x0 = (
            cy - t // 2 + self.rng.integers(-t // 4, t // 4 + 1),
            cx - t // 2 + self.rng.integers(-t // 4, t // 4 + 1),
        )
        xt = np.zeros((x.shape[0], t, t), "float32")
        yt = np.zeros((t, t), "float32")
        mt = np.zeros((t, t), "float32")
        sy0, sx0 = max(y0, 0), max(x0, 0)
        sy1, sx1 = min(y0 + t, h), min(x0 + t, w)
        if sy1 > sy0 and sx1 > sx0:
            dy, dx = slice(sy0 - y0, sy1 - y0), slice(sx0 - x0, sx1 - x0)
            xt[:, dy, dx] = x[:, sy0:sy1, sx0:sx1]
            yt[dy, dx] = np.nan_to_num(f.y[s, sy0:sy1, sx0:sx1])
            mt[dy, dx] = f.valid[sy0:sy1, sx0:sx1]
        if self.aug:
            xt, yt, mt = augment(
                xt, yt, mt, int(self.rng.integers(4)), bool(self.rng.integers(2)), self.channels
            )
        return xt, yt, mt


# ------------------------------------------------------------------------ model
if torch is not None:

    class Block(nn.Module):
        def __init__(self, cin, cout, dropout=0.0):
            super().__init__()
            g = 8 if cout % 8 == 0 else 1
            self.net = nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1),
                nn.GroupNorm(g, cout),
                nn.GELU(),
                nn.Dropout2d(dropout),
                nn.Conv2d(cout, cout, 3, padding=1),
                nn.GroupNorm(g, cout),
                nn.GELU(),
            )

        def forward(self, x):
            return self.net(x)

    class UNet(nn.Module):
        """4-level U-Net (Ronneberger et al. 2015) with GroupNorm; output: logits (B,1,H,W)."""

        def __init__(self, cin, base=32, depth=4, dropout=0.1):
            super().__init__()
            ch = [base * 2**i for i in range(depth + 1)]
            self.enc = nn.ModuleList(
                [Block(cin, ch[0])] + [Block(ch[i], ch[i + 1], dropout) for i in range(depth)]
            )
            self.up = nn.ModuleList(
                [nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))]
            )
            self.dec = nn.ModuleList([Block(2 * ch[i], ch[i]) for i in reversed(range(depth))])
            self.head = nn.Conv2d(ch[0], 1, 1)
            self.depth = depth

        def forward(self, x):
            skips = []
            for i, e in enumerate(self.enc):
                x = e(x if i == 0 else F.max_pool2d(x, 2))
                skips.append(x)
            x = skips.pop()
            for up, dec in zip(self.up, self.dec):
                x = dec(torch.cat([up(x), skips.pop()], 1))
            return self.head(x)

    class FireModel(nn.Module):
        """Wraps the U-Net with the cumulative-burn output and, in hybrid modes, the physics residual.

        hybrid_fuel adds one learnable log ROS factor per burnable fuel group (`log_factor`); the physics
        forecast of each block is interpolated in the phys_stack channels at the block's factor
        (see :meth:`physics_prob`). The stack channels are not U-Net inputs."""

        def __init__(self, channels, mode, factor_init=0.2, **kw):
            super().__init__()
            self.channels, self.mode = list(channels), mode
            self.ib = self.channels.index("burned_t")
            self.ip = self.channels.index(PHYS_PROB) if mode in ("hybrid", "hybrid_fuel") else None
            unet_in = [i for i, c in enumerate(self.channels) if not is_stack(c)]
            self.register_buffer("unet_idx", torch.tensor(unet_in), persistent=False)
            self.unet = UNet(len(unet_in), **kw)
            self.fuel = mode == "hybrid_fuel"
            if self.fuel:
                st = sorted([c for c in self.channels if is_stack(c)], key=stack_factor)
                self.register_buffer(
                    "stack_idx", torch.tensor([self.channels.index(c) for c in st]), persistent=False
                )
                self.register_buffer(
                    "log_grid",
                    torch.tensor([math.log(stack_factor(c)) for c in st], dtype=torch.float32),
                    persistent=False,
                )
                self.register_buffer(
                    "fuel_idx",
                    torch.tensor([self.channels.index(f"fuel_{g}") for g in BURNABLE_GROUPS]),
                    persistent=False,
                )
                self.log_factor = nn.Parameter(torch.full((len(BURNABLE_GROUPS),), math.log(factor_init)))
                self.log_init = math.log(factor_init)
            if self.ip is not None:  # start exactly at the physics forecast
                nn.init.zeros_(self.unet.head.weight)
                nn.init.zeros_(self.unet.head.bias)

        def fuel_factors(self) -> dict:
            return {g: float(math.exp(v)) for g, v in zip(BURNABLE_GROUPS, self.log_factor.detach().cpu())}

        def physics_prob(self, x):
            """(B,1,H,W) physics burn probability: the given phys_prob, or for hybrid_fuel the phys_stack
            forecast at each block's fuel-weighted factor (linear in log factor between stack levels)."""
            if not self.fuel:
                return x[:, self.ip : self.ip + 1].clamp(0, 1)
            with torch.autocast(x.device.type, enabled=False):
                x = x.float()
                w = x[:, self.fuel_idx].clamp_min(0)  # fuel group fractions (not normalised)
                sw = w.sum(1, keepdim=True)
                lf = (w * self.log_factor[None, :, None, None]).sum(1, keepdim=True) / sw.clamp_min(1e-6)
                lf = torch.where(sw > 1e-3, lf, torch.full_like(lf, self.log_init))
                g = self.log_grid
                lf = lf.clamp(float(g[0]), float(g[-1]))
                hats = []
                for k in range(len(g)):  # piecewise-linear "hat" weights, summing to 1
                    left = (lf - g[k - 1]) / (g[k] - g[k - 1]) if k > 0 else torch.ones_like(lf)
                    right = (g[k + 1] - lf) / (g[k + 1] - g[k]) if k < len(g) - 1 else torch.ones_like(lf)
                    hats.append(torch.where(lf <= g[k], left, right).clamp(0, 1))
                s = x[:, self.stack_idx].clamp(0, 1)
                return (torch.cat(hats, 1) * s).sum(1, keepdim=True)

        def forward(self, x):
            bt = x[:, self.ib : self.ib + 1].clamp(0, 1)
            z = self.unet(x.index_select(1, self.unet_idx))
            if self.ip is not None:
                pp = self.physics_prob(x)
                p_new_phys = ((pp - bt) / (1 - bt).clamp_min(1e-3)).clamp(1e-4, 1 - 1e-4)
                z = z + torch.logit(p_new_phys)
            p_new = torch.sigmoid(z)
            return (bt + (1 - bt) * p_new).squeeze(1), bt.squeeze(1)

    def loss_fn(p, bt, y, m, dice_w=1.0, pos_weight=5.0):
        """BCE on not-yet-burned blocks (newly burned ones up-weighted) + soft Dice on the newly burned area."""
        w = m * (bt < 0.99) * (1 + pos_weight * (y - bt).clamp_min(0))
        bce = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), y.clamp(0, 1), reduction="none")
        bce = (bce * w).sum() / w.sum().clamp_min(1)
        pn, yn = (p - bt).clamp_min(0) * m, (y - bt).clamp_min(0) * m
        dice = 1 - (2 * (pn * yn).sum() + 1) / (pn.sum() + yn.sum() + 1)
        return bce + dice_w * dice


# --------------------------------------------------------------------- metrics
def step_metrics(p: np.ndarray, bt: np.ndarray, y: np.ndarray, valid: np.ndarray, thr=0.5) -> dict:
    """Burned = >= 50 % of a block for observations; predictions burned when p >= thr (decision threshold)."""
    v = valid & np.isfinite(y)
    bb = (bt >= 0.5) & v
    pb, yb = ((p >= thr) & v) | bb, (y >= 0.5) & v
    pn, yn = pb & ~bb, yb & ~bb
    iou = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)  # noqa: E731
    return dict(
        iou=iou(pb, yb),
        iou_new=iou(pn, yn) if (pn | yn).any() else np.nan,
        new_obs=int(yn.sum()),
        new_pred=int(pn.sum()),
        tp_new=int((pn & yn).sum()),
        union_new=int((pn | yn).sum()),
        area_ratio=pn.sum() / max(yn.sum(), 1),
    )


def summarize(rows: pd.DataFrame) -> dict:
    """Mean per-step IoUs plus pooled (area-weighted) new-burn IoU over steps with observed growth."""
    if len(rows) == 0:
        return dict(
            steps=0,
            steps_growing=0,
            iou=np.nan,
            iou_new=np.nan,
            iou_new_pooled=np.nan,
            area_ratio_median=np.nan,
        )
    g = rows[rows["new_obs"] > 0]
    return dict(
        steps=len(rows),
        steps_growing=len(g),
        iou=rows["iou"].mean(),
        iou_new=g["iou_new"].mean(),
        iou_new_pooled=g["tp_new"].sum() / max(g["union_new"].sum(), 1),
        area_ratio_median=g["area_ratio"].median(),
    )


# -------------------------------------------------------------------- training
@dataclass
class TrainConfig:
    mode: str = "ml"
    epochs: int = 40
    batch: int = 32
    tile: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-4
    base: int = 32
    dropout: float = 0.1
    samples_per_epoch: int = 4000
    p_front: float = 0.8
    pos_weight: float = 5.0  # extra BCE weight on newly burned blocks
    dice_w: float = 1.0
    smooth: int = 3  # pick the best epoch on a trailing mean of this many validation scores
    seed: int = 42
    workers: int = 2
    factor_init: float = 0.2  # hybrid_fuel: starting ROS factor of every fuel group (the calibrated one)
    factor_lr: float = 5e-3  # hybrid_fuel: peak learning rate of the log factors (no weight decay)


def _pad16(a, mult=16):
    h, w = a.shape[-2:]
    ph, pw = (-h) % mult, (-w) % mult
    return np.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, ph), (0, pw)]), (h, w)


def predict_fire(model, fire: Fire, x: np.ndarray, device, batch=4) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for a in range(0, x.shape[0], batch):
            xb, (h, w) = _pad16(x[a : a + batch])
            p, _ = model(torch.from_numpy(xb).to(device))
            out.append(p.float().cpu().numpy()[:, :h, :w])
    return np.concatenate(out)


THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def predict_split(model, fires, xs, device, split) -> list:
    out = []
    for f, x in zip(fires, xs):
        if f.split == split:
            out.append(
                (f, predict_fire(model, f, x, device), np.nan_to_num(f.x[:, f.channels.index("burned_t")]))
            )
    return out


def metrics_at(preds, thr=0.5) -> pd.DataFrame:
    rows = []
    for f, p, bt in preds:
        for s in range(p.shape[0]):
            rows.append(dict(fire=f.fire_id, step=s, **step_metrics(p[s], bt[s], f.y[s], f.valid, thr)))
    return pd.DataFrame(rows)


def calibrate_threshold(preds) -> float:
    """Decision threshold that maximises the pooled new-burn IoU (chosen on validation fires only)."""
    if not preds:
        return 0.5
    scores = [np.nan_to_num(summarize(metrics_at(preds, t))["iou_new_pooled"]) for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmax(scores))])


def evaluate(model, fires, xs, device, split, thr=0.5) -> pd.DataFrame:
    return metrics_at(predict_split(model, fires, xs, device, split), thr)


def physics_fuel_only(model, fires, xs, device, split, thr=0.5) -> pd.DataFrame:
    """Scores of hybrid_fuel's physics forecast alone (per-fuel factors as learned, no U-Net residual)."""
    rows = []
    model.eval()
    with torch.no_grad():
        for f, x in zip(fires, xs):
            if f.split != split:
                continue
            pp = model.physics_prob(torch.from_numpy(x).to(device)).float().cpu().numpy()[:, 0]
            bt = np.nan_to_num(f.x[:, f.channels.index("burned_t")])
            for s in range(bt.shape[0]):
                rows.append(dict(fire=f.fire_id, step=s, **step_metrics(pp[s], bt[s], f.y[s], f.valid, thr)))
    return pd.DataFrame(rows)


def physics_only(fires, split, thr=0.5) -> pd.DataFrame:
    """Scores of the physics forecast itself (phys_prob), the physics-only baseline."""
    rows = []
    for f in fires:
        if f.split == split and PHYS_PROB in f.channels:
            bt = np.nan_to_num(f.x[:, f.channels.index("burned_t")])
            pp = np.nan_to_num(f.x[:, f.channels.index(PHYS_PROB)])
            for s in range(bt.shape[0]):
                rows.append(dict(fire=f.fire_id, step=s, **step_metrics(pp[s], bt[s], f.y[s], f.valid, thr)))
    return pd.DataFrame(rows)


def persistence(fires, split) -> pd.DataFrame:
    rows = []
    for f in fires:
        if f.split == split:
            bt = np.nan_to_num(f.x[:, f.channels.index("burned_t")])
            for s in range(bt.shape[0]):
                rows.append(dict(fire=f.fire_id, step=s, **step_metrics(bt[s], bt[s], f.y[s], f.valid)))
    return pd.DataFrame(rows)


def autocast_dtype(device) -> torch.dtype | None:
    """Mixed-precision type for training: bfloat16 on GPUs with native support (Ampere and newer:
    A100, L4, RTX 30/40), float16 with loss scaling on older GPUs (T4, V100), none on CPU."""
    if str(device) != "cuda":
        return None
    if torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def train(fires: list[Fire], cfg: TrainConfig, out_dir: Path, device=None, log=print) -> dict:
    torch.manual_seed(cfg.seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    channels = mode_channels(cfg.mode, fires[0].channels)
    norm = Normalizer.fit(fires, channels)
    xs = [norm.apply(f) for f in fires]
    train_idx = [i for i, f in enumerate(fires) if f.split == "train"]
    ds = TileDataset(
        [fires[i] for i in train_idx],
        [xs[i] for i in train_idx],
        channels,
        cfg.tile,
        cfg.p_front,
        samples_per_epoch=cfg.samples_per_epoch,
        seed=cfg.seed,
    )
    model = FireModel(channels, cfg.mode, cfg.factor_init, base=cfg.base, dropout=cfg.dropout).to(device)
    groups = [{"params": list(model.unet.parameters()), "lr": cfg.lr, "weight_decay": cfg.weight_decay}]
    if model.fuel:  # no weight decay on the log factors (it would pull every factor towards 1)
        groups.append({"params": [model.log_factor], "lr": cfg.factor_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)
    steps = cfg.epochs * math.ceil(len(ds) / cfg.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, [g["lr"] for g in groups], total_steps=steps, pct_start=0.1
    )
    amp_dtype = autocast_dtype(device)
    use_amp = amp_dtype is not None
    # float16 needs loss scaling against gradient underflow; bfloat16 does not.
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    log(f"device {device}, mixed precision: {amp_dtype or 'off (float32)'}")
    hist, best, best_state = [], -1.0, None
    rng = np.random.default_rng(cfg.seed)
    for ep in range(cfg.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        nb = math.ceil(len(ds) / cfg.batch)
        for _ in range(nb):
            items = [ds[int(rng.integers(len(ds)))] for _ in range(cfg.batch)]
            xb, yb, mb = (torch.from_numpy(np.stack(a)).to(device) for a in zip(*items))
            with torch.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=use_amp):
                p, bt = model(xb)
            loss = loss_fn(p.float(), bt.float(), yb, mb, cfg.dice_w, cfg.pos_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        val = summarize(evaluate(model, fires, xs, device, "val"))
        hist.append(
            dict(
                epoch=ep + 1,
                loss=tot / nb,
                **{f"val_{k}": v for k, v in val.items()},
                seconds=time.time() - t0,
            )
        )
        if model.fuel:
            hist[-1].update({f"factor_{g}": v for g, v in model.fuel_factors().items()})
        recent = [np.nan_to_num(h["val_iou_new_pooled"]) for h in hist[-cfg.smooth :]]
        score = float(np.mean(recent)) if val["steps"] else ep  # no val fires: keep the last epoch
        if score >= best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log(
            f"epoch {ep + 1:3d}  loss {tot / nb:.4f}  val IoU {val['iou']:.3f}  new-burn IoU (pooled) "
            f"{val['iou_new_pooled']:.3f}  {time.time() - t0:.0f}s"
        )
    model.load_state_dict(best_state)
    res = {"config": asdict(cfg), "history": hist}
    if model.fuel:
        res["fuel_factors"] = model.fuel_factors()
        log("learned ROS factors: " + ", ".join(f"{g} {v:.3f}" for g, v in res["fuel_factors"].items()))
    preds = {sp: predict_split(model, fires, xs, device, sp) for sp in ("val", "test")}
    thr = calibrate_threshold(preds["val"])
    res["threshold"] = thr
    for split in ("val", "test"):
        if not preds[split]:
            continue
        rows = metrics_at(preds[split], 0.5)
        rows.to_csv(out_dir / f"{cfg.mode}_{split}_steps.csv", index=False)
        res[split] = summarize(rows)
        cal = metrics_at(preds[split], thr)
        cal.to_csv(out_dir / f"{cfg.mode}_{split}_steps_cal.csv", index=False)
        res[split + "_cal"] = summarize(cal)
        res[split + "_persistence"] = summarize(persistence(fires, split))
        if PHYS_PROB in fires[0].channels:
            res[split + "_physics"] = summarize(physics_only(fires, split))
        if model.fuel:
            res[split + "_physics_fuel"] = summarize(physics_fuel_only(model, fires, xs, device, split))
    log(
        f"decision threshold (val) {thr:.2f}; test new-burn IoU {res.get('test_cal', {}).get('iou_new_pooled', np.nan):.3f}"
    )
    torch.save(
        {"state_dict": model.state_dict(), "normalizer": norm.to_json(), "config": asdict(cfg)},
        out_dir / f"{cfg.mode}.pt",
    )
    (out_dir / f"{cfg.mode}_results.json").write_text(json.dumps(res, indent=2, default=float))
    return res


def run_experiments(
    fires: list[Fire],
    run_dir: Path,
    modes=("ml", "physics_features", "hybrid"),
    seeds=(42, 7, 2026),
    log=print,
    **common,
) -> dict:
    """Train every (mode, seed); a finished run (its results JSON exists) is loaded instead of retrained,
    so an interrupted run can simply be restarted. The hybrid is skipped without phys_prob."""
    run_dir = Path(run_dir)
    results = {}
    for mode in modes:
        if mode.startswith("hybrid") and PHYS_PROB not in fires[0].channels:
            log(f"phys_prob not in the samples yet (run `firespread physics`); skipping {mode}")
            continue
        if mode == "hybrid_fuel" and not any(is_stack(c) for c in fires[0].channels):
            log(
                "phys_stack not in the samples (run `firespread physics --factor-stack`); skipping hybrid_fuel"
            )
            continue
        for seed in seeds:
            tag, out = f"{mode}_s{seed}", run_dir / f"{mode}_s{seed}"
            done = out / f"{mode}_results.json"
            if done.exists():
                log(f"=== {tag}: already done, loading")
                results[tag] = json.loads(done.read_text())
                continue
            log(f"=== {tag} ===")
            results[tag] = train(fires, TrainConfig(mode=mode, seed=seed, **common), out, log=log)
    return results


def _pooled_by_fire(d: pd.DataFrame) -> dict:
    out = {}
    for fid, g in d.groupby("fire"):
        gg = g[g.new_obs > 0]
        out[fid] = dict(iou=g.iou.mean(), iou_new_pooled=gg.tp_new.sum() / max(gg.union_new.sum(), 1))
    return out


def summarize_runs(results: dict, fires: list[Fire], run_dir: Path) -> pd.DataFrame:
    """Write runs.csv, summary.csv (mean/std over seeds), per_test_fire.csv, training_curves.png and
    all_results.json into run_dir, as the Colab notebook does. Returns the summary table."""
    run_dir = Path(run_dir)
    rows = []
    for tag, r in results.items():
        model, seed = tag.rsplit("_s", 1)
        for split in ("val", "test"):
            if split not in r:
                continue
            rows.append(dict(model=model, seed=int(seed), split=split, **r[split]))
            if split + "_cal" in r:
                rows.append(
                    dict(model=f"{model} (val thr)", seed=int(seed), split=split, **r[split + "_cal"])
                )
            if split + "_physics_fuel" in r:  # hybrid_fuel's learned per-fuel factors, physics alone
                rows.append(
                    dict(model="physics per-fuel", seed=int(seed), split=split, **r[split + "_physics_fuel"])
                )
    for split in ("val", "test"):  # baselines scored on the samples as loaded now
        rows.append(dict(model="persistence", seed=0, split=split, **summarize(persistence(fires, split))))
        if PHYS_PROB in fires[0].channels:
            rows.append(
                dict(model="physics only", seed=0, split=split, **summarize(physics_only(fires, split)))
            )
    runs = pd.DataFrame(rows).drop_duplicates(["model", "seed", "split"])
    runs.to_csv(run_dir / "runs.csv", index=False)
    metrics = ["iou", "iou_new", "iou_new_pooled", "area_ratio_median"]
    table = runs.groupby(["split", "model"])[metrics].agg(["mean", "std"]).round(3)
    table.to_csv(run_dir / "summary.csv")

    per = []
    for tag in results:
        model, seed = tag.rsplit("_s", 1)
        p = run_dir / tag / f"{model}_test_steps_cal.csv"
        if p.exists():
            for fid, v in _pooled_by_fire(pd.read_csv(p)).items():
                per.append(dict(model=model, seed=seed, fire=fid, **v))
    if PHYS_PROB in fires[0].channels:
        for fid, v in _pooled_by_fire(physics_only(fires, "test")).items():
            per.append(dict(model="physics only", seed="-", fire=fid, **v))
    if per:
        pt = pd.DataFrame(per).groupby(["fire", "model"])[["iou", "iou_new_pooled"]].mean().round(3)
        pt.to_csv(run_dir / "per_test_fire.csv")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for tag, r in results.items():
        h = pd.DataFrame(r["history"])
        ax[0].plot(h.epoch, h.loss, label=tag)
        ax[1].plot(h.epoch, h.val_iou_new_pooled, label=tag)
    ax[0].set_title("training loss")
    ax[1].set_title("validation new-burn IoU (pooled)")
    for a in ax:
        a.legend(fontsize=7)
        a.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(run_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    fac = [
        dict(seed=int(t.rsplit("_s", 1)[1]), **r["fuel_factors"])
        for t, r in results.items()
        if "fuel_factors" in r
    ]
    if fac:
        ft = pd.DataFrame(fac).set_index("seed")
        ft.loc["mean"], ft.loc["std"] = ft.mean(), ft.std()
        ft.round(4).to_csv(run_dir / "fuel_factors.csv")

    (run_dir / "all_results.json").write_text(
        json.dumps(
            {t: {k: v for k, v in r.items() if k != "history"} for t, r in results.items()},
            indent=2,
            default=float,
        )
    )
    return table
