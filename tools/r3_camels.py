#!/usr/bin/env python3
"""R-3: do local Minkowski-functional fields, as extra CNN channels, help infer cosmology from
2D total-matter maps?

Data: CAMELS Multifield Dataset (Villaescusa-Navarro et al. 2022), IllustrisTNG, latin-hypercube
set at z = 0: Maps_Mtot_IllustrisTNG_LH_z=0.00.npy (15 000 maps of 256^2, 15 per simulation, a
(25 Mpc/h)^2 periodic projection) and params_LH_IllustrisTNG.txt (1000 rows: Omega_m, sigma_8 and
four feedback parameters). Download (about 3.9 GB) from
https://users.flatironinstitute.org/~fvillaescusa/priv/DEPnzxoWlaTQ6CjrXqsm0vYi8L7Jy/CMD/2D_maps/data/IllustrisTNG/

Inputs, per map: x = log10(Mtot) block-averaged to --size^2 (average of the density, then the
log), standardised with the training set's mean and standard deviation. Three models predict
(Omega_m, sigma_8), standardised, by mean squared error, with the same optimiser and epochs:

  cnn        a CNN on x alone;
  cnn+mf     the same CNN on x and 9 more channels: the area, perimeter and Euler densities of the
             excursion sets {x >= nu} for nu in --thresholds (in units of the map's own standard
             deviation about its own mean), each smoothed by a periodic Gaussian window of radius
             --radius pixels (rapidht.MinkowskiFields in 2D, normalisation 'mean');
  mlp-mf     an MLP on the global Minkowski curves: area, perimeter and Euler characteristic of the
             excursion sets at --curve-points thresholds from -2.5 to 3.5 standard deviations
             (rapidht.minkowski_functionals on each map) -- the classical summary statistic.

Train / validation / test: simulations 0-799 / 800-899 / 900-999 (all 15 maps of a simulation in
one part). Augmentation: the 8 symmetries of the square, the maps being periodic and isotropic.
The epoch with the least validation loss is kept. Reported on the test maps: RMSE and R^2 of each
parameter in its own units.

    ~/projects/hno-porous/.venv/bin/python tools/r3_camels.py --data ~/data/camels
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import rapidht

PARAMS = ("Omega_m", "sigma_8")


def load(data: Path, size: int) -> tuple[np.ndarray, np.ndarray]:
    maps = np.load(data / "Maps_Mtot_IllustrisTNG_LH_z=0.00.npy", mmap_mode="r")
    params = np.loadtxt(data / "params_LH_IllustrisTNG.txt")[:, :2]
    n, full = maps.shape[0], maps.shape[1]
    f = full // size
    x = np.empty((n, size, size), np.float32)
    for start in range(0, n, 500):
        block = np.asarray(maps[start : start + 500], dtype=np.float64)
        block = block.reshape(-1, size, f, size, f).mean(axis=(2, 4))
        x[start : start + 500] = np.log10(block).astype(np.float32)
    return x, params[np.arange(n) // 15].astype(np.float32)


def mf_channels(x: np.ndarray, thresholds: list[float], radius: float) -> np.ndarray:
    """(n, 3 * len(thresholds), size, size): local area, perimeter, Euler densities per threshold."""
    n, size = x.shape[0], x.shape[1]
    fields = rapidht.MinkowskiFields((size, size), radii=(radius,), window="gaussian", normalisation="mean")
    out = np.empty((n, 3 * len(thresholds), size, size), np.float16)
    for i in range(n):
        m = x[i]
        z = (m - m.mean()) / m.std()
        for t, nu in enumerate(thresholds):
            out[i, 3 * t : 3 * t + 3] = fields(z >= nu)[:, 0]
    return out


def mf_curves(x: np.ndarray, points: int) -> np.ndarray:
    """(n, 3 * points): the global functionals of the excursion sets, per pixel."""
    levels = np.linspace(-2.5, 3.5, points)
    out = np.empty((x.shape[0], 3 * points), np.float32)
    area = float(x.shape[1] * x.shape[2])
    for i in range(x.shape[0]):
        m = x[i]
        z = (m - m.mean()) / m.std()
        row = []
        for nu in levels:
            f = rapidht.minkowski_functionals(z >= nu)
            row += [f["area"] / area, f["perimeter"] / area, f["euler"] / area]
        out[i] = row
    return out


class CNN(nn.Module):
    """Five stride-2 stages of two 3x3 convolutions (circular padding: the maps are periodic)."""

    def __init__(self, channels: int, width: int = 32):
        super().__init__()
        layers, c = [], channels
        for stage in range(5):
            w = width * 2 ** min(stage, 3)
            for k in range(2):
                layers += [
                    nn.Conv2d(c, w, 3, stride=2 if k == 0 and stage > 0 else 1, padding=1, padding_mode="circular"),
                    nn.BatchNorm2d(w),
                    nn.GELU(),
                ]
                c = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(c, 128), nn.GELU(), nn.Linear(128, 2))

    def forward(self, x):
        return self.head(self.body(x).mean(dim=(2, 3)))


def dihedral(x: torch.Tensor, k: int) -> torch.Tensor:
    x = torch.rot90(x, k % 4, dims=(-2, -1))
    return torch.flip(x, dims=(-1,)) if k >= 4 else x


def train(model, inputs, targets, split, epochs, seed, batch, device, image: bool):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = epochs * ((len(split["train"]) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    y = torch.as_tensor(targets, device=device)

    def predict(idx):
        model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(idx), 256):
                xb = torch.as_tensor(np.asarray(inputs[idx[s : s + 256]], np.float32), device=device)
                out.append(model(xb))
        return torch.cat(out)

    best, best_state = np.inf, None
    for _ in range(epochs):
        model.train()
        order = rng.permutation(split["train"])
        for s in range(0, len(order), batch):
            idx = order[s : s + batch]
            xb = torch.as_tensor(np.asarray(inputs[idx], np.float32), device=device)
            if image:
                xb = dihedral(xb, int(rng.integers(8)))
            loss = ((model(xb) - y[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        val = float(((predict(split["val"]) - y[split["val"]]) ** 2).mean())
        if val < best:
            best, best_state = val, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return predict(split["test"]).cpu().numpy(), best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, required=True, help="folder with the CAMELS map and parameter files")
    parser.add_argument("--size", type=int, default=128, help="maps are block-averaged to size^2")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[-0.5, 0.5, 1.5])
    parser.add_argument("--radius", type=float, default=4.0, help="Gaussian window of the local fields, pixels")
    parser.add_argument("--curve-points", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    data = args.data.expanduser()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    t0 = time.time()
    x, theta = load(data, args.size)
    sims = np.arange(len(x)) // 15
    split = {"train": np.flatnonzero(sims < 800), "val": np.flatnonzero((sims >= 800) & (sims < 900)),
             "test": np.flatnonzero(sims >= 900)}  # fmt: skip
    mu, sd = x[split["train"]].mean(), x[split["train"]].std()
    tm, ts = theta[split["train"]].mean(0), theta[split["train"]].std(0)
    targets = (theta - tm) / ts
    print(f"{len(x)} maps at {args.size}^2, log10 Mtot mean {mu:.3f} sd {sd:.3f}; {time.time() - t0:.0f} s", flush=True)

    t0 = time.time()
    local = mf_channels(x, args.thresholds, args.radius)
    curves = mf_curves(x, args.curve_points)
    # Channel-wise standardisation with the training set.
    lm = local[split["train"]].astype(np.float32).mean(axis=(0, 2, 3), keepdims=True)
    ls = local[split["train"]].astype(np.float32).std(axis=(0, 2, 3), keepdims=True) + 1e-6
    cm, cs = curves[split["train"]].mean(0), curves[split["train"]].std(0) + 1e-6
    print(f"Minkowski channels {local.shape[1]} and curves {curves.shape[1]}: {time.time() - t0:.0f} s", flush=True)

    image = ((x - mu) / sd)[:, None].astype(np.float16)
    both = np.concatenate([image, ((local.astype(np.float32) - lm) / ls).astype(np.float16)], axis=1)
    feats = ((curves - cm) / cs).astype(np.float32)
    runs = {
        "cnn": (CNN(1), image, True),
        "cnn+mf": (CNN(both.shape[1]), both, True),
        "mlp-mf": (nn.Sequential(nn.Linear(feats.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                                 nn.Linear(256, 2)), feats, False),  # fmt: skip
    }
    print(f"{'model':8} {'params':>8} {'val loss':>9} " + " ".join(f"{'RMSE ' + p:>14} {'R2 ' + p:>12}" for p in PARAMS))
    truth = theta[split["test"]]
    for name, (model, inputs, is_image) in runs.items():
        t0 = time.time()
        pred, val = train(model, inputs, targets, split, args.epochs, args.seed, args.batch, device, is_image)
        pred = pred * ts + tm
        cells = []
        for j in range(2):
            rmse = float(np.sqrt(((pred[:, j] - truth[:, j]) ** 2).mean()))
            r2 = 1.0 - ((pred[:, j] - truth[:, j]) ** 2).sum() / ((truth[:, j] - truth[:, j].mean()) ** 2).sum()
            cells.append(f"{rmse:14.4f} {r2:12.3f}")
        params = sum(p.numel() for p in model.parameters())
        print(f"{name:8} {params:8d} {val:9.4f} " + " ".join(cells) + f"   ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
