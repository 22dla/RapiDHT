#!/usr/bin/env python3
"""B-302: three-class segmentation of the dissertation's synthetic samples by Minkowski-functional
fields, redone: standardised features, GMM fitted on a subsample and applied to the whole volume, K
chosen by BIC -- against k-means++ on the same features and the true masks.

Data: the 120 samples of the dissertation (MATLAB/final/GeneratedCores/128x128x128complex2 of its
archive): SampleN.raw, a binary 128^3 volume (1 = solid), and SampleNmask.raw, its three layers
(classes 1-3) of equal porosity (~0.27) and different structure -- so the volume fraction carries no
class information, the surface, curvature and Euler characteristic do.

Features: rapidht.MinkowskiFields of the solid with Gaussian windows of radius --radii (8, 16, 32:
the best of (4, 8, 16), (8, 16, 32) and (16, 24, 32) on samples 1-3 for gmm3; scored on 11-120), normalised
by the window weight (densities per voxel), 4 functionals x len(radii) scales, each standardised to
zero mean and unit variance over the volume. Methods, each fitted on --subsample random voxels and
applied to all:

  gmm3       GaussianMixture, 3 components, full covariances;
  kmeans3    KMeans (k-means++), 3 clusters;
  gmm-bic    GaussianMixture with K in 2..6, the K of least BIC.

The 3-cluster results are matched to the mask's classes one to one (Hungarian, on the overlaps);
gmm-bic's clusters each go to the class they overlap most. Scores: the usual MeanIoU (the mean over
classes of each class's IoU) and the dissertation's (intersections summed over unions summed,
CalculateMeanIoU.m). B-301 recomputed the dissertation's own saved segmentations: GMM 0.597 +- 0.128,
k-means 0.712 +- 0.153 (usual MeanIoU, mean +- SD).

    ~/projects/hno-porous/.venv/bin/python tools/b302_segmentation.py --final ".../MATLAB/final"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

import rapidht

N = 128
CLASSES = (1, 2, 3)


def features(solid: np.ndarray, radii: tuple[float, ...]) -> np.ndarray:
    """(voxels, 4 * len(radii)), standardised."""
    fields = rapidht.MinkowskiFields(solid.shape, radii, window="gaussian", normalisation="mean")(solid)
    x = fields.reshape(4 * len(radii), -1).T.astype(np.float64)
    sd = x.std(axis=0)
    keep = sd > 0
    return (x[:, keep] - x[:, keep].mean(axis=0)) / sd[keep]


def overlaps(mask: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """(k clusters, 3 classes) voxel counts."""
    c = np.zeros((k, len(CLASSES)), dtype=np.int64)
    np.add.at(c, (labels, mask - 1), 1)
    return c


def match_one_to_one(mask, labels, k):
    rows, cols = linear_sum_assignment(-overlaps(mask, labels, k))
    lut = np.zeros(k, dtype=np.uint8)
    lut[rows] = np.array(CLASSES)[cols]
    return lut[labels]


def match_majority(mask, labels, k):
    lut = np.array(CLASSES, dtype=np.uint8)[overlaps(mask, labels, k).argmax(axis=1)]
    return lut[labels]


def mean_iou(mask, pred):
    return float(np.mean([((mask == c) & (pred == c)).sum() / ((mask == c) | (pred == c)).sum() for c in CLASSES]))


def pooled_iou(mask, pred):
    return sum(int(((mask == c) & (pred == c)).sum()) for c in CLASSES) / sum(
        int(((mask == c) | (pred == c)).sum()) for c in CLASSES
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--final", type=Path, required=True, help="MATLAB/final of the dissertation's code")
    parser.add_argument("--radii", type=float, nargs="+", default=[8.0, 16.0, 32.0])
    parser.add_argument("--subsample", type=int, default=20000)
    parser.add_argument("--first", type=int, default=1, help="first sample to score (the radii were chosen on 1-3)")
    parser.add_argument("--samples", type=int, default=120, help="last sample to score")
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    data = args.final.expanduser() / "GeneratedCores" / "128x128x128complex2"
    rng = np.random.default_rng(args.seed)
    radii = tuple(args.radii)

    scores: dict[str, list[tuple[float, float]]] = {"gmm3": [], "kmeans3": [], "gmm-bic": []}
    chosen_k = []
    for n in range(args.first, args.samples + 1):
        solid = np.fromfile(data / f"Sample{n}.raw", dtype=np.uint8).reshape(N, N, N) != 0
        mask = np.fromfile(data / f"Sample{n}mask.raw", dtype=np.uint8).reshape(N, N, N).ravel()
        x = features(solid, radii)
        sub = x[rng.choice(len(x), size=args.subsample, replace=False)]
        state = int(rng.integers(1 << 31))

        gmm = GaussianMixture(3, covariance_type="full", random_state=state).fit(sub)
        km = KMeans(3, init="k-means++", n_init=4, random_state=state).fit(sub)
        fits = {k: GaussianMixture(k, covariance_type="full", random_state=state).fit(sub) for k in range(2, 7)}
        k_best = min(fits, key=lambda k: fits[k].bic(sub))
        chosen_k.append(k_best)

        for name, labels, k, match in (
            ("gmm3", gmm.predict(x), 3, match_one_to_one),
            ("kmeans3", km.predict(x), 3, match_one_to_one),
            ("gmm-bic", fits[k_best].predict(x), k_best, match_majority),
        ):
            pred = match(mask, labels, k)
            scores[name].append((mean_iou(mask, pred), pooled_iou(mask, pred)))
        if (n - args.first + 1) % 20 == 0:
            print(f"  {n} samples done", flush=True)

    print(f"samples {args.first}-{args.samples}; features: 4 Minkowski functionals x Gaussian windows {radii}, standardised;")
    print(f"fitted on {args.subsample} voxels, applied to all {N}^3. MeanIoU, mean +- SD (median) over the samples")
    print(f"{'method':9} {'usual MeanIoU':>24} {'dissertation pooled':>24}")
    for name, s in scores.items():
        a = np.array(s)
        cells = [f"{a[:, i].mean():.3f} +- {a[:, i].std(ddof=1):.3f} ({np.median(a[:, i]):.3f})" for i in range(2)]
        print(f"{name:9} {cells[0]:>24} {cells[1]:>24}")
    ks, counts = np.unique(chosen_k, return_counts=True)
    print("K chosen by BIC: " + ", ".join(f"{k}: {c}" for k, c in zip(ks, counts)) + " (true: 3)")


if __name__ == "__main__":
    main()
