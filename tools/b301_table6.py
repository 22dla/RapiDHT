#!/usr/bin/env python3
"""B-301: table 6 of the dissertation (MeanIoU of k-means++, GMM and 3D U-Net segmentations of the
120 synthetic samples) recomputed from its sources.

Sources, in the dissertation's code archive (MATLAB/final/GeneratedCores):

  Статистика.xlsx               the sheet table 6 was copied from: per-sample MeanIoU in columns G
                                (headed GMM), H (headed kmeans) and J (3D U-Net, samples 11-120),
                                mean, median and "std" above them;
  128x128x128complex2/          per sample: the true three-class mask (SampleNmask.raw), and saved
                                segmentations, SampleN<method>[окно<window>шаг<step>].raw, uint8 128^3.

The script prints, for each column, the statistics as the sheet's formulas compute them and as they
should be, and the MeanIoU of every saved segmentation recomputed against its mask -- with the
dissertation's definition (CalculateMeanIoU.m: the intersections of all classes summed over the
unions summed, which for a full labelling is accuracy / (2 - accuracy)) and with the usual one (the
mean over classes of each class's IoU) -- and how each matches the sheet's columns.

Result (2026-12-01):
  - the "std" row is =VAR.S(...), a variance: the standard deviations are 0.138 (G), 0.047 (H) and
    0.064 (J), not 0.019, 0.002 and 0.004;
  - column G is the GMM segmentation with a 32-voxel window and step 8 (gmmокно32шаг8): 119 of 120
    samples to machine precision; sample 4 differs (its file was rewritten later -- Segmentation.m
    still has a "k = 4" in its loop). Table 6 gives these figures (0.598) to k-means++ and the column
    H figures (0.793) to GMM: the methods are swapped;
  - column H matches no saved segmentation (the nearest, kmeansокно32шаг8, has mean 0.733 and
    correlation 0.69), and 110 of its 120 values have two decimals: typed in, not computed.

Only the standard library and numpy.

    python3 tools/b301_table6.py --final "~/Documents/career/phd/НИР общее/MATLAB/final"
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
SAMPLES = range(1, 121)
VARIANTS = ["kmeans", "gmm", "kmeansокно32шаг8", "gmmокно32шаг8", "kmeansокно64шаг8", "GMMокно64шаг8"]


def read_sheet(path: Path) -> tuple[dict[str, object], dict[str, str]]:
    """Values and formulas of the first sheet, by cell reference (an .xlsx is a zip of XML)."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ElementTree.fromstring(z.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")) for si in root.findall("m:si", NS)]
        root = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
    values, formulas = {}, {}
    for c in root.iter(f"{{{NS['m']}}}c"):
        ref = c.get("r")
        f = c.find("m:f", NS)
        v = c.find("m:v", NS)
        if f is not None and f.text:
            formulas[ref] = "=" + f.text
        if v is None:
            continue
        values[ref] = shared[int(v.text)] if c.get("t") == "s" else float(v.text)
    return values, formulas


def column(values: dict, col: str) -> np.ndarray:
    return np.array([values.get(f"{col}{r}", np.nan) for r in range(15, 135)], float)


def pooled_iou(mask: np.ndarray, pred: np.ndarray, classes=(1, 2, 3)) -> float:
    """CalculateMeanIoU.m: sum of intersections over sum of unions."""
    inter = sum(int(((mask == c) & (pred == c)).sum()) for c in classes)
    union = sum(int(((mask == c) | (pred == c)).sum()) for c in classes)
    return inter / union


def class_mean_iou(mask: np.ndarray, pred: np.ndarray, classes=(1, 2, 3)) -> float:
    ious = []
    for c in classes:
        union = int(((mask == c) | (pred == c)).sum())
        ious.append(int(((mask == c) & (pred == c)).sum()) / union if union else 1.0)
    return float(np.mean(ious))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--final", type=Path, required=True, help="MATLAB/final of the dissertation's code")
    args = parser.parse_args()
    root = args.final.expanduser() / "GeneratedCores"
    values, formulas = read_sheet(root / "Статистика.xlsx")

    print("Table 6 sheet: the statistics rows as computed by its formulas and as they should be")
    print(f"{'col':3} {'header':9} {'n':>4} {'mean':>7} {'median':>7} {'sheet std':>9} {'formula':22} {'sd':>7} {'2-dec':>5}")
    cols = {}
    for col in "GHJ":
        a = column(values, col)
        a = a[~np.isnan(a)]
        cols[col] = column(values, col)
        two = int(np.sum(np.isclose(a, np.round(a, 2), atol=1e-12)))
        print(f"{col:3} {values.get(f'{col}8')!s:9} {len(a):4} {a.mean():7.4f} {np.median(a):7.4f} "
              f"{values.get(f'{col}12', float('nan')):9.4f} {formulas.get(f'{col}12', ''):22} {a.std(ddof=1):7.4f} {two:5}")

    data = root / "128x128x128complex2"
    load = lambda name: np.fromfile(data / name, dtype=np.uint8)
    print("\nSaved segmentations against their masks (all 120 samples)")
    print(f"{'file suffix':20} {'pooled':>7} {'sd':>6} {'class-mean':>10} {'sd':>6} {'corr G':>7} {'n = G':>6} {'corr H':>7}")
    for v in VARIANTS:
        pooled, mean = [], []
        for n in SAMPLES:
            mask, pred = load(f"Sample{n}mask.raw"), load(f"Sample{n}{v}.raw")
            pooled.append(pooled_iou(mask, pred))
            mean.append(class_mean_iou(mask, pred))
        p, m = np.array(pooled), np.array(mean)
        same = int(np.sum(np.abs(p - cols["G"]) < 1e-9))
        print(f"{v:20} {p.mean():7.4f} {p.std(ddof=1):6.4f} {m.mean():10.4f} {m.std(ddof=1):6.4f} "
              f"{np.corrcoef(p, cols['G'])[0, 1]:+7.3f} {same:6} {np.corrcoef(p, cols['H'])[0, 1]:+7.3f}")
        if same > 100:
            off = [n for n, x, g in zip(SAMPLES, p, cols["G"]) if abs(x - g) >= 1e-9]
            print(f"{'':20} column G is this one; samples that differ: {off}")
    print("\nTable 6 of the dissertation: k-means++ 0.598 / 0.589 / 0.019, GMM 0.793 / 0.800 / 0.002, "
          "3D U-Net 0.782 / 0.801 / 0.004 (mean / median / 'SD').")


if __name__ == "__main__":
    main()
