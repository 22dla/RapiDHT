#!/usr/bin/env python3
"""B-401: is the permeability anisotropy k33 / k11 ~ 3 of the dissertation (tables 8, 9) a property
of the Hanford columns or of how it was computed?

The dissertation's pipeline (MATLAB/permeability_phd, read 2026-12-01): grey volumes 320 x 320 x 500
(the 640 x 640 x 1000 data halved), voxels 93.3 x 93.3 x 250 um -- dz / dx = 2.68 --, filtered
(imgaussfilt3 sigma 1 + medfilt3 5^3, in voxels, the spacing ignored), thresholded to the laboratory
porosity, and the permeability tensor from the LBM on the 32^3 cubes (every 64 voxels) of uniform
k-means label (calculate_velocity_fields.m): Haslam's D3Q19 solver (lbm3D.m) driven along each axis
in turn, the mean velocities fitted to K = -mu/p u (Permeability3DAlter.m). Three things in it can make
k33 differ from k11 besides the rock:

  1. the cubes are cubic in voxels, so the lattice squeezes the sample 2.68 times along z;
  2. the driving along z is (dtz / dt)^2 = (dz / dx)^4 times that along x and y -- the code converts
     the force with a time step of its own per axis, though one LBM run has one time step --, and with
     its dx = Hx / NX (Hx already a cube's length) dz / dx comes out 2.15, so the factor is 21.4;
  3. the runs stop at 5000 steps, before the flow in a 32^3 cube is steady (~ L^2 / nu ~ 3e4 steps).

Methods, per column and per filter of the dissertation (none, 2D, 3D):

  A  the dissertation's, ported (tools/b401_haslam.py: Haslam's solver, its kicks, its stopping rule,
     every uniform cube, the mean velocity per driving axis, K from Permeability3DAlter with its p);
  B  the same 32^3 binary cubes, converged TRT LBM (hno-porous's scheme), the same force along every
     axis: the lattice (squeezed) sample's own anisotropy, without factors 2 and 3;
  C  physically cubic sub-volumes -- 32 voxels along x and y, 32 / 2.68 slices along z -- resampled to
     an isotropic 32^3 grid (linear in the grey values), thresholded at the volume's threshold, then
     as B: the sample's anisotropy without factors 1-3.

Filters, on the unfiltered volume, compared by C: a Gaussian of sigma 1 voxel along every axis (as
imgaussfilt3 did, the spacing ignored) against sigma 1 pixel in physical units (sigma_z = 1 / 2.68
slice), both through rapidht's LinearConvolution with normalised edges.

Reported: the diagonal of K and the ratio k33 / k11 and k33 / ((k11 + k22) / 2); for A also the
dissertation's table 8 (3D row) beside it, and the share of A's velocity that the kick drives (the
runs repeated without it). B and C are in voxel^2 of their lattices; only their ratios mean anything
here. All use --cubes randomly chosen uniform cubes (seeded), A the first --a-cubes of them.

Found on the first look (2026-12-01): the archived A is not a flow computation. The kicks are ~1e-9 in
lattice units, and Haslam's start (every population 1/19, not the equilibrium) sets off a transient
that bounce-back turns into mean velocities of ~1e-7, still there at step 5000: on six cubes the same
runs without any kick give the same velocities to 0.2 %. K from them is noise, and table 8 cannot have
come from this code as archived.

    ~/projects/hno-porous/.venv/bin/python tools/b401_anisotropy.py --phd ".../MATLAB/permeability_phd"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b401_haslam import haslam, trt_tensor

import rapidht

CORES = {"C6197A": 0.178, "C6203A": 0.300}  # laboratory porosity (dissertation, table 7)
P_AUTHOR = {"C6197A": 0.3, "C6203A": 0.55}  # Permeability3DAlter.m, the "pressure" per column
TABLE8_3D = {"C6197A": (8.13, 9.56, 23.82), "C6203A": (8.68, 13.07, 29.72)}  # diag, 3D-filtered, D
DZ_DX = 2.5e-2 / 9.3e-3  # table 7
CUBE, STEP = 32, 64


def threshold_by_porosity(v: np.ndarray, porosity: float, tol: float = 1e-3, max_iter: int = 25) -> float:
    """threshold_segmentation_by_porosity.m: solid = v >= t, bisection on t."""
    lo, hi = float(v.min()), float(v.max())
    t = 0.5 * (lo + hi)
    for _ in range(max_iter):
        t = 0.5 * (lo + hi)
        phi = 1.0 - float((v >= t).mean())
        if abs(phi - porosity) < tol:
            break
        if phi < porosity:
            lo = t
        else:
            hi = t
    return t


def uniform_cubes(label: np.ndarray) -> list[tuple[int, int, int]]:
    nx, ny, nz = label.shape
    out = []
    for x in range(0, nx - CUBE + 1, STEP):
        for y in range(0, ny - CUBE + 1, STEP):
            for z in range(0, nz - CUBE + 1, STEP):
                c = label[x : x + CUBE, y : y + CUBE, z : z + CUBE]
                if (c == c.flat[0]).all():
                    out.append((x, y, z))
    return out


def author_kicks(shape: tuple[int, int, int]) -> np.ndarray:
    """deltaU for x, y, z as calculate_velocity_fields.m computes it (0.5 of its fx, fy, fz)."""
    nx_all, _, nz_all = shape
    hx = 4.76e-2 * (CUBE / nx_all)
    hz = 25e-2 * (CUBE / nz_all)
    rho, mu = 998.0, 1.002e-3
    nu_p = mu / rho
    dx, dz = hx / nx_all, hz / nz_all  # sic: the cube's length over the volume's voxel count
    nu_lb = (1.0 / 3.0) * (1.0 / 1.6667 - 0.5)
    dt, dtz = nu_lb * dx**2 / nu_p, nu_lb * dz**2 / nu_p
    dpdx = 1.50e-3 / hx
    fx = dpdx * dt**2 / (rho * dx)
    fz = dpdx * dtz**2 / (rho * dx)
    return 0.5 * np.array([[fx, 0, 0], [0, fx, 0], [0, 0, fz]])


def author_tensor(u: np.ndarray, p: float) -> np.ndarray:
    """Permeability3DAlter.m / CalculateTensor1: least squares for the symmetric K, then to darcy."""
    mu = 1.002e-3
    a = np.zeros((9, 6))
    rows = [(0, 0), (1, 1), (2, 2), (3, 1), (4, 3), (5, 4), (6, 2), (7, 4), (8, 5)]
    for r, c in rows:
        a[r, c] = p
    b = u.reshape(9)  # [ux; uy; uz], each the velocity vector for one driving axis
    k = np.linalg.lstsq(-(1.0 / mu) * a, b, rcond=None)[0]
    kk = np.array([[k[0], k[1], k[2]], [k[1], k[3], k[4]], [k[2], k[4], k[5]]])
    return kk * 1e12 / 0.9869


def isotropic_cube(grey: np.ndarray, x: int, y: int, z: int, t: float) -> np.ndarray | None:
    """A physically cubic block (32 dx along z too) resampled to 32^3; True = pore."""
    span = CUBE / DZ_DX  # slices
    zs = z + (np.arange(CUBE) + 0.5) * span / CUBE - 0.5
    if zs[-1] >= grey.shape[2] - 1:
        return None
    z0 = np.floor(zs).astype(int)
    w = (zs - z0)[None, None, :]
    block = grey[x : x + CUBE, y : y + CUBE, :]
    vals = (1 - w) * block[:, :, z0] + w * block[:, :, z0 + 1]
    return vals < t


def ratios(k: np.ndarray) -> tuple[float, float]:
    d = np.abs(np.diag(k))
    return d[2] / d[0], d[2] / (0.5 * (d[0] + d[1]))


def gaussian(grey: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    """sigma 1 in the unit of `spacing`, normalised edges (x, y, z order -> numpy is the same here)."""
    k = rapidht.gaussian_kernel(3, 1.0, spacing=spacing, truncate=2.0)
    return rapidht.LinearConvolution(grey.shape, k, edges="normalized", dtype=np.float32)(grey.astype(np.float32))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--phd", type=Path, required=True, help="MATLAB/permeability_phd of the dissertation's code")
    parser.add_argument("--cubes", type=int, default=24, help="uniform cubes per volume for B and C")
    parser.add_argument("--seed", type=int, default=11, help="which cubes B and C take")
    parser.add_argument("--a-cubes", type=int, default=8, help="uniform cubes for A (the slow float64 port)")
    args = parser.parse_args()
    args.phd = args.phd.expanduser()
    rng = np.random.default_rng(args.seed)

    print(f"dz/dx = {DZ_DX:.3f}; A: all uniform 32^3 cubes; B, C: {args.cubes} of them (seed {args.seed})")
    head = f"{'column':7} {'filter':9} {'method':7} {'k11':>10} {'k22':>10} {'k33':>10} {'k33/k11':>8} {'k33/kxy':>8}"
    print(head)
    for core, porosity in CORES.items():
        label = h5py.File(args.phd / "labels" / "kmeans" / f"{core}_3D.h5", "r")["label"][:].transpose(2, 1, 0)
        cubes = uniform_cubes(label)
        chosen = [cubes[i] for i in sorted(rng.choice(len(cubes), size=min(args.cubes, len(cubes)), replace=False))]
        volumes = {}
        for mode in ("none", "2D", "3D"):
            raw = h5py.File(args.phd / "labels" / "kmeans" / f"{core}_{mode}.h5", "r")["raw"][:]
            volumes[mode] = raw.transpose(2, 1, 0).astype(np.float32)  # (x, y, z), as MATLAB's
        volumes["gauss-vox"] = gaussian(volumes["none"], (1.0, 1.0, 1.0))
        volumes["gauss-phys"] = gaussian(volumes["none"], (1.0, 1.0, DZ_DX))

        for mode, grey in volumes.items():
            t = threshold_by_porosity(grey, porosity)
            solid = grey >= t
            rows = []
            if mode in ("none", "2D", "3D") and args.a_cubes > 0:
                bound = np.stack([solid[x : x + CUBE, y : y + CUBE, z : z + CUBE] for x, y, z in chosen[: args.a_cubes]])
                kicks = author_kicks(grey.shape)
                u = np.stack([haslam(bound, tuple(kicks[a]))[0].mean(0) for a in range(3)])
                # The same runs without any kick: the start-up transient alone.
                u0 = haslam(bound, (0.0, 0.0, 0.0))[0].mean(0)
                ka = author_tensor(u, P_AUTHOR[core])
                rows.append(("A", np.diag(ka), ratios(ka)))
                driven = np.array([abs(u[a, a] - u0[a]) for a in range(3)])
                print(f"{core:7} {mode:9} A: velocity along the kick, x y z {np.diag(u)}; the same without a kick"
                      f" {u0}; |driven part| / |total| = {np.round(driven / np.abs(np.diag(u)), 4)}", flush=True)
            if mode in ("none", "2D", "3D"):
                pores = np.stack([~solid[x : x + CUBE, y : y + CUBE, z : z + CUBE] for x, y, z in chosen])
                info: list = []
                kb = trt_tensor(pores, info=info).mean(0)
                print(f"{core:7} {mode:9} B: steps per axis {[i[1] for i in info]}, cubes not converged on their own"
                      f" scale {[i[2] for i in info]} of {len(pores)}", flush=True)
                rows.append(("B", np.diag(kb), ratios(kb)))
            iso = [isotropic_cube(grey, x, y, z, t) for x, y, z in chosen]
            iso = np.stack([c for c in iso if c is not None])
            info = []
            kc = trt_tensor(iso, info=info).mean(0)
            print(f"{core:7} {mode:9} C: steps per axis {[i[1] for i in info]}, cubes not converged on their own"
                  f" scale {[i[2] for i in info]} of {len(iso)}", flush=True)
            rows.append(("C", np.diag(kc), ratios(kc)))
            for method, d, (r1, r2) in rows:
                print(f"{core:7} {mode:9} {method:7} {d[0]:10.4g} {d[1]:10.4g} {d[2]:10.4g} {r1:8.2f} {r2:8.2f}", flush=True)
            if mode == "3D" and args.a_cubes > 0:
                d = TABLE8_3D[core]
                print(f"{core:7} {mode:9} {'table 8':7} {d[0]:10.4g} {d[1]:10.4g} {d[2]:10.4g} "
                      f"{d[2] / d[0]:8.2f} {d[2] / (0.5 * (d[0] + d[1])):8.2f}", flush=True)
    print("A in darcy as the dissertation scales it (sign as computed); B, C in voxel^2 of their lattices.")


if __name__ == "__main__":
    main()
