"""B-401: a faithful port of the dissertation's LBM solver, MATLAB/permeability/lbm3D.m.

Iain Haslam's D3Q19 MATLAB LBM as the dissertation used it: populations started at density / 19
each, BGK with omega = 1.6667 and the quadratic equilibrium, bounce-back on solid nodes by swapping
the populations captured after streaming, periodic in every direction, and the flow driven not by a
body force but by adding deltaU to the velocity of the first plane along the driving axis before the
equilibrium is formed, every step. It stops after 5000 steps, or earlier when the mean x-velocity
changes by less than 1e-10 (relative) in a step -- the x-velocity even when driving along y or z --
but never before 100. The result is the mean of UX, UY, UZ over the fluid nodes, taken from the last
step's macroscopic fields (the inlet kick included). Below 10 % porosity it returns eps along the
driving axis instead of running.

Batched over cubes of one shape, in float64: the dissertation's kicks are ~1e-9 in lattice units,
under float32's resolution next to populations of ~1/19. Each cube stops on its own criterion, as a
separate MATLAB call would. Axis order: MATLAB's (x, y, z) are dims 1, 2, 3 of BOUND; here a batch is
(B, X, Y, Z) with the same meaning.
"""

from __future__ import annotations

import numpy as np
import torch

# MATLAB index -> velocity (dx, dy, dz) as lbm3D.m streams it: F(:,:,:,2) = F(:,:,[nz 1:nz-1],2) moves
# population 2 one node towards +z, and so on.
VELOCITIES = {
    1: (0, 0, 0),
    2: (0, 0, 1), 3: (0, 0, -1), 4: (0, 1, 0), 5: (0, -1, 0), 6: (1, 0, 0), 7: (-1, 0, 0),
    8: (1, 1, 0), 9: (1, -1, 0), 10: (-1, 1, 0), 11: (-1, -1, 0),
    12: (1, 0, 1), 13: (1, 0, -1), 14: (-1, 0, 1), 15: (-1, 0, -1),
    16: (0, 1, 1), 17: (0, 1, -1), 18: (0, -1, 1), 19: (0, -1, -1),
}  # fmt: skip
# REFLECTED in lbm3D.m: the population written back into each one at a solid node.
REFLECT = {2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6, 8: 11, 9: 10, 10: 9, 11: 8,
           12: 15, 13: 14, 14: 13, 15: 12, 16: 19, 17: 18, 18: 17, 19: 16}  # fmt: skip


def haslam(bound: np.ndarray, delta_u: tuple[float, float, float], device=None, max_steps: int = 5000):
    """Mean (UX, UY, UZ) over the fluid of each cube: bound (B, X, Y, Z), True = solid."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    kw = {"device": device, "dtype": torch.float64}
    solid = torch.as_tensor(np.asarray(bound, dtype=bool), device=device)
    batch = solid.shape[0]
    porosity = 1.0 - solid.flatten(1).double().mean(1)  # Porosity(BOUND) = 1 - nnz / numel
    fluid = ~solid
    active = fluid.flatten(1).double().sum(1)

    omega, t1, t2, t3 = 1.6667, 1.0 / 3.0, 1.0 / 18.0, 1.0 / 36.0
    weight = {1: t1, **{i: t2 for i in range(2, 8)}, **{i: t3 for i in range(8, 20)}}
    e = {i: torch.tensor(v, **kw) for i, v in VELOCITIES.items()}
    f = torch.full((19, *solid.shape), 1.0 / 19.0, **kw)  # repmat(density/19, ...)
    kick = torch.tensor(delta_u, **kw)

    running = torch.ones(batch, dtype=torch.bool, device=device)
    avu = torch.ones(batch, **kw)
    steps = torch.zeros(batch, dtype=torch.long, device=device)
    result = torch.zeros(batch, 3, **kw)
    for ts in range(max_steps):
        # Propagate.
        f = torch.stack([torch.roll(f[i - 1], VELOCITIES[i], dims=(1, 2, 3)) for i in range(1, 20)])
        bounced = {i: f[i - 1].clone() for i in REFLECT}  # F(TO_REFLECT), at every node; used at solids
        density = f.sum(0)
        u = torch.stack(
            [sum(e[i][a] * f[i - 1] for i in range(2, 20)) / density for a in range(3)]
        )  # UX, UY, UZ = momentum / density
        u[0, :, 0, :, :] += kick[0]  # UX(1,:,:) += deltaU(1)
        u[1, :, :, 0, :] += kick[1]
        u[2, :, :, :, 0] += kick[2]
        u = u * fluid
        density = density * fluid
        usq = (u * u).sum(0)
        feq = []
        for i in range(1, 20):
            eu = sum(e[i][a] * u[a] for a in range(3))
            feq.append(weight[i] * density * (1 + 3 * eu + 4.5 * eu * eu - 1.5 * usq))
        f = omega * torch.stack(feq) + (1 - omega) * f
        for i, j in REFLECT.items():  # F(REFLECTED) = BOUNCEDBACK at the solid nodes
            f[j - 1] = torch.where(solid, bounced[i], f[j - 1])

        prev = avu
        avu = u[0].flatten(1).sum(1) / active
        mean_u = torch.stack([(u[a] * fluid).flatten(1).sum(1) / active for a in range(3)], 1)
        # Cubes still running take this step's result; a cube stops after the step where its test fails.
        result = torch.where(running[:, None], mean_u, result)
        steps = torch.where(running, torch.full_like(steps, ts + 1), steps)
        change = (prev - avu).abs() / avu.abs()
        go_on = ((ts + 1) < 100) | (((ts + 1) < max_steps) & (change > 1e-10))
        running = running & go_on
        if not bool(running.any()):
            break

    # Porosity(BOUND) < 0.1: eps along the driving axis, no run.
    low = porosity < 0.1
    if bool(low.any()):
        drive = int(np.argmax(np.asarray(delta_u) > 0))
        fill = torch.zeros(3, **kw)
        fill[drive] = np.finfo(float).eps
        result[low] = fill
    return result.cpu().numpy(), steps.cpu().numpy()


def _trt_step(f, e, w, opp, shifts, from_solid, solid, fluid_f, source, half_g, om_p: float, om_m: float):
    """One TRT step of a batch (Q, B, X, Y, Z); compiled by trt_tensor."""
    rho = f.sum(0)
    u = (torch.einsum("qd,qbxyz->dbxyz", e, f) + half_g) * fluid_f
    feq = w * (rho + 3.0 * torch.einsum("qd,dbxyz->qbxyz", e, u))
    fo, eo = f[opp], feq[opp]
    post = f - om_p * (0.5 * (f + fo) - 0.5 * (feq + eo)) - om_m * (0.5 * (f - fo) - 0.5 * (feq - eo))
    post = post + source * fluid_f
    streamed = torch.stack([torch.roll(post[i], shifts[i], dims=(1, 2, 3)) for i in range(len(shifts))])
    new = torch.where(from_solid, post[opp], streamed)
    return torch.where(solid.unsqueeze(0), torch.zeros_like(new), new)


_compiled_step = None


def trt_tensor(chi: np.ndarray, g: float = 1e-5, nu: float = 1.0 / 6.0, tol: float = 1e-5,
               check_every: int = 500, max_steps: int = 60_000, device=None, info: list | None = None):
    """Converged permeability tensors of a batch of cubes, voxel^2: chi (B, X, Y, Z), True = pore.

    hno-porous's StokesLBM (TRT, Lambda = 3/16, halfway bounce-back, Guo body force, linear Stokes
    equilibrium, deviations from rest in float32, the mean of two steps at the end) with a batch
    dimension, the step fused by torch.compile (4.5 times faster than eager on 24 cubes of 32^3).
    The batch stops when every cube's Darcy velocity changes per check by less than tol times the
    batch's largest one -- a cube with next to no flow (no path across it) would never meet a
    criterion relative to its own velocity, and once held a batch to 200 000 steps -- or at
    max_steps. K[b, :, j] = nu <u> / g with the force along axis j. If `info` is given, it receives
    (axis, steps, cubes whose own relative change was still above tol) per axis.
    """
    global _compiled_step
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path.home() / "projects" / "hno-porous" / "src"))
    from hno_porous.lbm import OPP, E, W, taus

    if _compiled_step is None:
        _compiled_step = torch.compile(_trt_step)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    kw = {"device": device, "dtype": torch.float32}
    fluid = torch.as_tensor(np.asarray(chi, dtype=bool), device=device)
    solid = ~fluid
    fluid_f = fluid.to(torch.float32)
    q = len(E)
    shifts = tuple(tuple(int(c) for c in v) for v in E)
    from_solid = torch.stack([torch.roll(solid, s, dims=(1, 2, 3)) for s in shifts])
    e = torch.as_tensor(E, **kw)
    w = torch.as_tensor(W, **kw).view(q, 1, 1, 1, 1)
    opp = torch.as_tensor(OPP, device=device)
    tau_p, tau_m = taus(nu)
    om_p, om_m = 1.0 / tau_p, 1.0 / tau_m
    out = np.zeros((fluid.shape[0], 3, 3))
    for axis in range(3):
        gvec = torch.zeros(3, **kw)
        gvec[axis] = g
        half_g = 0.5 * gvec.view(3, 1, 1, 1, 1)
        source = ((1.0 - 0.5 * om_m) * 3.0 * torch.as_tensor(W, **kw) * (e @ gvec)).view(q, 1, 1, 1, 1)
        f = torch.zeros(q, *fluid.shape, **kw)
        args = (e, w, opp, shifts, from_solid, solid, fluid_f, source, half_g, om_p, om_m)

        def darcy(f):
            return ((torch.einsum("qd,qbxyz->dbxyz", e, f) + half_g) * fluid_f).mean(dim=(2, 3, 4))

        prev, change, cur, steps = None, None, None, 0
        with torch.no_grad():
            while steps < max_steps:
                for _ in range(check_every):
                    f = _compiled_step(f, *args)
                steps += check_every
                cur = darcy(f)[axis]
                change = (cur - prev).abs() if prev is not None else None
                if change is not None and bool((change <= tol * cur.abs().max()).all()):
                    break
                prev = cur
            if info is not None:
                own = int((change > tol * cur.abs()).sum()) if change is not None else len(cur)
                info.append((axis, steps, own))
            u0 = darcy(f)
            f = _compiled_step(f, *args)
            ud = 0.5 * (u0 + darcy(f))  # (3, B): the mean of two steps
        out[:, :, axis] = (nu * ud / g).T.double().cpu().numpy()
    return out
