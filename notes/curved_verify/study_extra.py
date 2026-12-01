"""Further checks.

A. Varying curvature: wavy circle r = 1 + eps cos(k theta) (the closed analogue of the Gabor / Mexican-hat bends),
   uniform tangential slip and a varying slip, against the dislocation integral; even, jittered, graded meshes.
B. Open-fault analogue: a smooth compact slip bump on part of a circle (zero slip elsewhere = an arc fault with
   smoothly tapered slip).
C. Solved slip off the boundary: Kirsch hole, stress on a ring at r = 1.3 vs the full Kirsch field (jittered and
   alternating meshes, where the boundary hoop stress is first order).
D. Curved thrust meeting a free surface (triple junction), uniform slip: Richardson self-convergence of surface
   displacement and stress at probes, global vs auto.

Run: PYTHONPATH=<worktree> conda run -n bemcs python study_extra.py
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from common import (MU, NU, Curve, circle, els_from_points, mid_params, node_params, plain_values, polygon,  # noqa: E402
                    quiet, solve, stress_at, tractions)
import bemcs  # noqa: E402

RES = {}


def wavy(eps=0.08, k=6):
    r = lambda t: 1 + eps * np.cos(k * t)  # noqa: E731
    return Curve(lambda t: r(t) * np.cos(np.pi / 2 - t), lambda t: r(t) * np.sin(np.pi / 2 - t))


def prescribed_run(curve, slip, N, kind, frame, values, ref, ring, ring_ref, seed=0):
    th = node_params(curve, N, kind, seed=seed)
    els = els_from_points(polygon(curve, th))
    v = plain_values(curve, slip, els, th)
    if values == "chord":
        v = bemcs.chord_slip(els, v)
    mesh = C.fault_mesh(els, v, frame)
    x = solve(mesh)
    rt, rn = ref.traction_on(mid_params(curve, th))
    sc = max(np.abs(rt).max(), np.abs(rn).max())
    o = {}
    for mode in ("point", "mean"):
        tau, sig = tractions(mesh, x, mode=mode)
        o[mode] = [float(np.abs(tau - rt).max() / sc), float(np.abs(sig - rn).max() / sc)]
    f = stress_at(mesh, x, ring[:, 0], ring[:, 1])
    o["ring"] = float(np.abs(np.array([f["sxx"], f["syy"], f["sxy"]]) - ring_ref).max() / sc)
    h = np.asarray(els.lengths)
    o["alpha_max"] = float((h * np.abs(curve.kappa_at(mid_params(curve, th)))).max())
    return o


def part_a_b():
    C.calibrate()
    cases = {
        "wavy_rot": (wavy(), lambda t: (np.ones_like(t), 0 * t)),
        "wavy_open": (wavy(), lambda t: (0 * t, np.ones_like(t))),
        "wavy_var": (wavy(), lambda t: (1 + 0.5 * np.cos(t), 0.2 * np.sin(2 * t))),
        "wavy12_rot": (wavy(0.04, 12), lambda t: (np.ones_like(t), 0 * t)),
        # B: bump of tangential slip on |theta - pi| < 1 (an open arc with smooth taper)
        "arc_bump": (circle(), lambda t: (np.where(np.abs(np.mod(t, 2 * np.pi) - np.pi) < 1,
                                                   np.cos(np.pi * (np.mod(t, 2 * np.pi) - np.pi) / 2) ** 4, 0.0),
                                          0 * t)),
    }
    only = os.environ.get("ONLY")
    for name, (curve, slip) in cases.items():
        if only and name != only:
            continue
        ref = C.Reference(curve, slip, n=2 ** 14)
        th = 2 * np.pi * np.arange(48) / 48
        ring = np.r_[0.75 * curve.points(th), 1.3 * curve.points(th)]
        ring_ref = ref.stress_off(ring[:, 0], ring[:, 1])
        for kind in ("even", "graded", "jitter"):
            for frame in ("global", "auto"):
                for values in ("plain", "chord"):
                    key = f"{name}|{kind}|{frame}|{values}"
                    RES[key] = {N: prescribed_run(curve, slip, N, kind, frame, values, ref, ring, ring_ref)
                                for N in (32, 64, 128, 256, 512)}
                    print(key, " ".join(f"{o['point'][0]:.1e}/{o['point'][1]:.1e}/{o['mean'][1]:.1e}/{o['ring']:.1e}"
                                        for o in RES[key].values()), flush=True)


def kirsch_y(X, Y, S=1.0, a=1.0):
    """Kirsch field for remote uniaxial S along y (hole radius a): (sxx, syy, sxy)."""
    r, th = np.hypot(X, Y), np.arctan2(Y, X)
    c2, s2 = -np.cos(2 * th), -np.sin(2 * th)  # load along y: theta -> theta - pi/2
    q = (a / r) ** 2
    srr = S / 2 * (1 - q) + S / 2 * (1 - 4 * q + 3 * q * q) * c2
    stt = S / 2 * (1 + q) - S / 2 * (1 + 3 * q * q) * c2
    srt = -S / 2 * (1 + 2 * q - 3 * q * q) * s2
    c, s = np.cos(th), np.sin(th)
    sxx = srr * c * c + stt * s * s - 2 * srt * s * c
    syy = srr * s * s + stt * c * c + 2 * srt * s * c
    sxy = (srr - stt) * s * c + srt * (c * c - s * s)
    return np.array([sxx, syy, sxy])


def part_c():
    c = circle()
    th = 2 * np.pi * np.arange(64) / 64 + 0.05
    X, Y = 1.3 * np.cos(th), 1.3 * np.sin(th)
    ex = kirsch_y(X, Y)
    bg = bemcs.uniform_background((0.0, 1.0, 0.0), geometry="planestrain", mu=MU, nu=NU)
    for kind in ("even", "jitter", "alt", "step"):
        errs = []
        for N in (32, 64, 128, 256, 512):
            els = els_from_points(polygon(c, node_params(c, N, kind)))
            mesh = bemcs.Mesh(els, bc_type=np.full((N, 2), "t"), bc_value=np.zeros((N, 2)), mu_minus=MU, mu_plus=MU,
                              basis={"slip": "hat"})
            x = quiet(bemcs.solve, mesh, geometry="planestrain", mu=MU, nu=NU, background=bg)
            f = bemcs.evaluate_fields(mesh, x, X, Y, geometry="planestrain", mu=MU, nu=NU, background=bg)
            errs.append(float(np.abs(np.array([f["sxx"], f["syy"], f["sxy"]]) - ex).max() / 3.0))
        RES[f"kirsch_ring|{kind}"] = errs
        print("kirsch ring r=1.3", kind, " ".join(f"{e:.1e}" for e in errs), flush=True)


def concat(*chains):
    els = bemcs.initialize_els()
    x1, y1, x2, y2 = [], [], [], []
    for p in chains:
        x1 += list(p[:-1, 0]); y1 += list(p[:-1, 1]); x2 += list(p[1:, 0]); y2 += list(p[1:, 1])  # noqa: E702
    els.x1, els.y1, els.x2, els.y2 = map(np.array, (x1, y1, x2, y2))
    bemcs.standardize_els_geometry(els, reorder=False)
    return els


def junction(nf, frame):
    """Circular-arc thrust (radius 1.5, quarter circle) from (0, -1.5) up to the surface at (-1.5, 0); free surface
    y = 0 on [-8, 8], elements ~ 1.5 (pi / 2) / nf near the junction, growing away. Uniform tangential slip."""
    h = 1.5 * np.pi / 2 / nf
    t = np.linspace(0, 1, nf + 1)
    arc = np.c_[1.5 * np.sin(np.pi / 2 * t) - 1.5, 1.5 * np.cos(np.pi / 2 * t) - 1.5][::-1]
    # free surface: graded geometric away from the junction, ratio 1.1
    left, right = [-1.5], [-1.5]
    d = h
    while left[-1] > -8:
        left.append(left[-1] - d); d *= 1.1
    d = h
    while right[-1] < 8:
        right.append(right[-1] + d); d *= 1.1
    xs = np.r_[np.array(left[::-1]), np.array(right[1:])]
    surf = np.c_[xs, 0 * xs][::-1]
    els = concat(surf, arc)
    ns, n = len(surf) - 1, nf
    bc = np.r_[np.full((ns, 2), "t"), np.full((n, 2), "s")]
    v = np.r_[np.zeros((ns, 2)), np.c_[np.ones(n), np.zeros(n)]]
    mesh = bemcs.Mesh(els, bc_type=bc, bc_value=v, mu_minus=MU, mu_plus=MU, basis={"slip": "hat"},
                      slip_gradient_frame=frame)
    x = solve(mesh)
    Xs = np.linspace(-4, 3, 15)
    pr = np.array([[-0.5, -0.6], [-1.0, -1.2], [0.5, -0.5], [-2.5, -0.8], [-1.2, -0.3]])
    f = stress_at(mesh, x, np.r_[Xs, pr[:, 0]], np.r_[0 * Xs - 1e-9, pr[:, 1]])
    return np.r_[f["ux"][:15], f["uy"][:15]], np.array([f["sxx"][15:], f["syy"][15:], f["sxy"][15:]]).ravel()


def part_d():
    for frame in ("global", "auto"):
        us, ss = [], []
        nfs = (8, 16, 32, 64, 128, 256)
        for nf in nfs:
            u, s = junction(nf, frame)
            us.append(u); ss.append(s)  # noqa: E702
        us, ss = np.array(us), np.array(ss)
        du = [float(np.abs(us[i] - us[-1]).max() / np.abs(us[-1]).max()) for i in range(len(nfs) - 1)]
        ds = [float(np.abs(ss[i] - ss[-1]).max() / np.abs(ss[-1]).max()) for i in range(len(nfs) - 1)]
        RES[f"junction|{frame}"] = {"u": du, "s": ds, "u_fine": us[-1].tolist(), "s_fine": ss[-1].tolist()}
        print("junction", frame, "u:", " ".join(f"{e:.1e}" for e in du), " s:", " ".join(f"{e:.1e}" for e in ds), flush=True)
    a, b = np.array(RES["junction|global"]["s_fine"]), np.array(RES["junction|auto"]["s_fine"])
    print("junction fine global vs auto, stress", np.abs(a - b).max() / np.abs(a).max())


if __name__ == "__main__":
    which = sys.argv[1:] or ["ab", "c", "d"]
    if "c" in which:
        part_c()
    if "d" in which:
        part_d()
    if "ab" in which:
        part_a_b()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"extra_{'_'.join(which)}{os.environ.get('ONLY', '')}.json"), "w") as fh:
        json.dump(RES, fh, indent=1)
