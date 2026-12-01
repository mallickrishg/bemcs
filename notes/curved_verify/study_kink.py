"""A real kink of angle theta (2 to 30 degrees) in a fault with uniform tangential slip and smooth cos^2 tapers at
both tips, around the "auto" corner threshold (5 degrees). Exact reference: the dislocation density of the tapers
(Gauss-Legendre) plus one point dislocation V (t2 - t1) at the kink. Probe stress on rings of radius 0.3 and 0.6
about the kink; frames global, local, auto; even and unequal (ratio 2 across the kink) elements.

Also the IrregularCurvedFaultWarning on these meshes and on near-straight arcs.

Run: PYTHONPATH=<worktree> conda run -n bemcs python study_kink.py
"""

import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from common import els_from_points, solve, stress_at  # noqa: E402
import bemcs  # noqa: E402
import bemcs.bemAssembly as GF  # noqa: E402

L, TAPER = 2.0, 0.6


def profile(s):
    """Slip magnitude along a segment, s = distance from the tip (0 at the tip): cos^2 rise over TAPER."""
    return np.where(s >= TAPER, 1.0, np.sin(np.pi / 2 * np.clip(s, 0, None) / TAPER) ** 2)


def geometry(theta):
    t1 = np.array([1.0, 0.0])
    t2 = np.array([np.cos(theta), np.sin(theta)])
    return t1, t2


def reference(theta, X, Y, ng=200):
    t1, t2 = geometry(theta)
    g, w = np.polynomial.legendre.leggauss(ng)
    out = np.zeros((3, len(X)))
    # segment 1 from (-L t1) to 0, slip V t1 profile(distance from -L t1); segment 2 from 0 to L t2
    for t, start, sgn in ((t1, -L * t1, 1), (t2, np.zeros(2), -1)):
        # taper zone: for seg 1 near s = 0 of the segment (its tip at start), for seg 2 near its end
        u = TAPER * (g + 1) / 2
        ww = w * TAPER / 2
        if sgn == 1:  # tip at start; position start + u t, slip t profile(u): dS/du = t profile'(u)
            pos = start[None] + u[:, None] * t[None]
            dp = np.pi / (2 * TAPER) * np.sin(np.pi * u / TAPER)
            b = t[None] * (dp * ww)[:, None]
        else:  # tip at L t2; position L t - u t, slip t profile(u); along increasing arc s = L - u: dS/ds = -t p'(u)
            pos = (L * t)[None] - u[:, None] * t[None]
            dp = np.pi / (2 * TAPER) * np.sin(np.pi * u / TAPER)
            b = -t[None] * (dp * ww)[:, None]
        s = C.disl_stress(X[:, None] - pos[None, :, 0], Y[:, None] - pos[None, :, 1], b[None, :, 0], b[None, :, 1])
        out += np.array([C.SIGN * c.sum(axis=1) for c in s])
    # kink: S jumps from t1 to t2 along increasing s
    bk = t2 - t1
    s = C.disl_stress(X, Y, bk[0], bk[1])
    out += np.array([C.SIGN * c for c in s])
    return out


def mesh_pts(theta, n, ratio=1.0):
    """n elements on segment 1, n / ratio on segment 2 (lengths differ by `ratio` across the kink)."""
    t1, t2 = geometry(theta)
    m = max(2, int(round(n / ratio)))
    s1 = np.linspace(-L, 0, n + 1)[:-1]
    s2 = np.linspace(0, L, m + 1)
    return np.r_[s1[:, None] * t1[None], s2[:, None] * t2[None]]


def run(theta, n, frame, ratio=1.0):
    pts = mesh_pts(theta, n, ratio)
    els = els_from_points(pts)
    # slip values at centres: profile of the distance to the nearer tip along the fault
    xc, yc = els.x_centers, els.y_centers
    t1, t2 = geometry(theta)
    on1 = (xc * t1[0] + yc * t1[1]) < 0
    d = np.where(on1, L + xc * t1[0] + yc * t1[1], L - (xc * t2[0] + yc * t2[1]))
    v = np.c_[profile(d), np.zeros(len(d))]
    mesh = C.fault_mesh(els, v, frame)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        x = bemcs.solve(mesh, geometry="planestrain", mu=C.MU, nu=C.NU)
    warned = any(issubclass(w.category, bemcs.IrregularCurvedFaultWarning) for w in wl)
    return mesh, x, warned, len(GF.slip_gradient_corners(els))


def main():
    C.calibrate()
    a = np.linspace(0, 2 * np.pi, 25)[:-1] + 0.13
    X = np.r_[0.3 * np.cos(a), 0.6 * np.cos(a)]
    Y = np.r_[0.3 * np.sin(a), 0.6 * np.sin(a)]
    res = {}
    for deg in (2.0, 4.0, 4.9, 5.1, 6.0, 10.0, 30.0):
        th = np.deg2rad(deg)
        ref = reference(th, X, Y)
        sc = np.abs(ref).max()
        for ratio in (1.0, 2.0):
            for frame in ("global", "local", "auto"):
                errs, info = [], []
                for n in (8, 16, 32, 64, 128):
                    mesh, x, warned, nc = run(th, n, frame, ratio)
                    f = stress_at(mesh, x, X, Y)
                    errs.append(float(np.abs(np.array([f["sxx"], f["syy"], f["sxy"]]) - ref).max() / sc))
                    info.append((warned, nc))
                res[f"{deg}|{ratio}|{frame}"] = {"err": errs, "info": info}
                print(f"kink {deg:5.1f} ratio {ratio} {frame:6s}", " ".join(f"{e:.1e}" for e in errs),
                      "warn/corners", info, flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "kink.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
