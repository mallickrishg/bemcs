"""The 45-degree corner cut (31a48af) and the IrregularCurvedFaultWarning cases of caeb79f.

1. Coarse smooth curves whose kinks straddle 45 degrees: regular N-gons inscribed in a circle (kink 360/N),
   jittered coarse circles, a coarse 2:1 ellipse. Prescribed slip: rigid rotation (exact 0), and V = cos 2 theta + 1/2
   against the dislocation integral. Frames global, local, auto; number of corners found.
2. Warnings: an arc tangent to a coarse straight run (no warning expected), a jittered bend (warning expected),
   a back-slip closure loop around a bend (no warning expected), an uneven circle (warning), a bend made of
   kinks just under / over 45 degrees.

Run: PYTHONPATH=<worktree> conda run -n bemcs python study_threshold.py
"""

import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from common import circle, ellipse, els_from_points, mid_params, node_params, plain_values, polygon, solve  # noqa: E402
from study_corners import rot_values  # noqa: E402
import bemcs  # noqa: E402
import bemcs.bemAssembly as GF  # noqa: E402

V = lambda t: (np.cos(2 * t) + 0.5, 0 * t)  # noqa: E731


def part1():
    C.calibrate()
    out = {}
    c = circle()
    refc = C.Reference(c, V)
    cases = [(f"regular{N}", c, node_params(c, N), refc) for N in (5, 6, 7, 8, 9, 10, 12, 16)]
    cases += [(f"jitter{N}_{s}", c, node_params(c, N, "jitter", seed=s), refc) for N in (8, 10, 12) for s in range(3)]
    e2 = ellipse(1, 0.5)
    refe = C.Reference(e2, V)
    cases += [(f"ellipse2_{N}", e2, node_params(e2, N, "param"), refe) for N in (8, 10, 12, 16, 24)]
    for name, curve, th, ref in cases:
        els = els_from_points(polygon(curve, th))
        t = np.asarray(els.x_shears), np.asarray(els.y_shears)
        kinks = np.degrees(np.arccos(np.clip(t[0] * np.roll(t[0], 1) + t[1] * np.roll(t[1], 1), -1, 1)))
        nc = len(GF.slip_gradient_corners(els))
        rt, rn = ref.traction_on(mid_params(curve, th))
        sc = max(np.abs(rt).max(), np.abs(rn).max())
        row = {"kink_min": float(kinks.min()), "kink_max": float(kinks.max()), "corners": nc}
        for frame in ("global", "local", "auto"):
            m = C.fault_mesh(els, rot_values(els), frame)
            tau, sig = C.tractions(m, solve(m))
            rot = float(max(np.abs(tau).max(), np.abs(sig).max()))
            m = C.fault_mesh(els, plain_values(curve, V, els, th), frame)
            x = solve(m)
            tau, sig = C.tractions(m, x, mode="mean")
            row[frame] = [rot, float(np.abs(tau - rt).max() / sc), float(np.abs(sig - rn).max() / sc)]
        out[name] = row
        print(name, {k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 2)) for k, v in row.items()}, flush=True)
    return out


def warns(pts_list, bc=None):
    els = bemcs.initialize_els()
    x1, y1, x2, y2 = [], [], [], []
    for p in pts_list:
        x1 += list(p[:-1, 0]); y1 += list(p[:-1, 1]); x2 += list(p[1:, 0]); y2 += list(p[1:, 1])  # noqa: E702
    els.x1, els.y1, els.x2, els.y2 = map(np.array, (x1, y1, x2, y2))
    bemcs.standardize_els_geometry(els, reorder=False)
    n = len(els.x1)
    v = np.c_[np.ones(n), np.zeros(n)]
    m = bemcs.Mesh(els, bc_type=np.full((n, 2), "s") if bc is None else bc, bc_value=v, mu_minus=1.0, mu_plus=1.0)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        bemcs.solve(m, geometry="planestrain", mu=1.0, nu=0.25)
    return [w.category.__name__ for w in wl if "Irregular" in w.category.__name__], len(GF.slip_gradient_corners(els))


def part2():
    out = {}
    rng = np.random.default_rng(4)
    # arc (radius 2, 40 short elements, 60 deg) tangent to a straight run of 4 long elements on each side
    a = np.linspace(-np.pi / 6, np.pi / 6, 41)
    arc = np.c_[2 * np.sin(a), 2 - 2 * np.cos(a)]
    tl, tr = np.array([np.cos(-np.pi / 6), np.sin(-np.pi / 6)]), np.array([np.cos(np.pi / 6), np.sin(np.pi / 6)])
    left = arc[0][None] - np.linspace(4, 0, 5)[:, None] * tl[None]
    right = arc[-1][None] + np.linspace(0, 4, 5)[:, None] * tr[None]
    pts = np.r_[left[:-1], arc, right[1:]]
    out["arc_tangent_to_coarse_straight"] = warns([pts])
    # the same arc, jittered
    aj = a.copy()
    aj[1:-1] += rng.uniform(-0.3, 0.3, len(a) - 2) * (a[1] - a[0])
    arcj = np.c_[2 * np.sin(aj), 2 - 2 * np.cos(aj)]
    out["jittered_bend"] = warns([np.r_[left[:-1], arcj, right[1:]]])
    # back-slip closure loop around a Mexican-hat bend (profile + 3 closure elements)
    xf = np.r_[np.linspace(-7, -5, 9)[:-1], np.linspace(-5, 5, 101), np.linspace(5, 7, 9)[1:]]
    f = lambda x: np.where(np.abs(x) > 5, 0.0, 0.2 * (1 - x ** 2) * np.exp(-x ** 2 / 2))  # noqa: E731
    loop = np.r_[np.c_[xf, f(xf)], [[7, -2], [-7, -2], [-7, 0.0]]]
    out["closure_loop"] = warns([loop])
    # uneven circle
    out["uneven_circle"] = warns([polygon(circle(), node_params(circle(), 32, "jitter", seed=1))])
    # a 90-degree bend made of 2 kinks of 44 / 46 degrees (plus a straight middle element) with unequal lengths
    for deg in (44.0, 46.0):
        d = np.deg2rad(deg)
        p = np.array([[-3, 0], [-1.5, 0], [0, 0], [0.6 * np.cos(d), 0.6 * np.sin(d)]])
        p = np.r_[p, p[-1] + np.array([[np.cos(2 * d), np.sin(2 * d)]]) * 0.3, p[-1] + np.array([[np.cos(2 * d), np.sin(2 * d)]]) * 2.0]
        out[f"two_kinks_{deg:.0f}"] = warns([p])
    for k, v in out.items():
        print("warn", k, v, flush=True)
    return out


if __name__ == "__main__":
    res = {"warnings": part2(), "threshold": part1()}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "threshold.json"), "w") as fh:
        json.dump(res, fh, indent=1)
