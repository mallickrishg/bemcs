"""Prescribed slip on closed smooth curves (circle, ellipses) against the dislocation-integral reference.

For each curve, slip, mesh kind, frame (global = main's rows, auto = the branch default), values (plain, chord_slip)
and readout (centre point, element mean): max over the fault of |error| / scale for the shear and normal traction,
and the max error of the stress on two off-fault rings. Writes results/prescribed.json.

Run: PYTHONPATH=<worktree> conda run -n bemcs python study_prescribed.py
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (Reference, calibrate, circle, ellipse, els_from_points, fault_mesh, mid_params,  # noqa: E402
                    node_params, plain_values, polygon, solve, stress_at, tractions)
import bemcs  # noqa: E402

SLIPS = {
    "rot": lambda t: (np.ones_like(t), 0 * t),  # uniform tangential: rigid rotation on a circle
    "open": lambda t: (0 * t, np.ones_like(t)),  # uniform opening: Lame on a circle
    "cos2t": lambda t: (np.cos(2 * t) + 0.5, 0 * t),  # varying tangential slip (V' != 0)
    "mixed": lambda t: (np.cos(t) + 0.3 * np.sin(3 * t), 0.5 * np.sin(2 * t)),
}


def run_case(curve, cname, slip, N, kind, frame, values, ref, ring_pts, ring_ref, seed=0, ratio=2.0):
    th = node_params(curve, N, kind, seed=seed, ratio=ratio)
    els = els_from_points(polygon(curve, th))
    v = plain_values(curve, SLIPS[slip], els, th)
    if values == "chord":
        v = bemcs.chord_slip(els, v)
    mesh = fault_mesh(els, v, frame)
    x = solve(mesh)
    tm = mid_params(curve, th)
    rt, rn = ref.traction_on(tm)
    scale = max(np.abs(rt).max(), np.abs(rn).max(), 1.0 if slip == "rot" else 0.0)
    out = {}
    for mode in ("point", "mean"):
        tau, sig = tractions(mesh, x, mode=mode)
        out[mode] = [float(np.abs(tau - rt).max() / scale), float(np.abs(sig - rn).max() / scale)]
    f = stress_at(mesh, x, ring_pts[:, 0], ring_pts[:, 1])
    num = np.array([f["sxx"], f["syy"], f["sxy"]])
    out["ring"] = float(np.abs(num - ring_ref).max() / scale)
    h = np.asarray(els.lengths)
    kap = np.abs(curve.kappa_at(tm))
    out["alpha_max"] = float((h * kap).max())
    out["h_max"] = float(h.max())
    out["ratio_max"] = float(max(np.r_[h[1:], h[0]] / h).max() if True else 0)
    return out


def main():
    calibrate()
    curves = {"circle": circle(), "ellipse2": ellipse(1.0, 0.5), "ellipse4": ellipse(1.0, 0.25)}
    res = {}
    Ns = (16, 32, 64, 128, 256, 512)
    t0 = time.time()
    for cname, curve in curves.items():
        for slip in SLIPS:
            if cname != "circle" and slip == "open":
                continue
            ref = Reference(curve, SLIPS[slip])
            # off-fault rings: scaled copies of the curve at 0.6 and 1.5
            th = 2 * np.pi * np.arange(48) / 48
            ring = np.r_[0.6 * curve.points(th), 1.5 * curve.points(th)]
            ring_ref = ref.stress_off(ring[:, 0], ring[:, 1])
            for kind in ("even", "graded", "jitter", "alt", "step"):
                for frame in ("global", "auto"):
                    for values in ("plain", "chord"):
                        key = f"{cname}|{slip}|{kind}|{frame}|{values}"
                        res[key] = {}
                        for N in Ns:
                            res[key][N] = run_case(curve, cname, slip, N, kind, frame, values, ref, ring, ring_ref)
                        r = res[key]
                        print(key, " ".join(f"{r[N]['point'][0]:.1e}/{r[N]['point'][1]:.1e}" for N in Ns),
                              f"[{time.time() - t0:.0f}s]", flush=True)
    os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
    with open(os.path.join(os.path.dirname(__file__), "results", "prescribed.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
