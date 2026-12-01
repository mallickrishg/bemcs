"""Meshing rules: error vs kink angle alpha = h kappa (even circles) and vs neighbour length ratio r (alternating
h, r h on a circle), prescribed slip, frames global / auto, values plain / chord_slip, readouts point / mean.

Run: PYTHONPATH=<worktree> conda run -n bemcs python study_ratio.py
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from common import circle, els_from_points, mid_params, node_params, plain_values, polygon, solve, stress_at, tractions  # noqa: E402
from study_prescribed import SLIPS  # noqa: E402
import bemcs  # noqa: E402


def errors(curve, slip, th, frame, values, ref, ring, ring_ref):
    els = els_from_points(polygon(curve, th))
    v = plain_values(curve, SLIPS[slip], els, th)
    if values == "chord":
        v = bemcs.chord_slip(els, v)
    mesh = C.fault_mesh(els, v, frame)
    x = solve(mesh)
    rt, rn = ref.traction_on(mid_params(curve, th))
    sc = max(np.abs(rt).max(), np.abs(rn).max(), 1.0)
    o = {}
    for mode in ("point", "mean"):
        tau, sig = tractions(mesh, x, mode=mode)
        o[mode] = [float(np.abs(tau - rt).max() / sc), float(np.abs(sig - rn).max() / sc)]
    f = stress_at(mesh, x, ring[:, 0], ring[:, 1])
    o["ring"] = float(np.abs(np.array([f["sxx"], f["syy"], f["sxy"]]) - ring_ref).max() / sc)
    # displacement jump consistency is prescribed; report the displacement at the ring vs a fine solve later
    o["u"] = np.array([f["ux"], f["uy"]]).tolist()
    return o


def main():
    C.calibrate()
    c = circle()
    res = {"alpha": {}, "ratio": {}}
    th = 2 * np.pi * np.arange(64) / 64
    ring = np.r_[0.8 * c.points(th), 1.25 * c.points(th)]  # 0.2 R off the fault
    for slip in ("rot", "open", "cos2t", "mixed"):
        ref = C.Reference(c, SLIPS[slip])
        ring_ref = ref.stress_off(ring[:, 0], ring[:, 1])
        for frame in ("global", "auto"):
            for N in (8, 12, 16, 24, 32, 48, 64, 96, 128, 256):
                o = errors(c, slip, node_params(c, N), frame, "plain", ref, ring, ring_ref)
                res["alpha"][f"{slip}|{frame}|{N}"] = o
                print("alpha", slip, frame, N, o["point"], o["mean"], f"{o['ring']:.2e}", flush=True)
            for N in (16, 32, 64, 128):
                for r in (1.1, 1.25, 1.5, 2.0, 3.0):
                    for values in ("plain", "chord"):
                        o = errors(c, slip, node_params(c, N, "alt", ratio=r), frame, values, ref, ring, ring_ref)
                        res["ratio"][f"{slip}|{frame}|{values}|{N}|{r}"] = o
                        print("ratio", slip, frame, values, N, r, o["point"], o["mean"], f"{o['ring']:.2e}", flush=True)
    for d in res.values():
        for o in d.values():
            o.pop("u")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "ratio.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
