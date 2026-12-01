"""Reproduce the branch's Gabor-bend jitter claim with a finer reference (even h = 0.00625) and one more level,
using the branch test's own mesh builder (tests/test_curved_faults._gabor_shear), several jitter seeds.

Run: PYTHONPATH=<worktree> conda run -n bemcs python study_gabor.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests"))
import test_curved_faults as T  # noqa: E402

xr, tr = T._gabor_shear(0.00625, "even")
sc = np.abs(tr[np.abs(xr) < 2]).max()
out = {}
for kind, chord in (("even", False), ("graded", False), ("jitter", False), ("jitter", True)):
    for seed in ((2, 5, 7) if kind == "jitter" else (2,)):
        errs = []
        for h in (0.05, 0.025, 0.0125, 0.00625):
            x, t = T._gabor_shear(h, kind, chord=chord, seed=seed)
            m = np.abs(x) < 2
            errs.append(float(np.abs(t - np.interp(x, xr, tr))[m].max() / sc))
        out[f"{kind}|chord={chord}|seed={seed}"] = errs
        print(kind, "chord" if chord else "plain", seed, " ".join(f"{100 * e:.2f}%" for e in errs), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "gabor.json"), "w"), indent=1)
