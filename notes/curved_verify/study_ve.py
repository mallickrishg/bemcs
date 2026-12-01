"""Plane-strain Maxwell full space (eta = mu = 1 on both faces) with a closed prescribed-slip fault.

- rigid rotation (circle: uniform tangential slip; square and coarse ellipse: the polygon's rotation): exact,
  no relaxation at any time;
- uniform opening of a circle: exact correspondence solution, derived here. With 3D-deviatoric Maxwell flow and
  elastic bulk K, mu~(s) = mu s / (s + mu / eta): inside the circle u = A(t) x with
  A(t) = A(0) exp(-t / tau'), tau' = (eta / mu) (K + 4 mu / 3) / K (1.8 for nu = 1/4); outside u_r = R^2 (A + J/R)/r;
- eigenvalues of the state matrix (max real part) and SpuriousGrowthWarning per frame;
- build times.

Run: PYTHONPATH=<worktree> conda run -n bemcs python study_ve.py
"""

import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from common import NU, circle, ellipse, els_from_points, node_params, polygon  # noqa: E402
from study_corners import rot_values, square_pts  # noqa: E402
import bemcs  # noqa: E402

K = 2 * (1 + NU) / (3 * (1 - 2 * NU))  # 3D bulk modulus for mu = 1
TAU = (K + 4 / 3) / K


def ve_op(els, values, frame, **kw):
    n = len(els.x1)
    mesh = C.fault_mesh(els, values, frame, rheology={"eta_minus": np.ones(n), "eta_plus": np.ones(n)})
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        ve = bemcs.ViscoelasticOperator(mesh, geometry="planestrain", nu=NU, **kw)
        dt = time.perf_counter() - t0
    names = sorted({w.category.__name__ for w in wl})
    return ve, dt, names


def maxre(ve):
    w = np.linalg.eigvals(ve.A)
    return float(w.real.max()), float(w.real.min())


def main():
    out = {}
    th = np.linspace(0, 2 * np.pi, 9)[:-1] + 0.2
    Xi, Yi = 0.4 * np.cos(th), 0.4 * np.sin(th)
    Xo, Yo = 1.6 * np.cos(th), 1.6 * np.sin(th)
    X, Y = np.r_[Xi, Xo], np.r_[Yi, Yo]
    T = np.array([0.5, 2.0, 10.0])
    cases = []
    for N in (16, 32, 64):
        cases.append((f"circle{N}", polygon(circle(), node_params(circle(), N))))
        cases.append((f"circle_jit{N}", polygon(circle(), node_params(circle(), N, "jitter", seed=1))))
    cases.append(("ellipse4_16", polygon(ellipse(1, 0.25), node_params(ellipse(1, 0.25), 16, "even"))))
    cases.append(("square32", square_pts(8, L=1.5)))
    for name, pts in cases:
        els = els_from_points(pts)
        for frame in ("global", "auto", "local"):
            ve, dt, warns = ve_op(els, rot_values(els), frame)
            du = ve.displacement_change(ve.initial_state(), T, X, Y)
            r = {"rot_du": float(np.abs(du).max()), "build_s": dt, "warn": warns}
            r["maxre"], r["minre"] = maxre(ve)
            if name.startswith("circle"):
                n = len(els.x1)
                ve2, _, w2 = ve_op(els, np.c_[np.zeros(n), np.ones(n)], frame)
                du2 = ve2.displacement_change(ve2.initial_state(), T, X, Y)
                u0 = ve2.elastic_displacement(X, Y)
                ur0 = (u0[..., 0] * X + u0[..., 1] * Y).ravel()
                A0 = float(np.mean(ur0[:8] / 0.16))  # u_r = A r at r = 0.4
                exact_in = (np.exp(-T / TAU) - 1)[:, None] * A0 * 0.4
                exact_out = (np.exp(-T / TAU) - 1)[:, None] * A0 / 1.6  # R^2 dA / r, R = 1
                dur = (du2[..., 0] * X + du2[..., 1] * Y) / np.hypot(X, Y)
                ex = np.c_[exact_in.repeat(8, 1), exact_out.repeat(8, 1)]
                r["open_err"] = float(np.abs(dur - ex).max() / np.abs(ex).max())
                r["open_A0"] = A0
                r["open_maxre"] = maxre(ve2)[0]
                r["open_warn"] = w2
            out[f"{name}|{frame}"] = r
            print(name, frame, {k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "ve.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
