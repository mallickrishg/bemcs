"""Solved slip (traction-free holes, Kirsch / Inglis) and force interfaces (circular inhomogeneity) on curved
boundaries, closed forms derived here. Meshes: even, graded, jittered, alternating, abrupt step. Frames: global
(main), local, auto (= global on solved-slip boundaries by construction).

Run: PYTHONPATH=<worktree> conda run -n bemcs python study_solved_force.py
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (GAUSS8, MU, NU, circle, ellipse, els_from_points, mid_params, node_params, polygon,  # noqa: E402
                    quiet)
import bemcs  # noqa: E402


def inglis_hoop(a, b, S, beta, eta):
    """Hoop stress on an elliptical hole x = a cos eta, y = b sin eta under remote uniaxial S at angle beta to x."""
    m = (a - b) / (a + b)
    return S * (1 - m * m + 2 * m * np.cos(2 * beta) - 2 * np.cos(2 * (beta - eta))) / (1 - 2 * m * np.cos(2 * eta) + m * m)


def hole(a, b, N, kind, frame, beta, seed=0):
    curve = ellipse(a, b)
    th = node_params(curve, N, kind, seed=seed)
    els = els_from_points(polygon(curve, th))
    n = len(els.x1)
    mesh = bemcs.Mesh(els, bc_type=np.full((n, 2), "t"), bc_value=np.zeros((n, 2)), mu_minus=MU, mu_plus=MU,
                      basis={"slip": "hat"}, slip_gradient_frame=frame)
    c, s = np.cos(beta), np.sin(beta)
    stress = (c * c, s * s, c * s)
    bg = bemcs.uniform_background(stress, geometry="planestrain", mu=MU, nu=NU)
    x = quiet(bemcs.solve, mesh, geometry="planestrain", mu=MU, nu=NU, background=bg)
    eta = np.pi / 2 - mid_params(curve, th)
    exact = inglis_hoop(a, b, 1.0, beta, eta)
    out = {}
    e = els
    for mode in ("point", "mean"):
        q, w = (np.zeros(1), np.ones(1)) if mode == "point" else (GAUSS8[0], GAUSS8[1] / 2)
        X = e.x_centers[:, None] + e.half_lengths[:, None] * q * e.x_shears[:, None] + 1e-7 * e.x_normals[:, None]
        Y = e.y_centers[:, None] + e.half_lengths[:, None] * q * e.y_shears[:, None] + 1e-7 * e.y_normals[:, None]
        f = bemcs.evaluate_fields(mesh, x, X.ravel(), Y.ravel(), geometry="planestrain", mu=MU, nu=NU, background=bg)
        sxx, syy, sxy = (f[k].reshape(X.shape) for k in ("sxx", "syy", "sxy"))
        tx, ty = e.x_shears[:, None], e.y_shears[:, None]
        hoop = (sxx * tx * tx + 2 * sxy * tx * ty + syy * ty * ty) @ w
        nx, ny = e.x_normals[:, None], e.y_normals[:, None]
        tn = np.hypot(sxx * nx + sxy * ny, sxy * nx + syy * ny) @ w  # residual traction (should be ~0)
        out[mode] = [float(np.abs(hoop - exact).max() / np.abs(exact).max()), float(np.abs(tn).max())]
    h = np.asarray(els.lengths)
    out["alpha_max"] = float((h * np.abs(curve.kappa_at(mid_params(curve, th)))).max())
    return out


def inclusion_inside(mu_i, mu_m, nu, stress):
    """Uniform stress inside a circular inhomogeneity (plane strain, same nu) under remote (sxx, syy, sxy).
    Mean part: Lame matching with K2 = lambda + mu = mu / (1 - 2 nu). Deviatoric part: the n = 2 Goursat solution,
    factor mu_i (1 + kappa_m) / (mu_m + kappa_m mu_i), kappa = 3 - 4 nu."""
    K2i, K2m = mu_i / (1 - 2 * nu), mu_m / (1 - 2 * nu)
    km = 3 - 4 * nu
    S = 0.5 * (stress[0] + stress[1])
    T1, T2 = 0.5 * (stress[0] - stress[1]), stress[2]
    fm = K2i * (K2m + mu_m) / (K2m * (K2i + mu_m))
    fd = mu_i * (1 + km) / (mu_m + km * mu_i)
    return fm * S + fd * T1, fm * S - fd * T1, fd * T2


def inclusion(mu_i, N, kind, a=1.0, b=1.0, seed=0, stress=(0.6, -0.3, 0.45)):
    curve = ellipse(a, b)
    th = node_params(curve, N, kind, seed=seed)
    els = els_from_points(polygon(curve, th))
    n = len(els.x1)
    mesh = bemcs.Mesh(els, bc_type=["h"] * n, mu_minus=mu_i, mu_plus=MU, basis={"force": "hat"})
    bg = bemcs.uniform_background(stress, geometry="planestrain", mu=MU, nu=NU, mu_medium=MU)
    x = quiet(bemcs.solve, mesh, geometry="planestrain", mu=MU, nu=NU, background=bg)
    t = np.linspace(0, 2 * np.pi, 13)[:-1] + 0.1
    X = np.r_[0.0, 0.3 * a * np.cos(t), 0.6 * a * np.cos(t)]
    Y = np.r_[0.0, 0.3 * b * np.sin(t), 0.6 * b * np.sin(t)]
    f = bemcs.evaluate_fields(mesh, x, X, Y, geometry="planestrain", mu=MU, nu=NU, background=bg,
                              mu_field=lambda p, q: np.where((p / a) ** 2 + (q / b) ** 2 < 1, mu_i, MU))
    num = np.array([f["sxx"], f["syy"], f["sxy"]])
    return num, els


def main():
    res = {}
    t0 = time.time()
    Ns = (32, 64, 128, 256, 512)
    for a, b in ((1.0, 1.0), (1.0, 0.5), (1.0, 0.25)):
        for kind in ("even", "param", "graded", "jitter", "alt", "step"):
            for frame in ("global", "local"):
                key = f"hole{a}x{b}|{kind}|{frame}"
                res[key] = {N: hole(a, b, N, kind, frame, beta=np.pi / 2) for N in Ns}
                r = res[key]
                print(key, " ".join(f"{r[N]['point'][0]:.1e}/{r[N]['mean'][0]:.1e}" for N in Ns),
                      f"[{time.time() - t0:.0f}s]", flush=True)
    # circular inhomogeneity: exact inside stress
    for mu_i in (0.25, 4.0, 100.0):
        ex = np.array(inclusion_inside(mu_i, MU, NU, (0.6, -0.3, 0.45)))
        for kind in ("even", "graded", "jitter", "alt", "step"):
            key = f"incl{mu_i}|{kind}"
            res[key] = {}
            for N in Ns:
                num, _ = inclusion(mu_i, N, kind)
                res[key][N] = float(np.abs(num - ex[:, None]).max() / np.abs(ex).max())
            print(key, " ".join(f"{res[key][N]:.1e}" for N in Ns), f"[{time.time() - t0:.0f}s]", flush=True)
    # elliptical inhomogeneity: no closed form used; Eshelby says the inside stress is uniform -> spread + Richardson
    for mu_i in (4.0,):
        for kind in ("param", "jitter", "step"):
            key = f"incl_ell{mu_i}|{kind}"
            vals = {N: inclusion(mu_i, N, kind, a=1.0, b=0.4)[0] for N in Ns}
            fine = vals[Ns[-1]]
            sc = np.abs(fine).max()
            res[key] = {N: [float(np.abs(vals[N] - fine).max() / sc),
                            float(np.abs(vals[N] - vals[N].mean(axis=1, keepdims=True)).max() / sc)] for N in Ns}
            print(key, " ".join(f"{res[key][N][0]:.1e}/{res[key][N][1]:.1e}" for N in Ns), flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "solved_force.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
