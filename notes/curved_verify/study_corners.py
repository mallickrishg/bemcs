"""Corners and the "auto" corner classification.

1. Rigid-rotation patch test on arbitrary polygons: slip = the polygon's own rigid rotation sampled at chord centres
   (exact data, exactly representable), exact stress 0. Any node where the rows exclude rotations gives an error.
   Polygons: regular N-gons, jittered circles, ellipses (coarse to fine), a square, a lens (two arcs, two corners).
2. Corner classification vs mesh: number of corners `slip_gradient_corners` finds on smooth curves (jittered circle,
   ellipses) as N varies.
3. A non-rigid slip at real corners (square loop, S_global = (x^2 - y, x y + 0.5 x)): global vs local rows against a
   dislocation-integral reference on the exact polygon (Gauss-Legendre per side), at off-fault probes and at element
   means next to a corner.

Run: PYTHONPATH=<worktree> conda run -n bemcs python study_corners.py
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from common import circle, ellipse, els_from_points, node_params, polygon, solve, stress_at, tractions  # noqa: E402
import bemcs  # noqa: E402
import bemcs.bemAssembly as GF  # noqa: E402


def rot_values(els, c=(0.03, -0.02)):
    w = np.c_[-(els.y_centers - c[1]), els.x_centers - c[0]]
    return np.c_[w[:, 0] * els.x_shears + w[:, 1] * els.y_shears, w[:, 0] * els.x_normals + w[:, 1] * els.y_normals]


def patch(pts, frame):
    els = els_from_points(pts)
    mesh = C.fault_mesh(els, rot_values(els), frame)
    x = solve(mesh)
    tau, sig = tractions(mesh, x, mode="point")
    ncorner = len(GF.slip_gradient_corners(els))
    return float(max(np.abs(tau).max(), np.abs(sig).max())), ncorner


def square_pts(n_side, L=1.0):
    q = np.linspace(0, L, n_side + 1)[:-1]
    sq = np.r_[np.c_[q, 0 * q], np.c_[L + 0 * q, q], np.c_[L - q, L + 0 * q], np.c_[0 * q, L - q], [[0.0, 0.0]]]
    return sq[::-1] - L / 2  # clockwise: normals out


def lens_pts(n_arc, half_angle=np.deg2rad(60)):
    """Two circular arcs of radius 1 through (+-sin a, 0), meeting at corners (each arc subtends 2a)."""
    a = half_angle
    t = np.linspace(-a, a, n_arc + 1)
    up = np.c_[np.sin(t), np.cos(t) - np.cos(a)]
    dn = np.c_[np.sin(t[::-1]), -(np.cos(t[::-1]) - np.cos(a))]
    return np.r_[up, dn[1:]]


def part1():
    out = {}
    for frame in ("global", "auto", "local"):
        rows = []
        for N in (4, 5, 6, 8, 12, 24):
            rows.append(("regular", N) + patch(polygon(circle(), node_params(circle(), N)), frame))
        for N in (8, 16, 32, 64, 128):
            for seed in range(3):
                rows.append((f"jitter{seed}", N) + patch(polygon(circle(), node_params(circle(), N, "jitter", seed=seed)), frame))
        for N in (8, 16, 32, 64, 128):
            rows.append(("ellipse4_param", N) + patch(polygon(ellipse(1, 0.25), node_params(ellipse(1, 0.25), N, "param")), frame))
            rows.append(("ellipse4_even", N) + patch(polygon(ellipse(1, 0.25), node_params(ellipse(1, 0.25), N, "even")), frame))
            rows.append(("ellipse2_even", N) + patch(polygon(ellipse(1, 0.5), node_params(ellipse(1, 0.5), N, "even")), frame))
            rows.append(("circle_step4", N) + patch(polygon(circle(), node_params(circle(), N, "step", ratio=4.0)), frame))
        for n in (2, 4, 8, 16, 32):
            rows.append(("square", 4 * n) + patch(square_pts(n), frame))
            rows.append(("lens", 2 * n) + patch(lens_pts(n), frame))
        out[frame] = rows
        for r in rows:
            print(frame, *r, flush=True)
    return out


def ref_polygon_stress(pts, Sfun, X, Y, ng=64, nsub=64):
    """Dislocation-integral stress of slip S_global(x, y) (continuous along the polygon) on a closed polygon."""
    g, w = np.polynomial.legendre.leggauss(ng)
    out = np.zeros((3, len(X)))
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        for j in range(nsub):
            u0, u1 = j / nsub, (j + 1) / nsub
            u = u0 + (u1 - u0) * (g + 1) / 2
            xi = a[None] + u[:, None] * (b - a)[None]
            eps = 1e-6
            dS = (np.array(Sfun(*(a + (u + eps)[:, None] * (b - a)).T)) - np.array(Sfun(*(a + (u - eps)[:, None] * (b - a)).T))) / (2 * eps)
            ww = w * (u1 - u0) / 2  # du weights; b du = dS/du du
            s = C.disl_stress(X[:, None] - xi[None, :, 0], Y[:, None] - xi[None, :, 1], (dS[0] * ww)[None], (dS[1] * ww)[None])
            out += np.array([C.SIGN * c.sum(axis=1) for c in s])
    return out


def part3():
    C.calibrate()

    def S(x, y):
        return (x * x - y, x * y + 0.5 * x)
    corners = square_pts(1)
    th = np.linspace(0, 2 * np.pi, 41)[:-1]
    X = np.r_[0.3 * np.cos(th), 0.8 * np.cos(th)]
    Y = np.r_[0.3 * np.sin(th), 0.8 * np.sin(th)]
    ref = ref_polygon_stress(corners, S, X, Y)
    sc = np.abs(ref).max()
    out = {}
    for frame in ("global", "local"):
        errs = []
        for n in (4, 8, 16, 32, 64):
            els = els_from_points(square_pts(n))
            Sg = np.array(S(els.x_centers, els.y_centers)).T
            v = np.c_[Sg[:, 0] * els.x_shears + Sg[:, 1] * els.y_shears, Sg[:, 0] * els.x_normals + Sg[:, 1] * els.y_normals]
            mesh = C.fault_mesh(els, v, frame)
            x = solve(mesh)
            f = stress_at(mesh, x, X, Y)
            num = np.array([f["sxx"], f["syy"], f["sxy"]])
            e_in = np.abs(num[:, :40] - ref[:, :40]).max() / sc
            e_out = np.abs(num[:, 40:] - ref[:, 40:]).max() / sc
            # traction at the element means of the 2nd element from a corner vs reference just off it
            k = 1
            tm, sm = tractions(mesh, x, sel=np.array([k]), mode="mean")
            errs.append((n, float(e_in), float(e_out)))
            print("square nonrigid", frame, n, f"{e_in:.2e} {e_out:.2e}", flush=True)
        out[frame] = errs
    return out


def part2():
    """Corner counts on smooth meshes."""
    rows = []
    for N in (8, 16, 24, 32, 48, 64, 96, 128, 256):
        nj = [len(GF.slip_gradient_corners(els_from_points(polygon(circle(), node_params(circle(), N, "jitter", seed=s)))))
              for s in range(20)]
        ne4 = len(GF.slip_gradient_corners(els_from_points(polygon(ellipse(1, 0.25), node_params(ellipse(1, 0.25), N, "even")))))
        ne4p = len(GF.slip_gradient_corners(els_from_points(polygon(ellipse(1, 0.25), node_params(ellipse(1, 0.25), N, "param")))))
        ne10 = len(GF.slip_gradient_corners(els_from_points(polygon(ellipse(1, 0.1), node_params(ellipse(1, 0.1), N, "even")))))
        st = len(GF.slip_gradient_corners(els_from_points(polygon(circle(), node_params(circle(), N, "step", ratio=4.0)))))
        al = len(GF.slip_gradient_corners(els_from_points(polygon(circle(), node_params(circle(), N, "alt", ratio=3.0)))))
        rows.append((N, float(np.mean(nj)), int(np.max(nj)), ne4, ne4p, ne10, st, al))
        print("corners", rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    res = {"part2": part2(), "part1": part1(), "part3": part3()}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "corners.json"), "w") as fh:
        json.dump(res, fh, indent=1)
