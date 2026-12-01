"""Backward compatibility: the same meshes solved by main (4bf030f, a clean `git archive`) and by the branch with
slip_gradient_frame = global / auto / local. Writes the solution vectors, fields at probe points and wall times.

Usage: PYTHONPATH=<code> conda run -n bemcs python compat.py <tag> <out.npz>
(tag "main" passes no frame; otherwise the frame name.)
"""

import inspect
import sys
import time
import warnings

import numpy as np

import bemcs

NU = 0.25


def els_from_points(pts):
    els = bemcs.initialize_els()
    els.x1, els.y1, els.x2, els.y2 = pts[:-1, 0], pts[:-1, 1], pts[1:, 0], pts[1:, 1]
    bemcs.standardize_els_geometry(els, reorder=False)
    return els


def concat(*chains):
    els = bemcs.initialize_els()
    x1, y1, x2, y2 = [], [], [], []
    for p in chains:
        x1 += list(p[:-1, 0]); y1 += list(p[:-1, 1]); x2 += list(p[1:, 0]); y2 += list(p[1:, 1])
    els.x1, els.y1, els.x2, els.y2 = map(np.array, (x1, y1, x2, y2))
    bemcs.standardize_els_geometry(els, reorder=False)
    return els


def circle_pts(N, R=1.0):
    th = np.pi / 2 - 2 * np.pi * np.arange(N + 1) / N
    p = np.c_[R * np.cos(th), R * np.sin(th)]
    p[-1] = p[0]
    return p


def meshes(kw):
    out = {}
    # planar fault with a smooth slip bump (tips clamped)
    p = np.c_[np.linspace(-1, 1, 41), 0.3 * np.linspace(-1, 1, 41)]
    els = els_from_points(p)
    n = len(els.x1)
    v = np.c_[np.cos(np.pi * els.x_centers / 2) ** 2, 0.2 * np.sin(np.pi * els.x_centers)]
    out["planar"] = bemcs.Mesh(els, bc_type=np.full((n, 2), "s"), bc_value=v, mu_minus=1.0, mu_plus=1.0, **kw)
    # kinked fault, 30 degrees
    a = np.deg2rad(30)
    s = np.linspace(0, 1, 11)
    p = np.r_[np.c_[s - 1, 0 * s][:-1], np.c_[s * np.cos(a), s * np.sin(a)]]
    els = els_from_points(p)
    n = len(els.x1)
    out["kink30"] = bemcs.Mesh(els, bc_type=np.full((n, 2), "s"), bc_value=np.c_[np.ones(n), np.zeros(n)],
                               mu_minus=1.0, mu_plus=1.0, **kw)
    # circular fault, uniform tangential slip
    els = els_from_points(circle_pts(48))
    out["circle_fault"] = bemcs.Mesh(els, bc_type=np.full((48, 2), "s"), bc_value=np.c_[np.ones(48), np.zeros(48)],
                                     mu_minus=1.0, mu_plus=1.0, **kw)
    # square loop, prescribed rigid rotation (real corners)
    q = np.linspace(0, 1, 9)[:-1]
    sq = np.r_[np.c_[q, 0 * q], np.c_[1 + 0 * q, q], np.c_[1 - q, 1 + 0 * q], np.c_[0 * q, 1 - q], [[0.0, 0.0]]][::-1]
    els = els_from_points(sq)
    n = len(els.x1)
    w = np.c_[-(els.y_centers - 0.5), els.x_centers - 0.5]
    v = np.c_[w[:, 0] * els.x_shears + w[:, 1] * els.y_shears, w[:, 0] * els.x_normals + w[:, 1] * els.y_normals]
    out["square_rot"] = bemcs.Mesh(els, bc_type=np.full((n, 2), "s"), bc_value=v, mu_minus=1.0, mu_plus=1.0, **kw)
    # traction-free circular boundary: free disk with a cos 2 theta load
    els = els_from_points(circle_pts(64))
    th = np.arctan2(els.y_centers, els.x_centers)
    tc = np.cos(2 * th)
    out["free_disk"] = bemcs.Mesh(els, bc_type=np.full((64, 2), "t"),
                                  bc_value=np.c_[tc * els.x_normals, tc * els.y_normals], mu_minus=1.0, mu_plus=1.0, **kw)
    # fault meeting a free surface (triple junction): curved (arc) thrust to the surface
    t = np.linspace(0, 1, 13)
    arc = np.c_[1.5 * np.sin(np.pi / 2 * t) - 1.5, 1.5 * np.cos(np.pi / 2 * t) - 1.5]  # from (-1.5, 0) down to (0, -1.5)
    arc = arc[::-1]  # deep end first, ending on the surface at (-1.5, 0)
    xs = np.r_[np.linspace(-4, -1.5, 11)[:-1], np.linspace(-1.5, 4, 23)]
    surf = np.c_[xs, 0 * xs][::-1]
    els = concat(surf, arc)
    ns, nf = len(surf) - 1, len(arc) - 1
    bc = np.r_[np.full((ns, 2), "t"), np.full((nf, 2), "s")]
    v = np.r_[np.zeros((ns, 2)), np.c_[np.ones(nf), np.zeros(nf)]]
    out["junction_arc"] = bemcs.Mesh(els, bc_type=bc, bc_value=v, mu_minus=1.0, mu_plus=1.0, **kw)
    # circular inclusion (force hats)
    els = els_from_points(circle_pts(64))
    out["inclusion"] = bemcs.Mesh(els, bc_type=["h"] * 64, mu_minus=4.0, mu_plus=1.0, basis={"force": "hat"})
    return out


def main():
    tag, path = sys.argv[1], sys.argv[2]
    has = "slip_gradient_frame" in inspect.signature(bemcs.Mesh.__init__).parameters
    kw = {} if tag == "main" else {"slip_gradient_frame": tag}
    assert has or tag == "main"
    res = {}
    rng = np.random.default_rng(5)
    X, Y = rng.uniform(-2.5, 2.5, 60), rng.uniform(-2.5, 0.5, 60)
    for name, m in meshes(kw).items():
        bg = None
        if name == "inclusion":
            bg = bemcs.uniform_background((0.6, -0.3, 0.45), geometry="planestrain", mu=1.0, nu=NU, mu_medium=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t0 = time.perf_counter()
            x = bemcs.solve(m, geometry="planestrain", mu=1.0, nu=NU, background=bg)
            dt = time.perf_counter() - t0
            f = bemcs.evaluate_fields(m, x, X, Y, geometry="planestrain", mu=1.0, nu=NU, background=bg)
        res[name + "_x"] = x
        res[name + "_f"] = np.array([f[k] for k in ("ux", "uy", "sxx", "syy", "sxy")])
        res[name + "_t"] = dt
        print(tag, name, len(x), f"{dt:.2f}s", flush=True)
    np.savez(path, **res)


if __name__ == "__main__":
    main()
