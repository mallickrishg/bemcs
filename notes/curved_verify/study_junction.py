"""Triple junctions of prescribed-slip faults (rows of 25de1bf): fault networks that cut the plane into blocks.

Slip on every branch = u_minus - u_plus of the two blocks it separates (minus side = -n). Two problems:
- rigid blocks (random rotation + translation per block): exact stress 0;
- non-rigid blocks (u = A x + c + quadratic terms, different per block): exact stress from the dislocation integral on
  the exact branch geometry (Gauss-Legendre per branch, dS/ds by central differences, point dislocations at the branch
  ends; they cancel at junctions), no bemcs involved.

Networks: sq_diag (square + diagonal: straight, non-collinear junctions at two corners), sq_mid (square + vertical
midline: EXACTLY collinear junctions), circ_diam (circle + diameter: a branch off a smooth curve, collinear in the
limit), lens_mid (two circular arcs meeting at 2 x 60 deg corners + the straight midline: curved, non-collinear).
Meshes: even, jittered (+-0.3 h). Frames: global (= main), local, auto.

Run: PYTHONPATH=<worktree> conda run -n bemcs python study_junction.py
"""

import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import bemcs  # noqa: E402


def arc(c, R, a0, a1):
    return lambda u: np.c_[c[0] + R * np.cos(a0 + (a1 - a0) * u), c[1] + R * np.sin(a0 + (a1 - a0) * u)]


def seg(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return lambda u: p[None] + np.asarray(u)[:, None] * (q - p)[None]


def networks():
    """name -> (branches [(curve(u), n_scale)], block(x, y) -> label)."""
    out = {}
    # square [-1, 1]^2 + diagonal (-1,-1)->(1,1); blocks: O outside, A above the diagonal, B below
    sq = [seg((-1, -1), (1, -1)), seg((1, -1), (1, 1)), seg((1, 1), (-1, 1)), seg((-1, 1), (-1, -1))]
    out["sq_diag"] = ([(sq[0], 1), (sq[1], 1), (sq[2], 1), (sq[3], 1), (seg((-1, -1), (1, 1)), 1.41)],
                      lambda x, y: np.where((np.abs(x) > 1) | (np.abs(y) > 1), 0, np.where(y > x, 1, 2)))
    # square + vertical midline: junctions at (0, +-1), the top and bottom sides pass straight through
    sqh = [seg((-1, -1), (0, -1)), seg((0, -1), (1, -1)), sq[1], seg((1, 1), (0, 1)), seg((0, 1), (-1, 1)), sq[3]]
    out["sq_mid"] = ([(b, 0.5 if i in (0, 1, 3, 4) else 1) for i, b in enumerate(sqh)] + [(seg((0, -1), (0, 1)), 1)],
                     lambda x, y: np.where((np.abs(x) > 1) | (np.abs(y) > 1), 0, np.where(x < 0, 1, 2)))
    # circle + diameter
    out["circ_diam"] = ([(arc((0, 0), 1, np.pi, 0), np.pi / 2), (arc((0, 0), 1, 0, -np.pi), np.pi / 2),
                         (seg((-1, 0), (1, 0)), 1)],
                        lambda x, y: np.where(x * x + y * y > 1, 0, np.where(y > 0, 1, 2)))
    # lens: arcs of radius 1 centred at (0, -+cos 60) through (+-sin 60, 0), + midline
    s, c = np.sin(np.pi / 3), np.cos(np.pi / 3)
    up = arc((0, -c), 1, np.pi / 2 + np.pi / 3, np.pi / 2 - np.pi / 3)
    dn = arc((0, c), 1, -np.pi / 2 + np.pi / 3, -np.pi / 2 - np.pi / 3)
    out["lens_mid"] = ([(up, 1.05), (dn, 1.05), (seg((-s, 0), (s, 0)), 1)],
                       lambda x, y: np.where((x * x + (y + c) ** 2 > 1) | (x * x + (y - c) ** 2 > 1), 0,
                                             np.where(y > 0, 1, 2)))
    return out


def mesh_branch(f, n, kind, rng):
    u = np.linspace(0, 1, n + 1)
    if kind == "jitter":
        u[1:-1] += rng.uniform(-0.3, 0.3, n - 1) / n
    return f(u)


def block_fields(kind, rng):
    """Three block displacement fields u_k(x, y) -> (n, 2)."""
    fields = []
    for k in range(3):
        if kind == "rigid":
            w, t = rng.normal(), rng.normal(size=2)
            fields.append(lambda x, y, w=w, t=t: np.c_[t[0] - w * y, t[1] + w * x])
        else:
            A, t, Q = rng.normal(size=(2, 2)), rng.normal(size=2), 0.3 * rng.normal(size=(2, 3))
            fields.append(lambda x, y, A=A, t=t, Q=Q: np.c_[t[0] + A[0, 0] * x + A[0, 1] * y + Q[0, 0] * x * x + Q[0, 1] * x * y + Q[0, 2] * y * y,
                                                           t[1] + A[1, 0] * x + A[1, 1] * y + Q[1, 0] * x * x + Q[1, 1] * x * y + Q[1, 2] * y * y])
    return fields


def sides(f, block):
    """(minus, plus) block labels of a branch, read once on the exact curve at u = 0.5, 0.05 off it."""
    u = np.array([0.5])
    t = f(u + 1e-6) - f(u - 1e-6)
    t /= np.hypot(t[:, 0], t[:, 1])[:, None]
    p, n = f(u)[0], np.array([-t[0, 1], t[0, 0]])
    return int(block(*(p - 0.05 * n))), int(block(*(p + 0.05 * n)))


def slip_fn(mp, fields, x, y):
    """Global slip u_minus - u_plus at points (x, y) of a branch with blocks mp = (minus, plus)."""
    return fields[mp[0]](x, y) - fields[mp[1]](x, y)


def reference(branches, block, fields, X, Y, ng=64, nsub=48):
    g, w = np.polynomial.legendre.leggauss(ng)
    out = np.zeros((3, len(X)))
    for f, _ in branches:
        mp = sides(f, block)
        for j in range(nsub):
            u0, u1 = j / nsub, (j + 1) / nsub
            u = u0 + (u1 - u0) * (g + 1) / 2
            p = f(u)
            d = 1e-6
            tt = f(u + d) - f(u - d)
            tt /= np.hypot(tt[:, 0], tt[:, 1])[:, None]
            Sf = lambda uu: slip_fn(mp, fields, *f(uu).T)  # noqa: E731
            dS = (Sf(u + d) - Sf(u - d)) / (2 * d)  # per du
            b = dS * (w * (u1 - u0) / 2)[:, None]
            s = C.disl_stress(X[:, None] - p[None, :, 0], Y[:, None] - p[None, :, 1], b[None, :, 0], b[None, :, 1])
            out += np.array([C.SIGN * cc.sum(axis=1) for cc in s])
        # end-point dislocations: S jumps from 0 at the start and back to 0 at the end
        for u_end, sgn in ((0.0, 1.0), (1.0, -1.0)):
            ue = np.array([u_end + (1e-7 if u_end == 0 else -1e-7)])
            p = f(ue)
            tt = f(ue + 1e-7) - f(ue - 1e-7)
            tt /= np.hypot(tt[:, 0], tt[:, 1])[:, None]
            S = slip_fn(mp, fields, p[:, 0], p[:, 1])[0] * sgn
            s = C.disl_stress(X - p[0, 0], Y - p[0, 1], S[0], S[1])
            out += np.array([C.SIGN * cc for cc in s])
    return out


def build(branches, block, fields, n, kind, frame, seed=0):
    rng = np.random.default_rng(seed)
    els = bemcs.initialize_els()
    x1, y1, x2, y2, Ss = [], [], [], [], []
    for f, sc in branches:
        mp = sides(f, block)
        p = np.round(mesh_branch(f, max(2, int(round(n * sc))), kind, rng), 12) + 0.0
        x1 += list(p[:-1, 0]); y1 += list(p[:-1, 1]); x2 += list(p[1:, 0]); y2 += list(p[1:, 1])  # noqa: E702
        Ss.append(slip_fn(mp, fields, 0.5 * (p[:-1, 0] + p[1:, 0]), 0.5 * (p[:-1, 1] + p[1:, 1])))
    els.x1, els.y1, els.x2, els.y2 = map(np.array, (x1, y1, x2, y2))
    bemcs.standardize_els_geometry(els, reorder=False)
    S = np.vstack(Ss)
    v = np.c_[S[:, 0] * els.x_shears + S[:, 1] * els.y_shears, S[:, 0] * els.x_normals + S[:, 1] * els.y_normals]
    mesh = C.fault_mesh(els, v, frame)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        x = bemcs.solve(mesh, geometry="planestrain", mu=C.MU, nu=C.NU)
    names = sorted({w.category.__name__ for w in wl})
    return mesh, x, names


def probes(block):
    rng = np.random.default_rng(11)
    P = rng.uniform(-1.6, 1.6, (4000, 2))
    return P


def main():
    C.calibrate()
    res = {}
    for name, (branches, block) in networks().items():
        # probe points at least 0.15 from every branch
        P = probes(block)
        allp = np.vstack([f(np.linspace(0, 1, 400)) for f, _ in branches])
        dmin = np.min(np.hypot(P[:, None, 0] - allp[None, :, 0], P[:, None, 1] - allp[None, :, 1]), axis=1)
        P = P[dmin > 0.15][:120]
        for field_kind in ("rigid", "nonrigid"):
            fields = block_fields(field_kind, np.random.default_rng(3))
            ref = None if field_kind == "rigid" else reference(branches, block, fields, P[:, 0], P[:, 1])
            for kind in ("even", "jitter"):
                for frame in ("global", "local", "auto"):
                    errs, warns = [], []
                    for n in (8, 16, 32, 64):
                        mesh, x, wn = build(branches, block, fields, n, kind, frame)
                        if field_kind == "rigid":
                            tau, sig = C.tractions(mesh, x)
                            errs.append(float(max(np.abs(tau).max(), np.abs(sig).max())))
                        else:
                            f = C.stress_at(mesh, x, P[:, 0], P[:, 1])
                            num = np.array([f["sxx"], f["syy"], f["sxy"]])
                            errs.append(float(np.abs(num - ref).max() / np.abs(ref).max()))
                        warns.append(wn)
                    key = f"{name}|{field_kind}|{kind}|{frame}"
                    res[key] = {"err": errs, "warn": warns}
                    print(key, " ".join(f"{e:.1e}" for e in errs), [w for w in warns[-1]], flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "junction.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
