"""Force hat basis (basis "hat" on the quadratic-force element DOFs: values at x1, midpoint, x2),
checked from its definition, independently of how it is built (verifier session, 2026-11-30).

- reproduction: every quadratic in arc length (times a constant global vector) is in the span of
  one chain, up to free ends; independent quadratics on the branches of a triple junction and on
  both sides of a break; constants on a closed loop
- no cubic on chains of 4+ elements (the span is the C1 quadratic spline, not more)
- C1 along a chain for any coefficients; normalization (unit value at the own centre); support
- element-centre collocation of a smooth F converges at third order up to the free ends
- the hat kernels equal the quadratic-element kernels times the transform
"""

import numpy as np
import pytest

import bemcs
from bemcs import bemAssembly as ba

RNG = np.random.default_rng(7)


def _els(x1, y1, x2, y2):
    els = bemcs.initialize_els()
    els.x1, els.y1 = np.asarray(x1, float), np.asarray(y1, float)
    els.x2, els.y2 = np.asarray(x2, float), np.asarray(y2, float)
    bemcs.standardize_els_geometry(els, reorder=False)
    return els


def _polyline(P, flip=None):
    """Elements along the points P (m, 2); flip[k] reverses element k's orientation."""
    P = np.asarray(P, float)
    a, b = P[:-1].copy(), P[1:].copy()
    if flip is not None:
        f = np.asarray(flip, bool)
        a[f], b[f] = P[1:][f], P[:-1][f]
    return a, b


def _chain(kind, n, flip=True):
    """Points of a chain: straight with non-uniform spacing, or a curved arc."""
    u = np.sort(np.r_[0.0, RNG.uniform(0, 1, n - 1), 1.0]) if n > 1 else np.array([0.0, 1.0])
    u = 0.5 * u + 0.5 * np.linspace(0, 1, n + 1)  # keep the spacing ratio bounded
    if kind == "straight":
        P = np.c_[-1 + 2.5 * u, 0.3 + 0.4 * u]
    else:
        th = 0.2 + 1.8 * u
        P = np.c_[1.7 * np.cos(th), 1.7 * np.sin(th)]
    fl = RNG.uniform(size=n) < 0.5 if flip else None
    return P, fl


def _arclength_nodes(P):
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]


def _T(els, geometry, breaks=None):
    T = ba.basis_transform(els, kind="force", basis="hat", geometry=geometry, breaks=breaks)
    n = len(els.x_centers)
    return T if geometry == "antiplane" else T.reshape(6 * n, 2 * n)


def _targets(els, segs, geometry):
    """Element-DOF vector (x1, mid, x2 values, local frame) of a field given per element by a function
    of the global point: segs = list of (element indices, f(x, y) -> (n_pts, pe) global)."""
    n = len(els.x_centers)
    pe = 1 if geometry == "antiplane" else 2
    v = np.zeros((n, 3, pe))
    for idx, f in segs:
        for e in idx:
            xs = np.array([els.x1[e], els.x_centers[e], els.x2[e]])
            ys = np.array([els.y1[e], els.y_centers[e], els.y2[e]])
            g = np.asarray(f(xs, ys), float).reshape(3, pe)
            v[e] = g if pe == 1 else g @ np.asarray(els.rot_mats[e])  # local = R^T g, row form
    return v.ravel()


def _residual(T, target):
    c, *_ = np.linalg.lstsq(T, target, rcond=None)
    return np.abs(T @ c - target).max() / max(np.abs(target).max(), 1e-300)


def _arc_field(P, coeffs, vec):
    """f(x, y) = poly(arc length of the nearest polyline point) * vec, for points on the polyline P."""
    sn = _arclength_nodes(P)

    def f(x, y):
        out = []
        for xi, yi in zip(x, y):
            best = None
            for k in range(len(P) - 1):
                d = P[k + 1] - P[k]
                L = np.hypot(*d)
                t = np.clip(((xi - P[k, 0]) * d[0] + (yi - P[k, 1]) * d[1]) / L**2, 0, 1)
                dist = np.hypot(xi - P[k, 0] - t * d[0], yi - P[k, 1] - t * d[1])
                if best is None or dist < best[0]:
                    best = (dist, sn[k] + t * L)
            out.append(np.polyval(coeffs, best[1]) * np.asarray(vec, float))
        return np.array(out)

    return f


GEOMS = ["planestrain", "antiplane"]


def _vec(geometry):
    return [1.0] if geometry == "antiplane" else [0.6, -1.3]


@pytest.mark.parametrize("geometry", GEOMS)
@pytest.mark.parametrize("shape", ["straight", "arc"])
@pytest.mark.parametrize("n,deg", [(1, 0), (2, 1), (3, 2), (4, 2), (9, 2)])
def test_chain_reproduces_polynomials_up_to_free_ends(geometry, shape, n, deg):
    P, fl = _chain(shape, n)
    els = _els(*_polyline(P, fl)[0].T, *_polyline(P, fl)[1].T)
    T = _T(els, geometry)
    assert T.shape[1] == n * (1 if geometry == "antiplane" else 2)
    for d in range(deg + 1):
        coeffs = RNG.normal(size=d + 1)
        tgt = _targets(els, [(range(n), _arc_field(P, coeffs, _vec(geometry)))], geometry)
        assert _residual(T, tgt) < 1e-10, (n, d)


@pytest.mark.parametrize("geometry", GEOMS)
def test_chain_has_no_cubic(geometry):
    P, fl = _chain("straight", 8)
    els = _els(*_polyline(P, fl)[0].T, *_polyline(P, fl)[1].T)
    tgt = _targets(els, [(range(8), _arc_field(P, [1.0, 0, 0, 0], _vec(geometry)))], geometry)
    assert _residual(_T(els, geometry), tgt) > 1e-4


def _node_slopes(els, e, vals, forward):
    """d/d(arc length along the walk) at the walk start and end of element e from (x1, mid, x2) values."""
    L = 2 * els.half_lengths[e]
    f0, f1, f2 = vals
    d_x1 = (-3 * f0 + 4 * f1 - f2) / L  # along t at x1
    d_x2 = (f0 - 4 * f1 + 3 * f2) / L
    return (d_x1, d_x2) if forward else (-d_x2, -d_x1)


@pytest.mark.parametrize("geometry", GEOMS)
def test_chain_is_c1_for_any_coefficients(geometry):
    n = 7
    P, fl = _chain("arc", n)
    els = _els(*_polyline(P, fl)[0].T, *_polyline(P, fl)[1].T)
    pe = 1 if geometry == "antiplane" else 2
    vals = (_T(els, geometry) @ RNG.normal(size=n * pe)).reshape(n, 3, pe)
    g = vals if pe == 1 else np.stack(
        [vals[e] @ np.asarray(els.rot_mats[e]).T for e in range(n)])  # global (x1, mid, x2)
    for k in range(n - 1):
        fwd_k, fwd_n = not fl[k], not fl[k + 1]
        end_k = g[k, 2] if fwd_k else g[k, 0]
        start_n = g[k + 1, 0] if fwd_n else g[k + 1, 2]
        np.testing.assert_allclose(end_k, start_n, atol=1e-12)
        sk = _node_slopes(els, k, g[k], fwd_k)[1]
        sn = _node_slopes(els, k + 1, g[k + 1], fwd_n)[0]
        # elements are chords of an arc: the slope in the global frame is continuous (vector spline)
        np.testing.assert_allclose(sk, sn, atol=1e-10)


@pytest.mark.parametrize("geometry", GEOMS)
def test_normalization_and_support(geometry):
    n = 9
    P, fl = _chain("straight", n)
    els = _els(*_polyline(P, fl)[0].T, *_polyline(P, fl)[1].T)
    pe = 1 if geometry == "antiplane" else 2
    T = _T(els, geometry).reshape(n, 3, pe, n, pe)
    for p in range(n):
        np.testing.assert_allclose(T[p, 1, :, p, :], np.eye(pe), atol=1e-13)  # own centre, own frame
        nz = sorted({e for e in range(n) if np.abs(T[e, :, :, p, :]).max() > 1e-14})
        if 3 <= p <= n - 4:
            assert nz == [p - 1, p, p + 1], (p, nz)
        else:  # hats 0..2 (and the last three) also carry a share of the tip B-spline
            assert set(nz) <= set(range(max(0, p - 1), min(n, p + 2))) | {0, n - 1}, (p, nz)


@pytest.mark.parametrize("geometry", GEOMS)
def test_triple_junction_branches_are_independent(geometry):
    # three branches of 4 elements meeting at the origin; elements alternately reversed
    arms = []
    for ang in (0.3, 2.2, 4.1):
        r = np.r_[0.0, np.cumsum(RNG.uniform(0.2, 0.35, 4))]
        arms.append(np.c_[r * np.cos(ang + 0.1 * r), r * np.sin(ang + 0.1 * r)])
    a, b, segs, start = [], [], [], 0
    for P in arms:
        fl = RNG.uniform(size=4) < 0.5
        pa, pb = _polyline(P, fl)
        a.append(pa), b.append(pb)
        segs.append((range(start, start + 4), _arc_field(P, RNG.normal(size=3), RNG.normal(size=len(_vec(geometry))))))
        start += 4
    a, b = np.vstack(a), np.vstack(b)
    els = _els(a[:, 0], a[:, 1], b[:, 0], b[:, 1])
    T = _T(els, geometry)
    assert T.shape[1] == 12 * (1 if geometry == "antiplane" else 2)
    assert _residual(T, _targets(els, segs, geometry)) < 1e-10


@pytest.mark.parametrize("geometry", GEOMS)
def test_break_splits_the_chain(geometry):
    n = 10
    P, fl = _chain("straight", n)
    els = _els(*_polyline(P, fl)[0].T, *_polyline(P, fl)[1].T)
    segs = [(range(0, 4), _arc_field(P, RNG.normal(size=3), _vec(geometry))),
            (range(4, n), _arc_field(P, RNG.normal(size=3), _vec(geometry)[::-1]))]
    tgt = _targets(els, segs, geometry)
    assert _residual(_T(els, geometry, breaks=[P[4]]), tgt) < 1e-10
    assert _residual(_T(els, geometry), tgt) > 1e-4  # without the break: one C1 spline


@pytest.mark.parametrize("geometry", GEOMS)
def test_closed_loop(geometry):
    n = 16
    th = np.sort(2 * np.pi * (np.arange(n) + 0.3 * RNG.uniform(size=n)) / n)
    P = np.c_[np.cos(th), 0.8 * np.sin(th)]
    P = np.vstack([P, P[:1]])
    fl = RNG.uniform(size=n) < 0.5
    els = _els(*_polyline(P, fl)[0].T, *_polyline(P, fl)[1].T)
    T = _T(els, geometry)
    assert T.shape[1] == n * (1 if geometry == "antiplane" else 2)
    const = lambda x, y: np.tile(_vec(geometry), (len(x), 1))  # noqa: E731
    assert _residual(T, _targets(els, [(range(n), const)], geometry)) < 1e-10


def _collocation_error(n, geometry):
    """Collocate F = smooth(arc) * vec at element centres with the hats; max error at nodes and centres."""
    P = np.c_[np.linspace(0, 2, n + 1), 0.1 * np.linspace(0, 2, n + 1) ** 2]
    els = _els(*_polyline(P)[0].T, *_polyline(P)[1].T)
    pe = 1 if geometry == "antiplane" else 2
    T = _T(els, geometry).reshape(n, 3, pe, n * pe)
    fun = lambda s: np.exp(0.8 * s) * np.cos(1.3 * s)  # noqa: E731
    sn = _arclength_nodes(P)
    vec = np.asarray(_vec(geometry))
    # true F at (x1, mid, x2) in local frame (arc length of the chord points: chain ~ straight-ish)
    want = np.zeros((n, 3, pe))
    for e in range(n):
        L = sn[e + 1] - sn[e]
        R = np.eye(1) if pe == 1 else np.asarray(els.rot_mats[e])
        for j, s in enumerate((sn[e], sn[e] + L / 2, sn[e + 1])):
            want[e, j] = (fun(s) * vec) @ R if pe == 2 else fun(s) * vec
    A = T[:, 1].reshape(n * pe, n * pe)  # centre values
    c = np.linalg.solve(A, want[:, 1].ravel())
    got = (T.reshape(n * 3 * pe, n * pe) @ c).reshape(n, 3, pe)
    return np.abs(got - want).max()


@pytest.mark.parametrize("geometry", GEOMS)
def test_centre_collocation_converges_to_the_free_ends(geometry):
    e = [_collocation_error(n, geometry) for n in (8, 16, 32, 64)]
    rates = np.log2(np.array(e[:-1]) / np.array(e[1:]))
    assert rates[-2:].min() > 2.75, (e, rates)  # measured 2.57, 2.81, 2.91 (third order)


@pytest.mark.parametrize("geometry", GEOMS)
def test_hat_kernels_are_quadratic_kernels_times_T(geometry):
    n = 6
    P, fl = _chain("arc", n)
    els = _els(*_polyline(P, fl)[0].T, *_polyline(P, fl)[1].T)
    xo, yo = np.array([0.1, -0.5, 2.0]), np.array([0.4, 1.9, 0.3])
    kw = {"nu": 0.3} if geometry == "planestrain" else {}
    Uh, Sh, _ = bemcs.get_force_kernels(xo, yo, els, geometry=geometry, mu=1.2, basis="hat", use_numba=False, **kw)
    Uq, Sq, _ = bemcs.get_force_kernels(xo, yo, els, geometry=geometry, mu=1.2, basis="quadratic",
                                        use_numba=False, **kw)
    T = _T(els, geometry)
    if geometry == "antiplane":
        np.testing.assert_allclose(Uh, np.einsum("osc,sp->opc", Uq, T), rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(Sh, np.einsum("osc,sp->opc", Sq, T), rtol=1e-12, atol=1e-14)
    else:
        T4 = T.reshape(3 * n, 2, n, 2)
        np.testing.assert_allclose(Uh, np.einsum("oscl,slpm->opcm", Uq, T4), rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(Sh, np.einsum("oscl,slpm->opcm", Sq, T4), rtol=1e-12, atol=1e-14)
