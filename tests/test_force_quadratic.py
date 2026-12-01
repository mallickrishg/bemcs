"""Quadratic line-force kernels (`bemcs.force_quadratic`, notes/quadratic_forces_theory.md section Q), checked independently:

- the linear and constant force densities reproduce the existing linear-force kernels (`element_kernels_force`)
  to rounding near the element (the closed forms of the old kernels lose digits in the far field, where the new
  moments switch to Gauss-Legendre: there the new kernel is the one that matches the reference);
- every kernel (antiplane log / plane-strain Kelvin, displacement and stress, all three shape functions) against
  adaptive high-precision quadrature of the point-source solution, at points 1e-6 to 1e-3 element lengths from
  the nodes, on the element (the two-sided average) and in the far field;
- the jump across the element: traction (+ side) - (average) = -f/2 in plane strain (Kelvin), +f/2 in antiplane;
- equilibrium off the element (div sigma = 0, finite differences) and the mirror symmetry of a reversed element;
- numba against numpy (the reference) at 1e-13.
"""

import mpmath as mp
import numpy as np
import pytest

import bemcs
from bemcs import bemAssembly as ba
from bemcs import force_quadratic as fq

MU, NU = 1.3, 0.27
LAM = 2 * MU * NU / (1 - 2 * NU)
ANGLES = [0.0, np.pi / 6, -2.1]


def _els(x1, y1, x2, y2):
    e = bemcs.initialize_els()
    e.x1, e.y1, e.x2, e.y2 = (np.atleast_1d(np.asarray(v, float)) for v in (x1, y1, x2, y2))
    bemcs.standardize_els_geometry(e, reorder=False)
    return e


def _element(angle, L=2.0, x0=0.3, y0=-0.2):
    return _els(x0, y0, x0 + L * np.cos(angle), y0 + L * np.sin(angle))


def _shape(j, s, w):
    return (s * (s - w) / (2 * w * w), 1 - s * s / (w * w), s * (s + w) / (2 * w * w))[j]


def _local_points(w):
    """Local (x, y) test points: next to both nodes (1e-6 ... 1e-3 element lengths, several directions, on the
    element and on its extension), on the element, and away from it."""
    L = 2 * w
    pts = []
    for d in (1e-6, 1e-5, 1e-4, 1e-3):
        for node in (-w, w):
            out = np.sign(node)
            pts += [(node + out * d * L, 0.0),  # on the extension
                    (node - out * d * L, 0.0),  # on the element, next to the node
                    (node, d * L), (node + out * 0.7 * d * L, -0.7 * d * L), (node - out * 0.5 * d * L, 0.9 * d * L)]
    pts += [(-0.7 * w, 0.0), (0.2 * w, 0.0), (0.0, 1e-3 * w), (0.4 * w, -0.3 * w), (1.7 * w, 0.9 * w),
            (-3.1 * w, 2.0 * w), (5.0 * w, -2.0 * w), (30.0 * w, 12.0 * w)]
    return np.array(pts)


def _to_global(els, xl, yl):
    R = els.rot_mats[0]
    return els.x_centers[0] + R[0, 0] * xl + R[0, 1] * yl, els.y_centers[0] + R[1, 0] * xl + R[1, 1] * yl


def _local_of(els, xo, yo):
    """Local coordinates as the kernels compute them; |y| <= 1e-12 (w + |x|) is on the element (y = 0)."""
    a = float(els.angles[0])
    cs, sn = np.cos(a), np.sin(a)
    dx, dy = xo - els.x_centers[0], yo - els.y_centers[0]
    xl, yl = cs * dx + sn * dy, -sn * dx + cs * dy
    w = float(els.half_lengths[0])
    yl = np.where(np.abs(yl) <= 1e-12 * (w + np.abs(xl)), 0.0, yl)
    return np.column_stack([xl, yl])


# ---------------------------------------------------------------------------
# reference: point-source solutions integrated with mpmath (breakpoint at the projection of the point)
# ---------------------------------------------------------------------------


def _kelvin(rx, ry, fx, fy):
    """Plane-strain Kelvin solution of a unit force (fx, fy) at the origin: ux, uy, sxx, syy, sxy at (rx, ry)."""
    r2 = rx * rx + ry * ry
    cf = 1 / (8 * mp.pi * MU * (1 - NU))
    lnr = mp.log(r2) / 2
    rf = rx * fx + ry * fy
    ux = cf * (-(3 - 4 * NU) * lnr * fx + rx * rf / r2)
    uy = cf * (-(3 - 4 * NU) * lnr * fy + ry * rf / r2)
    c = -1 / (4 * mp.pi * (1 - NU) * r2)
    sxx = c * ((1 - 2 * NU) * (2 * rx * fx - rf) + 2 * rx * rx * rf / r2)
    syy = c * ((1 - 2 * NU) * (2 * ry * fy - rf) + 2 * ry * ry * rf / r2)
    sxy = c * ((1 - 2 * NU) * (rx * fy + ry * fx) + 2 * rx * ry * rf / r2)
    return ux, uy, sxx, syy, sxy


def _log(rx, ry):
    r2 = rx * rx + ry * ry
    return mp.log(r2) / (4 * mp.pi * MU), rx / (2 * mp.pi * r2), ry / (2 * mp.pi * r2)  # uz, sxz, syz


def _reference(xl, yl, w, j, geometry, f_local=None):
    """Local-frame field of node j's density at local (xl, yl); on the element (yl = 0) the two-sided average
    (principal value of the stress)."""
    mp.mp.dps = 30
    xl, yl, w = mp.mpf(xl), mp.mpf(yl), mp.mpf(w)
    brk = [-w] + ([xl] if -w < xl < w else []) + [w]

    def comp(k):
        def integrand(s):
            v = _log(xl - s, yl) if geometry == "antiplane" else _kelvin(xl - s, yl, *f_local)
            return _shape(j, s, w) * v[k]
        if yl == 0 and -w < xl < w:  # principal value: symmetric limit around the point
            eps = mp.mpf(10) ** -12 * w
            return mp.quad(integrand, [-w, xl - eps]) + mp.quad(integrand, [xl + eps, w])
        return mp.quad(integrand, brk, maxdegree=10)
    n = 3 if geometry == "antiplane" else 5
    return np.array([float(comp(k)) for k in range(n)])


def _local_field(U, S, i, col, els, geometry, fd=None):
    """Kernel values of one column at point i, rotated to the element's local frame."""
    R = els.rot_mats[0]
    if geometry == "antiplane":
        sx, sy = S[i, col, 0], S[i, col, 1]
        return np.array([U[i, col, 0], R[0, 0] * sx + R[1, 0] * sy, R[0, 1] * sx + R[1, 1] * sy])
    u = R.T @ U[i, col, :, fd]
    sg = np.array([[S[i, col, 0, fd], S[i, col, 2, fd]], [S[i, col, 2, fd], S[i, col, 1, fd]]])
    sl = R.T @ sg @ R
    return np.array([u[0], u[1], sl[0, 0], sl[1, 1], sl[0, 1]])


@pytest.mark.parametrize("geometry", ["antiplane", "planestrain"])
@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.slow
def test_kernels_match_point_source_quadrature(geometry, angle):
    els = _element(angle)
    w = float(els.half_lengths[0])
    P = _local_points(w)
    xo, yo = _to_global(els, P[:, 0], P[:, 1])
    P = _local_of(els, xo, yo)  # the local coordinates the kernel sees (rounding of the global points)
    U, S = fq.element_kernels_force_quadratic(xo, yo, els, geometry=geometry, mu=MU, nu=NU, use_numba=False)
    worst = 0.0
    for i, (xl, yl) in enumerate(P):
        for j in range(3):
            for fd in ((None,) if geometry == "antiplane" else (0, 1)):
                got = _local_field(U, S, i, j, els, geometry, fd)
                want = _reference(xl, yl, w, j, geometry, None if fd is None else np.eye(2)[fd])
                scale = max(1.0, np.abs(want).max())
                err = np.abs(got - want).max() / scale
                worst = max(worst, err)
                assert err < 1e-11, (i, (xl, yl), j, fd, got, want)
    assert worst < 1e-11


@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("basis", ["linear", "constant"])
@pytest.mark.parametrize("geometry", ["antiplane", "planestrain"])
def test_linear_and_constant_densities_reproduce_linear_kernels(angle, basis, geometry):
    els = _els([0.3, 0.3 + 2 * np.cos(angle)], [-0.2, -0.2 + 2 * np.sin(angle)],
               [0.3 + 2 * np.cos(angle), 1.0 + 2 * np.cos(angle)], [-0.2 + 2 * np.sin(angle), 0.9])
    rng = np.random.default_rng(1)
    xo, yo = rng.uniform(-3, 5, 300), rng.uniform(-3, 4, 300)
    # on-element points and points next to the nodes
    t = np.array([0.1, 0.5, 0.93, 1e-7, 1 - 1e-6])
    xo = np.r_[xo, els.x1[0] + t * (els.x2[0] - els.x1[0]), els.x2[0] + 1e-6, els.x1[1] - 1e-5]
    yo = np.r_[yo, els.y1[0] + t * (els.y2[0] - els.y1[0]), els.y2[0] - 2e-6, els.y1[1] + 1e-5]
    U, S = ba.element_kernels_force(xo, yo, els, geometry=geometry, mu=MU, nu=NU, use_numba=False)
    Uq, Sq = fq.element_kernels_force_quadratic(xo, yo, els, geometry=geometry, mu=MU, nu=NU, use_numba=False)
    P = np.zeros((6, 4))
    for e in range(2):  # ramp 0 = (w+s)/2w: node values (0, 1/2, 1); ramp 1: (1, 1/2, 0)
        P[3 * e: 3 * e + 3, 2 * e] = [0, 0.5, 1]
        P[3 * e: 3 * e + 3, 2 * e + 1] = [1, 0.5, 0]
    if basis == "constant":
        U, S = U[:, 0::2] + U[:, 1::2], S[:, 0::2] + S[:, 1::2]
        P = P[:, 0::2] + P[:, 1::2]
    Ul = np.einsum("os...,sr->or...", Uq, P)
    Sl = np.einsum("os...,sr->or...", Sq, P)
    np.testing.assert_allclose(Ul, U, rtol=0, atol=2e-14 * np.abs(U).max())
    np.testing.assert_allclose(Sl, S, rtol=0, atol=2e-14 * np.abs(S).max())


@pytest.mark.parametrize("geometry", ["antiplane", "planestrain"])
def test_far_field_beats_linear_closed_form(geometry):
    """At R = 50 and 100 half-lengths the linear kernel's closed form loses digits; the quadratic one (Gauss-Legendre
    there) matches the quadrature reference to rounding."""
    els = _element(0.4)
    w = float(els.half_lengths[0])
    P = np.array([[50 * w, 3 * w], [-70 * w, -70 * w]])
    xo, yo = _to_global(els, P[:, 0], P[:, 1])
    P = _local_of(els, xo, yo)
    U, S = fq.element_kernels_force_quadratic(xo, yo, els, geometry=geometry, mu=MU, nu=NU, use_numba=False)
    for i, (xl, yl) in enumerate(P):
        for j in range(3):
            for fd in ((None,) if geometry == "antiplane" else (0, 1)):
                got = _local_field(U, S, i, j, els, geometry, fd)
                want = _reference(xl, yl, w, j, geometry, None if fd is None else np.eye(2)[fd])
                np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-16)


@pytest.mark.parametrize("geometry", ["antiplane", "planestrain"])
def test_traction_jump_is_the_line_force(geometry):
    """Across the element the traction jumps by the local force density: sigma.n (+ side) - average = -f/2 for
    the Kelvin kernels, +f/2 for antiplane (mu lap u = f delta). Displacement is continuous."""
    els = _element(0.7)
    w = float(els.half_lengths[0])
    s = np.array([-0.8, -0.3, 0.0, 0.45, 0.9]) * w
    d = 1e-9 * w
    pts = {k: _to_global(els, s, k * d * np.ones_like(s)) for k in (-1, 0, 1)}
    K = {k: fq.element_kernels_force_quadratic(*pts[k], els, geometry=geometry, mu=MU, nu=NU, use_numba=False)
         for k in pts}
    nx, ny = els.x_normals[0], els.y_normals[0]
    for j in range(3):
        f = _shape(j, s, w)
        for fd in ((None,) if geometry == "antiplane" else (0, 1)):
            def trac(k):
                U, S = K[k]
                if geometry == "antiplane":
                    return U[:, j, 0], S[:, j, 0] * nx + S[:, j, 1] * ny
                tx = S[:, j, 0, fd] * nx + S[:, j, 2, fd] * ny
                ty = S[:, j, 2, fd] * nx + S[:, j, 1, fd] * ny
                return U[:, j, :, fd], np.stack([tx, ty], axis=1)
            (up, tp), (u0, t0), (um, tm) = trac(1), trac(0), trac(-1)
            np.testing.assert_allclose(up, u0, atol=1e-8)
            np.testing.assert_allclose(um, u0, atol=1e-8)
            if geometry == "antiplane":
                np.testing.assert_allclose(tp - t0, f / 2, atol=1e-7)
                np.testing.assert_allclose(tm - t0, -f / 2, atol=1e-7)
            else:
                fdir = els.rot_mats[0][:, fd]  # local direction fd in global components
                np.testing.assert_allclose(tp - t0, -np.outer(f, fdir) / 2, atol=1e-7)
                np.testing.assert_allclose(tm - t0, np.outer(f, fdir) / 2, atol=1e-7)


@pytest.mark.parametrize("geometry", ["antiplane", "planestrain"])
def test_equilibrium_off_the_element(geometry):
    """div sigma = 0 away from the element (central differences), and the stress is the Hooke stress of the
    displacement gradient."""
    els = _element(-0.5)
    rng = np.random.default_rng(3)
    x0 = els.x_centers[0] + rng.uniform(-2.5, 2.5, 12)
    y0 = els.y_centers[0] + rng.uniform(-2.5, 2.5, 12)
    keep = np.hypot(x0 - els.x_centers[0], y0 - els.y_centers[0]) > 0  # all
    x0, y0 = x0[keep], y0[keep]
    h = 1e-4
    off = [(0, 0), (h, 0), (-h, 0), (0, h), (0, -h)]
    K = [fq.element_kernels_force_quadratic(x0 + a, y0 + b, els, geometry=geometry, mu=MU, nu=NU, use_numba=False)
         for a, b in off]
    U0, S0 = K[0]
    dUx = (K[1][0] - K[2][0]) / (2 * h)
    dUy = (K[3][0] - K[4][0]) / (2 * h)
    dSx = (K[1][1] - K[2][1]) / (2 * h)
    dSy = (K[3][1] - K[4][1]) / (2 * h)
    scale = np.abs(S0).max()
    if geometry == "antiplane":
        np.testing.assert_allclose(dSx[..., 0] + dSy[..., 1], 0, atol=1e-6 * scale)
        np.testing.assert_allclose(MU * dUx[..., 0], S0[..., 0], atol=1e-6 * scale)
        np.testing.assert_allclose(MU * dUy[..., 0], S0[..., 1], atol=1e-6 * scale)
        return
    np.testing.assert_allclose(dSx[:, :, 0] + dSy[:, :, 2], 0, atol=1e-6 * scale)  # d sxx/dx + d sxy/dy
    np.testing.assert_allclose(dSx[:, :, 2] + dSy[:, :, 1], 0, atol=1e-6 * scale)  # d sxy/dx + d syy/dy
    exx, eyy = dUx[:, :, 0], dUy[:, :, 1]
    exy = 0.5 * (dUy[:, :, 0] + dUx[:, :, 1])
    np.testing.assert_allclose(LAM * (exx + eyy) + 2 * MU * exx, S0[:, :, 0], atol=1e-6 * scale)
    np.testing.assert_allclose(LAM * (exx + eyy) + 2 * MU * eyy, S0[:, :, 1], atol=1e-6 * scale)
    np.testing.assert_allclose(2 * MU * exy, S0[:, :, 2], atol=1e-6 * scale)


@pytest.mark.parametrize("geometry", ["antiplane", "planestrain"])
def test_reversed_element_is_the_same_source(geometry):
    """Reversing an element swaps its nodes (x1 <-> x2) and flips its local frame (t, n -> -t, -n): the same physical
    force gives the same field."""
    a = _els(0.2, -0.1, 1.9, 0.8)
    b = _els(1.9, 0.8, 0.2, -0.1)
    rng = np.random.default_rng(5)
    xo = np.r_[rng.uniform(-2, 4, 40), 1.05, 0.2 + 1e-5]
    yo = np.r_[rng.uniform(-2, 3, 40), 0.35, -0.1]
    Ua, Sa = fq.element_kernels_force_quadratic(xo, yo, a, geometry=geometry, mu=MU, nu=NU, use_numba=False)
    Ub, Sb = fq.element_kernels_force_quadratic(xo, yo, b, geometry=geometry, mu=MU, nu=NU, use_numba=False)
    sign = 1.0 if geometry == "antiplane" else -1.0
    # 1e-10: the last point is 1e-5 from a node, where the two frames round its local coordinates differently
    np.testing.assert_allclose(Ua, sign * Ub[:, ::-1], rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(Sa, sign * Sb[:, ::-1], rtol=1e-10, atol=1e-13)


@pytest.mark.numba
@pytest.mark.parametrize("geometry", ["antiplane", "planestrain"])
def test_numba_matches_numpy(geometry):
    t = np.linspace(0, 2 * np.pi, 13)[:-1]
    P = np.column_stack([np.cos(t) * (1 + 0.3 * np.sin(3 * t)), 0.8 * np.sin(t)])
    Q = np.roll(P, -1, axis=0)
    els = _els(P[:, 0], P[:, 1], Q[:, 0], Q[:, 1])
    rng = np.random.default_rng(2)
    xo = np.r_[rng.uniform(-3, 3, 150), els.x_centers, els.x1 + 1e-6, 40.0]
    yo = np.r_[rng.uniform(-3, 3, 150), els.y_centers, els.y1 - 1e-7, -25.0]
    a = fq.element_kernels_force_quadratic(xo, yo, els, geometry=geometry, mu=MU, nu=NU, use_numba=False)
    b = fq.element_kernels_force_quadratic(xo, yo, els, geometry=geometry, mu=MU, nu=NU, use_numba=True)
    for x, y in zip(a, b):
        np.testing.assert_allclose(y, x, rtol=0, atol=1e-13 * np.abs(x).max())
