"""Pressure-layer kernels (notes/viscoelastic_theory.md 3.3, 3.7): the displacement of the body force mu0 grad P of
an incompressible viscous flow, as layers of [P] and [dP/dn] on the surfaces where P jumps.

- one element against direct quadrature of the kernels, displacement and gradient;
- a disk holding P = 1 (one layer, [P] = -1) and P = x (both layers) against the potential solution
  u = grad Phi, laplacian Phi = -mu0 / (lambda0 + 2 mu0) P inside, decaying outside;
- the two-point DtN map (note 3.5b) on a disk and on an open line. The quadratic kernels and the sampling are in
  test_pressure_layer_quadratic.py.
"""

import numpy as np
import pytest
from scipy.integrate import quad

from bemcs.pressure_layer import element_kernels_pressure
from meshes import _els

MU, NU = 1.0, 0.25
LAM = 2 * MU * NU / (1 - 2 * NU)
C0 = MU / (LAM + 2 * MU)
C = (1 - 2 * NU) / (8 * np.pi * MU * (1 - NU))


def _direct(x, y, w, ramp, kind):
    """u_i at (x, y) (local frame, element on [-w, w], normal +y) by quadrature."""
    phi = (lambda s: (w + s) / (2 * w)) if ramp == 0 else (lambda s: (w - s) / (2 * w))

    def k(s, i):
        rx, ry = x - s, y
        r2 = rx * rx + ry * ry
        if kind == 0:  # double layer: dH_i/dn' = -dH_i/dr_y
            return -(rx * ry / r2 if i == 0 else 0.5 * np.log(r2) + ry * ry / r2)
        return -((rx if i == 0 else ry) * 0.5 * np.log(r2))  # single layer: -H_i

    return np.array([MU * C * quad(lambda s: phi(s) * k(s, i), -w, w, points=[np.clip(x, -w, w)], limit=200,
                                   epsabs=1e-14)[0] for i in range(2)])


@pytest.mark.parametrize("kind", [0, 1])
def test_one_element_against_quadrature(kind):
    w, ang = 0.4, 0.7
    x1 = np.array([-w * np.cos(ang), -w * np.sin(ang)]) + 0.2
    x2 = np.array([w * np.cos(ang), w * np.sin(ang)]) + 0.2
    els = _els([x1[0]], [x1[1]], [x2[0]], [x2[1]])
    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.uniform(-1, 1.4, 12), rng.uniform(-1, 1.4, 12)])
    U, S = element_kernels_pressure(pts[:, 0], pts[:, 1], els, mu=MU, nu=NU)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    h = 1e-6
    for o, p in enumerate(pts):
        loc = R.T @ (p - 0.2)
        for ramp in (0, 1):
            np.testing.assert_allclose(U[o, ramp, :, kind], R @ _direct(*loc, w, ramp, kind), atol=1e-11)
            # stress from the gradient by central differences of the direct integral (global frame)
            G = np.zeros((2, 2))
            for j in range(2):
                d = np.zeros(2)
                d[j] = h
                G[:, j] = (R @ _direct(*(R.T @ (p + d - 0.2)), w, ramp, kind)
                           - R @ _direct(*(R.T @ (p - d - 0.2)), w, ramp, kind)) / (2 * h)
            th = G[0, 0] + G[1, 1]
            sig = [LAM * th + 2 * MU * G[0, 0], LAM * th + 2 * MU * G[1, 1], MU * (G[0, 1] + G[1, 0])]
            np.testing.assert_allclose(S[o, ramp, :, kind], sig, atol=2e-6)


def _disk(n):
    th = -np.linspace(0, 2 * np.pi, n + 1)[:-1]  # clockwise: normal out, the inside is the -n side
    x, y = np.cos(th), np.sin(th)
    return _els(x, y, np.roll(x, -1), np.roll(y, -1))


PTS_IN = np.array([[0.3, 0.1], [-0.4, 0.2]])
PTS_OUT = np.array([[1.5, 0.3], [-0.2, -2.0]])


def test_uniform_pressure_in_a_disk():
    """P = 1 inside: u = -(c0 / 2) r inside, -(c0 a^2 / 2) r / r^2 outside, interior stress -(lambda + mu) c0 I
    (exact on the polygon). Second order in h: 6.9e-4, 1.7e-4, 4.3e-5 for n = 32, 64, 128."""
    errs = []
    for n in (32, 64):
        els = _disk(n)
        P = np.r_[PTS_IN, PTS_OUT]
        U, S = element_kernels_pressure(P[:, 0], P[:, 1], els, mu=MU, nu=NU)
        dens = -np.ones(2 * n)  # [P] = 0 - 1
        u = np.einsum("osc,s->oc", U[:, :, :, 0], dens)
        s = np.einsum("osc,s->oc", S[:, :, :, 0], dens)
        ex = np.r_[-(C0 / 2) * PTS_IN, -(C0 / 2) * PTS_OUT / (PTS_OUT**2).sum(1)[:, None]]
        errs.append(np.abs(u - ex).max())
        np.testing.assert_allclose(s[:2], [[-(LAM + MU) * C0, -(LAM + MU) * C0, 0.0]] * 2, atol=1e-10)
    assert errs[1] < 2e-4 and errs[1] < errs[0] / 3.5


def test_linear_pressure_in_a_disk():
    """P = x inside: [P] = -x on the nodes and [dP/dn] = -n_x. Phi = -c0 x r^2 / 8 + c0 x / 4 inside and
    c0 x / (8 r^2) outside (continuous with its gradient). Second order: 5.3e-4, 1.3e-4, 3.4e-5."""
    errs = []
    for n in (32, 64):
        els = _disk(n)
        P = np.r_[PTS_IN, PTS_OUT]
        U, _ = element_kernels_pressure(P[:, 0], P[:, 1], els, mu=MU, nu=NU)
        xd = np.empty(2 * n)
        xd[0::2], xd[1::2] = els.x2, els.x1  # ramp 0 is the value at x2, ramp 1 at x1
        u = np.einsum("osc,s->oc", U[:, :, :, 0], -xd) + np.einsum("osc,s->oc", U[:, :, :, 1], -np.repeat(els.x_normals, 2))
        X, Y = P[:, 0], P[:, 1]
        r2 = X**2 + Y**2
        ex_in = np.column_stack([-C0 * (3 * X**2 + Y**2) / 8 + C0 / 4, -C0 * X * Y / 4])
        ex_out = np.column_stack([C0 / 8 * (Y**2 - X**2) / r2**2, -C0 / 4 * X * Y / r2**2])
        ex = np.where((r2 < 1)[:, None], ex_in, ex_out)
        errs.append(np.abs(u - ex).max())
    assert errs[1] < 2e-4 and errs[1] < errs[0] / 3.5


# ----------------------------------------------------------------------------
# Dirichlet-to-Neumann map of a viscous zone
# ----------------------------------------------------------------------------


def test_dtn_of_a_disk():
    """The two-point map (note 3.5b) with P = x and x^2 - y^2 sampled half an element inside the unit disk (a
    boundary of logarithmic capacity 1, where the single layer is degenerate without the zero-flux row): second
    order, 7.3e-4, 2.0e-4, 5.1e-5 for P = x and 3.9e-3, 8.4e-4, 2.0e-4 for x^2 - y^2 (n = 32, 64, 128). The
    one-point map (9.5e-3, 2.4e-3, 6.0e-4 for P = x) needed P on the boundary itself."""
    from bemcs.pressure_layer import dtn_two_point, run_trace
    errs = []
    for n in (32, 64):
        els = _disk(n)
        xc, yc, nx, ny = els.x_centers, els.y_centers, els.x_normals, els.y_normals
        W = run_trace(els.lengths, True, np.cumsum(els.lengths) - els.lengths / 2)
        R = np.zeros((3 * n, n))
        for e in range(n):
            R[3 * e:3 * e + 3] = W[e]
        off = 0.5 * els.lengths
        xs, ys = xc - off * nx, yc - off * ny  # the zone is the -n side
        _, Dq = dtn_two_point(els, -np.ones(n), R, R, xs, ys, xc - 1e-9 * nx, yc - 1e-9 * ny, offsets=off)
        errs.append((np.abs(Dq @ xs - nx).max(), np.abs(Dq @ (xs**2 - ys**2) - 2 * (xc * nx - yc * ny)).max()))
    assert errs[1][0] < 3e-4 and errs[1][1] < 1.2e-3 and errs[1][0] < errs[0][0] / 3.5


@pytest.mark.slow
def test_dtn_of_an_open_boundary():
    """P = Re 1/(z - i) below a truncated line, sampled half an element below it: dP/dy on the line, 1.9e-4,
    1.2e-5, 2.2e-6 for h = 0.1, 0.05, 0.025 (the one-point map with boundary values: 2.0e-2, 5.2e-3, 1.3e-3)."""
    from bemcs.pressure_layer import dtn_two_point, run_trace
    errs = []
    for h in (0.1, 0.05):
        xs_ = np.arange(-20.0, 20.0 + 1e-9, h)
        n = len(xs_) - 1
        els = _els(xs_[:-1], 0 * xs_[:-1], xs_[1:], 0 * xs_[1:])
        xc = els.x_centers
        W = run_trace(els.lengths, False, xc - xs_[0])
        R = np.zeros((3 * n, n))
        for e in range(n):
            R[3 * e:3 * e + 3] = W[e]
        ys = np.full(n, -0.5 * h)
        _, Dq = dtn_two_point(els, -np.ones(n), R, R, xc, ys, xc, np.full(n, -1e-9 * h), offsets=np.full(n, 0.5 * h))
        P = xc / (xc**2 + (ys - 1) ** 2)
        q, qex = Dq @ P, 2 * xc / (xc**2 + 1) ** 2
        mid = np.abs(xc) < 3
        errs.append(np.abs(q[mid] - qex[mid]).max() / np.abs(qex).max())
    assert errs[1] < 3e-5 and errs[1] < errs[0] / 3.5, errs
