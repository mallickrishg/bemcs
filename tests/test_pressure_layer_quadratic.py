"""Pressure-layer kernels on quadratic elements and the two-point Dirichlet-to-Neumann map (notes/viscoelastic_theory.md
sections 3.3, 3.5b and 3.7), checked independently of the operator:

- the closed-form element moments against high-precision quadrature, on the element, next to a node and in the
  far field (Gauss-Legendre there);
- the quadratic kernels reduce to the linear-ramp ones and to bemcs's force kernels; the double layer of a uniform
  P is the line force mu0 [P] n;
- no node singularity for continuous densities;
- the DtN map is second order on a circle, on a jittered square away from its corners, and across a slit (a
  fault) where P jumps; the old one-point map with averaged node values was first order on a circle and did not
  converge on an irregular mesh;
- end to end, the layer of a disk holding a harmonic P reproduces the Newtonian-potential solution at second order;
- the numba kernels (the default backend) agree with the numpy ones (the reference) to rounding.
"""

import warnings

import mpmath as mp
import numpy as np
import pytest

import bemcs
from bemcs import bemAssembly as ba
from bemcs import pressure_layer as pl

MU, NU = 1.3, 0.27
LAM = 2 * MU * NU / (1 - 2 * NU)


def _els(x1, y1, x2, y2):
    e = bemcs.initialize_els()
    e.x1, e.y1, e.x2, e.y2 = (np.asarray(v, float) for v in (x1, y1, x2, y2))
    bemcs.standardize_els_geometry(e, reorder=False)
    return e


def _polygon(P):
    P = np.asarray(P, float)
    Q = np.roll(P, -1, axis=0)
    return _els(P[:, 0], P[:, 1], Q[:, 0], Q[:, 1])


def _circle(N, R=1.0):
    t = np.linspace(0, 2 * np.pi, N + 1)[:-1]
    return _polygon(R * np.column_stack([np.cos(t), np.sin(t)]))


@pytest.mark.numba
def test_numba_kernels_match_numpy():
    """Moments, pressure layer, quadratic line force and Laplace layers: numba vs numpy on a non-convex closed
    curve, at random points, on nodes and midpoints (the layer's own collocation points), next to nodes, in the far
    field (Gauss-Legendre) and across the NEAR switch. Kernels to 1e-13 of their largest entry; each moment to
    1e-12 of its largest value (closed forms just inside NEAR half-lengths cancel two primitives, so one ulp of a
    logarithm shows up as ~1e-14 there, in both backends alike)."""
    t = np.linspace(0, 2 * np.pi, 41)[:-1]
    r = 1 + 0.2 * np.cos(3 * t)
    els = _polygon(np.column_stack([r * np.cos(t), r * np.sin(t)]))
    rng = np.random.default_rng(1)
    xo = np.concatenate([rng.uniform(-3, 3, 300), els.x1, els.x_centers, 0.5 * (els.x1 + els.x_centers) + 1e-9,
                         els.x1 + 1e-7, [30.0, 300.0, 3e4]])
    yo = np.concatenate([rng.uniform(-3, 3, 300), els.y1, els.y_centers, 0.5 * (els.y1 + els.y_centers),
                         els.y1 - 1e-7, [1.0, -200.0, 1e4]])
    for f, kw in ((pl.element_kernels_pressure_q, dict(mu=MU, nu=NU)),
                  (pl.element_kernels_line_force_q, dict(mu=MU, nu=NU)), (pl.laplace_q, {})):
        for a, b in zip(f(xo, yo, els, use_numba=False, **kw), f(xo, yo, els, use_numba=True, **kw)):
            assert a.shape == b.shape
            assert np.abs(b - a).max() <= 1e-13 * np.abs(a).max(), (f.__name__, np.abs(b - a).max() / np.abs(a).max())
    w = 0.7
    ang = rng.uniform(0, 2 * np.pi, 400)
    R = w * np.concatenate([rng.uniform(0, 8, 300), pl.NEAR * (1 + rng.uniform(-1e-3, 1e-3, 100))])
    x = np.concatenate([R * np.cos(ang), [w, -w, w * (1 - 1e-6), 0.1, 2 * w]])
    y = np.concatenate([R * np.sin(ang), [1e-14 * w, -1e-14 * w, 1e-7, 1e-12, 1e-10]])
    Ma, Mb = pl.moments(x, y, w, use_numba=False), pl.moments(x, y, w, use_numba=True)
    assert set(Ma) == set(Mb)
    for k in Ma:
        assert np.abs(Mb[k] - Ma[k]).max() <= 1e-12 * np.abs(Ma[k]).max(), k


@pytest.mark.parametrize("x, y", [(0.2, 0.3), (0.5 + 1e-6, 1e-6), (0.1, 1e-9), (-3.0, 2.0), (300.0, 100.0),
                                  (30000.0, 10000.0)])
def test_element_moments_match_quadrature(x, y):
    """Closed form near the element (endpoint-factored), Gauss-Legendre beyond 4 half-lengths: the closed form
    alone lost 1e-6 at R/w ~ 600 and 1e-3 at 6000 by cancelling two large primitives."""
    w = 0.5
    M = pl.moments(np.array([x]), np.array([y]), w)
    X, Y = mp.mpf(x), mp.mpf(y)
    lnr = lambda t: mp.log(t * t + Y * Y) / 2  # noqa: E731
    integrand = {"L0": lambda s: lnr(X - s), "X2": lambda s: s * s * (X - s) * lnr(X - s),
                 "Y1_y": lambda s: s * (Y * Y / ((X - s) ** 2 + Y * Y) + lnr(X - s)),
                 "L2_xx": lambda s: s * s * (Y * Y - (X - s) ** 2) / ((X - s) ** 2 + Y * Y) ** 2,
                 "X1_xy": lambda s: -s * Y * ((X - s) ** 2 - Y * Y) / ((X - s) ** 2 + Y * Y) ** 2}
    with mp.workdps(40):
        for name, f in integrand.items():
            pts = [-w, X, w] if -w < x < w else [-w, w]
            ref = float(mp.quad(f, pts))
            assert abs(M[name][0] - ref) <= 1e-9 * abs(ref) + 1e-14, (name, M[name][0], ref)


def test_quadratic_kernels_reduce_to_the_linear_ones():
    """A linear density on the quadratic element (nodal 0, 1/2, 1) is the linear ramp of the existing kernels, and
    the quadratic line force is bemcs's linear force element, also 1e-5 from a node."""
    E = _els([0.2, 1.0], [0.1, 0.4], [1.0, 1.7], [0.4, 0.2])
    xo, yo = np.array([0.5, 2.5, 1.0, 1.0 + 1e-5]), np.array([0.9, -0.5, 0.7, 0.4 + 1e-5])
    ramp = np.array([0.0, 0.5, 1.0])
    Uq, Sq = pl.element_kernels_pressure_q(xo, yo, E, mu=MU, nu=NU)
    Ul, Sl = pl.element_kernels_pressure(xo, yo, E, mu=MU, nu=NU)
    assert np.allclose(np.einsum("osck,s->ock", Uq[:, :3], ramp), Ul[:, 0], rtol=0, atol=1e-12)
    # stresses away from the node; 1e-5 from it the old linear forms (expanded x^2 - 2wx + w^2 + y^2) are off by
    # 2e-8 and the new ones by 1e-13 (a 40-digit reference)
    assert np.allclose(np.einsum("osck,s->ock", Sq[:3, :3], ramp), Sl[:3, 0], rtol=0, atol=1e-10)
    assert np.allclose(Sq[3, :3, :, 0].T @ ramp, [0.400688246647, -0.52158434039, -0.448757005072], rtol=0, atol=1e-11)
    SLq, DLq = pl.laplace_q(xo, yo, E)
    SLl, DLl = pl.laplace_element_integrals(xo, yo, E)
    assert np.allclose(SLq[:, :3] @ ramp, SLl[:, 0], atol=1e-13) and np.allclose(DLq[:, :3] @ ramp, DLl[:, 0], atol=1e-13)
    Uf, Sf = pl.element_kernels_line_force_q(xo, yo, E, mu=MU, nu=NU)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Ub, Sb, _ = ba.get_kernels(xo, yo, bemcs.Mesh(E, labels="force", basis={"force": "linear"}),
                                   geometry="planestrain", mu=MU, nu=NU)
    assert np.allclose(np.einsum("oscf,s->ocf", Uf[:, :3], ramp), Ub[:, 0], rtol=1e-12, atol=1e-14)
    assert np.allclose(np.einsum("oscf,s->ocf", Sf[:, :3], ramp), Sb[:, 0], rtol=1e-10, atol=1e-12)


def test_quadratic_density_matches_quadrature():
    """A genuinely quadratic density, rotated element: displacement against quadrature, stress against finite
    differences of the displacement."""
    th, w = 0.4, 0.7
    E = _els([0.3 - w * np.cos(th)], [-0.2 - w * np.sin(th)], [0.3 + w * np.cos(th)], [-0.2 + w * np.sin(th)])
    rho = lambda s: 1 + 0.3 * s - 2 * s * s  # noqa: E731
    nod = np.array([rho(-w), rho(0.0), rho(w)])
    c = (1 - 2 * NU) / (8 * np.pi * MU * (1 - NU))
    for a, b in [(0.5, 0.4), (3.0, -2.0)]:
        cs, sn = np.cos(th), np.sin(th)
        X, Y = cs * (a - 0.3) + sn * (b + 0.2), -sn * (a - 0.3) + cs * (b + 0.2)
        q = lambda f: float(mp.quad(f, [-w, w]))  # noqa: E731
        r2 = lambda s: (X - s) ** 2 + Y ** 2  # noqa: E731
        dbl = [MU * c * q(lambda s: -rho(s) * (X - s) * Y / r2(s)),
               MU * c * q(lambda s: -rho(s) * (mp.log(r2(s)) / 2 + Y ** 2 / r2(s)))]
        sgl = [-MU * c * q(lambda s: rho(s) * (X - s) * mp.log(r2(s)) / 2),
               -MU * c * q(lambda s: rho(s) * Y * mp.log(r2(s)) / 2)]
        R = np.array([[cs, -sn], [sn, cs]])
        U, S = pl.element_kernels_pressure_q([a], [b], E, mu=MU, nu=NU)
        u = np.einsum("sck,s->ck", U[0], nod)
        ref = np.column_stack([R @ dbl, R @ sgl])
        assert np.abs(u - ref).max() < 1e-13 * np.abs(ref).max()
        h = 1e-5
        du = lambda dx, dy: np.einsum("sck,s->ck", pl.element_kernels_pressure_q([a + dx], [b + dy], E, mu=MU, nu=NU)[0][0], nod)  # noqa: E731
        gx, gy = (du(h, 0) - du(-h, 0)) / (2 * h), (du(0, h) - du(0, -h)) / (2 * h)
        tr = gx[0] + gy[1]
        sfd = np.stack([LAM * tr + 2 * MU * gx[0], LAM * tr + 2 * MU * gy[1], MU * (gy[0] + gx[1])])
        s = np.einsum("sck,s->ck", S[0], nod)
        assert np.abs(s - sfd).max() < 1e-8 * np.abs(s).max()


@pytest.mark.parametrize("mu", [1.0, 3.7])
def test_double_layer_of_uniform_P_is_the_line_force_mu0_P_n(mu):
    """Inside and outside a polygon holding P = 1: the double layer equals the line force of density mu0 (the
    factor the operator's dropped boundary line force needs)."""
    E = _circle(40)
    xo, yo = np.array([0.3, 1.6]), np.array([0.2, -0.4])
    U, _ = pl.element_kernels_pressure_q(xo, yo, E, mu=mu, nu=0.3)
    Uf, _ = pl.element_kernels_line_force_q(xo, yo, E, mu=mu, nu=0.3)
    one = np.ones(U.shape[1])
    assert np.allclose(np.einsum("osc,s->oc", U[..., 0], one), mu * np.einsum("osc,s->oc", Uf[..., 1], one), rtol=1e-12)


def test_no_node_singularity_for_continuous_densities():
    """Stress approaching a shared node of two collinear elements: bounded for a continuous [P] (the double
    layer's 1/r kernel) and for any [dP/dn] (the single layer's kernel), log-growing for a [P] that jumps."""
    E = _els([-1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0])
    cont = np.array([0.0, 0.5, 1.0, 1.0, 0.5, 0.0])  # a hat on the node
    jump = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    vals = {}
    for d in (1e-3, 1e-7):
        _, S = pl.element_kernels_pressure_q([0.0], [d], E, mu=1.0, nu=0.25)
        vals[d] = [np.abs(S[0, :, :, 0].T @ cont).max(), np.abs(S[0, :, :, 1].T @ jump).max(),
                   np.abs(S[0, :, :, 0].T @ jump).max()]
    assert abs(vals[1e-7][0] - vals[1e-3][0]) < 1e-2 * vals[1e-3][0]
    assert abs(vals[1e-7][1] - vals[1e-3][1]) < 1e-2 * vals[1e-3][1]
    assert vals[1e-7][2] > 1.5 * vals[1e-3][2]


# ----------------------------------------------------------------------------- the DtN map


def _zone(E, sides, runs, share, offset=0.5):
    """Rq, Rp and the sample and foot points for runs of a zone given as (elements in walk order, closed):
    one sample per element at its midpoint."""
    n = len(E.lengths)
    Rq = np.zeros((3 * n, n))
    ends = {}
    for r, (els_, closed) in enumerate(runs):
        L = E.lengths[els_]
        W = pl.run_trace(L, closed, np.concatenate([[0.0], np.cumsum(L)])[:-1] + L / 2)
        for a, e in enumerate(els_):
            Rq[3 * e:3 * e + 3, els_] = W[a]
        ends[(r, 0)], ends[(r, 1)] = 3 * els_[0], 3 * els_[-1] + 2
    Rp = Rq.copy()
    for a, b in share:
        Rp[ends[a]] = Rp[ends[b]] = 0.5 * (Rq[ends[a]] + Rq[ends[b]])
    nrm = np.column_stack([-np.sin(E.angles), np.cos(E.angles)]) * np.asarray(sides)[:, None]
    xs = np.column_stack([E.x_centers, E.y_centers]) + offset * E.lengths[:, None] * nrm
    xb = np.column_stack([E.x_centers, E.y_centers]) + 1e-10 * E.lengths[:, None] * nrm
    return Rp, Rq, xs, xb, nrm


def _dtn_error(E, sides, runs, share, Pf, grad, mask=None, pair=None):
    Rp, Rq, xs, xb, nrm = _zone(E, sides, runs, share)
    Dp, Dq = pl.dtn_two_point(E, sides, Rp, Rq, xs[:, 0], xs[:, 1], xb[:, 0], xb[:, 1], offsets=0.5 * E.lengths)
    q = Dq @ Pf(xs[:, 0], xs[:, 1])
    gx, gy = grad(xb[:, 0], xb[:, 1])
    qex = -(gx * nrm[:, 0] + gy * nrm[:, 1])
    if pair is not None:  # coincident faces: the jump q+ + q- is what the layer needs
        i, j = pair
        q, qex = np.r_[q[:i.start], q[i] + q[j]], np.r_[qex[:i.start], qex[i] + qex[j]]
    e = np.abs(q - qex) / np.abs(qex).max()
    return e.max() if mask is None else e[mask].max()


def test_dtn_is_second_order_on_a_circle():
    Pf = lambda x, y: np.exp(x) * np.cos(y) + x  # noqa: E731
    G = lambda x, y: (np.exp(x) * np.cos(y) + 1, -np.exp(x) * np.sin(y))  # noqa: E731
    e = [_dtn_error(_circle(N), np.ones(N), [(list(range(N)), True)], (), Pf, G) for N in (32, 64, 128)]
    assert e[2] < 1e-4 and e[1] / e[2] > 3.5 and e[0] / e[1] > 3.5, e


def test_dtn_converges_on_an_irregular_square():
    """Jittered nodes: the old map (node means of the samples, one-point identity) stayed at O(1) everywhere; now
    second order away from the corners (the corner error is the known corner defect, graded meshes)."""
    rng = np.random.default_rng(1)
    V = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
    Pf = lambda x, y: np.exp(x) * np.cos(y) + x * x - y * y  # noqa: E731
    G = lambda x, y: (np.exp(x) * np.cos(y) + 2 * x, -np.exp(x) * np.sin(y) - 2 * y)  # noqa: E731
    errs = []
    for N in (32, 128):
        P, runs = [], []
        for a, b in zip(V, np.roll(V, -1, axis=0)):
            t = np.linspace(0, 1, N + 1)[:-1]
            t[1:] = np.sort(t[1:] + 0.3 * rng.uniform(-1, 1, N - 1) / N)
            runs.append((list(range(len(P), len(P) + N)), False))
            P += list(a + t[:, None] * (b - a))
        E = _polygon(P)
        far = np.ones(len(P), bool)
        for v in V:
            far &= np.hypot(E.x_centers - v[0], E.y_centers - v[1]) > 0.15
        share = [((r, 1), ((r + 1) % 4, 0)) for r in range(4)]
        errs.append(_dtn_error(E, np.ones(len(P)), runs, share, Pf, G, mask=far))
    assert errs[1] < 1e-4 and errs[0] / errs[1] > 8, errs


@pytest.mark.parametrize("jump", ["vanishing", "nonzero at tips"])
def test_dtn_across_a_slit_where_P_jumps(jump):
    """A buried fault: a slit in a disk, P = Re of a Cauchy integral with a prescribed jump (P discontinuous
    across the slit, as the pressure from fault slip). Each face is its own run (no averaging across the fault);
    [dP/dn] = q+ + q- converges at second order."""
    a_, b_ = -0.5, 0.5
    jf = (lambda x: 16 * (x - a_) ** 2 * (b_ - x) ** 2) if jump == "vanishing" else (lambda x: 1 + 0.5 * x)
    gx_, gw_ = np.polynomial.legendre.leggauss(30)

    def Phi(z):
        xi, wt = (b_ - a_) / 2 * gx_, (b_ - a_) / 2 * gw_
        z = np.asarray(z, complex)[..., None]
        Q = ((jf(xi) - jf(z)) / (xi - z) * wt).sum(-1)
        return (Q + jf(z[..., 0]) * np.log((b_ - z[..., 0]) / (a_ - z[..., 0]))) / (2j * np.pi)
    Pf = lambda x, y: np.real(Phi(x + 1j * y)) + 0.3 * x  # noqa: E731

    def G(x, y, h=1e-6):
        d = (Phi(x + 1j * y + h) - Phi(x + 1j * y - h)) / (2 * h)
        return np.real(d) + 0.3, -np.imag(d)
    errs = []
    for N in (32, 64):
        C = _circle(4 * N, 2.0)
        xs_ = np.linspace(a_, b_, N + 1)
        E = _els(np.r_[C.x1, xs_[:-1], xs_[:-1]], np.r_[C.y1, 0 * xs_[:-1], 0 * xs_[:-1]],
                 np.r_[C.x2, xs_[1:], xs_[1:]], np.r_[C.y2, 0 * xs_[1:], 0 * xs_[1:]])
        nc = 4 * N
        sides = np.r_[np.ones(nc), np.ones(N), -np.ones(N)]
        runs = [(list(range(nc)), True), (list(range(nc, nc + N)), False), (list(range(nc + N, nc + 2 * N)), False)]
        errs.append(_dtn_error(E, sides, runs, (), Pf, G, pair=(slice(nc, nc + N), slice(nc + N, nc + 2 * N))))
    assert errs[1] < 1e-4 and errs[0] / errs[1] > 3.5, errs


def test_layer_of_a_disk_matches_the_newtonian_potential():
    """End to end: P = r^2 cos 2 theta held in the unit disk, sampled half an element inside; the layer's
    displacement and stress inside and outside against u = grad Phi, lap Phi = -mu0 P / (lambda0 + 2 mu0)."""
    mu, nu = 1.0, 0.25
    lam = 2 * mu * nu / (1 - 2 * nu)
    k, m = mu / (lam + 2 * mu), 2
    B = k / (4 * m)
    A = B - k / (4 * (m + 1))
    obs = np.array([(0.3, 0.1), (0.5, -0.4), (0.0, 0.9), (1.05, 0.1), (1.5, 0.7), (-2.0, 1.0)])

    def exact(x, y):
        P = x * x - y * y
        if x * x + y * y < 1:  # Phi = -k r^2 P / 12 + B P
            r2 = x * x + y * y
            gx = -k * (2 * x * P + r2 * 2 * x) / 12 + B * 2 * x
            gy = -k * (2 * y * P - r2 * 2 * y) / 12 - B * 2 * y
            hxx = -k * (2 * P + 8 * x * x + 2 * r2) / 12 + 2 * B
            hyy = -k * (2 * P - 8 * y * y - 2 * r2) / 12 - 2 * B
            hxy = -k * (4 * x * y - 4 * x * y) / 12
            lap = -k * P
        else:  # Phi = A cos 2 theta / r^2 = A (x^2 - y^2) / r^4
            f = lambda x, y: A * (x * x - y * y) / (x * x + y * y) ** 2  # noqa: E731
            h = 1e-4
            gx, gy = (f(x + h, y) - f(x - h, y)) / (2 * h), (f(x, y + h) - f(x, y - h)) / (2 * h)
            hxx = (f(x + h, y) - 2 * f(x, y) + f(x - h, y)) / h ** 2
            hyy = (f(x, y + h) - 2 * f(x, y) + f(x, y - h)) / h ** 2
            hxy = (f(x + h, y + h) - f(x + h, y - h) - f(x - h, y + h) + f(x - h, y - h)) / (4 * h * h)
            lap = 0.0
        return [gx, gy, 2 * mu * hxx + lam * lap, 2 * mu * hyy + lam * lap, 2 * mu * hxy]
    ex = np.array([exact(*p) for p in obs])
    errs = []
    for N in (64, 128):
        E = _circle(N)
        Rp, Rq, xs, xb, _ = _zone(E, np.ones(N), [(list(range(N)), True)], ())
        Dp, Dq = pl.dtn_two_point(E, np.ones(N), Rp, Rq, xs[:, 0], xs[:, 1], xb[:, 0], xb[:, 1], offsets=0.5 * E.lengths)
        Ps = xs[:, 0] ** 2 - xs[:, 1] ** 2
        U, S = pl.element_kernels_pressure_q(obs[:, 0], obs[:, 1], E, mu=mu, nu=nu)
        dP, dQ = Rp @ (Dp @ Ps), -(Rq @ (Dq @ Ps))
        u = np.einsum("osc,s->oc", U[..., 0], dP) + np.einsum("osc,s->oc", U[..., 1], dQ)
        s = np.einsum("osc,s->oc", S[..., 0], dP) + np.einsum("osc,s->oc", S[..., 1], dQ)
        errs.append((np.abs(np.hstack([u, s]) - ex) / np.abs(ex).max(axis=0)).max())
    assert errs[1] < 3e-3 and errs[0] / errs[1] > 3.3, errs
