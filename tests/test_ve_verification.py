"""Independent verification of the viscoelastic operator, gravity and the pressure layer (review of
viscoelastic_theory.md sections 1 to 4). Every reference here is built in this file from first principles, not
from the other test modules' reference helpers.

- Correspondence principle at real s, antiplane: the Laplace transform of the operator's step response, taken
  from its own resolvent, L[y](s) = (sI - A)^-1 y0 and L[u](s) = u_el / s + fields(M^-1 R Lam L[y]) / s, equals
  1/s times the elastic `solve` of the same mesh with every viscous side at mu~(s) (Maxwell and Burgers, an
  inclusion under remote stress and a layered half-space with a fault through the interface): an identity of
  the discrete model, to round-off (measured 1e-16 to 1e-13).
- Time domain, antiplane: the closed form against a Gaver-Stehfest inversion (N = 14) of elastic solves at
  real s (measured 3e-6 to 8e-6 of |u|; the inversion itself limits it).
- t = 0 and t -> infinity, antiplane: `initial_state` / `elastic_displacement` equal the elastic solve
  (exactly); `asymptote` equals the elastic solve with the relaxed moduli (Maxwell and Burgers: 0, i.e. a tiny
  value; measured 9e-13 for mu = 1e-12).
- Plane strain, a fully viscous tank (uniform nu~(s) = (3K - 2 mu~) / (2 (3K + mu~)) at fixed K, so the elastic
  comparison is possible with bemcs' uniform nu), with and without gravity: t = 0 exact; the resolvent against
  the elastic Laplace-domain solve converges first order in h (s = 0.3: 1.1e-2, 5.3e-3, 2.6e-3 for
  h = 0.2, 0.1, 0.05 with gravity; 1.4e-2, 7.5e-3, 3.9e-3 without). With gravity, late times reach isostasy -q / (rho g) (3e-6 at t = 300).
- Gravity (elastic), against a Chebyshev-collocation solution of the Navier equations in depth for a cos kx
  mode (no propagator), written here: a tank with a free loaded top, an ocean (rho - rho_w), a light layer with
  a modulus contrast; the fault term on a horizontal opening fault (1 - cos 2kx) in uniform density; the
  physical stress tau = sigma' + rho g u_y I.
- Pressure layer (note 3.3) against a direct volume integration of the plane-strain Kelvin solution against the
  distributional body force mu0 grad P_dist (the volume gradient plus the line force mu0 [P] n on the zone
  boundary), for harmonic P in a disk, a square with corners and two squares sharing an edge: second order in h;
  and the local pressure law (dilatation -mu0 / (lambda0 + 2 mu0) P inside, 0 outside), second order.
- The running plane-strain operator's layer densities ([P], and [dP/dn] from the DtN map) for an analytic
  harmonic P sampled at its state points: first order on an interface; on a tank they converge except at the
  corner elements (an O(1) error in dP/dn there, see the report).
"""

import warnings
from math import factorial

import numpy as np
import pytest

import bemcs
from bemcs.pressure_layer import element_kernels_pressure
from meshes import INCLUSION_MU_M, LAYERED_H, _els, inclusion_mesh, layered_mesh


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


# ----------------------------------------------------------------------------
# helpers: Laplace-domain moduli and the operator's resolvent
# ----------------------------------------------------------------------------


def _mu_tilde(mu, eta, mu_K, eta_K, s):
    """[1/mu + 1/(eta s) + 1/(mu_K + eta_K s)]^-1 (note section 1)."""
    inv = 1.0 / mu + (1.0 / (eta * s) if np.isfinite(eta) else 0.0)
    if np.isfinite(eta_K) and np.isfinite(mu_K):
        inv += 1.0 / (mu_K + eta_K * s)
    return 1.0 / inv


def _laplace_mesh(mesh, s=None, relaxed=None):
    """The mesh with every viscous side at mu~(s), or (relaxed=value) at the relaxed modulus: Maxwell and Burgers
    both relax fully (the dashpot in series), so the relaxed modulus is `value` (tiny)."""
    rh = mesh.rheology
    mm, mp = np.array(mesh.mu_minus, float), np.array(mesh.mu_plus, float)
    for arr, k in ((mm, "minus"), (mp, "plus")):
        for e in range(mesh.n_els):
            eta, mk, ek = rh["eta_" + k][e], rh["mu_K_" + k][e], rh["eta_K_" + k][e]
            if np.isfinite(eta):
                arr[e] = relaxed if relaxed is not None else _mu_tilde(arr[e], eta, mk, ek, s)
    return bemcs.Mesh(mesh.els, labels=mesh.labels, bc_type=mesh.bc_type, bc_value=mesh.bc_value, mu_minus=mm,
                      mu_plus=mp, basis=mesh.basis,
                      connectivity={k: v for k, v in mesh.connectivity.items() if v is not None},
                      rheology={"eta_minus": np.inf})


def _resolvent(ve, y0, s, xo, yo):
    """s L[y](s) and s L[u](s) - u_el of the step response, from the operator's own matrices."""
    Ly = np.linalg.solve(s * np.eye(ve.n_y) - ve.A, y0)
    f = ve._fields(ve._MinvR @ (ve._Lam @ Ly), xo, yo)
    if ve.geometry == "antiplane":
        return s * Ly, np.ravel(f["uz"])
    du = np.column_stack([np.ravel(f["ux"]), np.ravel(f["uy"])])
    return s * Ly, du + ve._layer_displacement(xo, yo, ve._Lpi @ Ly, ve._Lrho @ Ly)[0]


# ----------------------------------------------------------------------------
# antiplane: correspondence, t = 0, t -> infinity, time domain
# ----------------------------------------------------------------------------

BG = bemcs.uniform_background((0.0, 0.7), geometry="antiplane", mu_medium=INCLUSION_MU_M)
BURGERS = {"eta": 1.0, "mu_K": 2.0, "eta_K": 0.5}


def _inclusion(n, rh):
    m0 = inclusion_mesh(n, 3.0, force_basis="trapezoid")
    return bemcs.Mesh(m0.els, bc_type=m0.bc_type, mu_minus=3.0, mu_plus=INCLUSION_MU_M, basis={"force": "trapezoid"},
                      rheology={k + "_minus": v for k, v in rh.items()})


def _layered(D, h, rh, L=100.0):
    """Compliant lid (mu 1) over a stiff (mu 4) viscous half-space, fault to depth D (through the interface for
    D > 1): the interface and the fault elements below it are viscous."""
    m0 = layered_mesh(D, h, L=L, force_basis="trapezoid")
    typ = m0.bc_type[:, 0]
    below = m0.els.y_centers < -LAYERED_H + 1e-9
    minus, plus = (typ == "h") | ((typ == "s") & below), (typ == "s") & below
    rheo = {}
    for k, v in rh.items():
        rheo[k + "_minus"], rheo[k + "_plus"] = np.where(minus, v, np.inf), np.where(plus, v, np.inf)
    return bemcs.Mesh(m0.els, labels=m0.labels, bc_type=typ, bc_value=m0.bc_value[:, 0], connectivity=m0.connectivity,
                      mu_minus=m0.mu_minus, mu_plus=m0.mu_plus, basis=m0.basis, rheology=rheo)


def _elastic_uz(mesh, xo, yo, bg):
    x = _quiet(bemcs.solve, mesh, geometry="antiplane", background=bg)
    return _quiet(bemcs.evaluate_fields, mesh, x, xo, yo, geometry="antiplane", background=bg)["uz"]


ANTIPLANE_CASES = [("inclusion maxwell", lambda: _inclusion(48, {"eta": 1.0}), BG),
                   ("inclusion burgers", lambda: _inclusion(48, BURGERS), BG),
                   ("layered burgers, fault through the interface", lambda: _layered(1.63, 0.1, BURGERS), None)]
AP_OBS = (np.array([1.5, -0.4, 0.2, 3.0]), np.array([0.6, 1.9, -1e-9, -1e-9]))


@pytest.mark.parametrize("name, build, bg", ANTIPLANE_CASES, ids=[c[0] for c in ANTIPLANE_CASES])
def test_antiplane_resolvent_is_the_elastic_solve_with_laplace_moduli(name, build, bg):
    """s L[u](s) and s L[t](s) from the operator equal the elastic solve with mu~(s) to round-off (measured
    1e-16 to 8e-14 for s = 0.05 to 5); t = 0 is the elastic solve exactly."""
    mesh = build()
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane")
    xo, yo = AP_OBS
    y0 = ve.initial_state(background=bg)
    u0 = ve.elastic_displacement(xo, yo, background=bg)
    assert np.abs(u0 - _elastic_uz(mesh, xo, yo, bg)).max() < 1e-13
    for s in (0.05, 1.0, 5.0):
        sLy, du = _resolvent(ve, y0, s, xo, yo)
        m = _laplace_mesh(mesh, s)
        us = _elastic_uz(m, xo, yo, bg)
        ys = _quiet(bemcs.ViscoelasticOperator, m, geometry="antiplane").initial_state(background=bg)
        assert np.abs(u0 + du - us).max() < 1e-11 * np.abs(us).max(), s
        assert np.abs(sLy[:ve.n_p] - ys[:ve.n_p]).max() < 1e-11 * np.abs(ys[:ve.n_p]).max(), s


@pytest.mark.parametrize("name, build, bg", ANTIPLANE_CASES, ids=[c[0] for c in ANTIPLANE_CASES])
def test_antiplane_asymptote_is_the_elastic_solve_with_relaxed_moduli(name, build, bg):
    """t -> infinity: Maxwell and Burgers relax fully (dashpot in series), so the end member is the elastic solve
    with the viscous moduli at a tiny value (measured 9e-13 to 3e-10, proportional to that value)."""
    mesh = build()
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane")
    xo, yo = AP_OBS
    y0 = ve.initial_state(background=bg)
    u_inf = ve.elastic_displacement(xo, yo, background=bg) + ve.relaxed_displacement_change(y0, xo, yo)
    u_rel = _elastic_uz(_laplace_mesh(mesh, relaxed=1e-11), xo, yo, bg)
    assert np.abs(u_inf - u_rel).max() < 1e-8 * np.abs(u_rel).max()


def _stehfest(N):
    V = np.zeros(N)
    for i in range(1, N + 1):
        V[i - 1] = (-1) ** (i + N // 2) * sum(
            kk ** (N // 2) * factorial(2 * kk) / (factorial(N // 2 - kk) * factorial(kk) * factorial(kk - 1)
                                                 * factorial(i - kk) * factorial(2 * kk - i))
            for kk in range((i + 1) // 2, min(i, N // 2) + 1))
    return V


def test_antiplane_time_domain_matches_a_stehfest_inversion_of_elastic_solves():
    """Burgers inclusion: u(t) from the closed form against Gaver-Stehfest (N = 14, real s only, so the ordinary
    elastic solve suffices): measured 2.9e-6 (t = 0.5) and 7.7e-6 (t = 2) of |u|, the inversion's own accuracy."""
    mesh = _inclusion(24, BURGERS)
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane")
    xo, yo = np.array([1.5, -0.4]), np.array([0.6, 1.9])
    y0 = ve.initial_state(background=BG)
    u0 = ve.elastic_displacement(xo, yo, background=BG)
    N, V = 14, _stehfest(14)
    for t in (0.5, 2.0):
        f = sum(V[i - 1] * _elastic_uz(_laplace_mesh(mesh, i * np.log(2) / t), xo, yo, BG) / (i * np.log(2) / t)
                for i in range(1, N + 1)) * np.log(2) / t
        u = u0 + ve.displacement_change(y0, [t], xo, yo)[0]
        assert np.abs(f - u).max() < 3e-5 * np.abs(u).max(), t


# ----------------------------------------------------------------------------
# plane strain: a fully viscous tank (uniform nu~(s) at fixed K)
# ----------------------------------------------------------------------------

NU = 0.25
K_BULK = 2 * (1 + NU) / (3 * (1 - 2 * NU))  # mu = 1
W_T, D_T = 4.0, 3.0
K_T = np.pi / W_T


def _nu_tilde(mut):
    return (3 * K_BULK - 2 * mut) / (2 * (3 * K_BULK + mut))


def _tank(W, D, h, interfaces=(), fault=None, mus=(1.0,), rhos=(1.0,), rho_out=0.0, q=None, eta=None):
    """Box [0, W] x [-D, 0], clockwise (normals out): free top loaded by the pressure q(x) (fluid of density
    rho_out above), roller walls, clamped bottom; 'h' interfaces at the given depths (layer i between them);
    `fault` = (depth, normal slip function of x) wall to wall; eta: Maxwell viscosity of the whole box."""
    cuts = sorted(set([0.0, D] + list(interfaces) + ([fault[0]] if fault else [])))
    dl = [0.0] + list(interfaces) + [D]

    def seg(p, r):
        n = max(1, int(round(np.hypot(r[0] - p[0], r[1] - p[1]) / h)))
        t = np.linspace(0, 1, n + 1)
        P = np.asarray(p, float)[None] + t[:, None] * (np.asarray(r, float) - np.asarray(p, float))[None]
        return list(zip(P[:-1, 0], P[:-1, 1], P[1:, 0], P[1:, 1]))
    parts = [(seg((0, 0), (W, 0)), "top")]
    parts += [(seg((W, -a), (W, -b)), "wall") for a, b in zip(cuts[:-1], cuts[1:])]
    parts += [(seg((W, -D), (0, -D)), "bottom")]
    parts += [(seg((0, -b), (0, -a)), "wall") for a, b in list(zip(cuts[:-1], cuts[1:]))[::-1]]
    parts += [(seg((0, -d), (W, -d)), "inter") for d in interfaces]
    if fault:
        parts += [(seg((0, -fault[0]), (W, -fault[0])), "fault")]
    E = np.array([s for p, _ in parts for s in p])
    kind = np.array([nm for p, nm in parts for _ in p])
    els = _els(E[:, 0], E[:, 1], E[:, 2], E[:, 3])
    n = len(kind)
    bc = np.array([["t", "t"]] * n, dtype=object)
    val = np.zeros((n, 2))
    xc, yc = els.x_centers, els.y_centers
    if q is not None:
        val[kind == "top", 1] = -q(xc[kind == "top"])
    bc[kind == "wall"] = ["t_local", "u_local"]
    bc[kind == "bottom"] = ["u", "u"]
    bc[kind == "inter"] = ["h", "h"]
    bc[kind == "fault"] = ["s", "s"]
    if fault:
        val[kind == "fault", 1] = fault[1](xc[kind == "fault"])
    layer = np.array([max(i for i in range(len(dl) - 1) if -y >= dl[i] - 1e-12) for y in yc])  # top: 0
    inter = kind == "inter"
    below = np.minimum(np.searchsorted(dl, -yc - 1e-12), len(dl) - 2)
    li_m = np.where(inter, below, layer)  # interface: minus side = the layer below
    li_p = np.where(inter, below - 1, layer)
    mus, rhos = np.asarray(mus, float), np.asarray(rhos, float)
    rho_p = np.where(inter, rhos[li_p], np.where(kind == "fault", rhos[layer], np.where(kind == "top", rho_out, 0.0)))  # outside the box: void
    kw = {}
    if eta is not None:
        kw["rheology"] = {"eta_minus": np.full(n, eta), "eta_plus": np.where(kind == "top", np.inf, eta)}
    return bemcs.Mesh(els, labels=np.where(inter, "f", "s"), bc_type=bc.astype(str), bc_value=val,
                      mu_minus=mus[li_m], mu_plus=mus[li_p],
                      basis={"slip": "hat", "force": "trapezoid"} if inter.any() else {"slip": "hat"},
                      density={"rho_minus": rhos[li_m], "rho_plus": rho_p}, **kw)


def _ps_elastic(mesh, mu, nu, gravity, xo, yo):
    m = bemcs.Mesh(mesh.els, labels=mesh.labels, bc_type=mesh.bc_type, bc_value=mesh.bc_value, mu_minus=mu,
                   mu_plus=mu, basis=mesh.basis, density=mesh.density and
                   {"rho_minus": mesh.density["rho_minus"], "rho_plus": mesh.density["rho_plus"]})
    kw = dict(geometry="planestrain", mu=1.0, nu=nu, gravity=gravity)
    f = _quiet(bemcs.evaluate_fields, m, _quiet(bemcs.solve, m, **kw), xo, yo, **kw)
    return np.column_stack([np.ravel(f["ux"]), np.ravel(f["uy"])])


PS_OBS = (np.array([0.5, 1.3, 3.1, 1.0, 2.5]), np.array([-1e-6, -1e-6, -1e-6, -1.0, -2.0]))


@pytest.mark.parametrize("gravity", [None, {"g": 1.0}], ids=["no gravity", "gravity"])
def test_planestrain_viscous_tank_resolvent_converges_to_the_elastic_laplace_solve(gravity):
    """Fully Maxwell tank (eta = 1), surface load cos kx: t = 0 equals the elastic solve exactly; the resolvent at
    s = 0.3 and s = 0.05 against the elastic solve with mu~(s), nu~(s) at fixed K. With the two-point DtN and the
    boundary pressure in the traction law (note 3.5b): h = 0.2, 0.1 without gravity 6.1e-3, 4.4e-3 (s = 0.3) and
    7.8e-3, 5.7e-3 (s = 0.05); with gravity 1.2e-3, 8.6e-4 and 1.3e-3, 5.2e-4. Before, the pressure states sampled
    half an element inside were read as boundary values, most of the error: without gravity 1.4e-2, 7.5e-3 and
    1.9e-2, 9.9e-3; with 1.1e-2, 5.3e-3 and 1.6e-2, 8.1e-3. Without gravity the corners now dominate (dP/dn first
    order there, the resolvent converging more slowly)."""
    xo, yo = PS_OBS
    errs = []
    for h in (0.2, 0.1):
        mesh = _tank(W_T, D_T, h, q=lambda x: np.cos(K_T * x), eta=1.0)
        ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU, gravity=gravity)
        y0 = ve.initial_state()
        u0 = ve.elastic_displacement(xo, yo)
        assert np.abs(u0 - _ps_elastic(mesh, 1.0, NU, gravity, xo, yo)).max() < 1e-12
        e = []
        for s in (0.3, 0.05):
            mut = _mu_tilde(1.0, 1.0, np.inf, np.inf, s)
            us = _ps_elastic(mesh, mut, _nu_tilde(mut), gravity, xo, yo)
            e.append(np.abs(u0 + _resolvent(ve, y0, s, xo, yo)[1] - us).max() / np.abs(us).max())
        errs.append(e)
    errs = np.array(errs)
    assert (errs[1] < 0.8 * errs[0]).all() and errs[1].max() < (7e-3 if gravity is None else 1.5e-3)


def test_planestrain_viscous_tank_with_gravity_relaxes_to_isostasy():
    """The fully Maxwell tank with gravity: the surface reaches -q / (rho g) (measured 3.2e-6 at t = 300). Without
    gravity there is no relaxed state and `asymptote` says so; with gravity it refuses too (zero modes it reads as
    relaxing, and the small positive eigenvalue at the bottom corners, 1.0e-3 at h = 0.1, which this load hardly
    excites), so the late-time state is the check."""
    xo, yo = np.array([0.5, 1.3]), np.array([-1e-6, -1e-6])
    mesh = _tank(W_T, D_T, 0.1, q=lambda x: np.cos(K_T * x), eta=1.0)
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU, gravity={"g": 1.0})
    y0 = ve.initial_state()
    u = ve.elastic_displacement(xo, yo)[:, 1] + ve.displacement_change(y0, [300.0], xo, yo)[0, :, 1]
    np.testing.assert_allclose(u, -np.cos(K_T * xo), rtol=2e-5)
    ve0 = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU)
    with pytest.raises(FloatingPointError, match="zero mode"):
        ve0.asymptote(ve0.initial_state())


# ----------------------------------------------------------------------------
# gravity: Chebyshev collocation of the Navier equations in depth (independent reference)
# ----------------------------------------------------------------------------


def _cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.r_[2, np.ones(N - 1), 2] * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    D = np.outer(c, 1 / c) / (X - X.T + np.eye(N + 1))
    return D - np.diag(D.sum(axis=1)), x


def _mode(k, layers, q=1.0, rho_w=0.0, g=1.0, jumps=None, N=40):
    """ux = U(y) sin kx, uy = V(y) cos kx in layers (thickness, mu, nu, rho) from y = 0 down to a clamped base:
    mu U'' - (lam + 2mu) k^2 U - (lam + mu) k V' = 0, (lam + 2mu) V'' - mu k^2 V + (lam + mu) k U' = 0. Top:
    sigma'_xy = 0, sigma'_yy + (rho - rho_w) g u_y = -q (physical traction = the load). Between layers: u
    continuous (or the jump `jumps[i]` = (sx, sy), above minus below), sigma'_xy continuous, the physical
    tau_yy = sigma'_yy + rho g u_y continuous (across a jump, in uniform density: tau_yy jumps by rho g s_y,
    the prestress difference of the facing material, so sigma'_yy is continuous). Returns y -> (U, V, S, T, tau)
    amplitudes."""
    jumps = jumps or {}
    D1, xc = _cheb(N)
    n, nL = N + 1, len(layers)
    tops = np.r_[0.0, -np.cumsum([L[0] for L in layers])]
    A = np.zeros((2 * n * nL, 2 * n * nL))
    b = np.zeros(2 * n * nL)
    ops = []
    for j, (H, mu, nu, rho) in enumerate(layers):
        lam = 2 * mu * nu / (1 - 2 * nu)
        c = lam + 2 * mu
        D = D1 * 2 / H
        iu, iv = 2 * n * j + np.arange(n), 2 * n * j + n + np.arange(n)
        A[np.ix_(iu, iu)] = mu * D @ D - c * k**2 * np.eye(n)
        A[np.ix_(iu, iv)] = -(lam + mu) * k * D
        A[np.ix_(iv, iv)] = c * D @ D - mu * k**2 * np.eye(n)
        A[np.ix_(iv, iu)] = (lam + mu) * k * D
        ops.append((D, lam, c, mu, rho, iu, iv))

    def row(j, p, what):
        D, lam, c, mu, rho, iu, iv = ops[j]
        r = np.zeros(A.shape[1])
        if what == "U":
            r[iu[p]] = 1
        elif what == "V":
            r[iv[p]] = 1
        elif what == "S":
            r[iu] = mu * D[p]
            r[iv[p]] -= mu * k
        else:  # tau = T + rho g V
            r[iu[p]] += lam * k
            r[iv] += c * D[p]
            r[iv[p]] += rho * g
        return r
    o = ops[0]
    A[o[5][0]], b[o[5][0]] = row(0, 0, "S"), 0.0
    A[o[6][0]], b[o[6][0]] = row(0, 0, "tau") - rho_w * g * row(0, 0, "V"), -q
    for j in range(nL - 1):
        sx, sy = jumps.get(j, (0.0, 0.0))
        a, c_ = ops[j], ops[j + 1]
        A[a[5][-1]], b[a[5][-1]] = row(j, N, "U") - row(j + 1, 0, "U"), sx
        A[a[6][-1]], b[a[6][-1]] = row(j, N, "V") - row(j + 1, 0, "V"), sy
        A[c_[5][0]], b[c_[5][0]] = row(j, N, "S") - row(j + 1, 0, "S"), 0.0
        # a fault (a jump) in uniform density: the faces meet material whose prestress differs by rho g s_y, so
        # tau jumps by rho g s_y and sigma'_yy is continuous (note 4.2); welded layers: tau continuous
        if j in jumps:
            assert a[4] == c_[4], "a fault between different densities is not covered"
        A[c_[6][0]], b[c_[6][0]] = row(j, N, "tau") - row(j + 1, 0, "tau"), a[4] * g * sy
    o = ops[-1]
    A[o[5][-1]], A[o[6][-1]] = row(nL - 1, N, "U"), row(nL - 1, N, "V")
    b[o[5][-1]] = b[o[6][-1]] = 0.0
    z = np.linalg.solve(A, b)
    C = np.polynomial.chebyshev

    def at(y):
        j = min(int(np.sum(y < tops[1:] - 1e-15)), nL - 1)
        D, lam, c, mu, rho, iu, iv = ops[j]
        H = layers[j][0]
        xx = 1 + 2 * (y - tops[j]) / H
        cu, cv = C.chebfit(xc, z[iu], N), C.chebfit(xc, z[iv], N)
        U, V = C.chebval(xx, cu), C.chebval(xx, cv)
        Up, Vp = C.chebval(xx, C.chebder(cu)) * 2 / H, C.chebval(xx, C.chebder(cv)) * 2 / H
        return U, V, mu * (Up - k * V), lam * k * U + c * Vp, lam * k * U + c * Vp + rho * g * V
    return at


def test_chebyshev_reference_reproduces_the_half_space_formulas():
    """The collocation reference against Flamant with buoyancy, uy = -q / (mu k / (1 - nu) + rho g), and
    ux = -(1 - 2 nu) q / (2 mu k) (deep layer, 1e-12)."""
    for rho in (0.0, 1.0):
        U, V, S, T, tau = _mode(1.3, [(20.0, 1.0, NU, rho)], N=60)(0.0)
        assert abs(V + 1 / (1.3 / (1 - NU) + rho)) < 1e-10 and abs(tau + 1) < 1e-9
    assert abs(_mode(1.3, [(20.0, 1.0, NU, 0.0)], N=60)(0.0)[0] + (1 - 2 * NU) / (2 * 1.3)) < 1e-10


GRAVITY_CASES = [  # name, interfaces, mus, rhos, rho_w, tol at h = 0.1 (measured)
    ("uniform", (), (1.0,), (1.0,), 0.0, 6e-3),                          # 2.6e-3 (1.8e-3 at h = 0.05)
    ("ocean", (), (1.0,), (1.0,), 0.4, 7e-3),                            # 3.3e-3 (2.2e-3)
    ("light layer, stiff base", (0.5,), (1.0, 2.0), (0.3, 1.0), 0.0, 3e-2),  # 1.6e-2 (8.1e-3)
    ("dense layer under an ocean", (0.5,), (1.0, 1.0), (2.0, 1.0), 0.5, 2.5e-2),  # 1.4e-2 (7.1e-3)
]


@pytest.mark.parametrize("name, inter, mus, rhos, rho_w, tol", GRAVITY_CASES, ids=[c[0] for c in GRAVITY_CASES])
def test_gravity_tank_against_the_collocation_reference(name, inter, mus, rhos, rho_w, tol):
    """Surface and interior u_y, u_x and the physical stress tau_yy (= sigma'_yy + rho g u_y from
    `evaluate_fields(gravity=)`), relative to the surface u_y (tau_yy error up to 2.0e-2 then 9.7e-3). The error is
    the tank's own (h^0.6 for uniform density: the same mesh without gravity has 5.1e-3, 3.4e-3, 2.3e-3 for
    h = 0.1, 0.05, 0.025, from the clamped-roller corners; first order with an interface), not gravity's. The
    outside of walls and base is void (rho_plus = 0): with equal densities there, `_gravity_roles` treats those
    boundary elements as faults and adds the fault term to them (see the report)."""
    layers = [(d1 - d0, mu, NU, rho) for d0, d1, mu, rho in zip((0.0,) + inter, inter + (D_T,), mus, rhos)]
    ref = _mode(K_T, layers, rho_w=rho_w)
    mesh = _tank(W_T, D_T, 0.1, interfaces=inter, mus=mus, rhos=rhos, rho_out=rho_w, q=lambda x: np.cos(K_T * x))
    kw = dict(geometry="planestrain", mu=1.0, nu=NU, gravity={"g": 1.0})
    x = _quiet(bemcs.solve, mesh, **kw)
    xo = np.array([0.5, 1.3, 2.0, 3.1])
    scale = abs(ref(0.0)[1])
    for yv in (-1e-7, -0.25, -1.2):
        f = _quiet(bemcs.evaluate_fields, mesh, x, xo, np.full_like(xo, yv), **kw)
        U, V, S, T, tau = ref(yv)
        assert np.abs(f["uy"] - V * np.cos(K_T * xo)).max() < tol * scale, yv
        assert np.abs(f["ux"] - U * np.sin(K_T * xo)).max() < tol * scale, yv
        assert np.abs(f["syy"] - tau * np.cos(K_T * xo)).max() < 2 * tol, yv


def test_gravity_on_an_opening_fault():
    """A horizontal fault wall to wall at depth 1 in uniform density opens by a (1 - cos 2kx) (zero at the walls):
    modes 0 and 2k of the collocation reference with the contact law (tau_yy jumps by rho g s_y, so sigma'_yy is
    continuous; note 4.2). Gravity acts at the free surface only: the surface uplift of mode 0 is 0.5 a (a
    without gravity). The BEM matches to 2.5e-3 a (h = 0.1) and 1.5e-3 a (h = 0.05), and tau_yy to 5.6e-4 and
    3.5e-4 on both faces."""
    a, Hf = 0.1, 1.0
    mesh = _tank(W_T, D_T, 0.1, fault=(Hf, lambda x: a * (1 - np.cos(2 * K_T * x))))
    kw = dict(geometry="planestrain", mu=1.0, nu=NU, gravity={"g": 1.0})
    x = _quiet(bemcs.solve, mesh, **kw)
    xo = np.array([0.5, 1.3, 2.0, 3.1])
    refs = [(_mode(kk, [(Hf, 1.0, NU, 1.0), (D_T - Hf, 1.0, NU, 1.0)], q=0.0, jumps={0: (0.0, amp)}), kk)
            for kk, amp in ((0.0, a), (2 * K_T, -a))]
    assert abs(refs[0][0](-1e-9)[1] - 0.5 * a) < 1e-6  # the buoyancy effect is large
    for yv in (-1e-7, -0.6, -Hf + 1e-7, -Hf - 1e-7, -2.0):
        f = _quiet(bemcs.evaluate_fields, mesh, x, xo, np.full_like(xo, yv), **kw)
        V = sum(r(yv)[1] * np.cos(kk * xo) for r, kk in refs)
        tau = sum(r(yv)[4] * np.cos(kk * xo) for r, kk in refs)
        assert np.abs(f["uy"] - V).max() < 3e-3 * a, yv
        assert np.abs(f["syy"] - tau).max() < 1e-3, yv


# ----------------------------------------------------------------------------
# the pressure layer against a volume integration (note 3.3)
# ----------------------------------------------------------------------------

LAM = 2 * NU / (1 - 2 * NU)  # mu0 = 1


def _kelvin(xo, yo, xs, ys, fx, fy, w):
    """Plane-strain Kelvin displacement of the point forces w f at (xs, ys)."""
    rx, ry = xo[:, None] - xs[None], yo[:, None] - ys[None]
    r2 = rx**2 + ry**2
    a = 1 / (8 * np.pi * (1 - NU))
    lr = -(3 - 4 * NU) * 0.5 * np.log(r2)
    return (a * ((lr + rx * rx / r2) * fx + rx * ry / r2 * fy)) @ w, (a * (rx * ry / r2 * fx + (lr + ry * ry / r2) * fy)) @ w


def _volume(xo, yo, poly, P, gP, n=40, m=6):
    """Kelvin field of mu0 grad P_dist for P in a convex polygon (counter-clockwise) and 0 outside: the volume
    force grad P plus the line force [P] n = -P n_out on the boundary."""
    g, gw = np.polynomial.legendre.leggauss(m)
    V = np.asarray(poly, float)
    ux = uy = 0.0
    c0 = V.mean(axis=0)
    for a, b in zip(V, np.roll(V, -1, axis=0)):  # triangles (c0, a, b) mapped from the unit square
        u_, v_ = np.meshgrid((g + 1) / 2, (g + 1) / 2)
        w2 = np.outer(gw, gw).ravel() / 4
        for i in range(n):
            for j in range(n):
                s = (i + u_.ravel()) / n
                t = (j + v_.ravel()) / n
                X = c0[0] + s * (a[0] - c0[0]) + s * t * (b[0] - a[0])
                Y = c0[1] + s * (a[1] - c0[1]) + s * t * (b[1] - a[1])
                jac = abs((a[0] - c0[0]) * (b[1] - a[1]) - (a[1] - c0[1]) * (b[0] - a[0])) * s / n**2
                gx, gy = gP(X, Y)
                r = _kelvin(xo, yo, X, Y, gx, gy, w2 * jac)
                ux, uy = ux + r[0], uy + r[1]
        L = np.hypot(*(b - a))
        tt = (b - a) / L
        e = np.linspace(0, L, 4 * n + 1)
        for i in range(4 * n):
            ss = e[i] + (e[i + 1] - e[i]) * (g + 1) / 2
            X, Y = a[0] + ss * tt[0], a[1] + ss * tt[1]
            pv = P(X, Y)
            r = _kelvin(xo, yo, X, Y, -pv * tt[1], pv * tt[0], gw * (e[i + 1] - e[i]) / 2)
            ux, uy = ux + r[0], uy + r[1]
    return np.column_stack([ux, uy])


def _layers(poly, h, P, gP, xo, yo):
    """The pressure layer of the same zone on elements of size h, densities on the element ramps from nodal
    values: [P] = -P, [dP/dn] = -dP/dn_out (elements clockwise: the zone on their -n side)."""
    V = np.asarray(poly, float)[::-1]
    x1, y1, x2, y2 = [], [], [], []
    for a, b in zip(V, np.roll(V, -1, axis=0)):
        k = max(1, int(round(np.hypot(*(b - a)) / h)))
        t = np.linspace(0, 1, k + 1)
        Q = a[None] + t[:, None] * (b - a)[None]
        x1 += list(Q[:-1, 0]); y1 += list(Q[:-1, 1]); x2 += list(Q[1:, 0]); y2 += list(Q[1:, 1])
    els = _els(x1, y1, x2, y2)
    U, S = element_kernels_pressure(xo, yo, els, mu=1.0, nu=NU)
    nodes = np.column_stack([els.x2, els.y2, els.x1, els.y1]).reshape(-1, 2)
    nrm = np.repeat(np.column_stack([els.x_normals, els.y_normals]), 2, axis=0)
    dP = -P(nodes[:, 0], nodes[:, 1])
    gx, gy = gP(nodes[:, 0], nodes[:, 1])
    dQ = -(gx * nrm[:, 0] + gy * nrm[:, 1])
    return (np.einsum("osc,s->oc", U[..., 0], dP) + np.einsum("osc,s->oc", U[..., 1], dQ),
            np.einsum("osc,s->oc", S[..., 0], dP) + np.einsum("osc,s->oc", S[..., 1], dQ))


ZONES = {
    "hexagon": ([(np.cos(a), np.sin(a)) for a in np.arange(6) * np.pi / 3],
                lambda x, y: x * x - y * y + 0.5 * x + 0.3, lambda x, y: (2 * x + 0.5, -2 * y)),
    "square": ([(0, 0), (1, 0), (1, 1), (0, 1)],
               lambda x, y: np.exp(x) * np.cos(y), lambda x, y: (np.exp(x) * np.cos(y), -np.exp(x) * np.sin(y))),
}


@pytest.mark.parametrize("zone", list(ZONES))
def test_pressure_layer_equals_the_volume_integral_of_the_kelvin_solution(zone):
    """Displacement outside and inside the zone: layers against the volume integral of mu0 grad P_dist (with the
    boundary line force mu0 [P] n, without which they differ by O(1)), second order in h (square: 8.1e-5,
    2.0e-5, 5.1e-6 of |u| = 7.3e-2 for h = 0.1, 0.05, 0.025). Local pressure law: the layers' dilatation is
    -mu0 / (lambda0 + 2 mu0) P inside and 0 outside (square: 3.9e-5, 9.8e-6, 2.4e-6)."""
    poly, P, gP = ZONES[zone]
    xo = np.array([1.7, -0.6, 0.5, 2.5, 0.4])
    yo = np.array([0.3, 1.6, -1.2, 0.5, 0.45])  # the last point is inside both zones
    ref = _volume(xo, yo, poly, P, gP)
    xi, yi = np.array([0.3, 0.6, 0.5]), np.array([0.4, 0.2, 0.7])
    c0 = 1 / (LAM + 2)
    eu, et = [], []
    for h in (0.1, 0.05):
        u, _ = _layers(poly, h, P, gP, xo, yo)
        eu.append(np.abs(u - ref).max() / np.abs(ref).max())
        _, s_in = _layers(poly, h, P, gP, xi, yi)
        _, s_out = _layers(poly, h, P, gP, xo[:4], yo[:4])
        et.append(max(np.abs((s_in[:, 0] + s_in[:, 1]) / (2 * (LAM + 1)) + c0 * P(xi, yi)).max(),
                      np.abs((s_out[:, 0] + s_out[:, 1]) / (2 * (LAM + 1))).max()))
    assert eu[1] < 0.35 * eu[0] and eu[1] < 1e-3
    assert et[1] < 0.35 * et[0] and et[1] < 1e-4


# ----------------------------------------------------------------------------
# the running operator's layer densities (DtN) for an analytic harmonic P
# ----------------------------------------------------------------------------

P_H = (lambda x, y: np.exp(0.5 * x) * np.cos(0.5 * y) + 0.3 * x * y,
       lambda x, y: (0.5 * np.exp(0.5 * x) * np.cos(0.5 * y) + 0.3 * y, -0.5 * np.exp(0.5 * x) * np.sin(0.5 * y) + 0.3 * x))


def _density_errors(ve):
    """[P] and [dP/dn] of the operator's layer for P_H sampled where its pressure states are (pressure_offset = 0.5
    element lengths into each side), against the analytic values: [P] at the quadratic element nodes (x1,
    midpoint, x2), [dP/dn] at the midpoints (at a polygon node the continuous trace cannot equal grad P . n of
    both elements, whose normals differ by the polygon's turn: a geometric O(h) that is not an error of the
    smooth boundary it approximates). |error| per node, per midpoint."""
    Ddbl, Dsgl, sub = ve._pl[:3]
    smp = ve.rows["_sample"]
    xs, ys = [], []
    for p, s, e in ve._entries:
        i, r0 = ve._pts[p][0], ve._pts[p][3][0]
        off = s * 0.5 * smp["L"][i]
        xs.append(ve.rows["x"][r0] + off * smp["nx"][i])
        ys.append(ve.rows["y"][r0] + off * smp["ny"][i])
    Pk = P_H[0](np.array(xs), np.array(ys))
    zs = np.sign(Ddbl.sum(axis=1))  # the zone side of each node
    nodes = np.column_stack([sub.x1, sub.y1, sub.x_centers, sub.y_centers, sub.x2, sub.y2]).reshape(-1, 2)
    gx, gy = P_H[1](sub.x_centers, sub.y_centers)
    return (np.abs(Ddbl @ Pk - zs * P_H[0](nodes[:, 0], nodes[:, 1])),
            np.abs((Dsgl @ Pk)[1::3] - zs[1::3] * (gx * sub.x_normals + gy * sub.y_normals)))


def test_operator_layer_densities_on_an_interface_converge():
    """A Maxwell inclusion ('h', samples at the trapezoid centres): [P] and [dP/dn] (two-point DtN, note 3.5b) are
    second order (max error 2.5e-3 then 4.8e-4 for [P], 5.4e-3 then 6.5e-4 for dP/dn, |dP/dn| up to 0.9). The
    one-point map with averaged node values was first order (5.3e-2 then 2.7e-2, 1.3e-1 then 6.4e-2)."""
    out = []
    for n in (48, 96):
        m0 = inclusion_mesh(n, 3.0, force_basis="trapezoid")
        mesh = bemcs.Mesh(m0.els, bc_type=m0.bc_type, mu_minus=3.0, mu_plus=1.0, basis={"force": "trapezoid"},
                          rheology={"eta_minus": 1.0})
        out.append([e.max() for e in _density_errors(_quiet(bemcs.ViscoelasticOperator, mesh,
                                                              geometry="planestrain", nu=0.27))])
    out = np.array(out)
    assert (out[1] < 0.3 * out[0]).all() and out[1, 0] < 1e-3 and out[1, 1] < 1e-3, out


def test_operator_layer_densities_on_free_surface_walls_and_base():
    """The viscous tank (free top, roller walls, clamped base; samples of the two corner elements coincide at a
    right-angle corner, which the Taylor rows of the DtN resolve). Medians: [P] 9.1e-6, 5.2e-7, 5.3e-8 and dP/dn
    1.9e-4, 1.3e-6, 7.7e-8 for h = 0.2, 0.1, 0.05. The maxima are at the corners: [P] second order (1.0e-2,
    2.6e-3, 6.5e-4), dP/dn first order (1.6e-1, 8.3e-2, 4.2e-2, against |dP/dn| up to 4.9). The one-point map with
    node averages had medians 1.1e-2, 2.7e-3, 8.2e-4, [P] at the corners first order and an O(1) dP/dn there
    (about 1.5) that did not fall with h."""
    med, corner = [], []
    for h in (0.2, 0.1):
        ve = _quiet(bemcs.ViscoelasticOperator, _tank(W_T, D_T, h, q=lambda x: np.cos(K_T * x), eta=1.0),
                    geometry="planestrain", nu=NU)
        eP, eQ = _density_errors(ve)
        med.append((np.median(eP), np.median(eQ)))
        corner.append((eP.max(), eQ.max()))
    med, corner = np.array(med), np.array(corner)
    assert (med[1] < 0.1 * med[0]).all() and med[1].max() < 1e-5
    assert corner[1, 0] < 0.3 * corner[0, 0] and corner[1, 1] < 0.6 * corner[0, 1] and corner[1, 1] < 0.1
