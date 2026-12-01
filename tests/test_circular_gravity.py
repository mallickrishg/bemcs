"""Circular (radial) gravity and self-gravity in plane strain (notes/viscoelastic_theory.md 4.4, stage 8; tests G5 to G9).

Gravity points to a centre, g = g(r) (a number, a profile, or "self": 2 G m(r) / r of the mesh densities), and the
vertical displacement of the flat case becomes the radial one, u_e = u . r_hat. Self-gravity adds the potential
phi_1 of the Eulerian surface mass sigma_m = -[rho u_n] of the density surfaces, a logarithmic single layer on
trapezoids, to every gravity term: chi = rho (g u_e + phi_1).

References are independent of the BEM: Michell (Airy) solutions of a disk and of a ring over a core, with the
surface law sigma'_rr + rho g (1 - 1/n) u_r = T for a degree-n load (1/n from self-gravity), and, for Maxwell
material, the correspondence principle (bulk modulus fixed) with Talbot inversion.
"""

import warnings

import mpmath as mp
import numpy as np
import pytest

import bemcs
from bemcs import bemAssembly as ba
from meshes import _els

NU, MU, RHO, R = 0.25, 1.0, 1.0, 1.0
GC = 1 / (2 * np.pi)  # gravitational constant giving g(R) = 2 pi G rho R = 1 for the uniform disk
K_BULK = MU * 2 * (1 + NU) / (3 * (1 - 2 * NU))


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def _grav(self_gravity=False, g="self"):
    return {"center": (0.0, 0.0), "g": g, "G": GC, "self_gravity": self_gravity}


def _circle(N, rad=R):
    th = -np.linspace(0, 2 * np.pi, N + 1)[:-1]  # clockwise: normal out, the inside is the -n side
    x, y = rad * np.cos(th), rad * np.sin(th)
    return x, y, np.roll(x, -1), np.roll(y, -1)


# ----------------------------------------------------------------------------
# Michell solutions (Airy f(r) cos n theta)
# ----------------------------------------------------------------------------


def _terms(n, r, mu, K=K_BULK):
    """(u_r, u_theta, s_rr, s_rtheta) amplitudes of the Airy terms r^n, r^(n+2), r^-n, r^(2-n) (plane strain,
    Poisson's ratio from mu and the bulk modulus K); u_r, s_rr go with cos n theta, the others with sin."""
    nu = (3 * K - 2 * mu) / (2 * (3 * K + mu))
    ka = 3 - 4 * nu
    cols = []
    for m, ur, ut in ((n, -n * r**(n - 1), n * r**(n - 1)),
                      (n + 2, (ka - n - 1) * r**(n + 1), (ka + n + 1) * r**(n + 1)),
                      (-n, n * r**(-n - 1), n * r**(-n - 1)),
                      (2 - n, (ka + n - 1) * r**(1 - n), -(ka - n + 1) * r**(1 - n))):
        f, fp = r**m, m * r**(m - 1)
        cols.append([ur / (2 * mu), ut / (2 * mu), fp / r - n * n * f / r**2, n * (fp / r - f / r**2)])
    return mp.matrix(cols).T


def _disk_ur(n, mu, fac):
    """u_r(R) per unit radial traction T cos n theta on a uniform disk: sigma'_rr + rho g(R) fac u_r = T."""
    M = _terms(n, R, mu)
    S = mp.matrix([[M[2, 0] + RHO * fac * M[0, 0], M[2, 1] + RHO * fac * M[0, 1]], [M[3, 0], M[3, 1]]])
    c = mp.lu_solve(S, mp.matrix([1, 0]))
    return M[0, 0] * c[0] + M[0, 1] * c[1]


def _ring_ur(n, mu_core, fac, a):
    """u_r(R) of an elastic ring a < r < R (mu) welded to a core r < a (mu_core, same K and density)."""
    Mc, Mi, Mo = _terms(n, a, mu_core), _terms(n, a, MU), _terms(n, R, MU)
    S = mp.zeros(6, 6)
    for i in range(4):
        S[i, 0], S[i, 1] = Mc[i, 0], Mc[i, 1]
        for j in range(4):
            S[i, 2 + j] = -Mi[i, j]
    for j in range(4):
        S[4, 2 + j] = Mo[2, j] + RHO * fac * Mo[0, j]
        S[5, 2 + j] = Mo[3, j]
    c = mp.lu_solve(S, mp.matrix([0, 0, 0, 0, 1, 0]))
    return sum(Mo[0, j] * c[2 + j] for j in range(4))


def test_michell_terms_reproduce_the_elastic_disk():
    """The reference itself: a uniform disk (no gravity) against a bemcs solve, first order (the polygon)."""
    errs = []
    for N in (64, 128):
        m = _disk(N, 2)
        x = _quiet(bemcs.solve, m, geometry="planestrain", mu=MU, nu=NU)
        errs.append(abs(_ur(m, x, None)[0] - float(_disk_ur(2, MU, 0.0))) / float(_disk_ur(2, MU, 0.0)))
    assert errs[1] < 3e-3 and errs[1] < 0.75 * errs[0]


# ----------------------------------------------------------------------------
# meshes
# ----------------------------------------------------------------------------


def _disk(N, n, eta=None):
    """A free disk under the radial traction cos n theta, density RHO inside, void outside."""
    els = _els(*_circle(N))
    tc = np.cos(n * np.arctan2(els.y_centers, els.x_centers))
    kw = {} if eta is None else {"rheology": {"eta_minus": np.full(N, eta), "eta_plus": np.full(N, np.inf)}}
    return bemcs.Mesh(els, bc_type=[["t", "t"]] * N, bc_value=np.column_stack([tc * els.x_normals, tc * els.y_normals]),
                      mu_minus=MU, mu_plus=MU, basis={"slip": "hat"},
                      density={"rho_minus": np.full(N, RHO), "rho_plus": np.zeros(N)}, **kw)


def _ring(N, n, a=0.6, eta=1.0):
    """An elastic ring a < r < R over a Maxwell core, uniform density, radial traction cos n theta at R. The
    interface gets an even number of elements (a closed trapezoid chain needs one)."""
    Na = 2 * int(round(N * a / 2))
    o, i = _circle(N), _circle(Na, a)
    els = _els(*(np.r_[p, q] for p, q in zip(o, i)))
    s = np.r_[np.ones(N, bool), np.zeros(Na, bool)]
    tc = np.cos(n * np.arctan2(els.y_centers, els.x_centers))
    bv = np.where(s[:, None], np.column_stack([tc * els.x_normals, tc * els.y_normals]), 0.0)
    return bemcs.Mesh(els, labels=np.where(s, "s", "f"), bc_type=[["t", "t"]] * N + [["h", "h"]] * Na, bc_value=bv,
                      mu_minus=MU, mu_plus=MU, basis={"slip": "hat", "force": "hat"},
                      rheology={"eta_minus": np.where(s, np.inf, eta), "eta_plus": np.full(len(s), np.inf)},
                      density={"rho_minus": np.full(len(s), RHO), "rho_plus": np.where(s, 0.0, RHO)})


def _surface_points(m, k=None):
    k = np.arange(0, 1) if k is None else k
    return m.els.x_centers[k] * (1 - 1e-9), m.els.y_centers[k] * (1 - 1e-9)


def _ur(m, x, gravity, k=None):
    """u_r / cos(n theta) at element centres (just inside) for a degree-2 load (k: element indices)."""
    xo, yo = _surface_points(m, k)
    f = _quiet(bemcs.evaluate_fields, m, x, xo, yo, geometry="planestrain", mu=MU, nu=NU, gravity=gravity)
    th = np.arctan2(yo, xo)
    return (f["ux"] * np.cos(th) + f["uy"] * np.sin(th)) / np.cos(2 * th)


# ----------------------------------------------------------------------------
# G9: the logarithmic single layer
# ----------------------------------------------------------------------------


def _layer(N):
    """`_self_gravity_setup` of a unit circle with the void outside."""
    m = _disk(N, 2)
    return ba._self_gravity_setup(m, ba._check_gravity(_grav(True), "planestrain", m)), m


def test_G9_degree_n_surface_mass_potential():
    """sigma = cos n theta on the circle: phi_1 = -(2 pi G R / n) (r/R)^(+-n) cos n theta inside and out (factor
    and sign of 2 G ln r). Second order (the polygon): 1.0e-2, 2.5e-3 for n = 2 and 2.1e-2, 5.2e-3 for n = 3 at
    N = 64, 128."""
    pts = np.array([[0.3, 0.2], [-0.5, 0.4], [1.6, -0.3], [-0.2, 2.5]])
    r, th = np.hypot(*pts.T), np.arctan2(pts[:, 1], pts[:, 0])
    for n in (2, 3):
        errs = []
        for N in (64, 128):
            sg, m = _layer(N)
            sig = np.cos(n * np.arctan2(m.els.y_centers, m.els.x_centers))
            phi = sg["phi"](pts[:, 0], pts[:, 1]) @ sig
            ex = -2 * np.pi * GC * R / n * np.where(r < R, (r / R) ** n, (R / r) ** n) * np.cos(n * th)
            errs.append(np.abs(phi - ex).max() / np.abs(ex).max())
        assert errs[1] < 6e-3 and errs[1] < errs[0] / 3.5


def test_G9_net_surface_mass_is_compensated_at_the_centre():
    """A uniform sigma: the neglected volume change (note 4.6) carries minus its total, at the centre, so the
    anomaly is zero. phi_1 = 2 G M ln(R / r) inside, 0 outside (no logarithmic tail, no unit dependence)."""
    sg, m = _layer(128)
    pts = np.array([[0.3, 0.2], [-0.5, 0.1], [3.0, 0.0], [0.0, -40.0]])
    r = np.hypot(*pts.T)
    M = 2 * np.pi * R  # total of sigma = 1 on the unit circle
    ex = np.where(r < R, 2 * GC * M * np.log(R / r), 0.0)
    phi = sg["phi"](pts[:, 0], pts[:, 1]) @ np.ones(m.n_els)
    np.testing.assert_allclose(phi[:2], ex[:2], rtol=1e-3)  # the polygon's perimeter and shape: 4e-4
    np.testing.assert_allclose(phi[2:], 0.0, atol=1e-12)


def test_translation_carries_its_own_potential():
    """Degree 1: the surface mass rho t.n of a rigid translation t has the potential -g(R) t.r_hat at the
    surface, so chi = rho (g u_e + phi_1) = 0 and the translation is free (note 4.4). 1e-3 at N = 128."""
    sg, m = _layer(128)
    t = np.array([0.3, -0.7])
    sig = RHO * (t[0] * sg["nx"] + t[1] * sg["ny"])  # -[rho u_n] with the void outside
    xc, yc = m.els.x_centers * (1 - 1e-9), m.els.y_centers * (1 - 1e-9)
    gg, ex, ey = ba._gravity_field(ba._check_gravity(_grav(True), "planestrain", m), xc, yc)
    chi = gg * (t[0] * ex + t[1] * ey) + sg["phi"](xc, yc) @ sig
    assert np.abs(chi).max() < 1e-3 * np.abs(t).max()


# ----------------------------------------------------------------------------
# G5: uniform elastic disk, degree-n load
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("n", [2, 4])
def test_G5_elastic_disk_degree_n_load(n):
    """u_r = T / (k_n + rho g(R) (1 - 1/n)) with self-gravity, T / (k_n + rho g(R)) without. Compared as the ratio
    to the no-gravity solve (which cancels the polygon error of the elastic part): radial 3.0e-4, 1.9e-4 and self
    4.6e-4, 1.9e-4 for n = 2 at N = 128, 256; n = 4 self 8.4e-5, 3.6e-6."""
    N = 128
    m = _disk(N, n)
    k = np.arange(0, N, N // 8)
    xo, yo = _surface_points(m, k)
    th = np.arctan2(yo, xo)
    keep = np.abs(np.cos(n * th)) > 0.3

    def ur(gravity):
        x = _quiet(bemcs.solve, m, geometry="planestrain", mu=MU, nu=NU, gravity=gravity)
        f = _quiet(bemcs.evaluate_fields, m, x, xo, yo, geometry="planestrain", mu=MU, nu=NU, gravity=gravity)
        return f["ux"] * np.cos(th) + f["uy"] * np.sin(th)

    u0 = ur(None)
    kn = 1 / float(_disk_ur(n, MU, 0.0))
    for sgf, fac in ((False, 1.0), (True, 1 - 1 / n)):
        ratio = ur(_grav(sgf)) / u0
        assert np.abs(ratio - kn / (kn + RHO * fac))[keep].max() < 1e-3


def test_physical_traction_at_the_loaded_surface():
    """evaluate_fields returns tau = sigma' + rho (g u_e + phi_1) I: its normal traction is the applied load
    (2e-3 just inside the surface, N = 128), while sigma' alone misses it by rho g (1 - 1/n) u_r (30 %)."""
    m = _disk(128, 2)
    gravity = _grav(True)
    x = _quiet(bemcs.solve, m, geometry="planestrain", mu=MU, nu=NU, gravity=gravity)
    k = np.array([0, 5, 16])
    xo, yo = m.els.x_centers[k] * 0.999, m.els.y_centers[k] * 0.999
    f = _quiet(bemcs.evaluate_fields, m, x, xo, yo, geometry="planestrain", mu=MU, nu=NU, gravity=gravity)
    th = np.arctan2(yo, xo)
    c, s = np.cos(th), np.sin(th)
    trr = f["sxx"] * c * c + 2 * f["sxy"] * c * s + f["syy"] * s * s
    np.testing.assert_allclose(trr, np.cos(2 * th), atol=2e-3)


# ----------------------------------------------------------------------------
# G6, G7: Maxwell disk, elastic ring over a Maxwell core
# ----------------------------------------------------------------------------


def _talbot(fun, times):
    with mp.workdps(25):
        return np.array([float(mp.invertlaplace(fun, t, method="talbot")) for t in times])


def _ve_ur(m, gravity, times):
    ve = _quiet(bemcs.ViscoelasticOperator, m, geometry="planestrain", nu=NU, gravity=gravity)
    xo, yo = _surface_points(m)
    th = np.arctan2(yo, xo)
    u = ve.elastic_displacement(xo, yo) + ve.displacement_change(ve.initial_state(), times, xo, yo)[:, 0]
    return (u[:, 0] * np.cos(th) + u[:, 1] * np.sin(th)) / np.cos(2 * th), ve


TIMES = [0.5, 2.0, 8.0, 40.0]


@pytest.mark.parametrize("sgf", [False, True])
def test_G6_maxwell_disk(sgf):
    """Degree 2 on a Maxwell disk (eta = 1): correspondence, Talbot; relaxed toward T / (rho g (1 - 1/n)) (2 with
    self-gravity, 1 without). Second order with force hats and element-mean rows: 1.2e-3, 3.0e-4 for N = 64, 128
    without self-gravity, 6.0e-3, 1.5e-3 with it (first order before: 5.6e-3, 3.4e-3 with self-gravity)."""
    fac = 0.5 if sgf else 1.0
    ref = _talbot(lambda s: _disk_ur(2, MU * s / (s + MU), fac) / s, TIMES)
    errs = [np.abs(_ve_ur(_disk(N, 2, eta=1.0), _grav(sgf), TIMES)[0] - ref).max() / np.abs(ref).max()
            for N in (64, 128)]
    assert errs[1] < (2.5e-3 if sgf else 5e-4) and errs[1] < 0.3 * errs[0]
    assert abs(ref[-1] - 1 / (RHO * fac)) < 0.02 / fac


def test_G7_elastic_ring_over_a_maxwell_core():
    """Degree 2, self-gravity, ring a = 0.6 < r < 1 over a Maxwell core: correspondence (core modulus only),
    Talbot. Second order with force hats and element-mean rows: 2.3e-3, 5.3e-4 for N = 64, 128 (trapezoids, first
    order: 2.3e-2, 1.6e-2; 3.6e-2, 2.1e-2 before the interface fix of note 3.5a). The elastic start agrees to 1e-3."""
    ref = _talbot(lambda s: _ring_ur(2, MU * s / (s + MU), 0.5, 0.6) / s, TIMES)
    out = [_ve_ur(_ring(N, 2), _grav(True), TIMES) for N in (64, 128)]
    errs = [np.abs(u - ref).max() / np.abs(ref).max() for u, _ in out]
    assert errs[1] < 1e-3 and errs[1] < 0.3 * errs[0]
    ve = out[1][1]
    xo, yo = _surface_points(_ring(128, 2))
    th = np.arctan2(yo, xo)
    u0 = ve.elastic_displacement(xo, yo)[0]
    assert abs((u0[0] * np.cos(th[0]) + u0[1] * np.sin(th[0])) - float(_ring_ur(2, MU, 0.5, 0.6))) < 1e-3


# ----------------------------------------------------------------------------
# G8: the fault term with radial gravity
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("sgf", [False, True])
def test_G8_physical_traction_jumps_by_the_prestress_difference_across_a_fault(sgf):
    """A fault with shear and opening slip inside a (self-)gravitating disk: at equal reference points the physical
    traction jumps by rho (g [u_r] + [phi_1]) n = rho g [u_r] n (phi_1 is continuous), the prestress difference of
    the facing material, and sigma' is continuous (note 4.2)."""
    N = 128
    xb = _circle(N)
    c, a = np.array([0.15, -0.3]), np.deg2rad(35.0)
    d = np.array([np.cos(a), np.sin(a)])
    nrm = np.array([-d[1], d[0]])
    nf = 32
    t = np.linspace(-0.4, 0.4, nf + 1)
    P = c[None] + t[:, None] * d[None]
    els = _els(np.r_[xb[0], P[:-1, 0]], np.r_[xb[1], P[:-1, 1]], np.r_[xb[2], P[1:, 0]], np.r_[xb[3], P[1:, 1]])
    slip = np.cos(0.5 * np.pi * 0.5 * (t[:-1] + t[1:]) / 0.4) ** 2
    n = N + nf
    mesh = bemcs.Mesh(els, bc_type=[["t", "t"]] * N + [["s", "s"]] * nf,
                      bc_value=np.r_[np.zeros((N, 2)), np.column_stack([0.3 * slip, 0.5 * slip])],
                      mu_minus=MU, mu_plus=MU, basis={"slip": "hat"},
                      density={"rho_minus": np.full(n, RHO), "rho_plus": np.r_[np.zeros(N), np.full(nf, RHO)]})
    gravity = _grav(sgf)
    kw = dict(geometry="planestrain", mu=MU, nu=NU, gravity=gravity)
    x = _quiet(bemcs.solve, mesh, **kw)
    pts = c[None] + np.array([-0.2, 0.0, 0.15])[:, None] * d[None]
    eps = 1e-5

    def at(sgn):
        f = _quiet(bemcs.evaluate_fields, mesh, x, pts[:, 0] + sgn * eps * nrm[0], pts[:, 1] + sgn * eps * nrm[1],
                   **kw)
        tr = np.column_stack([f["sxx"] * nrm[0] + f["sxy"] * nrm[1], f["sxy"] * nrm[0] + f["syy"] * nrm[1]])
        return tr, f["ux"], f["uy"]

    (tp, uxp, uyp), (tm, uxm, uym) = at(1), at(-1)
    gg, ex, ey = ba._gravity_field(ba._check_gravity(gravity, "planestrain", mesh), pts[:, 0], pts[:, 1])
    jump = RHO * gg * (ex * (uxp - uxm) + ey * (uyp - uym))
    assert np.abs(jump).min() > 0.05
    np.testing.assert_allclose(tp - tm, jump[:, None] * nrm[None, :], atol=5e-3 * np.abs(jump).max())


def _faulted_disk(N=96, nf=24, eta=1.0):
    xb = _circle(N)
    c, a = np.array([0.15, -0.3]), np.deg2rad(35.0)
    d = np.array([np.cos(a), np.sin(a)])
    t = np.linspace(-0.4, 0.4, nf + 1)
    P = c[None] + t[:, None] * d[None]
    els = _els(np.r_[xb[0], P[:-1, 0]], np.r_[xb[1], P[:-1, 1]], np.r_[xb[2], P[1:, 0]], np.r_[xb[3], P[1:, 1]])
    slip = np.cos(0.5 * np.pi * 0.5 * (t[:-1] + t[1:]) / 0.4) ** 2
    n = N + nf
    return bemcs.Mesh(els, bc_type=[["t", "t"]] * N + [["s", "s"]] * nf,
                      bc_value=np.r_[np.zeros((N, 2)), np.column_stack([0.3 * slip, 0.2 * slip])],
                      mu_minus=MU, mu_plus=MU, basis={"slip": "hat"},
                      rheology={"eta_minus": np.full(n, eta), "eta_plus": np.r_[np.full(N, np.inf), np.full(nf, eta)]},
                      density={"rho_minus": np.full(n, RHO), "rho_plus": np.r_[np.zeros(N), np.full(nf, RHO)]})


def test_viscoelastic_fault_with_self_gravity_starts_from_the_elastic_solve():
    """A fault with shear and opening slip in a self-gravitating Maxwell disk: the operator's elastic state is the
    elastic-gravitational solve (every gravity term, the fault line force and the pressure layer, also through the
    surface mass), and the deformation settles: a buried fault in a relaxed fluid reaches a static state (with the
    former fault term it drifted linearly, note 4.2). The body's rigid translation is free under self-gravity and
    follows the gauge length, so it is removed before comparing."""
    mesh = _faulted_disk()
    gravity = _grav(True)
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU, gravity=gravity)
    xo, yo = np.array([0.5, -0.6, 0.1]), np.array([0.6, 0.2, -0.85])
    x = _quiet(bemcs.solve, mesh, geometry="planestrain", mu=MU, nu=NU, gravity=gravity)
    f = _quiet(bemcs.evaluate_fields, mesh, x, xo, yo, geometry="planestrain", mu=MU, nu=NU, gravity=gravity)
    np.testing.assert_allclose(ve.elastic_displacement(xo, yo), np.column_stack([f["ux"], f["uy"]]), atol=1e-10)
    th = np.linspace(0, 2 * np.pi, 9)[:-1]
    xr, yr = 0.7 * np.cos(th), 0.7 * np.sin(th)
    du = ve.displacement_change(ve.initial_state(), [10.0, 100.0, 1000.0], xr, yr)
    # a free self-gravitating body: its translation is a null mode, and the gauge length of net-force
    # displacements (`gauge_length`) moves it rigidly; compare the deformation only
    B = np.zeros((2 * len(xr), 3))
    B[0::2, 0], B[1::2, 1], B[0::2, 2], B[1::2, 2] = 1, 1, -yr, xr

    def deform(d):
        d = d.ravel()
        return d - B @ np.linalg.lstsq(B, d, rcond=None)[0]
    assert np.abs(deform(du[2] - du[1])).max() < 0.1 * np.abs(deform(du[1] - du[0])).max() + 2e-3


@pytest.mark.parametrize("sgf, free_degrees", [(False, 1), (True, 2)])
def test_G8_buried_fault_in_a_relaxed_fluid_disk_reaches_isostasy(sgf, free_degrees):
    """A fault with shear and opening slip in a Maxwell disk: the relaxed surface is an equipotential, so its
    radial displacement keeps only degree 0 (radial gravity: g u_r = const) or degrees 0 and 1 (self-gravity:
    (1 - 1/n) g u_r = const, the translation free). Higher degrees fall from 1.5e-2 to below 1e-5 (N = 96)."""
    mesh = _faulted_disk()
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU, gravity=_grav(sgf))
    xo, yo = mesh.els.x_centers[:96] * (1 - 1e-9), mesh.els.y_centers[:96] * (1 - 1e-9)
    th = np.arctan2(yo, xo)
    u0 = ve.elastic_displacement(xo, yo)
    u = u0 + ve.displacement_change(ve.initial_state(), [300.0], xo, yo)[0]

    def degrees(v):
        return np.abs(np.fft.rfft(v[:, 0] * np.cos(th) + v[:, 1] * np.sin(th))) / len(th)
    d0, d = degrees(u0), degrees(u)
    assert d0[2:].max() > 1e-2
    assert d[free_degrees:].max() < 1e-4 * d0[2:].max() / 1e-2


# ----------------------------------------------------------------------------
# gauge, warnings, input
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("gravity, n_gauged", [({"g": 1.0}, 1), (_grav(False), 1), (_grav(True), 3)])
def test_rigid_modes_under_flat_radial_and_self_gravity(gravity, n_gauged):
    """A free disk with a density contrast all round: flat gravity keeps the horizontal translation, radial
    gravity the rotation about the centre, self-gravity all three modes (note 6.2)."""
    m = _disk(64, 2)
    _, _, rows = _quiet(ba.assemble, m, geometry="planestrain", mu=MU, nu=NU, gravity=gravity)
    G, _, info, _ = ba.gauge_border(m, geometry="planestrain", rows=rows, nu=NU, gravity=gravity)
    assert len(info) == n_gauged


@pytest.mark.parametrize("gravity, n_gauged", [(None, 3), (_grav(False), 1), (_grav(True), 3)])
def test_D4_viscoelastic_disk_null_modes_and_restoring_force(gravity, n_gauged):
    """D4 (note 9.7): a free Maxwell disk gets the gauge rows of note 6.2 in the operator too. Under a degree-2
    load it creeps without bound when nothing restores it (no gravity: steady flow, displacement linear in t
    through zero eigenvalues, 3.4, 34, 340 at t = 10, 100, 1000), and settles with radial gravity (with or
    without self-gravity). Flat gravity on a disk is an inverted density step on its lower half (a real
    Rayleigh-Taylor instability, eigenvalue 0.3, and a GravityGeometryWarning). With self-gravity a slow mode
    (rate 1.6e-3) of amplitude ~1e-6 is still decaying between t = 100 and 1000 (relative change 8.6e-7, 1.0e-6
    with the two-point DtN); by t = 1e4 every case has settled to 1e-12."""
    m = _disk(64, 2, eta=1.0)
    ve = _quiet(bemcs.ViscoelasticOperator, m, geometry="planestrain", nu=NU, gravity=gravity)
    assert len(ve.border[2]) == n_gauged
    xo, yo = _surface_points(m)
    du = ve.displacement_change(ve.initial_state(), [10.0, 100.0, 1000.0, 1e4], xo, yo)[:, 0, 0]
    if gravity is None:
        np.testing.assert_allclose(du[1:] / du[:-1], 10.0, rtol=2e-2)
    else:
        assert abs(du[2] - du[1]) < 3e-6 * abs(du[1]) and abs(du[3] - du[2]) < 1e-10 * abs(du[1])


@pytest.mark.parametrize("gravity", [{"g": 1.0}, _grav(False), _grav(True)])
def test_row_values_of_a_field_include_the_gravity_terms(gravity):
    """`row_field_values` (used for reaction and driven sources) gives each row what `assemble` moves to the
    right-hand side for a background field, gravity terms included (Robin rows, density interface rows, and the
    surface mass of self-gravity)."""
    m0 = _ring(64, 2, eta=np.inf)
    s = np.asarray(m0.labels) == "s"
    m = bemcs.Mesh(m0.els, labels=m0.labels, bc_type=m0.bc_type, bc_value=m0.bc_value, mu_minus=np.where(s, MU, 0.5),
                   mu_plus=MU, basis=m0.basis, density={"rho_minus": np.where(s, RHO, 2.0),
                                                       "rho_plus": np.where(s, 0.0, RHO)})

    def field(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return {"ux": 0.1 + 0.2 * x * y, "uy": -0.3 * x + 0.1 * y * y, "sxx": 0.2 * y, "syy": 0.1 + 0 * x,
                "sxy": 0.05 * x}
    kw = dict(geometry="planestrain", mu=MU, nu=NU, gravity=gravity)
    _, b0, rows = _quiet(ba.assemble, m, **kw)
    _, b1, _ = _quiet(ba.assemble, m, background=field, **kw)
    v = ba.row_field_values(m, rows, field, geometry="planestrain")
    ok = rows["_point"] >= 0
    np.testing.assert_allclose((b0 - b1)[ok], v[ok], atol=1e-12)


def test_profile_number_and_self_agree_at_the_surface():
    """g = "self" of a uniform disk is 2 pi G rho r inside: a constant g = 1 = g(R) gives the same surface
    response to the polygon's accuracy (the Robin rows sample g at the surface)."""
    m = _disk(128, 2)
    u = [_ur(m, _quiet(bemcs.solve, m, geometry="planestrain", mu=MU, nu=NU, gravity=g), g)[0]
         for g in (_grav(True), _grav(True, g=1.0), _grav(True, g=lambda r: 2 * np.pi * GC * RHO * np.minimum(r, R)))]
    assert abs(u[0] - u[1]) < 2e-3 * abs(u[0]) and abs(u[0] - u[2]) < 1e-3 * abs(u[0])


def test_circular_gravity_warnings():
    m = _disk(64, 2)
    kw = dict(geometry="planestrain", mu=MU, nu=NU)
    with pytest.warns(bemcs.GravityGeometryWarning, match="not inside material"):
        _ = bemcs.solve(m, gravity={"center": (3.0, 0.0), "g": 1.0}, **kw)
    with pytest.warns(bemcs.GravityGeometryWarning, match="circles about the centre"):
        _ = bemcs.solve(m, gravity={"center": (0.4, 0.0), "g": "self", "G": GC}, **kw)
    # an open free surface with material below: self-gravity on an unbounded region
    xs = np.linspace(-3, 3, 31)
    els = _els(xs[:-1], 0 * xs[:-1] + 2, xs[1:], 0 * xs[1:] + 2)
    open_m = bemcs.Mesh(els, bc_type=[["t", "t"]] * 30, bc_value=np.zeros((30, 2)), mu_minus=MU, mu_plus=MU,
                        basis={"slip": "hat"}, density={"rho_minus": np.ones(30), "rho_plus": np.zeros(30)})
    with pytest.warns(bemcs.GravityGeometryWarning, match="unbounded material region"):
        _quiet_but(bemcs.GravityGeometryWarning, bemcs.solve, open_m,
                   gravity={"center": (0.0, 0.0), "g": 1.0, "self_gravity": True, "G": GC}, **kw)


def _quiet_but(cat, f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("always", cat)
        return f(*a, **k)


def test_circular_gravity_input_errors():
    m = _disk(32, 2)
    kw = dict(geometry="planestrain", mu=MU, nu=NU)
    with pytest.raises(ValueError, match="circular gravity keys"):
        bemcs.solve(m, gravity={"center": (0, 0), "g": 1.0, "selfgravity": True}, **kw)
    with pytest.raises(ValueError, match="a number, a callable"):
        bemcs.solve(m, gravity={"center": (0, 0), "g": "radial"}, **kw)
    with pytest.raises(ValueError, match="'G'"):
        bemcs.solve(m, gravity={"center": (0, 0), "g": "self", "G": -1.0}, **kw)
    with pytest.raises(ValueError, match="takes 'g'"):
        bemcs.solve(m, gravity={"g": 1.0, "self_gravity": True}, **kw)
