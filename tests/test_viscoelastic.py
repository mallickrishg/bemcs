"""`ViscoelasticOperator`: antiplane Maxwell and Burgers in rate form (viscoelastic_theory.md).

- mesh rheology input and errors;
- circular inclusion: eigenvalues of A and the relaxation of the interior stress, Maxwell against the
  closed form, Burgers against the Laplace-transform (correspondence principle) solution;
- an elastic layer over a Maxwell half-space with a fault in the layer and through the interface
  (Savage and Prescott), the embedded-fault case;
- internal consistency: side independence, elastic limit, G against the elastic solve, the ODE
  integrator against the closed form, displacement against its velocity.
"""

import os
import warnings

import numpy as np
import pytest

import bemcs
from meshes import (CONTACT_D, CONTACT_MU1, CONTACT_MU2, CONTACT_SURFACE, INCLUSION_MU_M, LAYERED_H,
                    contact_mesh, inclusion_mesh, layered_mesh)
from reference_solutions import (halfspace_fault_displacement, layered_laplace_displacement,
                                 layered_maxwell_displacement, plate_displacement)

MU_I = 3.0
TAU_INF = 0.7
BG = bemcs.uniform_background((0.0, TAU_INF), geometry="antiplane", mu_medium=INCLUSION_MU_M)


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def _inclusion(n, **rheology):
    m0 = inclusion_mesh(n, MU_I, force_basis="trapezoid")
    mesh = bemcs.Mesh(m0.els, bc_type=m0.bc_type, mu_minus=MU_I, mu_plus=INCLUSION_MU_M,
                      basis={"force": "trapezoid"}, rheology=rheology)
    return mesh, _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane")


def _slowest(ve):
    """The slowest relaxation rate (the closed loop also has one unphysical net-force mode, rate alpha)."""
    w = np.sort(np.linalg.eigvals(ve.A).real)[::-1]
    return w[0]


def _decay(ve, y0, t):
    """Projection of the relaxing state on its initial value (the interior stress is uniform, so the
    interface traction keeps its shape: a single angular mode)."""
    Y = ve.relax(y0, t)[:, : ve.n_p]
    return (Y @ y0[: ve.n_p]) / (y0[: ve.n_p] @ y0[: ve.n_p])


def _layered(D, h, eta, hats=False, L=300.0):
    """Elastic layer (H) over a Maxwell half-space, one shear modulus: the fault elements below the
    interface and the half-space side of the interface are viscous."""
    m0 = layered_mesh(D, h, L=L, force_basis="trapezoid")
    typ = m0.bc_type[:, 0]
    below = m0.els.y_centers < -LAYERED_H + 1e-9
    eta_minus = np.where(typ == "h", eta, np.where((typ == "s") & below, eta, np.inf))
    eta_plus = np.where((typ == "s") & below, eta, np.inf)
    basis = {**m0.basis, "slip": "hat"} if hats else m0.basis
    conn = {k: v for k, v in m0.connectivity.items() if v is not None and (k == "force" or not hats)}
    return bemcs.Mesh(m0.els, labels=m0.labels, bc_type=typ, bc_value=m0.bc_value[:, 0], connectivity=conn,
                      mu_minus=1.0, mu_plus=1.0, basis=basis,
                      rheology={"eta_minus": eta_minus, "eta_plus": eta_plus})


# ----------------------------------------------------------------------------
# input and errors
# ----------------------------------------------------------------------------


def test_rheology_input_and_errors(tmp_path):
    m0 = inclusion_mesh(12, MU_I, force_basis="trapezoid")
    kw = dict(bc_type=m0.bc_type, mu_minus=MU_I, mu_plus=INCLUSION_MU_M, basis={"force": "trapezoid"})
    mesh = bemcs.Mesh(m0.els, rheology={"eta_minus": 2.0}, **kw)
    assert set(mesh.rheology) == set(bemcs.bemAssembly.RHEOLOGY_KEYS)
    assert (mesh.rheology["eta_minus"] == 2.0).all() and np.isinf(mesh.rheology["eta_plus"]).all()
    assert bemcs.Mesh(m0.els, **kw).rheology is None
    with pytest.raises(ValueError, match="rheology keys"):
        bemcs.Mesh(m0.els, rheology={"viscosity": 1.0}, **kw)
    with pytest.raises(ValueError, match="positive"):
        bemcs.Mesh(m0.els, rheology={"eta_minus": -1.0}, **kw)
    with pytest.raises(ValueError, match="no rheology"):
        bemcs.ViscoelasticOperator(bemcs.Mesh(m0.els, **kw), geometry="antiplane")
    with pytest.raises(ValueError, match="needs nu"):
        bemcs.ViscoelasticOperator(mesh, geometry="planestrain")
    path = os.path.join(tmp_path, "mesh.csv")
    with open(path, "w") as f:
        f.write("x1,z1,x2,z2,label,BC_type,value,mu_minus,mu_plus\n")
        f.write("-1,0,0,0,f,h,0,1,3\n0,0,1,0,f,h,0,1,3\n")
    rh = os.path.join(tmp_path, "rheology.csv")
    with open(rh, "w") as f:
        f.write("element,side,model,eta_M,mu_K,eta_K\n0,minus,maxwell,5,,\n1,minus,maxwell,7,,\n")
    mesh = bemcs.Mesh.from_csv(path, basis={"force": "trapezoid"}, rheology=rh)
    np.testing.assert_allclose(mesh.rheology["eta_minus"], [5.0, 7.0])
    assert np.isinf(mesh.rheology["mu_K_plus"]).all()


# ----------------------------------------------------------------------------
# prescribed traction on a viscous boundary: creep (a stress boundary-value problem)
# ----------------------------------------------------------------------------

HOLE_RHEOLOGY = {"maxwell": {"eta": 2.0}, "burgers": {"eta": 2.0, "mu_K": 1.5, "eta_K": 0.6}}


def _hole(n, rheology):
    """A circular hole (radius 1) in an infinite viscoelastic medium (mu = 1), traction 0.4 n_y on it."""
    from meshes import _els

    th = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    x1, y1 = np.cos(th), np.sin(th)
    els = _els(x1, y1, np.roll(x1, -1), np.roll(y1, -1))
    rh = {k + side: v for k, v in HOLE_RHEOLOGY[rheology].items() for side in ("_minus", "_plus")}
    return bemcs.Mesh(els, bc_type=["t"] * n, bc_value=0.4 * els.y_normals, mu_minus=1.0, mu_plus=1.0,
                      basis={"slip": "hat"}, rheology=rh)


def _creep(rheology, t):
    """mu J(t) (creep function) and its time integral, mu = 1."""
    p = HOLE_RHEOLOGY[rheology]
    J = 1 + t / p["eta"]
    intJ = t + t**2 / (2 * p["eta"])
    if "mu_K" in p:
        tau = p["eta_K"] / p["mu_K"]
        J = J + (1 - np.exp(-t / tau)) / p["mu_K"]
        intJ = intJ + (t - tau * (1 - np.exp(-t / tau))) / p["mu_K"]
    return J, intJ


@pytest.mark.parametrize("rheology", ["maxwell", "burgers"])
def test_prescribed_traction_on_a_viscous_boundary_creeps(rheology):
    """A traction held on the boundary of a hole in a Maxwell or Burgers medium: the stresses stay those of
    the elastic solution and the displacement creeps as u_el mu J(t); a traction ramp gives u_unit mu int J.
    Exact for any discretisation (a stress boundary-value problem), so checked to round-off. The traction-only
    problem has a rigid null mode (`solve`'s least squares; here a truncated pseudo-inverse)."""
    mesh = _hole(64, rheology)
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane")
    assert len(ve.traction) == 64
    y0 = ve.initial_state()
    given = 0.4 * mesh.els.y_normals[ve.state_info["element"][ve.traction]]
    np.testing.assert_allclose(y0[ve.traction], given, atol=1e-12)
    xo, yo = 2.0 * np.cos([0.3, 1.2, 2.5]), 2.0 * np.sin([0.3, 1.2, 2.5])
    t = np.array([0.5, 2.0, 5.0])
    J, intJ = _creep(rheology, t)
    u0 = ve.elastic_displacement(xo, yo)
    np.testing.assert_allclose((u0 + ve.displacement_change(y0, t, xo, yo)) / u0, np.repeat(J[:, None], 3, 1), rtol=1e-9)
    np.testing.assert_allclose(ve.relax(y0, t)[:, ve.traction], np.tile(y0[ve.traction], (3, 1)), atol=1e-10)
    ramp = ve.displacement_change(np.zeros(ve.n_y), t, xo, yo, v=ve.input_vector(mesh.bc_value))
    np.testing.assert_allclose(ramp / u0, np.repeat(intJ[:, None], 3, 1), rtol=1e-9)


def test_state_space_reproduces_the_operator():
    """`state_space`: B and D carry the prescribed-row rates and the remote stress rate; its rhs and output equal
    the direct `rhs` (with `background_rate`) and `velocity` (plus the remote field and its BEM response)."""
    mesh = _hole(64, "burgers")
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane")
    xo, yo = 2.0 * np.cos([0.3, 1.2, 2.5]), 2.0 * np.sin([0.3, 1.2, 2.5])
    ss = ve.state_space(xo, yo, remote_mu=1.0)
    assert ss.B.shape == (ve.n_y, len(ve.inputs["row"]) + 2) and ss.C.shape == (3, ve.n_y)
    assert ss.input_labels[-2:] == [("remote", "sxz", -1), ("remote", "syz", -1)]
    y = ve.relax(ve.initial_state(), [1.0])[0]
    v = ve.input_vector(mesh.bc_value)
    rate = (0.3, -0.2)
    bg = bemcs.uniform_background(rate, geometry="antiplane", mu=ve.mu0, mu_medium=1.0)
    u = np.r_[v, rate]
    np.testing.assert_allclose(ss.rhs(y, u), ve.rhs(y, v, ve.background_rate(bg)), atol=1e-12)
    direct = (ve.velocity(xo, yo, y, v) + bg(xo, yo)["uz"]
              + ve._fields(ve._M_solve(ve._background_b(bg)[0]), xo, yo)["uz"])
    np.testing.assert_allclose(ss.output(y, u), direct, atol=1e-12)


# ----------------------------------------------------------------------------
# circular inclusion: eigenvalues and relaxation
# ----------------------------------------------------------------------------


def test_maxwell_inclusion_eigenvalue_converges_to_closed_form():
    """Every angular mode of a Maxwell inclusion relaxes at beta alpha, beta = mu_m / (mu_i + mu_m)
    (the zero of mu_m + mu_i s/(s + alpha)); first order in the element size (curved interface)."""
    eta = 2.0
    exact = -(INCLUSION_MU_M / (MU_I + INCLUSION_MU_M)) * MU_I / eta
    err = []
    for n in (48, 96):
        _, ve = _inclusion(n, eta_minus=eta)
        err.append(abs(_slowest(ve) - exact))
        assert np.abs(np.linalg.eigvals(ve.A).imag).max() < 1e-10
        assert np.linalg.eigvals(ve.A).real.max() < 0
    assert err[1] < 0.01 and err[0] / err[1] > 1.7  # measured 0.0156 and 0.0080


def test_maxwell_inclusion_initial_state_and_decay():
    """Remote stress step: interior stress 2 mu_i / (mu_i + mu_m) tau, then exp(-beta alpha t)."""
    eta = 2.0
    mesh, ve = _inclusion(96, eta_minus=eta)
    y0 = ve.initial_state(values=np.zeros(mesh.n_els), background=BG)
    n_y = ve.state_info["y"]  # unit circle: the traction is sigma . n with sigma = (0, sigma_in)
    amp = np.linalg.lstsq(n_y[:, None], y0[: ve.n_p], rcond=None)[0][0]
    exact = 2 * MU_I / (MU_I + INCLUSION_MU_M) * TAU_INF
    assert abs(abs(amp) - exact) < 0.01 * exact  # measured 0.65 %
    t = np.array([0.0, 0.5, 1.0, 2.0])
    beta, alpha = INCLUSION_MU_M / (MU_I + INCLUSION_MU_M), MU_I / eta
    np.testing.assert_allclose(_decay(ve, y0, t), np.exp(-beta * alpha * t), atol=0.01)  # measured 0.008


def _burgers_factor(mu_i, eta_m, mu_k, eta_k):
    """Laplace transform of the interior stress of a step remote stress, in units of tau."""
    import mpmath as mp

    def mut(s):
        inv = 1 / mu_i + (1 / (eta_m * s) if np.isfinite(eta_m) else 0) + 1 / (mu_k + eta_k * s)
        return 1 / inv

    def f(t):
        with mp.workdps(15):  # other test modules raise the global mpmath precision
            return float(mp.invertlaplace(lambda s: 2 * mut(s) / (mut(s) + INCLUSION_MU_M) / s, t, method="talbot"))

    return f


def test_burgers_inclusion_matches_the_laplace_solution():
    """Two relaxation rates (the roots of the quadratic of the note) and the interior stress."""
    eta_m, mu_k, eta_k = 2.0, 1.5, 0.6
    mesh, ve = _inclusion(96, eta_minus=eta_m, mu_K_minus=mu_k, eta_K_minus=eta_k)
    beta = INCLUSION_MU_M / (MU_I + INCLUSION_MU_M)
    a_m, a_k, tau_k = MU_I / eta_m, MU_I / eta_k, eta_k / mu_k
    roots = np.sort(np.roots([1, beta * (a_m + a_k) + 1 / tau_k, beta * a_m / tau_k]).real)[::-1]
    assert abs(_slowest(ve) - roots[0]) < 0.02 * abs(roots[0])  # measured 1.3 % (first order, as for Maxwell)
    assert ve.n_K == ve.n_p  # one Kelvin state per viscous side (the inclusion side only)
    y0 = ve.initial_state(values=np.zeros(mesh.n_els), background=BG)
    assert np.allclose(y0[ve.n_p:], 0.0)  # no viscous strain yet
    t = np.array([0.1, 0.5, 1.0, 2.0, 4.0])
    f = _burgers_factor(MU_I, eta_m, mu_k, eta_k)
    exact = np.array([f(x) for x in t]) / (2 * MU_I / (MU_I + INCLUSION_MU_M))
    np.testing.assert_allclose(_decay(ve, y0, t), exact, atol=0.01)  # measured 0.006


def test_burgers_inclusion_both_rates_converge_first_order():
    """Both roots of the quadratic (fast -3.88, slow -0.241) are eigenvalues of A in the limit; the
    errors halve with the element size (measured 5.1e-2, 2.5e-2, 1.3e-2 and 5.2e-3, 2.6e-3, 1.3e-3)."""
    eta_m, mu_k, eta_k = 2.0, 1.5, 0.6
    beta = INCLUSION_MU_M / (MU_I + INCLUSION_MU_M)
    a_m, a_k, tau_k = MU_I / eta_m, MU_I / eta_k, eta_k / mu_k
    roots = np.roots([1, beta * (a_m + a_k) + 1 / tau_k, beta * a_m / tau_k]).real
    err = []
    for n in (48, 96, 192):
        _, ve = _inclusion(n, eta_minus=eta_m, mu_K_minus=mu_k, eta_K_minus=eta_k)
        w = np.linalg.eigvals(ve.A).real
        err.append([np.abs(w - r).min() for r in roots])
    err = np.array(err)
    assert (err[1] < 0.6 * err[0]).all() and (err[2] < 0.6 * err[1]).all()
    assert (err[2] < 0.01 * np.abs(roots)).all()  # measured 0.33 % and 0.54 % at n = 192


def test_remote_stress_rate_loading_of_a_maxwell_inclusion():
    """A remote stress ramp tau t: the interior stress follows y_el (1 - exp(-lambda t)) / lambda,
    lambda = beta alpha, with y_el the elastic response to a unit-time stress (g_r is that response)."""
    eta = 2.0
    mesh, ve = _inclusion(96, eta_minus=eta)
    zero = np.zeros(mesh.n_els)
    y_el = ve.initial_state(values=zero, background=BG)
    g = ve.background_rate(BG)
    np.testing.assert_allclose(g[: ve.n_p], y_el[: ve.n_p], atol=1e-10)
    lam = INCLUSION_MU_M / (MU_I + INCLUSION_MU_M) * MU_I / eta
    t = np.array([0.5, 2.0, 6.0])
    y = ve.relax(np.zeros(ve.n_y), t, g_r=g)
    proj = (y[:, : ve.n_p] @ y_el[: ve.n_p]) / (y_el[: ve.n_p] @ y_el[: ve.n_p])
    np.testing.assert_allclose(proj, (1 - np.exp(-lam * t)) / lam, rtol=0.03)  # measured 1.5 %


def test_burgers_inclusion_closed_form_equals_the_laplace_inversion():
    """The interior stress of a Burgers inclusion is a constant plus two exponentials (the residues at
    the roots of mu_m + mu~(s)); it equals the numerical inversion, so the Laplace route is a valid reference."""
    eta_m, mu_k, eta_k = 2.0, 1.5, 0.6
    num = np.array([0.0, MU_I * eta_m * mu_k, MU_I * eta_m * eta_k])  # mu eta_M s (mu_K + eta_K s)
    n_poly = np.array([MU_I * mu_k, eta_m * mu_k + MU_I * eta_k + MU_I * eta_m, eta_m * eta_k])
    den = INCLUSION_MU_M * n_poly + num
    roots, dden = np.roots(den[::-1]), np.polynomial.polynomial.polyder(den)
    pv = np.polynomial.polynomial.polyval
    f = _burgers_factor(MU_I, eta_m, mu_k, eta_k)
    for t in (0.1, 1.0, 4.0):
        closed = sum(2 * pv(r, num) / (pv(r, dden) * r) * np.exp(r * t) for r in roots).real
        assert abs(closed - f(t)) < 1e-9


def test_elastic_mesh_does_not_evolve():
    mesh, ve = _inclusion(24)  # rheology given but every viscosity infinite
    assert ve.n_K == 0 and np.abs(ve.A).max() == 0.0
    y0 = ve.initial_state(values=np.zeros(mesh.n_els), background=BG)
    np.testing.assert_allclose(ve.relax(y0, [0.0, 5.0])[1], y0)


# ----------------------------------------------------------------------------
# elastic layer over a Maxwell half-space (Savage and Prescott)
# ----------------------------------------------------------------------------

X_OBS = np.r_[-np.geomspace(5, 0.05, 6), np.geomspace(0.05, 5, 6)]


@pytest.mark.parametrize("D", [0.6, 1.63])
@pytest.mark.parametrize("hats", [False, True])
def test_layered_maxwell_with_the_fault_in_the_layer_and_through_the_interface(D, hats):
    """eta = mu = 1: a t / 2 = t / 2. D = 0.6 < H: a fault in the elastic lid. D = 1.63 > H: the fault
    runs through the interface into the Maxwell half-space (embedded fault)."""
    ve = _quiet(bemcs.ViscoelasticOperator, _layered(D, 0.1, 1.0, hats=hats), geometry="antiplane")
    assert np.linalg.eigvals(ve.A).real.max() < 1e-9
    y_obs = np.full_like(X_OBS, -1e-9)
    y0 = ve.initial_state()
    t = np.array([0.0, 1.0, 3.0, 10.0])
    u = ve.elastic_displacement(X_OBS, y_obs)[None] + ve.displacement_change(y0, t, X_OBS, y_obs)
    for k, tk in enumerate(t):
        ref = layered_maxwell_displacement(X_OBS, D, LAYERED_H, 0.5 * tk)
        assert np.abs(u[k] - ref).max() < 2e-3, tk  # measured 1e-4 (t = 0) to 9e-4 (t = 10)


def test_layered_maxwell_closed_form_equals_the_laplace_inversion():
    """The Savage and Prescott closed form against the numerical inversion of Rybicki's series."""
    xs = np.array([-0.5, 0.2, 1.0])
    for D in (0.6, 1.63):
        lap = layered_laplace_displacement(xs, D, LAYERED_H, lambda s: s / (s + 1.0), 3.0)
        np.testing.assert_allclose(lap, layered_maxwell_displacement(xs, D, LAYERED_H, 1.5), atol=1e-9)


def _layered_burgers(D, h, eta_m, mu_k, eta_k):
    """`_layered` with a Burgers half-space (the interface and the fault elements below it)."""
    m0 = layered_mesh(D, h, force_basis="trapezoid")
    typ = m0.bc_type[:, 0]
    below = m0.els.y_centers < -LAYERED_H + 1e-9
    minus = (typ == "h") | ((typ == "s") & below)
    plus = (typ == "s") & below
    rh = {}
    for key, val in (("eta", eta_m), ("mu_K", mu_k), ("eta_K", eta_k)):
        rh[key + "_minus"] = np.where(minus, val, np.inf)
        rh[key + "_plus"] = np.where(plus, val, np.inf)
    return bemcs.Mesh(m0.els, labels=m0.labels, bc_type=typ, bc_value=m0.bc_value[:, 0], connectivity=m0.connectivity,
                      mu_minus=1.0, mu_plus=1.0, basis=m0.basis, rheology=rh)


@pytest.mark.parametrize("D", [0.6, 1.63])
def test_layered_burgers_matches_the_laplace_solution(D):
    """Elastic layer over a Burgers half-space, fault in the layer (D < H) and through the interface
    (D > H), against the numerical inversion of Rybicki's series with the Burgers modulus."""
    eta_m, mu_k, eta_k = 1.0, 0.5, 0.3
    ve = _quiet(bemcs.ViscoelasticOperator, _layered_burgers(D, 0.1, eta_m, mu_k, eta_k), geometry="antiplane")
    assert np.linalg.eigvals(ve.A).real.max() < 1e-9
    xs = np.array([-0.5, 0.2, 1.0])
    yo = np.full_like(xs, -1e-9)
    t = np.array([1.0, 10.0])
    u = ve.elastic_displacement(xs, yo)[None] + ve.displacement_change(ve.initial_state(), t, xs, yo)

    def mu_tilde(s):
        return 1 / (1 + 1 / (eta_m * s) + 1 / (mu_k + eta_k * s))

    for k, tk in enumerate(t):
        ref = layered_laplace_displacement(xs, D, LAYERED_H, mu_tilde, tk)
        assert np.abs(u[k] - ref).max() < 1e-3, tk  # measured 2e-4 (t = 1) to 5e-4 (t = 10)


def _layered_u(D, h, L, t=10.0, eta=1.0):
    """Surface displacement at time t and its error against Savage and Prescott."""
    ve = _quiet(bemcs.ViscoelasticOperator, _layered(D, h, eta, L=L), geometry="antiplane")
    y_obs = np.full_like(X_OBS, -1e-9)
    u = ve.elastic_displacement(X_OBS, y_obs) + ve.displacement_change(ve.initial_state(), [t], X_OBS, y_obs)[0]
    return u, np.abs(u - layered_maxwell_displacement(X_OBS, D, LAYERED_H, 0.5 * t)).max()


@pytest.mark.parametrize("D", [0.6, 1.63])
def test_layered_maxwell_needs_the_mesh_to_reach_far_from_the_fault(D):
    """The closed form is for an infinite layer and half-space; the mesh truncates the free surface and
    interface at |x| = L. After relaxation (t = 10) the field has spread far from the fault, so a short
    mesh is wrong: the surface displacement keeps changing as L grows, by roughly 1/L, and has converged
    by L = 300 (change against L = 1000: measured 3.4e-3, 6.8e-4, 1.4e-4 for L = 30, 100, 300 at D = 0.6,
    and 5.7e-3, 3.6e-4, 3.7e-5 at D = 1.63)."""
    u = {L: _layered_u(D, 0.1, L)[0] for L in (30, 100, 300, 1000)}
    change = {L: np.abs(u[L] - u[1000]).max() for L in (30, 100, 300)}
    assert change[30] > 2e-3  # a short mesh is visibly wrong, so this test is sensitive to truncation
    assert change[30] > 3 * change[100] > 9 * change[300]
    assert change[300] < 3e-4  # L = 300 is converged to the level of the discretisation error


def test_layered_maxwell_converges_with_the_element_size():
    """D = 1.63 (fault through the interface), t = 10, L = 300: the error against Savage and Prescott
    falls with h (measured 9.4e-4, 4.3e-4, 2.7e-4 for h = 0.1, 0.05, 0.025); at t = 0 it is already 6e-6."""
    err = [_layered_u(1.63, h, 300.0)[1] for h in (0.1, 0.05, 0.025)]
    assert err[1] < 0.6 * err[0] and err[2] < err[1]
    assert err[2] < 4e-4


# ----------------------------------------------------------------------------
# fully relaxed end member: an elastic plate
# ----------------------------------------------------------------------------


def _relaxed_u(D, L, h=0.1):
    """Surface displacement of the Maxwell layered model at t -> infinity (`asymptote`)."""
    ve = _quiet(bemcs.ViscoelasticOperator, _layered(D, h, 1.0, L=L), geometry="antiplane")
    y_obs = np.full_like(X_OBS, -1e-9)
    y0 = ve.initial_state()
    return ve.elastic_displacement(X_OBS, y_obs) + ve.relaxed_displacement_change(y0, X_OBS, y_obs), None


def _soft_halfspace_u(D, L, mu2, h=0.1):
    """The same mesh solved elastically with a half-space of modulus mu2 (fault elements below the
    interface in it): the relaxed viscoelastic state in the limit mu2 -> 0."""
    m0 = layered_mesh(D, h, L=L, force_basis="trapezoid")
    typ = m0.bc_type[:, 0]
    below = m0.els.y_centers < -LAYERED_H + 1e-9
    soft_fault = (typ == "s") & below
    mu_minus = np.where(typ == "h", mu2, np.where(soft_fault, mu2, 1.0))
    mu_plus = np.where(typ == "h", 1.0, np.where(soft_fault, mu2, 1.0))
    mesh = bemcs.Mesh(m0.els, labels=m0.labels, bc_type=typ, bc_value=m0.bc_value[:, 0], connectivity=m0.connectivity,
                      mu_minus=mu_minus, mu_plus=mu_plus, basis=m0.basis)
    x = _quiet(bemcs.solve, mesh, geometry="antiplane")
    return _quiet(bemcs.evaluate_fields, mesh, x, X_OBS, np.full_like(X_OBS, -1e-9), geometry="antiplane")["uz"]


def test_plate_reference_is_the_long_time_limit_of_the_maxwell_closed_form():
    """The relaxed end member (an elastic plate, free top and bottom) against Savage and Prescott as
    a t -> infinity: the difference falls like 1 / (a t) (measured 4.8e-3 -> 1.2e-3 for D = 0.6 and
    1.2e-2 -> 3.0e-3 for D = 1.63, a t = 50 -> 200). For D > H the slip left at the plate base cuts it
    through and offsets the two halves rigidly by +-s(H)/2."""
    for D in (0.6, 1.63):
        ref = plate_displacement(X_OBS, D, LAYERED_H)
        d = [np.abs(layered_maxwell_displacement(X_OBS, D, LAYERED_H, at, m_max=600) - ref).max() for at in (50, 200)]
        assert d[1] < 0.35 * d[0] and d[1] < 5e-3, D
    through = plate_displacement(np.array([-1.0, 1.0]), 1.63, LAYERED_H)
    assert abs(through[0] + through[1]) < 1e-9 and through[1] > 0  # antisymmetric about the fault


@pytest.mark.parametrize("rheology", ["maxwell", "burgers"])
@pytest.mark.parametrize("D", [0.6, 1.63])
def test_relaxed_limit_is_the_plate_boundary_condition_elastic_solve(D, rheology):
    """The t -> infinity limit of the ODE, from its eigenvalues (sum over decaying modes of -c_k / lambda_k,
    no time value), is exactly the one-step elastic solve of the same mesh with a traction-free plate
    base: the interface with a vanishing half-space modulus mu2 (kappa -> 1, zero traction on the lid).
    The difference is proportional to mu2 down to round-off (measured 3.3 mu2 and 4.8 mu2: 3e-10 at
    mu2 = 1e-10), so the end member is an identity of the BEM-ODE, not a discretisation limit. The
    interface traction is then zero, and the limit agrees with the mode sum at t = 1e7."""
    mesh = _layered(D, 0.1, 1.0) if rheology == "maxwell" else _layered_burgers(D, 0.1, 1.0, 0.5, 0.3)
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane")
    y_obs = np.full_like(X_OBS, -1e-9)
    y0 = ve.initial_state()
    y_inf, _ = ve.asymptote(y0)
    assert np.abs(y_inf[ve.interface]).max() < 1e-12  # a free base
    u_inf = ve.elastic_displacement(X_OBS, y_obs) + ve.relaxed_displacement_change(y0, X_OBS, y_obs)
    u_late = ve.elastic_displacement(X_OBS, y_obs) + ve.displacement_change(y0, [1e7], X_OBS, y_obs)[0]
    assert np.abs(u_inf - u_late).max() < 1e-12
    for mu2, tol in ((1e-6, 1e-5), (1e-10, 1e-8)):
        assert np.abs(u_inf - _soft_halfspace_u(D, 300.0, mu2)).max() < tol


def test_relaxed_state_approaches_the_elastic_plate_as_the_mesh_grows():
    """D = 1.63: the plate (with the through-cut offset) is the relaxed solution of the infinite model; the
    truncated mesh approaches it like 1 / L (measured 1.3e-2, 3.1e-3, 6.9e-4 for L = 100, 300, 1000)."""
    ref = plate_displacement(X_OBS, 1.63, LAYERED_H)
    err = [np.abs(_relaxed_u(1.63, L)[0] - ref).max() for L in (100, 300, 1000)]
    assert err[1] < 0.4 * err[0] and err[2] < 0.4 * err[1] and err[2] < 1e-3


def test_uniform_maxwell_medium_has_no_viscous_source():
    """Lid and half-space both Maxwell (same eta): the interface carries no jump in fluidity, so the
    relaxation terms cancel and the faults (in a uniform region) are passive. The surface displacement
    stays at its coseismic value (antiplane dislocation fields do not depend on mu) and every traction
    decays as exp(-alpha t)."""
    m0 = layered_mesh(1.63, 0.1, force_basis="trapezoid")
    typ = m0.bc_type[:, 0]
    mesh = bemcs.Mesh(m0.els, labels=m0.labels, bc_type=typ, bc_value=m0.bc_value[:, 0], connectivity=m0.connectivity,
                      mu_minus=1.0, mu_plus=1.0, basis=m0.basis, rheology={"eta_minus": 1.0, "eta_plus": 1.0})
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane")
    y0 = ve.initial_state()
    assert np.abs(ve.displacement_change(y0, [1.0, 10.0], X_OBS, np.full_like(X_OBS, -1e-9))).max() < 1e-12
    np.testing.assert_allclose(ve.relax(y0, [2.0])[0], np.exp(-2.0) * y0, atol=1e-12)


def _contact_ve(dist, h, eta2):
    """`contact_mesh` with block 2 (x > dist, the +n side of the contact) Maxwell."""
    m0 = contact_mesh(dist, h, force_basis="trapezoid")
    typ = m0.bc_type[:, 0]
    surface_2 = (typ == "t") & (m0.els.x_centers > dist + 1e-9)
    fault_on_contact = (typ == "s") & (dist == 0)
    eta_plus = np.where((typ == "h") | surface_2 | fault_on_contact, eta2, np.inf)
    eta_minus = np.where(surface_2, eta2, np.inf)
    mesh = bemcs.Mesh(m0.els, bc_type=typ, bc_value=m0.bc_value[:, 0], mu_minus=m0.mu_minus, mu_plus=m0.mu_plus,
                      basis=m0.basis, rheology={"eta_minus": eta_minus, "eta_plus": eta_plus})
    return _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane")


@pytest.mark.parametrize("dist, tol", [(0.5, 1.2e-2), (0.0, 5e-2)])
def test_fault_near_and_on_a_maxwell_contact(dist, tol):
    """A modulus contrast (mu1 = 1, mu2 = 4) and a Maxwell block across a vertical contact, the fault at
    x = 0 (dist = 0: on the contact). Correspondence principle: u = S(x) + k(t) S(2 dist - x) for
    x < dist, (1 + k(t)) S(x) beyond, k(t) = 1 - (1 - k0) exp(-mu1 alpha2 t / (mu1 + mu2)). The elastic
    problem (t = 0) has a first-order error at the corner where the contact meets the free surface
    (test_heterogeneous, tasks.md P3); the BEM-ODE keeps that order at later times and halves it with h
    (measured at h = 0.05, t = 0 / 50: 6.1e-3 / 1.0e-2 for dist = 0.5, 2.3e-2 / 3.8e-2 for dist = 0)."""
    eta2 = 2.0
    k0 = (CONTACT_MU1 - CONTACT_MU2) / (CONTACT_MU1 + CONTACT_MU2)
    a2 = CONTACT_MU2 / eta2
    x, y = CONTACT_SURFACE, np.full_like(CONTACT_SURFACE, -1e-9)
    S = lambda xx: halfspace_fault_displacement(xx, y, CONTACT_D)  # noqa: E731
    t = np.array([0.0, 1.0, 5.0, 50.0])
    err = []
    for h in (0.1, 0.05):
        ve = _contact_ve(dist, h, eta2)
        u = ve.elastic_displacement(x, y)[None] + ve.displacement_change(ve.initial_state(), t, x, y)
        e = []
        for i, tk in enumerate(t):
            k = 1 - (1 - k0) * np.exp(-CONTACT_MU1 * a2 * tk / (CONTACT_MU1 + CONTACT_MU2))
            ref = np.where(x < dist, S(x) + k * S(2 * dist - x), (1 + k) * S(x))
            e.append(np.abs(u[i] - ref).max())
        err.append(e)
    err = np.array(err)
    assert (err[1] < tol).all()
    ratio = err[0] / err[1]
    assert (ratio[[0, 2, 3]] > 1.6).all()  # first order (t = 1 is a near-crossing of the error, ratio not meaningful)
    assert err[1].max() < 2 * err[1, 0]  # the time-dependent error stays of the elastic error's order


def test_burgers_reduces_to_maxwell_without_a_kelvin_element():
    """eta_K -> infinity: the Kelvin element never strains, and the result is the Maxwell result."""
    yo = np.full_like(X_OBS, -1e-9)
    mx = _quiet(bemcs.ViscoelasticOperator, _layered(1.63, 0.1, 1.0), geometry="antiplane")
    bu = _quiet(bemcs.ViscoelasticOperator, _layered_burgers(1.63, 0.1, 1.0, 1.0, 1e10), geometry="antiplane")
    u_m = mx.displacement_change(mx.initial_state(), [3.0], X_OBS, yo)
    u_b = bu.displacement_change(bu.initial_state(), [3.0], X_OBS, yo)
    assert np.abs(u_m - u_b).max() < 1e-9  # measured 8e-12


def test_side_independence_of_the_state_space_model():
    """Sampling the interface and fault tractions on either side gives the same system."""
    mesh = _layered(1.63, 0.1, 1.0)
    out = []
    for side in (-1, 1):
        ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane", side=side)
        y0 = ve.initial_state()
        u = ve.displacement_change(y0, [4.0], X_OBS, np.full_like(X_OBS, -1e-9))[0]
        out.append((np.sort(np.linalg.eigvals(ve.A).real), u))
    assert np.abs(out[0][1] - out[1][1]).max() < 1e-6
    np.testing.assert_allclose(out[0][0], out[1][0], atol=1e-6)  # measured 1e-8


# ----------------------------------------------------------------------------
# internal consistency
# ----------------------------------------------------------------------------


def test_G_is_the_elastic_traction_response_and_the_integrator_matches_the_closed_form():
    mesh = _layered(1.63, 0.1, 1.0)
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane")
    v = ve.input_vector(mesh.bc_value)  # a slip rate: the layered taper
    np.testing.assert_allclose(ve.G @ v, ve.initial_state(values=mesh.bc_value), atol=1e-10)
    y0 = np.zeros(ve.n_y)
    t = np.array([0.5, 2.0, 5.0])
    closed = ve.relax(y0, t, v=v)
    ode = ve.evolve(y0, t, v=v)
    assert np.abs(closed - ode).max() < 1e-6 * np.abs(closed).max()
    # short times: elastic loading, y = t G v
    np.testing.assert_allclose(ve.relax(y0, [1e-4], v=v)[0], 1e-4 * (ve.G @ v), rtol=1e-3, atol=1e-9)


def test_displacement_change_is_the_integral_of_the_velocity():
    ve = _quiet(bemcs.ViscoelasticOperator, _layered(1.63, 0.1, 1.0), geometry="antiplane")
    y0 = ve.initial_state()
    xo, yo = X_OBS[[0, 3, 8]], np.full(3, -1e-9)
    t, dt = 2.0, 1e-4
    du = ve.displacement_change(y0, [t - dt, t + dt], xo, yo)
    rate = ve.velocity(xo, yo, ve.relax(y0, [t])[0])
    np.testing.assert_allclose((du[1] - du[0]) / (2 * dt), rate, rtol=1e-5, atol=1e-9)
