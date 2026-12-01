"""Plane-strain viscoelastic operator (notes/viscoelastic_theory.md section 3, stage 5): compressible elastic part,
incompressible viscous flow, pressure states and the pressure layer.

- circular Maxwell and Burgers inclusions under remote stress: the uniform interior stress against the
  correspondence principle with the bulk modulus held fixed (Muskhelishvili inclusion with kappa_i(s) from
  nu_i(s), Talbot inversion), for the traction and pressure states.
"""

import warnings

import mpmath as mp
import numpy as np
import pytest

import bemcs
from meshes import inclusion_mesh

NU, MU_I, MU_M = 0.27, 3.0, 1.0
S_INF = np.array([0.4, -0.1, 0.25])


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def _interior(t, mu_tilde):
    """Interior stress (sxx, syy, sxy, szz) at t after a step remote stress, inclusion modulus mu_tilde(s), fixed
    bulk modulus, elastic matrix."""
    km = 3 - 4 * NU
    K_i = MU_I * 2 * (1 + NU) / (3 * (1 - 2 * NU))

    def F(s, which):
        mut = mu_tilde(s)
        nut = (3 * K_i - 2 * mut) / (2 * (3 * K_i + mut))
        kt = 3 - 4 * nut
        Rm = mut * (km + 1) / (2 * mut + MU_M * (kt - 1))
        Rd = mut * (km + 1) / (MU_M + km * mut)
        m, d = Rm * (S_INF[0] + S_INF[1]) / 2, Rd * (S_INF[0] - S_INF[1]) / 2
        return {"sxx": m + d, "syy": m - d, "sxy": Rd * S_INF[2], "szz": nut * 2 * m}[which] / s
    with mp.workdps(15):
        return np.array([float(mp.invertlaplace(lambda s: F(s, k), t, method="talbot"))
                         for k in ("sxx", "syy", "sxy", "szz")])


def _errors(n, rheology, mu_tilde, times):
    m0 = inclusion_mesh(n, MU_I)
    mesh = bemcs.Mesh(m0.els, bc_type=m0.bc_type, mu_minus=MU_I, mu_plus=MU_M, basis={"force": "hat"},
                      rheology=rheology)
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU)
    bg = bemcs.uniform_background(tuple(S_INF), geometry="planestrain", nu=NU, mu_medium=MU_M)
    y0 = ve.initial_state(background=bg)
    e = ve.state_info["element"]
    nx, ny = mesh.els.x_normals[e], mesh.els.y_normals[e]
    out = []
    for t, y in zip(times, ve.relax(y0, times)):
        r = _interior(t, mu_tilde)
        ref = np.column_stack([r[0] * nx + r[2] * ny, r[2] * nx + r[1] * ny])
        p = (r[0] + r[1] + r[3]) / 3
        out.append((np.abs(y[ve.traction].reshape(-1, 2) - ref).max() / np.abs(ref).max(),
                    np.abs(y[ve.pressure] - p).max() / abs(p)))
    return np.array(out)


def test_maxwell_inclusion_relaxes_like_the_correspondence_solution():
    """Maxwell inclusion (mu = 3, eta = 1) in an elastic matrix: tractions and pressures follow the reference
    through the relaxation, first order in h (relative to the largest value: traction 2.2e-2 then 1.1e-2,
    pressure 4e-2 then 2e-2)."""
    times = [0.1, 0.3, 1.0, 3.0]
    mt = lambda s: MU_I * s / (s + MU_I)  # noqa: E731
    e48, e96 = (_errors(n, {"eta_minus": 1.0}, mt, times) for n in (48, 96))
    assert e96[:, 0].max() < 1.5e-2 and e96[:, 1].max() < 3e-2
    assert (e96.max(axis=0) < 0.65 * e48.max(axis=0)).all()


def test_burgers_inclusion_relaxes_like_the_correspondence_solution():
    times = [0.2, 1.0, 4.0]
    mt = lambda s: 1 / (1 / MU_I + 1 / s + 1 / (2.0 + 0.5 * s))  # noqa: E731
    e48 = _errors(48, {"eta_minus": 1.0, "mu_K_minus": 2.0, "eta_K_minus": 0.5}, mt, times)
    assert e48[:, 0].max() < 2.5e-2 and e48[:, 1].max() < 2e-2  # 1.7e-2, 1.5e-2


def test_plane_strain_needs_nu():
    m0 = inclusion_mesh(24, MU_I)
    mesh = bemcs.Mesh(m0.els, bc_type=m0.bc_type, mu_minus=MU_I, mu_plus=MU_M, basis={"force": "hat"},
                      rheology={"eta_minus": 1.0})
    with pytest.raises(ValueError, match="needs nu"):
        bemcs.ViscoelasticOperator(mesh, geometry="planestrain")


# ----------------------------------------------------------------------------
# gravity: a Maxwell tank (G2) and an elastic plate over a Maxwell layer (G4)
# ----------------------------------------------------------------------------
# A closed tank (roller walls, clamped bottom, free loaded top) fits a cos kx mode exactly; the reference is
# the Fourier propagator of the layers with the correspondence principle (Maxwell shear modulus, fixed bulk
# modulus), inverted with Talbot. The surface sinks toward the isostatic value -q / (rho g).

W_T, D_T, RHO, G_ = 4.0, 3.0, 1.0, 1.0


def _tank_reference(times, H, nu=0.25, mu=1.0, eta=1.0, g=G_):
    k = np.pi / W_T
    K = mu * 2 * (1 + nu) / (3 * (1 - 2 * nu))

    def M(mut):
        lam = K - 2 * mut / 3
        c = lam + 2 * mut
        return mp.matrix([[0, k, 1 / mut, 0], [-lam * k / c, 0, 0, 1 / c],
                          [k * (c * k - lam * lam * k / c), 0, 0, k * lam / c], [0, 0, -k, 0]])

    def V0(mut_lower):
        Y = mp.expm(M(mut_lower) * (D_T - H)) * mp.matrix([[0, 0], [0, 0], [1, 0], [0, 1]])
        if H > 0:
            Y = mp.expm(M(mp.mpf(mu)) * H) * Y
        A = mp.matrix([[Y[2, 0], Y[2, 1]], [Y[3, 0] + RHO * g * Y[1, 0], Y[3, 1] + RHO * g * Y[1, 1]]])
        return (Y * mp.lu_solve(A, mp.matrix([0, -1])))[1]
    with mp.workdps(20):
        return np.array([float(mp.invertlaplace(lambda s: V0(mu * s / (s + mu / eta)) / s, t, method="talbot"))
                         for t in times]), k


def _viscous_tank(h, H):
    """The tank of test_gravity, uniform density 1, Maxwell (eta = 1) below depth H (the whole tank for H = 0)."""
    from test_gravity import _tank
    mesh0, _ = _tank(W_T, D_T, max(H, 0.5), RHO, RHO, h)
    lab = np.asarray(mesh0.labels)
    keep = np.ones(mesh0.n_els, bool) if H > 0 else lab == "s"
    from meshes import _els
    e0 = mesh0.els
    els = _els(*(np.asarray(v)[keep] for v in (e0.x1, e0.y1, e0.x2, e0.y2)))
    lab, inter = lab[keep], lab[keep] == "f"
    below = np.ones(len(lab), bool) if H == 0 else els.y_centers < -H - 1e-9
    return bemcs.Mesh(els, labels=lab, bc_type=mesh0.bc_type[keep], bc_value=mesh0.bc_value[keep], mu_minus=1.0,
                      mu_plus=1.0, basis={"slip": "hat", "force": "hat"} if inter.any() else {"slip": "hat"},
                      rheology={"eta_minus": np.where(inter | below, 1.0, np.inf),
                                "eta_plus": np.where(below & ~inter, 1.0, np.inf)},
                      density={"rho_minus": np.full(len(lab), RHO), "rho_plus": np.where(inter, RHO, 0.0)})


@pytest.mark.parametrize("H, h, tol", [(0.0, 0.1, 6e-3), (0.5, 0.1, 3e-3)])
def test_tank_with_gravity_relaxes_toward_isostasy(H, h, tol):
    """G2 (H = 0, the whole tank Maxwell): 0.6 % at h = 0.2, 0.4 % at h = 0.1 (first order, mostly the pressure
    sampling offset). G4 (an elastic layer of thickness 0.5 over Maxwell): 0.1 %."""
    times = [0.5, 2.0, 8.0]
    ref, k = _tank_reference(times, H)
    mesh = _viscous_tank(h, H)
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=0.25, gravity={"g": G_})
    xo, yo = np.array([0.5]), np.array([-1e-6])
    u = ve.elastic_displacement(xo, yo)[:, 1] + ve.displacement_change(ve.initial_state(), times, xo, yo)[:, 0, 1]
    np.testing.assert_allclose(u, ref * np.cos(k * 0.5), rtol=tol)


def _confined_tank(h):
    """The fully viscous tank with its top clamped: a confined zone (walls, base, top all held)."""
    m = _viscous_tank(h, 0.0)
    bt = np.array(m.bc_type, dtype=object).copy()
    bt[np.isclose(m.els.y_centers, 0.0)] = ["u", "u"]
    return bemcs.Mesh(m.els, labels=m.labels, bc_type=bt.tolist(), bc_value=np.zeros((m.n_els, 2)), mu_minus=1.0,
                      mu_plus=1.0, basis=m.basis, rheology=m.rheology_table(), density=m.density_table())


@pytest.mark.parametrize("h", [0.2, 0.1])
def test_isotropic_state_of_a_confined_zone_does_not_relax(h):
    """Note 3.5a: a uniform 3-D isotropic stress (t = n, P = 1) in a confined viscous zone has no deviatoric part,
    so it is an exact null mode. Before the fix A y_iso was O(1) at the corner elements (the layer's jump line force
    on the boundary has a corner-singular field the slip cannot cancel) and A had a positive eigenvalue (7.7e-4,
    1.6e-3, 1.1e-3 for h = 0.2, 0.1, 0.05); now A y_iso is round-off."""
    ve = _quiet(bemcs.ViscoelasticOperator, _confined_tank(h), geometry="planestrain", nu=0.25)
    sp = ve._slot_points()
    y = np.zeros(ve.n_y)
    tr = np.asarray(ve.traction)
    y[tr[0::2]], y[tr[1::2]] = sp[:, 3], sp[:, 4]
    y[np.asarray(ve.pressure)] = 1.0
    assert np.abs(ve.A @ y).max() < 1e-9
    ev = np.linalg.eigvals(ve.A)
    assert ev.real.max() < 1e-8 * np.abs(ev).max()


@pytest.mark.parametrize("gravity", [None, {"g": 1.0}])
def test_operator_does_not_depend_on_the_reference_modulus(gravity):
    """The reference modulus mu0 sets only the units of the kernels. The dropped boundary line force of the pressure
    layer is mu0 [P] n; it was built as [P] n, right only for mu0 = 1: at mu0 = 7 the confined zone's isotropic state
    had A y_iso = 0.2 and a growing eigenvalue 6.6e-4."""
    ev = []
    for mu0 in (1.0, 7.0):
        ve = _quiet(bemcs.ViscoelasticOperator, _confined_tank(0.2) if gravity is None else _viscous_tank(0.2, 0.5),
                    geometry="planestrain", nu=0.25, mu=mu0, gravity=gravity, check_stability=False)
        ev.append(np.sort_complex(np.linalg.eigvals(ve.A)))
    assert np.abs(ev[0] - ev[1]).max() < 1e-7 * np.abs(ev[0]).max()
    assert ev[1].real.max() < 1e-8 * np.abs(ev[1]).max()


@pytest.mark.parametrize("h", [0.1, 4 / 41])
def test_lid_over_maxwell_without_gravity_stays_bounded(h):
    """G4 without gravity (elastic lid H = 0.5 over Maxwell in the closed tank): no positive eigenvalue, and the
    late response follows the reference (h = 0.1: 0.3 % at t = 2, 1.9 % at t = 30, 4.9 % at t = 100). Before the
    fix the top eigenvalue was 1.6e-2 (h = 0.1) and the response blew up after t ~ 30 (note 3.5a). h = 0.1 has an
    even interface count (a node hat covers the node the trapezoids miss), 4/41 an odd one. The late error is the
    slowest decay rate: 4.91e-3 (h = 0.1) and 4.74e-3 (h = 0.05) against the exact pole 3.97e-3 of the loaded
    wavenumber, 24 % and 20 % (the one-point DtN: 5.07e-3 and 4.72e-3, 28 % and 19 %, closer at t = 30 by a
    cancellation). At the pole the Maxwell layer's modulus is |s/(1+s)| ~ 0.004, a stiffness contrast of ~250 under
    the lid, which amplifies the interface's first-order stiffness error (note 3.5b; the elastic analogue with
    mu2 = 0.01 is 19.5 % too stiff at h = 0.1). At moderate contrast the pole is right:
    test_lid_slow_pole_at_moderate_contrast."""
    times = [2.0, 30.0, 100.0]
    ref, k = _tank_reference(times, 0.5, g=1e-12)
    ve = _quiet(bemcs.ViscoelasticOperator, _viscous_tank(h, 0.5), geometry="planestrain", nu=0.25)
    ev = np.linalg.eigvals(ve.A)
    assert ev.real.max() < 1e-8 * np.abs(ev).max()
    xo, yo = np.array([0.5]), np.array([-1e-6])
    u = ve.elastic_displacement(xo, yo)[:, 1] + ve.displacement_change(ve.initial_state(), times, xo, yo)[:, 0, 1]
    err = np.abs(u / (ref * np.cos(k * 0.5)) - 1)
    assert (err < np.array([5e-3, 2.5e-2, 6e-2])).all(), err


def _tank_slow_pole(H, nu=0.25, mu=1.0):
    """The slowest pole of the loaded wavenumber without gravity: the real root of the propagator's determinant
    with mu_tilde(s) = mu s / (s + 1)."""
    k = mp.pi / W_T
    K = mu * 2 * (1 + nu) / (3 * (1 - 2 * nu))

    def M(mut):
        lam = K - 2 * mut / 3
        c = lam + 2 * mut
        return mp.matrix([[0, k, 1 / mut, 0], [-lam * k / c, 0, 0, 1 / c],
                          [k * (c * k - lam * lam * k / c), 0, 0, k * lam / c], [0, 0, -k, 0]])

    def det(s):
        Y = mp.expm(M(mp.mpf(mu)) * H) * mp.expm(M(mu * s / (s + 1)) * (D_T - H)) \
            * mp.matrix([[0, 0], [0, 0], [1, 0], [0, 1]])
        return Y[2, 0] * Y[3, 1] - Y[2, 1] * Y[3, 0]
    with mp.workdps(30):
        ss = -np.logspace(-5, -0.3, 200)
        v = [float(mp.re(det(mp.mpf(s)))) for s in ss]
        i = next(j for j in range(len(ss) - 1) if np.sign(v[j]) != np.sign(v[j + 1]))
        return float(mp.findroot(det, (ss[i], ss[i + 1]), solver="anderson"))


def test_lid_slow_pole_at_moderate_contrast():
    """A thicker lid (H = 1.5) has a faster slow pole (-3.01e-2, a Maxwell modulus |s/(1+s)| = 0.031 at the pole,
    contrast ~32): the discrete pole is -0.8 % off at h = 0.1 (0.05 % at h = 0.05). The 24 % of the H = 0.5 lid
    (contrast ~250) is the interface's stiffness error amplified by the contrast (note 3.5b); H = 1 gives 2.8 %."""
    ex = _tank_slow_pole(1.5)
    ve = _quiet(bemcs.ViscoelasticOperator, _viscous_tank(0.1, 1.5), geometry="planestrain", nu=0.25)
    lam, V = np.linalg.eig(ve.A)
    w = np.abs(np.linalg.solve(V, ve.initial_state())) * np.linalg.norm(V, axis=0)
    slow = lam[np.argmax(np.where(np.abs(lam) > 1e-7, w, 0))]  # the mode the load excites most
    assert abs(slow.imag) < 1e-12 and abs(slow.real / ex - 1) < 1.5e-2, (slow, ex)


def test_lid_over_maxwell_with_gravity_settles_to_isostasy():
    """G4 with gravity to long times: no positive eigenvalue (7.7e-3 before the fix), and the flexural relaxed
    state of the reference is reached and kept (0.15 % at t = 100 and 300)."""
    times = [8.0, 100.0, 300.0]
    ref, k = _tank_reference(times, 0.5)
    ve = _quiet(bemcs.ViscoelasticOperator, _viscous_tank(0.1, 0.5), geometry="planestrain", nu=0.25,
                gravity={"g": G_})
    ev = np.linalg.eigvals(ve.A)
    assert ev.real.max() < 1e-8 * np.abs(ev).max()
    xo, yo = np.array([0.5]), np.array([-1e-6])
    u = ve.elastic_displacement(xo, yo)[:, 1] + ve.displacement_change(ve.initial_state(), times, xo, yo)[:, 0, 1]
    np.testing.assert_allclose(u, ref * np.cos(k * 0.5), rtol=3e-3)



# An elastic lid over a Maxwell half-space, truncated (no walls, no bottom), under a Gaussian load with a net force,
# flat gravity g = 0.01 (flexural length alpha = 1.29, tau = 2 eta / (rho g alpha) = 155). Exact layered solution
# (lid over a Maxwell half-space, correspondence at fixed K, Talbot, as a Fourier integral) relative to x = 20 alpha:
# rows t / tau = 0.1, 1, 10, 100; columns x / alpha = 0, 1, 2, 4 (computed once, 90 s; session ve-instability's
# reference, plate_halfspace.py).
HS_REF = np.array([[-0.170524, -0.13784, -0.09182, -0.051847],
                   [-0.497907, -0.388479, -0.197631, -0.022771],
                   [-0.544931, -0.42298, -0.20419, 0.002942],
                   [-0.544931, -0.42298, -0.20419, 0.002942]])


def _halfspace_lid(L, h, end_h, H=0.5, alpha=1.2911, ratio=1.08, h_max=2.0, burgers=False, force_basis="hat"):
    """Surface and lid base on [-L, L]: h near the load, growing to h_max, graded back to end_h at the ends
    (end_h >= h_max: no grading). Maxwell (eta = 1) below the lid, or Burgers (Kelvin mu_K = 2, eta_K = 0.5)."""
    xs, step = [0.0], h
    while xs[-1] < L:
        x = xs[-1]
        if x >= 4 * alpha:
            step = min(step * ratio, h_max)
        xs.append(x + min(step, end_h + 0.2 * max(L - x, 0)))
    xs = np.array(xs)
    if xs[-1] - L > 0.5 * (xs[-1] - xs[-2]):
        xs = xs[:-1]
    xs = np.r_[-xs[:0:-1], xs] * (L / xs[-1])
    from meshes import _els
    n = len(xs) - 1
    els = _els(np.r_[xs[:-1], xs[:-1]], np.r_[np.zeros(n), np.full(n, -H)], np.r_[xs[1:], xs[1:]],
               np.r_[np.zeros(n), np.full(n, -H)])
    inter = np.r_[np.zeros(n, bool), np.ones(n, bool)]
    val = np.zeros((2 * n, 2))
    val[:n, 1] = -np.exp(-(els.x_centers[:n] / alpha) ** 2)
    kw = dict(labels=np.where(inter, "f", "s"), bc_type=[["h", "h"] if f else ["t", "t"] for f in inter],
              bc_value=val, mu_minus=1.0, mu_plus=1.0, basis={"slip": "hat", "force": force_basis},
              rheology={"eta_minus": np.where(inter, 1.0, np.inf), "eta_plus": np.full(2 * n, np.inf)},
              density={"rho_minus": np.ones(2 * n), "rho_plus": np.where(inter, 1.0, 0.0)})
    if burgers:
        kw["rheology"].update({"mu_K_minus": np.where(inter, 2.0, np.inf), "eta_K_minus": np.where(inter, 0.5, np.inf)})
    m0 = _quiet(bemcs.Mesh, els, **kw)
    return m0  # force hats: cut at the crossings by default


def test_truncated_lid_over_a_maxwell_half_space_with_gravity():
    """Note 3.5a / section 8 question 17: with the mesh unit as the reference of ln r in net-force displacements,
    the truncated lid had a growing mode (rate ~ rho g L / (4 eta): 0.097 at L = 30 alpha) that blew up by
    t / tau = 1. With the gauge length (10 x the mesh diameter) every eigenvalue is negative and the response
    settles to the flexural isostasy of the exact solution: 2.3, 7.7, 10, 10 % at h = 0.2 (1.9, 3.8, 5.0, 5.0 % at
    h = 0.1; first order)."""
    g, alpha = 0.01, 1.2911
    tau = 2 / (g * alpha)
    ve = _quiet(bemcs.ViscoelasticOperator, _halfspace_lid(30 * alpha, 0.2, 0.1), geometry="planestrain", nu=0.25,
                gravity={"g": g})
    assert np.linalg.eigvals(ve.A).real.max() < 0
    xo = np.r_[np.array([0.0, 1.0, 2.0, 4.0]) * alpha, 20 * alpha]
    yo = np.full_like(xo, -1e-6)
    times = np.array([0.1, 1.0, 10.0, 100.0]) * tau
    u = ve.elastic_displacement(xo, yo)[:, 1][None] + ve.displacement_change(ve.initial_state(), times, xo, yo)[:, :, 1]
    w = (u[:, :-1] - u[:, -1:]) * g  # in units of q0 / (rho g), relative to x = 20 alpha
    err = np.abs(w - HS_REF).max(axis=1) / np.abs(HS_REF).max(axis=1)
    assert err[0] < 4e-2 and err[1:].max() < 0.12, err


def test_short_gauge_length_grows_and_warns():
    """The runtime check (`check_stability`): a truncated lid with gravity and the mesh unit as the gauge length
    grows (3.1e-2 at L = 20 alpha) and warns, naming the gauge; the default gauge is stable (-4.5e-2). (With the
    one-point DtN it already grew at L = 10 alpha, 4.3e-3; the two-point map leaves that lid stable, -3.4e-3.)"""
    m = _halfspace_lid(20 * 1.2911, 0.4, 0.1)
    with pytest.warns(bemcs.SpuriousGrowthWarning, match="gauge_length"):
        bemcs.ViscoelasticOperator(m, geometry="planestrain", nu=0.25, gravity={"g": 0.01, "gauge_length": 1.0})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", bemcs.SpuriousGrowthWarning)
        ve = bemcs.ViscoelasticOperator(m, geometry="planestrain", nu=0.25, gravity={"g": 0.01})
    assert ve.check_stability() < 0


def test_inverted_density_warns_as_physical_growth():
    """Flat gravity on a free Maxwell disk: its lower half is material over void, an inverted density step
    (Rayleigh-Taylor). The operator grows (0.31) and says the growth is physical, without calling it spurious."""
    from test_circular_gravity import _disk
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ve = bemcs.ViscoelasticOperator(_disk(64, 2, eta=1.0), geometry="planestrain", nu=0.25, gravity={"g": 1.0})
    names = {w.category.__name__ for w in rec}
    assert "GravityInstabilityWarning" in names and "SpuriousGrowthWarning" not in names
    assert np.linalg.eigvals(ve.A).real.max() > 0.1


def _crossing_tank(h, W=8.0, D=4.0, H=1.0):
    """Lid tank (elastic lid H over Maxwell, roller walls, clamped base, free top) with a 35-degree fault of
    half-length 0.8 centred on the lid base: it crosses the interface at a node, viscous on both faces below."""
    from test_gravity import _tank
    from meshes import _els
    m0, _ = _tank(W, D, H, 1.0, 1.0, h)
    e0, lab0 = m0.els, np.asarray(m0.labels)
    t = np.array([np.cos(np.deg2rad(35.0)), np.sin(np.deg2rad(35.0))])
    n_f = max(6, int(round(1.6 / h)))
    F = np.array([W / 2, -H])[None] + np.linspace(-0.8, 0.8, n_f + 1)[:, None] * t[None]
    uc = 0.5 * (np.linspace(-1, 1, n_f + 1)[:-1] + np.linspace(-1, 1, n_f + 1)[1:])
    els = _els(np.r_[e0.x1, F[:-1, 0]], np.r_[e0.y1, F[:-1, 1]], np.r_[e0.x2, F[1:, 0]], np.r_[e0.y2, F[1:, 1]])
    nb = m0.n_els
    lab = np.r_[lab0, ["s"] * n_f]
    inter, fault = lab == "f", np.r_[np.zeros(nb, bool), np.ones(n_f, bool)]
    below = (els.y_centers < -H - 1e-9) & ~inter
    kw = dict(labels=lab, bc_type=np.r_[np.asarray(m0.bc_type).reshape(nb, 2), [["s", "s"]] * n_f].astype(str),
              bc_value=np.r_[np.zeros((nb, 2)), np.column_stack([np.cos(0.5 * np.pi * uc) ** 2, 0 * uc])],
              mu_minus=1.0, mu_plus=1.0, basis={"slip": "hat", "force": "hat"},
              rheology={"eta_minus": np.where(inter | below, 1.0, np.inf),
                        "eta_plus": np.where(below & fault, 1.0, np.inf)},
              density={"rho_minus": np.ones(len(lab)), "rho_plus": np.where(inter | fault, 1.0, 0.0)})
    return _quiet(bemcs.Mesh, els, **kw)  # force hats: cut at the crossings by default


def test_fault_crossing_the_lid_base_is_stable():
    """A fault crossing the interface under the lid leaves a 35-degree wedge of viscous material between its lower
    face and the lid base. Half an element in from the first element on either side is across the fault or in the
    lid, where neither the pressure state nor the zone's Green identity holds: with that plain offset the
    two-point DtN had growing modes (+0.34 at h = 0.2, +0.35 at h = 0.1; the one-point map was stable but leaked
    O(h) at the junction). Samples are kept to half the distance to the first element their normal meets
    (`_sample_offsets`, note 3.5b). The wedge is not a thin layer: no ThinLayerResolutionWarning at h = 0.1."""
    ve = _quiet(bemcs.ViscoelasticOperator, _crossing_tank(0.2), geometry="planestrain", nu=0.25,
                check_stability=False)
    ev = np.linalg.eigvals(ve.A).real
    assert ev.max() < 1e-8 * np.abs(ev).max()
    assert not bemcs.viscoelastic_ps._thin_layer_issues(_crossing_tank(0.1))


def test_coarse_truncated_lid_ends_warn():
    """Under-resolved open lid ends (elements of 4H = 2 at the truncation, no grading) carry a growing mode without
    gravity (8.4e-3 at L = 40 alpha; gravity damps it on this mesh), and the runtime check names the truncated end
    (note 3.5a resolution rules). Graded to H/5 the same lid has none (-1.4e-4). With the one-point DtN the coarse
    ends grew already at L = 15 alpha (2.2e-2; now -7.9e-4) and the graded L = 40 alpha lid grew too (8e-5).
    Measured on trapezoids (4.8e-2 now), which still show the warning; with force hats and element-mean rows the same
    coarse ends are stable (-3.1e-5)."""
    with pytest.warns(bemcs.SpuriousGrowthWarning, match="truncated end"):
        bemcs.ViscoelasticOperator(_halfspace_lid(40 * 1.2911, 0.4, 2.0, force_basis="trapezoid"), geometry="planestrain",
                                   nu=0.25)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ve = bemcs.ViscoelasticOperator(_halfspace_lid(40 * 1.2911, 0.4, 2.0), geometry="planestrain", nu=0.25)
    assert ve.check_stability() < 1e-8 * np.abs(np.linalg.eigvals(ve.A)).max()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ve = bemcs.ViscoelasticOperator(_halfspace_lid(40 * 1.2911, 0.4, 0.1), geometry="planestrain", nu=0.25)
    assert ve.check_stability() < 1e-8 * np.abs(np.linalg.eigvals(ve.A)).max()


# Acceptance matrix (note 3.5a, decision 2026-11-29): on resolved meshes A has no positive eigenvalue beyond round-off
# (relative to its fastest rate), with and without gravity, Maxwell and Burgers. Session ve-instability's matrix:
# half-spaces L = 30 to 1000 alpha, tanks and shells; these are its fast cases.


def _stable(ve, rel=1e-8):
    w = np.linalg.eigvals(ve.A)
    return w.real.max() <= rel * np.abs(w).max()


@pytest.mark.parametrize("burgers", [False, True])
@pytest.mark.parametrize("gravity, h_max", [({"g": 0.01}, 2.0), (None, 0.5)])
@pytest.mark.slow
def test_acceptance_truncated_lid(burgers, gravity, h_max):
    """Truncated lid, ends graded to H/5. With gravity any far element size is fine (top rate -1.3e-2); without
    gravity the far elements must also stay at most H (h_max = 2: +1.9e-4; h_max = 0.5: -2.7e-5)."""
    ve = _quiet(bemcs.ViscoelasticOperator, _halfspace_lid(30 * 1.2911, 0.2, 0.1, h_max=h_max, burgers=burgers),
                geometry="planestrain", nu=0.25, gravity=gravity)
    assert _stable(ve)


@pytest.mark.parametrize("burgers", [False, True])
def test_acceptance_tank_with_gravity(burgers):
    m = _viscous_tank(0.2, 0.5)
    if burgers:
        r = {k: np.asarray(v, float) for k, v in m.rheology.items()}
        visc = np.isfinite(r["eta_minus"])
        r["mu_K_minus"], r["eta_K_minus"] = np.where(visc, 2.0, np.inf), np.where(visc, 0.5, np.inf)
        visc_p = np.isfinite(r["eta_plus"])
        r["mu_K_plus"], r["eta_K_plus"] = np.where(visc_p, 2.0, np.inf), np.where(visc_p, 0.5, np.inf)
        m = bemcs.Mesh(m.els, labels=m.labels, bc_type=m.bc_type, bc_value=m.bc_value, mu_minus=1.0, mu_plus=1.0,
                       basis=m.basis, rheology=r, density=m.density_table())
    ve = _quiet(bemcs.ViscoelasticOperator, m, geometry="planestrain", nu=0.25, gravity={"g": G_})
    assert _stable(ve)


@pytest.mark.parametrize("burgers", [False, True])
def test_acceptance_shell_with_self_gravity(burgers):
    """G7 ring over a viscous core, degree-2 load, self-gravity (5.7e-4 before the interface fix)."""
    from test_circular_gravity import _ring, _grav
    m = _ring(64, 2)
    if burgers:
        r = {k: np.asarray(v, float) for k, v in m.rheology.items()}
        core = np.isfinite(r["eta_minus"])
        r["mu_K_minus"], r["eta_K_minus"] = np.where(core, 2.0, np.inf), np.where(core, 0.5, np.inf)
        m = bemcs.Mesh(m.els, labels=m.labels, bc_type=m.bc_type, bc_value=m.bc_value, mu_minus=1.0, mu_plus=1.0,
                       basis=m.basis, rheology=r, density=m.density_table())
    ve = _quiet(bemcs.ViscoelasticOperator, m, geometry="planestrain", nu=0.25, gravity=_grav(True))
    assert _stable(ve)


def test_thin_layer_resolution_warning():
    """Elements longer than the lid thickness (the gap between the free surface and the lid base) warn; elements
    at most the gap, graded to about gap / 5 at the open ends, do not (session ve-instability: the first leaves
    spurious modes without gravity, the second none). Tanks with h <= the layer thickness are silent."""
    with pytest.warns(bemcs.ThinLayerResolutionWarning):
        _quiet_but_thin(_halfspace_lid(20, 0.1, 0.1, h_max=2.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", bemcs.ThinLayerResolutionWarning)
        bemcs.ViscoelasticOperator(_halfspace_lid(20, 0.1, 0.1, h_max=0.5), geometry="planestrain", nu=0.25)
        bemcs.ViscoelasticOperator(_viscous_tank(0.1, 0.5), geometry="planestrain", nu=0.25)


def _quiet_but_thin(mesh):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("always", bemcs.ThinLayerResolutionWarning)
        return bemcs.ViscoelasticOperator(mesh, geometry="planestrain", nu=0.25)
