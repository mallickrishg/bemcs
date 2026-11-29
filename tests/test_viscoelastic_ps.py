"""Plane-strain viscoelastic operator (viscoelastic_theory.md section 3, stage 5): compressible elastic part,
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
    mesh = bemcs.Mesh(m0.els, bc_type=m0.bc_type, mu_minus=MU_I, mu_plus=MU_M, basis={"force": "trapezoid"},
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
    mesh = bemcs.Mesh(m0.els, bc_type=m0.bc_type, mu_minus=MU_I, mu_plus=MU_M, basis={"force": "trapezoid"},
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
                      mu_plus=1.0, basis={"slip": "hat", "force": "trapezoid"} if inter.any() else {"slip": "hat"},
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


def test_known_corner_eigenvalue_is_small_and_falls_with_h():
    """Known issue (note 3.5a): with gravity, a small positive eigenvalue sits on the pressure states at the
    corners of the viscous zone (G2 1.6e-3 then 1.0e-3, G4 7.7e-3 then 5.2e-3 for h = 0.1, 0.05). Its source is
    the node value of P averaged across a corner (an O(1) error in dP/dn on the corner elements); extrapolating
    along each side removes it but stops the solution converging. This records the size and trend; a fix
    should make it fail on purpose."""
    tops = [np.linalg.eigvals(_quiet(bemcs.ViscoelasticOperator, _viscous_tank(h, 0.5), geometry="planestrain",
                                     nu=0.25, gravity={"g": G_}).A).real.max() for h in (0.1, 0.05)]
    assert 0 < tops[1] < tops[0] < 1e-2
