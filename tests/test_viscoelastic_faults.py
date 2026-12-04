"""Faults inside viscous regions in plane strain (notes/viscoelastic_theory.md section 3.6, stage 7).

A fault in a viscous region carries the pressure layer on both faces ([P] = P_+ - P_-, and [dP/dn] from a DtN map
whose zone boundary includes both faces), and its face tractions relax. Gravity acts on density surfaces only (no
term on a fault in uniform density, note 4.2). The viscous line force mu0 (rho_-/mu_- - rho_+/mu_+) carries a jump of
the face tractions (where the moduli differ across a fault).

- correspondence: in a uniform viscous medium the uniform-nu solver gives the exact Laplace-domain reference,
  `solve` with mu~(s) and nu~(s) at fixed K; the operator's resolvent converges to it for planar, opening and curved
  faults, in a full space, in a closed tank (with and without gravity) and in a clamped disk;
- the fault-face law of note 3.6 (a): after the slip stops the pressure jump decays as exp(-g_nu alpha t) (Maxwell)
  and as the 2 by 2 Kelvin system (Burgers), which the operator reproduces without being told;
- side independence; the warning for an open (truncated) viscous region.
"""

import warnings

import numpy as np
import pytest
import scipy.linalg as sla

import bemcs
import test_ve_verification as V
from meshes import _els, graded

NU = V.NU
G_NU = (1 + NU) / (3 * (1 - NU))
XO_FULL = (np.array([0.6, -0.9, 0.2, 1.5]), np.array([-0.5, -1.6, -1.9, -0.3]))


def _fault_geometry(kind, h, centre=(0.0, -1.2)):
    """Fault segments and local slip (shear, normal): 'planar' (dipping 35 degrees), 'opening' (shear and opening),
    'curved' (an arc); slip tapered as cos^2."""
    n = max(4, int(round(1.6 / h)))
    t = np.linspace(-0.8, 0.8, n + 1)
    if kind == "curved":
        th, R = 0.6 * t, 1.5
        P = np.column_stack([centre[0] + R * np.sin(th), centre[1] + R * (1 - np.cos(th))])
    else:
        a = np.deg2rad(35.0)
        P = np.column_stack([centre[0] + t * np.cos(a), centre[1] + t * np.sin(a)])
    tc = 0.5 * (t[:-1] + t[1:])
    s = np.cos(0.5 * np.pi * tc / 0.8) ** 2
    val = np.column_stack([s, 0.4 * s if kind == "opening" else 0 * s])
    return P[:-1, 0], P[:-1, 1], P[1:, 0], P[1:, 1], val


def _full_space(kind, h, gravity=False, rheology=None):
    x1, y1, x2, y2, val = _fault_geometry(kind, h)
    n = len(x1)
    rh = rheology or {"eta_minus": np.ones(n), "eta_plus": np.ones(n)}
    dens = {"rho_minus": np.ones(n), "rho_plus": np.ones(n)} if gravity else None
    return bemcs.Mesh(_els(x1, y1, x2, y2), bc_type=[["s", "s"]] * n, bc_value=val, mu_minus=1.0, mu_plus=1.0,
                      basis={"slip": "hat"}, rheology=rh, density=dens)


def _tank_fault(h, kind, gravity):
    """The fully Maxwell tank of test_ve_verification (free top, roller walls, clamped base), no load, a fault
    inside it."""
    base = V._tank(V.W_T, V.D_T, h, q=lambda x: 0 * x, eta=1.0)
    e0 = base.els
    x1, y1, x2, y2, val_f = _fault_geometry(kind, h, centre=(2.0, -1.6))
    nb, n = base.n_els, len(x1)
    els = _els(np.r_[e0.x1, x1], np.r_[e0.y1, y1], np.r_[e0.x2, x2], np.r_[e0.y2, y2])
    dens = {"rho_minus": np.ones(nb + n), "rho_plus": np.r_[np.zeros(nb), np.ones(n)]} if gravity else None
    return bemcs.Mesh(els, bc_type=np.r_[base.bc_type, np.array([["s", "s"]] * n)], bc_value=np.r_[base.bc_value, val_f],
                      mu_minus=1.0, mu_plus=1.0, basis={"slip": "hat"},
                      rheology={"eta_minus": np.ones(nb + n), "eta_plus": np.ones(nb + n)}, density=dens)


def _clamped_disk(h, kind, R=2.0):
    nb = int(round(2 * np.pi * R / h))
    th = -np.linspace(0, 2 * np.pi, nb + 1)[:-1]  # clockwise: the inside is the -n side
    bx, by = R * np.cos(th), R * np.sin(th)
    x1, y1, x2, y2, val_f = _fault_geometry(kind, h, centre=(0.2, -0.1))
    n = len(x1)
    els = _els(np.r_[bx, x1], np.r_[by, y1], np.r_[np.roll(bx, -1), x2], np.r_[np.roll(by, -1), y2])
    return bemcs.Mesh(els, bc_type=np.r_[np.array([["u", "u"]] * nb), np.array([["s", "s"]] * n)],
                      bc_value=np.r_[np.zeros((nb, 2)), val_f], mu_minus=1.0, mu_plus=1.0, basis={"slip": "hat"},
                      rheology={"eta_minus": np.ones(nb + n), "eta_plus": np.ones(nb + n)})


def _laplace_errors(mesh, xo, yo, gravity=None, s_values=(0.3, 0.05)):
    """Relative error of the operator's resolvent against `solve` with mu~(s), nu~(s), and the t = 0 error."""
    g = {"g": 1.0} if gravity else None
    ve = V._quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU, gravity=g)
    y0 = ve.initial_state()
    u0 = ve.elastic_displacement(xo, yo)
    e0 = np.abs(u0 - V._ps_elastic(mesh, 1.0, NU, g, xo, yo)).max()
    out = []
    for s in s_values:
        mut = V._mu_tilde(1.0, 1.0, np.inf, np.inf, s)
        us = V._ps_elastic(mesh, mut, V._nu_tilde(mut), g, xo, yo)
        out.append(np.abs(u0 + V._resolvent(ve, y0, s, xo, yo)[1] - us).max() / np.abs(us).max())
    return np.array(out), e0


# ----------------------------------------------------------------------------
# correspondence
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("kind, tol", [("planar", 3.5e-2), ("opening", 6.5e-2), ("curved", 2.5e-2)])
def test_fault_in_a_full_space_matches_the_correspondence_solution(kind, tol):
    """A fault in a uniform Maxwell full space: t = 0 exact, first order in h (h = 0.1, 0.05; s = 0.3, 0.05):
    planar 3.9e-2, 6.0e-2 then 2.0e-2, 3.1e-2; opening 7.2e-2, 1.0e-1 then 4.2e-2, 5.9e-2; curved 2.9e-2, 4.1e-2
    then 1.5e-2, 2.1e-2."""
    (e1, z1), (e2, z2) = (_laplace_errors(_full_space(kind, h), *XO_FULL) for h in (0.1, 0.05))
    assert z1 < 1e-12 and z2 < 1e-12
    assert e2.max() < tol and e2.max() < 0.7 * e1.max()


@pytest.mark.parametrize("kind", ["planar", "opening"])
def test_gravity_does_not_act_on_a_fault_in_uniform_density(kind):
    """Note 4.2: a fault inside uniform density carries no gravity term (the facing material's prestress
    difference rho g s_y cancels the jump of rho g u_y). In a full space, with no density surface, the operator
    with gravity is the operator without it."""
    mesh = _full_space(kind, 0.1, gravity=True)
    a = V._quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU, gravity={"g": 1.0})
    b = V._quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU)
    np.testing.assert_allclose(a.A, b.A, atol=1e-10 * np.abs(b.A).max())
    np.testing.assert_allclose(a.elastic_displacement(*XO_FULL), b.elastic_displacement(*XO_FULL), atol=1e-12)


@pytest.mark.parametrize("kind, gravity, tol", [
    ("planar", False, 6e-2), ("curved", False, 4e-2), ("planar", True, 8e-2), ("curved", True, 5e-2),
    ("opening", False, 0), ("opening", True, 0),
])
@pytest.mark.slow
def test_fault_in_a_closed_viscous_tank(kind, gravity, tol):
    """The fully Maxwell tank with a fault inside (h = 0.2, 0.1), force hats with element-mean rows: planar 4.1e-3 then
    2.9e-3, curved 5.6e-3 then 3.2e-3, with gravity planar 3.6e-3 then 2.4e-3, curved 7.2e-3 then 4.0e-3 (max over
    the observation points). Trapezoids: planar 9.3e-2, 1.1e-1 then 4.7e-2, 5.6e-2;
    curved 6.3e-2, 8.4e-2 then 2.4e-2, 3.2e-2; with gravity (at the free surface only) planar 9.8e-2, 1.5e-1 then
    4.9e-2, 7.4e-2 (2.5e-2, 3.8e-2 at h = 0.05), curved 7.8e-2, 1.1e-1 then 3.1e-2, 4.4e-2. Opening slip (a net
    volume in a sealed region: a trapped pressure) converges too since the force hats and mean rows: 3.5e-2, 1.1e-3,
    1.4e-4 without gravity and 2.5e-2, 1.8e-3, 2.4e-4 with it at h = 0.2, 0.1, 0.05 (before: 6.7e-2, 8.9e-2, 5.9e-2
    and 2.2e-1, 2.0e-1, 1.2e-1, taken for a corner limit of dP/dn)."""
    (e1, _), (e2, _) = (_laplace_errors(_tank_fault(h, kind, gravity), *V.PS_OBS, gravity) for h in (0.2, 0.1))
    assert e2.max() < 5e-3 and e2.max() < 0.75 * e1.max()


@pytest.mark.parametrize("kind", ["planar", "opening"])
def test_fault_in_a_clamped_viscous_disk(kind):
    """A clamped Maxwell disk (smooth boundary) with a fault inside, s = 0.3: planar 7.2e-3, 5.1e-3, 4e-4 and opening
    1.5e-2, 5.0e-3, 4e-4 for h = 0.2, 0.1, 0.05 (two-point DtN and boundary pressure in the traction law, note
    3.5b). The one-point DtN with averaged node values was first order: planar 1.7e-1, 7.8e-2, 4.0e-2, opening
    2.8e-1, 1.6e-1, 9.2e-2."""
    xo, yo = np.array([0.9, -0.8, 1.3, -1.2]), np.array([0.5, -0.9, -0.6, 0.8])
    (e1, _), (e2, _) = (_laplace_errors(_clamped_disk(h, kind), xo, yo) for h in (0.2, 0.1))
    assert e2.max() < 0.75 * e1.max() and e2.max() < 8e-3


# ----------------------------------------------------------------------------
# the fault-face law, side independence
# ----------------------------------------------------------------------------


def _jump(ve, ts):
    """[p] = p_+ - p_- at the middle fault point for the relaxing state."""
    mid = ve.n_pts // 2
    km = [k for k, (p, s, e) in enumerate(ve._entries) if p == mid and s == -1][0]
    kp = [k for k, (p, s, e) in enumerate(ve._entries) if p == mid and s == 1][0]
    y0 = ve.initial_state()
    Y = np.vstack([y0] + list(ve.relax(y0, ts[1:])))
    return Y[:, ve.pressure[kp]] - Y[:, ve.pressure[km]]


@pytest.mark.parametrize("kind", ["planar", "opening"])
def test_pressure_jump_relaxes_like_the_fault_face_law(kind):
    """Maxwell: after the slip stops, [p](t) = [p](0) exp(-g_nu alpha t) to round-off (note 3.6 (a), reproduced by
    the BEM without being imposed)."""
    ts = np.array([0.0, 0.3, 1.0, 3.0])
    ve = V._quiet(bemcs.ViscoelasticOperator, _full_space(kind, 0.05), geometry="planestrain", nu=NU)
    j = _jump(ve, ts)
    np.testing.assert_allclose(j / j[0], np.exp(-G_NU * ts), atol=1e-10)


def test_pressure_jump_relaxes_like_the_kelvin_system_for_burgers():
    """Burgers: [p] and [p_K] follow the 2 by 2 system with rows (-g_nu (aM + aK), g_nu aK), (1/tau, -1/tau)."""
    eta, muK, etaK = 1.0, 2.0, 0.5
    n = 32
    rh = {"eta_minus": np.full(n, eta), "eta_plus": np.full(n, eta), "mu_K_minus": np.full(n, muK),
          "mu_K_plus": np.full(n, muK), "eta_K_minus": np.full(n, etaK), "eta_K_plus": np.full(n, etaK)}
    ve = V._quiet(bemcs.ViscoelasticOperator, _full_space("planar", 0.05, rheology=rh), geometry="planestrain", nu=NU)
    ts = np.array([0.0, 0.3, 1.0, 3.0])
    j = _jump(ve, ts)
    aM, aK, tau = 1.0 / eta, 1.0 / etaK, etaK / muK
    M = np.array([[-G_NU * (aM + aK), G_NU * aK], [1 / tau, -1 / tau]])
    ref = np.array([(sla.expm(M * t) @ np.array([1.0, 0.0]))[0] for t in ts])
    np.testing.assert_allclose(j / j[0], ref, atol=1e-10)


def test_fault_response_does_not_depend_on_the_sampled_side():
    """The operator built sampling the -n or the +n face gives the same displacements (with gravity: the faces'
    tractions differ by the fault term, carried by the jump state)."""
    xo, yo = XO_FULL
    out = []
    for side in (-1, 1):
        ve = V._quiet(bemcs.ViscoelasticOperator, _full_space("opening", 0.05, gravity=True), geometry="planestrain",
                      nu=NU, gravity={"g": 1.0}, side=side)
        y0 = ve.initial_state()
        out.append(ve.elastic_displacement(xo, yo) + ve.displacement_change(y0, [0.5, 2.0], xo, yo))
    np.testing.assert_allclose(out[0], out[1], atol=2e-3 * np.abs(out[0]).max())


# ----------------------------------------------------------------------------
# open viscous regions
# ----------------------------------------------------------------------------


def test_open_viscous_region_warns():
    """A fault under a truncated viscous free surface: the region is open. Planar and curved faults converge
    (2D half-space, h = 0.1, 0.05: 4.2e-2 then 1.5e-2, 3.2e-2 then 1.6e-2), but opening slip has a net volume,
    the viscous pressure decays only like 1/r, and the dropped far boundary of the pressure layer gives an error
    that does not vanish (a uniform drift of 0.5 to 1.0 against a reference that barely moves)."""
    x1, y1, x2, y2, val = _fault_geometry("planar", 0.1)
    xs = graded(0.1, L=20.0, flat=2.0, h_max=1.0)
    ns, nf = len(xs) - 1, len(x1)
    els = _els(np.r_[x1, xs[:-1]], np.r_[y1, 0 * xs[:-1]], np.r_[x2, xs[1:]], np.r_[y2, 0 * xs[1:]])
    n = nf + ns
    mesh = bemcs.Mesh(els, bc_type=[["s", "s"]] * nf + [["t", "t"]] * ns, bc_value=np.r_[val, np.zeros((ns, 2))],
                      mu_minus=1.0, mu_plus=1.0, basis={"slip": "hat"},
                      rheology={"eta_minus": np.ones(n), "eta_plus": np.ones(n)})
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        bemcs.ViscoelasticOperator(mesh, geometry="planestrain", nu=NU)
    assert any(issubclass(w.category, bemcs.TruncatedPlateWarning) and "region is open" in str(w.message) for w in rec)
