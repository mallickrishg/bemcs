"""Flat gravity in plane strain, elastic (viscoelastic_theory.md section 4, stage 4; test G1).

The solve is for the modified stress sigma' = tau - rho g u_y I, which obeys the ordinary equations; the rows
apply the physical traction:

- a traction boundary between different densities (free surface, ocean floor): Robin term
  (rho_material - rho_other) g u_y n;
- a density interface ("h"): line force g [rho] u_y n;
- a fault in uniform density: the fault term, a force layer rho g [u_y] n carrying the jump of sigma'.

References: the surface-load formula u_y = -q / (mu k / (1 - nu) + rho g) as a Fourier integral (G1), and a
Fourier propagator for a layer over a half-space in a closed tank (roller walls fit a cos kx mode exactly,
clamped bottom), with no truncation.
"""

import warnings

import numpy as np
import pytest
import scipy.linalg as sla
from scipy.integrate import quad

import bemcs
from bemcs import bemAssembly as ba
from meshes import _els, graded

NU = 0.25
G = {"g": 1.0}


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


# ----------------------------------------------------------------------------
# G1: surface load on a half-space
# ----------------------------------------------------------------------------


def _g1_reference(x, nu, rho_g, a=1.0, mu=1.0):
    """u_y at the surface under the pressure exp(-(x/a)^2): Fourier integral of -q / (mu k / (1 - nu) + rho g)."""
    Q = lambda k: a * np.sqrt(np.pi) * np.exp(-(k * a / 2) ** 2)  # noqa: E731
    return np.array([-quad(lambda k: Q(k) * np.cos(k * xx) / (mu * k / (1 - nu) + rho_g), 0, 40, limit=400)[0] / np.pi
                     for xx in x])


def _surface(h, L, rho, rho_out=0.0):
    """A free surface on [-L, L] (normal up, material below) under the pressure exp(-x^2)."""
    xs = graded(h, L=L, flat=4.0)
    els = _els(xs[:-1], 0 * xs[:-1], xs[1:], 0 * xs[1:])
    n = len(xs) - 1
    # element means of the load (traction rows are element means): exp(-x^2) averaged over each element
    from scipy.special import erf
    q = np.sqrt(np.pi) / 2 * (erf(xs[1:]) - erf(xs[:-1])) / (xs[1:] - xs[:-1])
    dens = {"element": list(range(n)), "side": ["minus"] * n, "rho": [rho] * n}
    if rho_out:
        dens = {k: v + w for (k, v), w in zip(dens.items(), (list(range(n)), ["plus"] * n, [rho_out] * n))}
    return bemcs.Mesh(els, bc_type=[["t", "t"]] * n, bc_value=np.column_stack([np.zeros(n), -q]), mu_minus=1.0,
                      mu_plus=1.0, basis={"slip": "hat"}, density=dens)


@pytest.mark.parametrize("nu", [0.25, 0.49])
def test_G1_surface_load_on_a_half_space(nu):
    """The truncated free surface matches the Fourier reference: 4.4e-5 at h = 0.1, L = 30 (nu = 0.25); a
    larger mesh (L = 60, h = 0.05) gives 5.5e-6. nu = 1/2 itself is outside the kernels' range."""
    mesh = _surface(0.1, 30.0, 1.0)
    kw = dict(geometry="planestrain", mu=1.0, nu=nu, gravity=G)
    x = bemcs.solve(mesh, **kw)
    xo = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
    u = bemcs.evaluate_fields(mesh, x, xo, np.full_like(xo, -1e-9), **kw)["uy"]
    ref = _g1_reference(xo, nu, 1.0)
    assert np.abs(u - ref).max() < 2e-4 * np.abs(ref).max()


def test_ocean_over_the_surface_reduces_the_buoyancy():
    """A fluid of density rho_w outside the free surface: the restoring term is (rho - rho_w) g."""
    mesh = _surface(0.1, 30.0, 1.0, rho_out=0.4)
    kw = dict(geometry="planestrain", mu=1.0, nu=NU, gravity=G)
    xo = np.array([0.0, 1.0, 2.0])
    u = bemcs.evaluate_fields(mesh, bemcs.solve(mesh, **kw), xo, np.full_like(xo, -1e-9), **kw)["uy"]
    np.testing.assert_allclose(u, _g1_reference(xo, NU, 0.6), rtol=3e-4)


def test_physical_stress_at_the_loaded_surface():
    """evaluate_fields(gravity=) returns tau = sigma' + rho g u_y I: at the surface tau_yy is the load."""
    mesh = _surface(0.1, 30.0, 1.0)
    kw = dict(geometry="planestrain", mu=1.0, nu=NU, gravity=G)
    xo = np.array([0.0, 0.31, 1.0])
    f = bemcs.evaluate_fields(mesh, bemcs.solve(mesh, **kw), xo, np.full_like(xo, -1e-7), **kw)
    np.testing.assert_allclose(f["syy"], -np.exp(-xo**2), atol=2e-3)


# ----------------------------------------------------------------------------
# a layer over a half-space in a closed tank: density interface
# ----------------------------------------------------------------------------


def _tank_reference(k, D, H, rho1, rho2, mu1, mu2, nu=NU, g=1.0):
    """Surface u_y amplitude for tau_yy = -cos kx on a layer (rho1, mu1, thickness H) over (rho2, mu2) down to a
    clamped bottom at depth D: a propagator of (U, V, sigma_xy, sigma'_yy) with the jump of sigma'_yy,
    (rho2 - rho1) g u_y, at the interface."""
    def M(mu):
        lam = 2 * mu * nu / (1 - 2 * nu)
        c = lam + 2 * mu
        return np.array([[0, k, 1 / mu, 0], [-lam * k / c, 0, 0, 1 / c],
                         [k * (c * k - lam * lam * k / c), 0, 0, k * lam / c], [0, 0, -k, 0]])
    Y = sla.expm(M(mu2) * (D - H)) @ np.eye(4)[:, 2:]  # bottom: U = V = 0
    J = np.eye(4)
    J[3, 1] += (rho2 - rho1) * g
    Y = sla.expm(M(mu1) * H) @ J @ Y
    c = np.linalg.solve(np.array([Y[2], Y[3] + rho1 * g * Y[1]]), np.array([0.0, -1.0]))
    return (Y @ c)[1]


def _tank(W, D, H, rho1, rho2, h, mu1=1.0, mu2=1.0):
    """A box [0, W] x [-D, 0]: loaded free top, roller walls, clamped bottom, and an interface at depth H from
    wall to wall (normal up). Clockwise, so every boundary normal points out of the material."""
    def seg(p, q, n):
        t = np.linspace(0, 1, n + 1)
        P = np.asarray(p, float)[None] + t[:, None] * (np.asarray(q, float) - np.asarray(p, float))[None]
        return P[:-1, 0], P[:-1, 1], P[1:, 0], P[1:, 1]
    nW, nH, nD = int(round(W / h)), int(round(H / h)), int(round((D - H) / h))
    parts = [(seg((0, 0), (W, 0), nW), "top"), (seg((W, 0), (W, -H), nH), "wall1"), (seg((W, -H), (W, -D), nD), "wall2"),
             (seg((W, -D), (0, -D), nW), "bottom"), (seg((0, -D), (0, -H), nD), "wall2"),
             (seg((0, -H), (0, 0), nH), "wall1"), (seg((0, -H), (W, -H), nW), "inter")]
    x1, y1, x2, y2 = (np.concatenate(v) for v in zip(*[p for p, _ in parts]))
    lab = np.concatenate([[name] * len(p[0]) for p, name in parts])
    els = _els(x1, y1, x2, y2)
    n, k = len(x1), np.pi / W
    bc = np.array([["t", "t"]] * n, dtype=object)
    val = np.zeros((n, 2))
    top, inter = lab == "top", lab == "inter"
    val[top, 1] = -np.cos(k * els.x_centers[top])
    bc[np.isin(lab, ("wall1", "wall2"))] = ["t_local", "u_local"]  # roller: no shear traction, no normal motion
    bc[lab == "bottom"] = ["u", "u"]
    bc[inter] = ["h", "h"]
    upper = np.isin(lab, ("top", "wall1"))
    rows = [(e, "minus", rho1 if upper[e] else rho2) for e in np.flatnonzero(~inter)]
    rows += [(e, s, r) for e in np.flatnonzero(inter) for s, r in (("minus", rho2), ("plus", rho1))]
    mu_in = np.where(upper, mu1, mu2)
    mesh = bemcs.Mesh(els, labels=np.where(inter, "f", "s"), bc_type=bc.astype(str), bc_value=val,
                      mu_minus=np.where(inter, mu2, mu_in), mu_plus=np.where(inter, mu1, mu_in),
                      basis={"slip": "hat", "force": "hat"},
                      density={"element": [r[0] for r in rows], "side": [r[1] for r in rows], "rho": [r[2] for r in rows]})
    return mesh, k


TANK = (4.0, 3.0)
XO = np.array([0.5, 1.0, 2.0, 3.0, 3.5])


def _tank_error(H, rho1, rho2, mu1, mu2, h):
    mesh, k = _tank(*TANK, H, rho1, rho2, h, mu1, mu2)
    kw = dict(geometry="planestrain", mu=1.0, nu=NU, gravity=G)
    with warnings.catch_warnings():
        warnings.simplefilter("error", bemcs.GravityGeometryWarning)  # a closed, level layout
        if rho1 > rho2:  # heavy over light: inverted (Rayleigh-Taylor), which warns; the elastic solve is fine
            warnings.simplefilter("ignore", bemcs.GravityInstabilityWarning)
        x = _quiet_except(bemcs.solve, mesh, **kw)
    u = bemcs.evaluate_fields(mesh, x, XO, np.full_like(XO, -1e-9), **kw)["uy"]
    ref = _tank_reference(k, TANK[1], H, rho1, rho2, mu1, mu2) * np.cos(k * XO)
    return np.abs(u - ref).max() / np.abs(ref).max()


def _quiet_except(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", bemcs.GravityGeometryWarning)
        warnings.simplefilter("ignore", bemcs.GravityInstabilityWarning)
        return f(*a, **k)


@pytest.mark.parametrize("rho1, rho2, mu1, mu2", [(0.3, 1.0, 1.0, 1.0), (0.3, 1.0, 1.0, 2.0), (2.0, 1.0, 1.0, 1.0)])
def test_density_interface_in_a_closed_tank(rho1, rho2, mu1, mu2):
    """A layer of density rho1 over rho2: first order in h (the error sits where the interface meets the walls,
    tasks.md section 0): force hats 4.5e-3, 3.0e-3, 1.9e-3 (h = 0.1, 0.05, 0.025) for a light layer, 5.1e-3,
    3.2e-3, 2.0e-3 with a modulus contrast as well (trapezoids 3.4e-2, 1.7e-2). A heavy layer on top warns
    (GravityInstabilityWarning); its error is far smaller (1.4e-5, 1.6e-4, 2.0e-4: no trend at that level)."""
    e1, e2 = (_tank_error(0.5, rho1, rho2, mu1, mu2, h) for h in (0.1, 0.05))
    assert e2 < 2e-2
    if rho1 < rho2:
        assert e2 < 0.7 * e1
    else:
        assert max(e1, e2) < 1e-3


def test_uniform_density_tank():
    assert _tank_error(1.0, 1.0, 1.0, 1.0, 1.0, 0.1) < 5e-3


# ----------------------------------------------------------------------------
# the fault term
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("angle", [0.0, 30.0])
def test_physical_traction_jumps_by_the_prestress_difference_across_a_fault(angle):
    """A fault with shear and opening slip in a uniform-density tank: the faces meet material whose prestress
    differs by rho g s_y, so at equal reference points tau.n jumps by rho g [u_y] n and sigma' is continuous
    (note 4.2): no gravity term on the fault."""
    mesh0, _ = _tank(*TANK, 1.0, 1.0, 1.0, 0.05)
    keep = mesh0.labels == "s"
    e0 = mesh0.els
    c, a = np.array([2.0, -1.4]), np.deg2rad(angle)
    d = np.array([np.cos(a), np.sin(a)])
    nrm = np.array([-d[1], d[0]])
    nf = 32
    t = np.linspace(-0.8, 0.8, nf + 1)
    P = c[None] + t[:, None] * d[None]
    x1, y1 = np.r_[np.asarray(e0.x1)[keep], P[:-1, 0]], np.r_[np.asarray(e0.y1)[keep], P[:-1, 1]]
    x2, y2 = np.r_[np.asarray(e0.x2)[keep], P[1:, 0]], np.r_[np.asarray(e0.y2)[keep], P[1:, 1]]
    nb, n = int(keep.sum()), len(x1)
    slip = np.cos(0.5 * np.pi * 0.5 * (t[:-1] + t[1:]) / 0.8) ** 2
    mesh = bemcs.Mesh(_els(x1, y1, x2, y2), bc_type=np.r_[mesh0.bc_type[keep], np.array([["s", "s"]] * nf)],
                      bc_value=np.r_[np.zeros((nb, 2)), np.column_stack([0.3 * slip, 0.5 * slip])],
                      mu_minus=1.0, mu_plus=1.0, basis={"slip": "hat"},
                      density={"element": list(range(n)) + list(range(nb, n)), "side": ["minus"] * n + ["plus"] * nf,
                               "rho": [1.0] * (n + nf)})
    kw = dict(geometry="planestrain", mu=1.0, nu=NU, gravity=G)
    x = _quiet(bemcs.solve, mesh, **kw)
    pts = c[None] + np.array([-0.4, 0.0, 0.3])[:, None] * d[None]
    eps = 1e-5

    def at(sgn):
        f = bemcs.evaluate_fields(mesh, x, pts[:, 0] + sgn * eps * nrm[0], pts[:, 1] + sgn * eps * nrm[1], **kw)
        return np.column_stack([f["sxx"] * nrm[0] + f["sxy"] * nrm[1], f["sxy"] * nrm[0] + f["syy"] * nrm[1]]), f["uy"]

    (tp, up), (tm, um) = at(1), at(-1)
    assert np.abs(up - um).min() > 0.2  # rho g [u_y]: the size of the tau jump
    np.testing.assert_allclose(tp - tm, (up - um)[:, None] * nrm[None, :], atol=5e-4)


# ----------------------------------------------------------------------------
# input checks, warnings and gauge
# ----------------------------------------------------------------------------


def test_gravity_input_errors():
    mesh = _surface(0.5, 5.0, 1.0)
    with pytest.raises(ValueError, match="plane strain only"):
        bemcs.solve(mesh, geometry="antiplane", mu=1.0, gravity=G)
    with pytest.raises(ValueError, match="'g' > 0"):
        bemcs.solve(mesh, geometry="planestrain", mu=1.0, nu=NU, gravity={"g": -1.0})
    with pytest.raises(ValueError, match="takes 'g'"):
        bemcs.solve(mesh, geometry="planestrain", mu=1.0, nu=NU, gravity={"g": 1.0, "centre": (0, 0)})
    bare = bemcs.Mesh(mesh.els, bc_type=mesh.bc_type, bc_value=mesh.bc_value, mu_minus=1.0, mu_plus=1.0,
                      basis={"slip": "hat"})
    with pytest.raises(ValueError, match="needs the densities"):
        bemcs.solve(bare, geometry="planestrain", mu=1.0, nu=NU, gravity=G)


def test_fault_on_a_density_jump_is_not_implemented():
    f = np.linspace(-1, 1, 5)
    els = _els(f[:-1], 0 * f[:-1], f[1:], 0 * f[1:])
    mesh = bemcs.Mesh(els, bc_type=[["s", "s"]] * 4, bc_value=np.zeros((4, 2)), mu_minus=1.0, mu_plus=1.0,
                      basis={"slip": "hat"}, density={"element": [0, 1, 2, 3] * 2, "side": ["minus"] * 4 + ["plus"] * 4,
                                                      "rho": [1.0] * 4 + [2.0] * 4})
    with pytest.raises(NotImplementedError, match="different densities"):
        _quiet(bemcs.solve, mesh, geometry="planestrain", mu=1.0, nu=NU, gravity=G)


def test_bare_density_interface_tips_warn():
    """A density interface that just stops (here at the truncation of a half-space) implies a vertical density
    step at its end, which is not hydrostatic; the truncated solution then drifts near the ends."""
    xs = graded(0.2, L=10.0, flat=2.0, h_max=0.5)
    n = len(xs) - 1
    x1, x2 = np.r_[xs[:-1], xs[:-1]], np.r_[xs[1:], xs[1:]]
    y = np.r_[np.zeros(n), np.full(n, -0.5)]
    els = _els(x1, y, x2, y)
    mesh = bemcs.Mesh(els, labels=np.r_[["s"] * n, ["f"] * n], bc_type=[["t", "t"]] * n + [["h", "h"]] * n,
                      bc_value=np.zeros((2 * n, 2)), mu_minus=1.0, mu_plus=1.0, basis={"slip": "hat", "force": "hat"},
                      density={"element": list(range(n)) + list(range(n, 2 * n)) * 2,
                               "side": ["minus"] * n + ["plus"] * n + ["minus"] * n, "rho": [0.3] * (2 * n) + [1.0] * n})
    with pytest.warns(bemcs.GravityGeometryWarning, match="bare tip"):
        _quiet_warn_only(bemcs.solve, mesh, geometry="planestrain", mu=1.0, nu=NU, gravity=G)


def _quiet_warn_only(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("always", bemcs.GravityGeometryWarning)
        return f(*a, **k)


def test_gravity_keeps_only_the_horizontal_translation_of_a_free_body():
    """A free disk with density inside and void outside: buoyancy resists vertical translation and rotation
    (they move its density boundary vertically), so only the horizontal translation is gauged. The free body
    is not hydrostatic either, which warns."""
    n = 48
    th = -np.linspace(0, 2 * np.pi, n + 1)[:-1]
    x, y = np.cos(th), np.sin(th)
    els = _els(x, y, np.roll(x, -1), np.roll(y, -1))
    phi = np.arctan2(els.y_centers, els.x_centers)
    val = np.column_stack([np.cos(2 * phi) * els.x_normals, np.cos(2 * phi) * els.y_normals])
    disk = bemcs.Mesh(els, bc_type=["t"] * n, bc_value=val, mu_minus=1.0, mu_plus=1.0, basis={"slip": "hat"},
                      density={"element": list(range(n)), "side": ["minus"] * n, "rho": [1.0] * n})
    with pytest.warns(bemcs.GravityGeometryWarning, match="more than 30 degrees"):
        _, (A, b, rows) = _quiet_warn_only(bemcs.solve, disk, geometry="planestrain", mu=1.0, nu=NU, gravity=G,
                                           return_system=True)
    border = ba.gauge_border(disk, geometry="planestrain", rows=rows, gravity=G, nu=NU)
    assert len(border[2]) == 1
    assert len(ba.gauge_border(disk, geometry="planestrain", rows=rows, nu=NU)[2]) == 3


def test_equal_densities_on_a_boundary_add_no_fault_term_and_warn():
    """An outer boundary with the same density on both sides has no density contrast: no restoring force and,
    unlike a crack inside a body, no fault term. The mesh is usually meant to have void outside, so it warns.
    (Before the fix the fault term was added there: u_y changed by 15 % in a viscous tank.)"""
    mesh0, _ = _tank(*TANK, 1.0, 1.0, 1.0, 0.1)
    keep = mesh0.labels == "s"
    e0 = mesh0.els
    els = _els(*(np.asarray(v)[keep] for v in (e0.x1, e0.y1, e0.x2, e0.y2)))
    n = int(keep.sum())
    kw = dict(geometry="planestrain", mu=1.0, nu=NU, gravity=G)
    m_eq = bemcs.Mesh(els, bc_type=mesh0.bc_type[keep], bc_value=mesh0.bc_value[keep], mu_minus=1.0, mu_plus=1.0,
                      basis={"slip": "hat"}, density={"rho_minus": np.ones(n), "rho_plus": np.ones(n)})
    assert (ba._gravity_roles(m_eq)[0] == 0).all() and (ba._gravity_roles(m_eq)[1] == 0).all()
    with pytest.warns(bemcs.GravityGeometryWarning, match="same non-zero density on both sides"):
        _quiet_warn_only(bemcs.solve, m_eq, **kw)
