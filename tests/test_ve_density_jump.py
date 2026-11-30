"""Plane-strain viscoelasticity with gravity at a density jump on an internal interface.

sigma'.n jumps across a density interface by J = -[rho] (g u_e + phi_1) n (tau.n is continuous, note 4.2). A
viscous side other than the operator's sampled side relaxes under t + J, so J is a state, as at faults. Before
2026-11-30 the operator used t on both sides. A density step with viscous material on both sides then relaxed wrongly
(41 % error at t/tau = 20 that did not change with h; an inverted step did not grow). So did an elastic lid over a
Maxwell layer whose interface normal pointed into the viscous side (80 %).

Tank: W = 4, D = 3, a lid of thickness 0.5 over a layer, roller walls, clamped base, g = 1, load -cos(pi x / W).
The cases come from the testing session's density-jump matrix (2026-11-30).
"""

import warnings

import numpy as np
import pytest
import scipy.linalg as sla

import bemcs
from meshes import _els

W, D, H, G, NU, MU = 4.0, 3.0, 0.5, 1.0, 0.25, 1.0
K_BULK = MU * 2 * (1 + NU) / (3 * (1 - 2 * NU))
KX = np.pi / W
XO = np.array([0.5, 1.0, 3.0, 3.5])


def _tank(h, rho_lid, rho_base, lid_viscous, flip=False):
    """flip: the interface runs right to left, so its -n side is the lid (the sampled side is the lid)."""
    def seg(p, q):
        n = max(1, int(round(np.hypot(q[0] - p[0], q[1] - p[1]) / h)))
        t = np.linspace(0, 1, n + 1)
        P = np.asarray(p, float)[None] + t[:, None] * (np.asarray(q, float) - np.asarray(p, float))[None]
        P[0], P[-1] = p, q
        return P[:-1, 0], P[:-1, 1], P[1:, 0], P[1:, 1]
    inter_seg = seg((W, -H), (0, -H)) if flip else seg((0, -H), (W, -H))
    parts = [(seg((0, 0), (W, 0)), "top"), (seg((W, 0), (W, -H)), "wall1"), (seg((W, -H), (W, -D)), "wall2"),
             (seg((W, -D), (0, -D)), "bottom"), (seg((0, -D), (0, -H)), "wall2"), (seg((0, -H), (0, 0)), "wall1"),
             (inter_seg, "inter")]
    x1, y1, x2, y2 = (np.concatenate(v) for v in zip(*[p for p, _ in parts]))
    lab = np.concatenate([[nm] * len(p[0]) for p, nm in parts])
    els = _els(x1, y1, x2, y2)
    n = len(x1)
    bc = np.array([["t", "t"]] * n, dtype=object)
    val = np.zeros((n, 2))
    top, inter, upper = lab == "top", lab == "inter", np.isin(lab, ("top", "wall1"))
    val[top, 1] = -np.cos(KX * els.x_centers[top])
    bc[np.isin(lab, ("wall1", "wall2"))] = ["t_local", "u_local"]
    bc[lab == "bottom"] = ["u", "u"]
    bc[inter] = ["h", "h"]
    eta_lid = 1.0 if lid_viscous else np.inf
    # the interface: below / above, swapped when flipped
    lo, hi = ("plus", "minus") if flip else ("minus", "plus")
    rho = {"minus": np.where(upper, rho_lid, rho_base), "plus": np.zeros(n)}
    eta = {"minus": np.where(upper, eta_lid, 1.0), "plus": np.full(n, np.inf)}
    rho[lo] = np.where(inter, rho_base, rho[lo])
    rho[hi] = np.where(inter, rho_lid, rho[hi])
    eta[lo] = np.where(inter, 1.0, eta[lo])
    eta[hi] = np.where(inter, eta_lid, eta[hi])
    return bemcs.Mesh(els, labels=np.where(inter, "f", "s"), bc_type=bc.astype(str), bc_value=val, mu_minus=MU,
                      mu_plus=MU, basis={"slip": "hat", "force": "trapezoid"},
                      rheology={"eta_minus": eta["minus"], "eta_plus": eta["plus"]},
                      density={"rho_minus": rho["minus"], "rho_plus": rho["plus"]})


def _operator(mesh):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bemcs.ViscoelasticOperator(mesh, geometry="planestrain", nu=NU, gravity={"g": G})


def _surface(ve, times):
    yo = np.full_like(XO, -1e-7)
    return ve.elastic_displacement(XO, yo)[:, 1][None] + ve.displacement_change(ve.initial_state(), times, XO, yo)[:, :, 1]


def _rt_rates(k, rho_lid, rho_base, smax=2.0):
    """Growth rates s > 0 of a two-Maxwell-layer tank (mu(s) = s / (s + 1), fixed bulk modulus): the real roots of
    the surface boundary determinant of the layered propagator (tau_yy continuous, sigma'_yy jumps by [rho] g V)."""
    def boundary(s):
        mu = s / (s + 1)
        lam = K_BULK - 2 * mu / 3
        c = lam + 2 * mu
        Mk = np.array([[0, k, 1 / mu, 0], [-lam * k / c, 0, 0, 1 / c],
                       [k * (c * k - lam * lam * k / c), 0, 0, k * lam / c], [0, 0, -k, 0]])
        Y = sla.expm(Mk * (D - H)) @ np.eye(4)[:, 2:]
        J = np.eye(4)
        J[3, 1] += (rho_base - rho_lid) * G
        Y = sla.expm(Mk * H) @ J @ Y
        return np.linalg.det(np.array([Y[2], Y[3] + rho_lid * G * Y[1]]))
    ss = np.geomspace(1e-4, smax, 2000)
    v = np.array([boundary(s) for s in ss])
    roots = []
    for i in np.flatnonzero(np.sign(v[1:]) != np.sign(v[:-1])):
        a, b = ss[i], ss[i + 1]
        for _ in range(60):
            m = 0.5 * (a + b)
            a, b = (m, b) if np.sign(boundary(m)) == np.sign(boundary(a)) else (a, m)
        roots.append(0.5 * (a + b))
    return roots


def test_two_maxwell_layers_relax_to_isostasy():
    """Both layers Maxwell, rho 0.5 over 1 (stable): no growing mode, and the fully relaxed surface carries the load
    by its own buoyancy, u_y = -q / (rho_lid g) = -2 cos kx (5e-4 at h = 0.2; it was 41 % wrong by t/tau = 20)."""
    ve = _operator(_tank(0.2, 0.5, 1.0, lid_viscous=True))
    ev = np.linalg.eigvals(ve.A).real
    assert ev.max() < 1e-8 * np.abs(ev).max()
    u = _surface(ve, [1e4])[-1]
    np.testing.assert_allclose(u / np.cos(KX * XO), -1 / (0.5 * G), rtol=1e-3)


@pytest.mark.parametrize("n_mode", [1, 2])
def test_inverted_two_maxwell_layers_grow_at_the_rayleigh_taylor_rate(n_mode):
    """A Maxwell lid of rho 2 over a Maxwell layer of rho 1: the operator has the Rayleigh-Taylor growth rate of each
    mode (0.1005 for n = 1, 0.1293 for n = 2; within 0.7 % at h = 0.2). Before the fix nothing grew."""
    ve = _operator(_tank(0.2, 2.0, 1.0, lid_viscous=True))
    ev = np.linalg.eigvals(ve.A)
    grow = ev.real[(ev.real > 1e-6) & (np.abs(ev.imag) < 1e-8)]
    rate = max(_rt_rates(n_mode * KX, 2.0, 1.0))
    assert np.abs(grow - rate).min() < 1.5e-2 * rate


def test_interface_orientation_does_not_matter():
    """An elastic lid (rho 0.5) over a Maxwell layer (rho 1). With the interface normal pointing into the viscous
    layer, that layer is not the sampled side and relaxes under t + J (80 % wrong at late times before the fix).
    Both orientations give the same history to within the discretization: flipping mirrors the trapezoid layout (it
    is counted from the other end), about 1e-3 at h = 0.2."""
    times = [0.1, 1.0, 10.0, 1000.0]
    u0 = _surface(_operator(_tank(0.2, 0.5, 1.0, lid_viscous=False)), times)
    u1 = _surface(_operator(_tank(0.2, 0.5, 1.0, lid_viscous=False, flip=True)), times)
    np.testing.assert_allclose(u1, u0, rtol=2e-3)
