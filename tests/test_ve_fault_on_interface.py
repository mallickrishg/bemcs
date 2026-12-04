r"""A fault lying on a viscoelastic interface in plane strain (notes/viscoelastic_theory.md section 3.6 (f)).

The fault is prescribed-slip elements covered by coincident force ('h') elements that share its nodes. The true
traction is continuous across a slipping fault, so the interface condition is the one of an interface without slip:
the fault is a slip input only, and the interface points under it carry the states, the relaxation and the zone
boundaries of the pressure layer. (Counted as an embedded fault as well, the operator had a growing mode of rate
0.3 and displacements 50 times too large, without a warning.)

Geometry: a closed rectangle B = [-W, W] x [-D, 0] below the interface y = 0, optionally a second one A above it,
in an elastic full space. The fault is |x| <= 1 with a cos^2 taper of tangential slip, on the interface or offset by
+-d from it.

- structure: no fault or fault-jump states, the interface states under the fault are indexed, the trapped pressure
  of the sealed viscous material stays a zero mode and nothing grows;
- a curved interface: the tangential slip of the polygon has a normal component of +-V theta / 2 at the element
  ends (theta the kink angle; the turning tangent in each chord's frame), no net opening, and the response
  converges in h with the zero mode kept;
- the limit of faults offset by +-d into either side, d -> 0 (element length d / 2), is the fault on the interface:
  displacements at t = 0 and their change by t = 0.5, 2, 10.
"""

import warnings

import numpy as np
import pytest

import bemcs
from meshes import _els

W, D, A_F, NU = 3.0, 2.0, 1.0, 0.25
INF = np.inf
XO = np.array([0.5, -1.2, 0.3, 2.0, 0.0, -0.6, 4.0, 0.0])
YO = np.array([1.0, 0.8, -1.0, -0.5, 1.5, -1.5, 0.5, 3.0])
TS = np.array([0.5, 2.0, 10.0])
# material below (B), above (A; None: the outside fills the upper side), outside: (mu, eta, mu_K, eta_K)
CASES = {
    "elastic_over_maxwell": dict(B=(1, 1, INF, INF), A=None, O=(1, INF, INF, INF)),
    "stiff_elastic_over_maxwell": dict(B=(1, 1, INF, INF), A=None, O=(3, INF, INF, INF)),
    "viscosity_contrast": dict(B=(1, 1, INF, INF), A=(1, 10, INF, INF), O=(1, INF, INF, INF)),
    "modulus_and_viscosity_contrast": dict(B=(1, 1, INF, INF), A=(2, 0.3, INF, INF), O=(1, INF, INF, INF)),
    "burgers_under_maxwell": dict(B=(1, 1, 1, 0.1), A=(1, 5, INF, INF), O=(1, INF, INF, INF)),
}


def _seg(p, q, n):
    t = np.linspace(0, 1, n + 1)
    P = np.asarray(p, float)[None] + t[:, None] * (np.asarray(q, float) - np.asarray(p, float))[None]
    return P[:-1, 0], P[:-1, 1], P[1:, 0], P[1:, 1]


def _mesh(case, yf, h, hc=0.1, amp=0.0, wid=0.7, opening=False, mixed=False):
    """The rectangles' interfaces (element length h on y = 0, hc elsewhere) and the fault at y = yf, whose nodes
    are the interface's nodes bit for bit (topology uses exact coordinates). `amp`: the common side is the curve
    y = amp exp(-x^2 / 2 wid^2) instead, and an offset fault is moved yf along its normal. `mixed`: shear and opening
    slip without symmetry, the opening with a net volume."""
    c = CASES[case]
    curve = lambda x: amp * np.exp(-x**2 / (2 * wid**2))  # noqa: E731

    def mat(x, y):
        out = np.empty((len(x), 4))
        out[:] = c["O"]
        out[(np.abs(x) < W) & (y < 0) & (y > -D)] = c["B"]
        if c["A"] is not None:
            out[(np.abs(x) < W) & (y > 0) & (y < D)] = c["A"]
        return out
    nT, nS, nB = int(round(2 * W / h)), int(round(D / hc)), int(round(2 * W / hc))
    parts = [_seg((-W, 0), (W, 0), nT), _seg((W, -D), (W, 0), nS), _seg((W, -D), (-W, -D), nB),
             _seg((-W, 0), (-W, -D), nS)]
    if c["A"] is not None:
        parts += [_seg((W, 0), (W, D), nS), _seg((W, D), (-W, D), nB), _seg((-W, D), (-W, 0), nS)]
    x1, y1, x2, y2 = (np.concatenate(v) for v in zip(*parts))
    n_i = len(x1)
    tx1, tx2 = parts[0][0], parts[0][2]
    if amp:  # bend the common side; the walls meet it at its end nodes exactly
        y_w = float(curve(np.array([W]))[0])
        for arr in (y1, y2):
            arr[arr == 0.0] = y_w
        y1[:nT], y2[:nT] = curve(tx1), curve(tx2)
    on = np.abs(0.5 * (tx1 + tx2)) < A_F
    fx1, fx2 = tx1[on], tx2[on]
    n_f = len(fx1)
    xp = 0.5 * (fx1 + fx2) / A_F
    s = np.cos(0.5 * np.pi * xp) ** 2
    slip = np.column_stack([0 * s, s] if opening else [s, 0 * s])
    if mixed:
        slip = np.column_stack([(1 - xp**2) ** 2 * (1 + 0.5 * xp), 0.5 * (1 - xp**2) ** 2 * (1 - 0.4 * xp)])
    xn = np.r_[fx1, fx2[-1]]  # fault nodes: the interface's, moved yf along the curve's normal
    sl = -xn / wid**2 * curve(xn)
    fx, fy = xn - yf * sl / np.hypot(sl, 1.0), curve(xn) + yf / np.hypot(sl, 1.0)
    els = _els(np.r_[x1, fx[:-1]], np.r_[y1, fy[:-1]], np.r_[x2, fx[1:]], np.r_[y2, fy[1:]])
    eps = 1e-7
    P = mat(els.x_centers + eps * els.x_normals, els.y_centers + eps * els.y_normals)
    M = mat(els.x_centers - eps * els.x_normals, els.y_centers - eps * els.y_normals)
    if amp:  # chord centres lie off the smooth curve: the sides of the common edge and the fault by construction
        above, below = c["A"] if c["A"] is not None else c["O"], c["B"]
        M[:nT], P[:nT] = below, above
        M[n_i:], P[n_i:] = (below, above) if yf == 0 else ((above, above) if yf > 0 else (below, below))
    rh = {"eta_minus": M[:, 1], "eta_plus": P[:, 1], "mu_K_minus": M[:, 2], "mu_K_plus": P[:, 2],
          "eta_K_minus": M[:, 3], "eta_K_plus": P[:, 3]}
    mesh = bemcs.Mesh(els, labels=np.r_[["f"] * n_i, ["s"] * n_f],
                      bc_type=np.r_[np.array([["h", "h"]] * n_i), np.array([["s", "s"]] * n_f)].astype(str),
                      bc_value=np.r_[np.zeros((n_i, 2)), slip],
                      mu_minus=M[:, 0], mu_plus=P[:, 0], basis={"slip": "hat", "force": "hat"}, rheology=rh)
    return mesh, n_f


def _operator(case, yf, h, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error", bemcs.SpuriousGrowthWarning)
        warnings.simplefilter("error", bemcs.MeshGapWarning)
        warnings.simplefilter("error", bemcs.MeshPropertyWarning)
        warnings.simplefilter("ignore", bemcs.ThinLayerResolutionWarning)  # an offset fault one d from the interface
        mesh, n_f = _mesh(case, yf, h, **kw)
        return bemcs.ViscoelasticOperator(mesh, geometry="planestrain", nu=NU, mu=1.0), mesh, n_f


def _response(case, yf, h, **kw):
    ve, mesh, _ = _operator(case, yf, h, **kw)
    y0 = ve.initial_state(mesh.bc_value)
    return ve.elastic_displacement(XO, YO, mesh.bc_value), ve.displacement_change(y0, TS, XO, YO)


@pytest.mark.parametrize("case", list(CASES))
def test_fault_on_an_interface_is_a_slip_input_only(case):
    """h = 0.2. The interface points carry the states; the sealed viscous material keeps its trapped-pressure zero
    mode and nothing grows."""
    ve, mesh, n_f = _operator(case, 0.0, 0.2)
    kinds = set(ve.state_info["kind"].tolist())
    assert "fault_jump" not in kinds and len(ve.fault) == 0
    assert len(ve.fault_on_interface) == 2 * n_f and set(ve.fault_on_interface) <= set(ve.interface)
    xs = ve.state_info["x"][ve.fault_on_interface[0::2] // 2]
    np.testing.assert_allclose(np.sort(xs), np.sort(mesh.els.x_centers[mesh.labels == "s"]), atol=1e-12)
    w = np.linalg.eigvals(ve.A)
    assert w.real.max() < 1e-8 * np.abs(w).max()
    # one zero mode: a uniform pressure in the sealed viscous material (two regions in contact share it, since the
    # normal traction is continuous across their common side)
    assert (np.abs(w) < 1e-8 * np.abs(w).max()).sum() == 1
    ss = ve.state_space()
    np.testing.assert_array_equal(ss.fault_on_interface, ve.fault_on_interface)
    # a slip rate on the fault reaches the traction states under it
    col = [k for k, lab in enumerate(ss.input_labels) if lab[0] == "s" and lab[2] == 0]
    assert len(col) and np.abs(ss.B[np.ix_(ve.fault_on_interface, col)]).max() > 0.1


@pytest.mark.slow
@pytest.mark.parametrize("case, tol", [("elastic_over_maxwell", 0.13), ("modulus_and_viscosity_contrast", 0.10)])
def test_offset_faults_converge_to_the_fault_on_the_interface(case, tol):
    """Faults at +-d, element length d / 2, d = 0.2 and 0.1: the linear extrapolation to d = 0 against the fault
    on the interface (h = 0.05), as a fraction of the largest value. Measured for u(t) - u(0), from above / below
    (pairs d = 0.4, 0.2 / 0.2, 0.1 / 0.1, 0.05 / 0.05, 0.025):
    elastic over Maxwell 0.30, 0.104, 0.031, 0.0085 / 0.23, 0.086, 0.027, 0.0074;
    modulus and viscosity contrast 0.20, 0.077, 0.023 / 0.18, 0.061, 0.018;
    stiff elastic lid, viscosity contrast, Burgers under Maxwell: 0.012 to 0.029 at the pair 0.1, 0.05.
    Elastic displacements: 0.020 to 0.037 at the pair 0.2, 0.1. The on-interface result itself changes by 1e-3
    from h = 0.1 to 0.025. (Before the fix it was about 50 times too large.)"""
    u_on, du_on = _response(case, 0.0, 0.05)
    for sgn in (1, -1):
        (u1, du1), (u2, du2) = _response(case, sgn * 0.2, 0.1), _response(case, sgn * 0.1, 0.05)
        assert np.abs(2 * u2 - u1 - u_on).max() < 0.05 * np.abs(u_on).max()
        assert np.abs(2 * du2 - du1 - du_on).max() < tol * np.abs(du_on).max()


def test_fault_on_a_curved_interface():
    """Elastic over Maxwell, the interface a Gaussian bump (0.2 high, 0.7 wide), tangential slip. Measured: the
    change of displacement at h = 0.2, 0.1, 0.05 differs from h = 0.025 by 6.7e-3, 1.5e-3, 3.6e-4 (second order);
    the limit of faults offset along the normal by +-d agrees to 0.041 from above and 0.013 from below at the pair
    d = 0.1, 0.05 (0.36, 0.13 / 0.13, 0.044 at the pairs before), as on a flat interface. The slip in the chords'
    frames has an opening component +-V theta / 2 at the element ends (theta: the kink angle) and none at the
    centres: the turning tangent, with zero net volume (1e-15), so the sealed region keeps its zero mode."""
    res = []
    for h in (0.2, 0.1):
        ve, mesh, n_f = _operator("elastic_over_maxwell", 0.0, h, amp=0.2)
        assert len(ve.fault) == 0 and len(ve.fault_on_interface) == 2 * n_f
        w = np.linalg.eigvals(ve.A)
        assert w.real.max() < 1e-8 * np.abs(w).max() and (np.abs(w) < 1e-8 * np.abs(w).max()).sum() == 1
        res.append(ve.displacement_change(ve.initial_state(mesh.bc_value), TS, XO, YO))
    assert np.abs(res[0] - res[1]).max() < 0.01 * np.abs(res[1]).max()


def test_opening_slip_on_an_interface():
    """Elastic over Maxwell, opening slip on the fault: a net volume in the sealed region, so a trapped uniform
    pressure (the zero mode) that does not relax. Measured with every side at h (change of displacement between
    h = 0.2, 0.1 and 0.1, 0.05): 2.6e-3, 7e-4 at t = 0.5; 9e-4, 4e-4 at t = 10; 8.2e-3, 4.2e-3 at t = 100, where
    the trapped pressure loads the rectangle's corners (first order). Here the other sides stay at 0.1."""
    res = []
    for h in (0.2, 0.1):
        ve, mesh, n_f = _operator("elastic_over_maxwell", 0.0, h, opening=True)
        w = np.linalg.eigvals(ve.A)
        assert w.real.max() < 1e-8 * np.abs(w).max()
        y0 = ve.initial_state(mesh.bc_value)
        res.append(ve.displacement_change(y0, np.array([0.5, 10.0, 100.0]), XO, YO))
        p = ve.relax(y0, np.array([100.0]))[0][ve.pressure]
        assert abs(p.mean()) > 100 * p.std()  # relaxed: a uniform trapped pressure
    assert np.abs(res[0] - res[1]).max() < 0.02 * np.abs(res[1]).max()


@pytest.mark.slow
def test_offset_faults_converge_on_a_curved_interface_with_shear_and_opening():
    """Elastic over Maxwell, the interface a Gaussian bump, slip with shear and opening components and no symmetry
    (opening with a net volume). Faults offset along the normal by +-d, element length d / 2. Extrapolated limit
    against the fault on the interface, pairs d = 0.4, 0.2 / 0.2, 0.1 / 0.1, 0.05 / 0.05, 0.025, from the elastic
    side; from the viscous side (study mesh refined around the fault only):
    u(0): 0.058, 0.015, 0.0035, 0.00085; 0.040, 0.011, 0.0031, 0.00079.
    u(t) - u(0), t = 0.5, 2, 10: 0.15, 0.061, 0.019, 0.0055; 0.16, 0.034, 0.0094, 0.0027.
    Opening with zero net volume: 0.27, 0.10, 0.031, 0.0085; 0.21, 0.063, 0.018, 0.0047.
    Fault tractions (viscous side, worst time, as a fraction of the initial shear), last two pairs: shear 0.042,
    0.014 (zero net volume 0.045, 0.016); normal 0.0070, 0.0041."""
    kw = dict(amp=0.2, mixed=True)
    u_on, du_on = _response("elastic_over_maxwell", 0.0, 0.05, **kw)
    for sgn in (1, -1):
        (u1, du1), (u2, du2) = (_response("elastic_over_maxwell", sgn * d, d / 2, **kw) for d in (0.2, 0.1))
        assert np.abs(2 * u2 - u1 - u_on).max() < 0.03 * np.abs(u_on).max()
        assert np.abs(2 * du2 - du1 - du_on).max() < 0.09 * np.abs(du_on).max()
