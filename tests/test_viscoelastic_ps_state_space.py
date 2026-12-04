"""`state_space` and `background_rate` of the plane-strain viscoelastic operator: the model dy/dt = A y + B u,
velocity = C y + D u, for coupling to a fault law or an integrator of the user's choice.

- packaging: B and D carry the rates of the prescribed rows, C the fields of the unknowns' rates and of the
  pressure and fault line-force layers; rhs and output equal `rhs` and `velocity`, and integrating the model
  reproduces `relax` and `displacement_change` (a fault inside a Maxwell tank, with and without gravity);
- remote stress-rate columns (sxx, syy, sxy): the elastic response of a Maxwell inclusion (the exact interior
  stress, `solve` for the displacement), `background_rate`, `initial_state(background=...)`, and independence of
  the reference modulus;
- closed loop: a planar fault with the linear viscous law v = tau / c_f inside a Maxwell channel between elastic
  walls that move at V_pl relative to each other. The steady state is Couette flow, so the fault takes
  V_pl / (1 + 2 H c_f / eta) of the relative motion.
"""

import warnings

import numpy as np
import pytest
import scipy.linalg as sla

import bemcs
import test_ve_verification as V
from meshes import _els, inclusion_mesh
from test_viscoelastic_faults import _tank_fault

NU = V.NU


def _operator(mesh, **kw):
    return V._quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", **{"nu": NU, **kw})


# ----------------------------------------------------------------------------
# packaging
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("kind, gravity", [("planar", False), ("curved", True)])
def test_state_space_reproduces_the_operator(kind, gravity):
    """A fault inside the Maxwell tank (fault, pressure and jump states, the fault line-force layer): for a random
    state and random input rates the model's rhs and output are `rhs` and `velocity` to round-off. Outputs are
    interleaved (ux, uy per point)."""
    mesh = _tank_fault(0.2, kind, gravity)
    ve = _operator(mesh, gravity={"g": 1.0} if gravity else None)
    xo, yo = V.PS_OBS
    ss = ve.state_space(xo, yo)
    n_in = len(ve.inputs["row"])
    assert ss.A is ve.A and ss.B.shape == (ve.n_y, n_in)
    assert ss.C.shape == (2 * len(xo), ve.n_y) and ss.D.shape == (2 * len(xo), n_in)
    assert ss.input_labels[0] == (str(ve.inputs["type"][0]), int(ve.inputs["element"][0]), int(ve.inputs["component"][0]))
    assert {"traction", "pressure", "fault_jump"} <= set(ss.state_info["kind"]) and len(ss.fault)
    rng = np.random.default_rng(3)
    y, u = rng.standard_normal(ve.n_y), rng.standard_normal(n_in)
    np.testing.assert_allclose(ss.rhs(y, u), ve.rhs(y, u), atol=1e-12)
    vel = ve.velocity(xo, yo, y, u)
    np.testing.assert_allclose(ss.output(y, u).reshape(-1, 2), vel, atol=1e-10 * np.abs(vel).max())
    # the layers are part of C: without them the output is off by O(1)
    no_layers = ve._fields(ve.xdot(y, u), xo, yo)
    assert np.abs(np.column_stack([no_layers["ux"], no_layers["uy"]]) - vel).max() > 1e-3 * np.abs(vel).max()
    assert ve.state_space().C is None  # no observation points: A and B only


@pytest.mark.parametrize("gravity", [False, True])
def test_integrating_the_state_space_matches_relax_and_displacement_change(gravity):
    """Constant slip rates after a coseismic step: the state and the time integral of the output, from one matrix
    exponential of [[A, 0, B u], [C, 0, D u], [0, 0, 0]], against the closed forms of the operator."""
    mesh = _tank_fault(0.2, "curved", gravity)
    ve = _operator(mesh, gravity={"g": 1.0} if gravity else None)
    xo, yo = V.PS_OBS
    ss = ve.state_space(xo, yo)
    y0 = ve.initial_state()
    u = 0.3 * ve.input_vector(mesh.bc_value)  # creep at a constant rate on the fault
    n, m = ve.n_y, ss.C.shape[0]
    M = np.zeros((n + m + 1, n + m + 1))
    M[:n, :n], M[:n, -1], M[n:n + m, :n], M[n:n + m, -1] = ss.A, ss.B @ u, ss.C, ss.D @ u
    t = np.array([0.5, 2.0, 6.0])
    Y, du = ve.relax(y0, t, u), ve.displacement_change(y0, t, xo, yo, v=u)
    for k, tk in enumerate(t):
        z = sla.expm(M * tk) @ np.r_[y0, np.zeros(m), 1.0]
        np.testing.assert_allclose(z[:n], Y[k], atol=1e-9 * np.abs(Y).max())
        np.testing.assert_allclose(z[n:n + m].reshape(-1, 2), du[k], atol=1e-9 * np.abs(du).max())


# ----------------------------------------------------------------------------
# remote stress rate
# ----------------------------------------------------------------------------

MU_I, MU_M, NU_I = 3.0, 1.0, 0.27
S_RATE = np.array([0.4, -0.1, 0.25])
XO_I = (np.array([0.3, -0.5, 1.7, -2.2, 0.1]), np.array([0.2, 0.4, -0.6, 1.1, 2.5]))


def _inclusion(n):
    m0 = inclusion_mesh(n, MU_I)
    return bemcs.Mesh(m0.els, bc_type=m0.bc_type, mu_minus=MU_I, mu_plus=MU_M, basis={"force": "hat"},
                      rheology={"eta_minus": 1.0})


def _inclusion_interior():
    """Elastic interior stress (sxx, syy, sxy) of the circular inclusion under the remote stress S_RATE."""
    km = 3 - 4 * NU_I
    Rm, Rd = MU_I * (km + 1) / (2 * MU_I + MU_M * (km - 1)), MU_I * (km + 1) / (MU_M + km * MU_I)
    m, d = Rm * (S_RATE[0] + S_RATE[1]) / 2, Rd * (S_RATE[0] - S_RATE[1]) / 2
    return m + d, m - d, Rd * S_RATE[2]


def test_remote_stress_rate_columns_are_the_elastic_response():
    """A Maxwell inclusion (mu = 3 in mu = 1) under a remote stress rate. The three remote columns of B, times the
    rate, are the rate of the states while nothing has relaxed: the exact uniform interior stress of the elastic
    inclusion (tractions 1.9e-3 then 4.6e-4, pressures 1.0e-2 then 3.7e-3 for n = 48, 96). They equal
    `background_rate` and `initial_state(background=...)` (a ramp of the background: the state at a short time
    dt is dt times it). The remote columns of D are the displacement of `solve` with the background."""
    sxx, syy, sxy = _inclusion_interior()
    err = []
    for n in (48, 96):
        mesh = _inclusion(n)
        ve = _operator(mesh, nu=NU_I)
        ss = ve.state_space(*XO_I, remote_mu=MU_M)
        assert ss.B.shape[1] == len(ve.inputs["row"]) + 3
        assert ss.input_labels[-3:] == [("remote", "sxx", -1), ("remote", "syy", -1), ("remote", "sxy", -1)]
        g = ss.B[:, -3:] @ S_RATE
        e = ve.state_info["element"]
        nx, ny = mesh.els.x_normals[e], mesh.els.y_normals[e]
        ref = np.column_stack([sxx * nx + sxy * ny, sxy * nx + syy * ny])
        p = (1 + NU_I) * (sxx + syy) / 3  # mean stress in plane strain
        err.append((np.abs(g[ve.traction].reshape(-1, 2) - ref).max() / np.abs(ref).max(),
                    np.abs(g[ve.pressure] - p).max() / abs(p)))
    err = np.array(err)
    assert err[1, 0] < 1e-3 and err[1, 1] < 6e-3 and (err[1] < 0.5 * err[0]).all()
    bg = bemcs.uniform_background(tuple(S_RATE), geometry="planestrain", mu=ve.mu0, nu=NU_I, mu_medium=MU_M)
    np.testing.assert_allclose(g, ve.background_rate(bg), atol=1e-13)
    y0 = ve.initial_state(background=bg)
    np.testing.assert_allclose(g, y0, atol=1e-13)
    dt = 1e-6
    np.testing.assert_allclose(ve.relax(np.zeros(ve.n_y), [dt], g_r=g)[0] / dt, y0, atol=1e-5)
    np.testing.assert_allclose(ss.rhs(y0, S_RATE), ve.rhs(y0, None, g), atol=1e-13)  # no prescribed rows here
    x = V._quiet(bemcs.solve, mesh, geometry="planestrain", nu=NU_I, background=bg)
    f = V._quiet(bemcs.evaluate_fields, mesh, x, *XO_I, geometry="planestrain", nu=NU_I, background=bg)
    np.testing.assert_allclose((ss.D[:, -3:] @ S_RATE).reshape(-1, 2), np.column_stack([f["ux"], f["uy"]]), atol=1e-12)


def test_remote_columns_do_not_depend_on_the_reference_modulus():
    """`remote_mu` is the modulus of the far field, where the stress rate is given: another reference modulus of
    the kernels gives the same columns (B) and the same displacement rates (D)."""
    mesh = _inclusion(48)
    a, b = (_operator(mesh, nu=NU_I, mu=mu0).state_space(*XO_I, remote_mu=MU_M) for mu0 in (1.0, 3.0))
    np.testing.assert_allclose(a.B, b.B, atol=1e-11)
    np.testing.assert_allclose(a.D, b.D, atol=1e-11)
    # a softer far field under the same stress rate strains more
    c = _operator(mesh, nu=NU_I).state_space(*XO_I, remote_mu=2.0 * MU_M)
    assert np.abs(c.D - a.D).max() > 1e-2


def test_remote_stress_rate_on_a_fault_in_a_uniform_medium():
    """Uniform moduli and no slip: the BEM response to a uniform stress is nil, so the remote columns are the
    background itself. Fault and interface tractions are sigma.n, pressures the mean stress (1 + nu)(sxx + syy)/3,
    the jump states zero; the displacement rate is the uniform strain rate times position."""
    mesh, _ = _channel(1.0, 0.5)
    ve = _operator(mesh)
    xo, yo = np.array([0.4, -3.0, 12.0]), np.array([0.3, -0.6, 2.0])
    ss = ve.state_space(xo, yo, remote_mu=1.0)
    g = ss.B[:, -3:] @ S_RATE
    e = ve.state_info["element"]
    nx, ny = mesh.els.x_normals[e], mesh.els.y_normals[e]
    ref = np.column_stack([S_RATE[0] * nx + S_RATE[2] * ny, S_RATE[2] * nx + S_RATE[1] * ny])
    np.testing.assert_allclose(g[ve.traction].reshape(-1, 2), ref, atol=1e-11)
    np.testing.assert_allclose(g[ve.pressure], (1 + NU) * (S_RATE[0] + S_RATE[1]) / 3, atol=1e-11)
    np.testing.assert_allclose(g[ve.n_p:], 0.0, atol=1e-11)
    bg = bemcs.uniform_background(tuple(S_RATE), geometry="planestrain", mu=1.0, nu=NU)(xo, yo)
    np.testing.assert_allclose((ss.D[:, -3:] @ S_RATE).reshape(-1, 2), np.column_stack([bg["ux"], bg["uy"]]), atol=1e-11)


# ----------------------------------------------------------------------------
# closed loop: a linear viscous fault in a Maxwell channel
# ----------------------------------------------------------------------------

V_PL, ETA, L_C = 1.0, 1.0, 8.0


def _channel(H, h):
    """A planar fault along y = 0 through a closed Maxwell channel (a stadium of half-thickness H, straight for
    |x| <= L_C, as examples/planestrain/example_viscoelastic_fault_channel.py with a flat fault), in elastic rock
    of the same moduli. The fault runs one H past each cap and is closed by a back-slip loop through the rock
    (down to y = -2 H), which carries the uniform slip vector V_PL x: the loop moves the block it encloses, and
    with it the lower wall of the channel, rigidly at V_PL relative to the rest. Returns the mesh (bc_value: V_PL
    everywhere on the loop) and the fault elements inside the channel."""
    h_ch = min(H / 2, h)
    x_cap, a = L_C + H, L_C + 2 * H
    n_out = max(2, int(round(H / h_ch)))
    xf = np.r_[np.linspace(-a, -x_cap, n_out + 1)[:-1], np.linspace(-x_cap, x_cap, int(round(2 * x_cap / h)) + 1),
               np.linspace(x_cap, a, n_out + 1)[1:]]
    n_flt = len(xf) - 1
    pts = np.r_[np.c_[xf, 0 * xf], [[a, -2 * H], [-a, -2 * H], [-a, 0.0]]]  # closure: one element per side
    xs = np.linspace(-L_C, L_C, int(round(2 * L_C / h_ch)) + 1)
    n_cap = max(8, int(np.ceil(np.pi * H / h_ch)))
    n_cap += n_cap % 2  # even, so that a cap node sits on the fault
    th = np.linspace(np.pi / 2, -np.pi / 2, n_cap + 1)
    cp = np.r_[np.c_[xs, np.full_like(xs, H)], np.c_[L_C + H * np.cos(th[1:]), H * np.sin(th[1:])],
               np.c_[xs[::-1][1:], np.full(len(xs) - 1, -H)], np.c_[-L_C - H * np.cos(th[1:]), -H * np.sin(th[1:])]]
    cp[np.abs(cp) < 1e-12] = 0.0
    cp[-1] = cp[0]  # clockwise: the inside is the -n side
    els = _els(np.r_[pts[:-1, 0], cp[:-1, 0]], np.r_[pts[:-1, 1], cp[:-1, 1]],
               np.r_[pts[1:, 0], cp[1:, 0]], np.r_[pts[1:, 1], cp[1:, 1]])
    n_f, n_c = len(pts) - 1, len(cp) - 1
    bc_value = np.zeros((n_f + n_c, 2))
    bc_value[:n_flt, 0] = V_PL
    c = slice(n_flt, n_f)
    bc_value[c, 0], bc_value[c, 1] = V_PL * els.x_shears[c], V_PL * els.x_normals[c]
    e = np.arange(n_f + n_c)
    inside = e[:n_flt][np.abs(els.x_centers[:n_flt]) < x_cap]
    rheology = {"element": np.r_[inside, inside, e[n_f:]],
                "side": ["minus"] * len(inside) + ["plus"] * len(inside) + ["minus"] * n_c,
                "model": "maxwell", "eta_M": ETA}
    mesh = bemcs.Mesh(els, bc_type=[["s", "s"]] * n_f + [["h", "h"]] * n_c, bc_value=bc_value, mu_minus=1.0,
                      mu_plus=1.0, basis={"slip": "hat", "force": "hat"}, rheology=rheology)
    return mesh, inside


def _closed_loop(H, h):
    """The pieces of the loop: P reads the shear traction tau of each fault element in the channel from the state
    (the traction vector on the fault face, along the element), B_f holds the columns of B for the tangential slip
    rates of those elements, and f is the forcing of the slip rates that stay prescribed (V_PL on the fault outside
    the channel and on the closure). With the law v = tau / c_f: dy/dt = (A + B_f P / c_f) y + f."""
    mesh, inside = _channel(H, h)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ve = bemcs.ViscoelasticOperator(mesh, geometry="planestrain", nu=NU)
    assert not rec  # a closed channel, resolved walls: no truncation, thin-layer or growth warnings
    ss = ve.state_space()
    tx, ty = ss.fault[0::2], ss.fault[1::2]
    el = ss.state_info["element"][tx // 2]
    assert sorted(el) == sorted(inside)
    P = np.zeros((len(el), ve.n_y))
    P[np.arange(len(el)), tx], P[np.arange(len(el)), ty] = mesh.els.x_shears[el], mesh.els.y_shears[el]
    col = {lab: k for k, lab in enumerate(ss.input_labels)}
    cols = np.array([col[("s", int(q), 0)] for q in el])
    u = ve.input_vector(mesh.bc_value)
    u[cols] = 0.0
    return ve, ss, P, ss.B[:, cols], ss.B @ u, mesh.els.x_centers[el]


def _steady(ve, A_cl, f):
    """The steady state of dy/dt = A_cl y + f as in the channel example: without the fault-jump states (no
    dynamics of their own, zero here) and without the zero modes (the trapped mean pressure of the sealed
    channel). Returns the state, the number of zero modes and the reduced matrix."""
    keep = ve.state_info["kind"] != "fault_jump"
    A_r = A_cl[np.ix_(keep, keep)]
    U, s, Vt = np.linalg.svd(A_r)
    k = s > 1e-10 * s[0]
    y = np.zeros(ve.n_y)
    y[keep] = -Vt[k].T @ ((U[:, k].T @ f[keep]) / s[k])
    assert np.abs(A_r @ y[keep] + f[keep]).max() < 1e-10 * np.abs(f).max()  # f does not excite the zero modes
    return y, int((~k).sum()), A_r


def _check_partition(H, h, tol, time_check=False):
    ve, ss, P, B_f, f, xc = _closed_loop(H, h)
    # a slip rate lowers the shear traction on its own element: with this sign the law v = +tau / c_f resists
    assert (np.diag(P @ B_f) < 0).all()
    mid = np.abs(xc) < 1.0  # the cap's effect decays along the channel (below 1e-3 here for c_f <= 1)
    keep = ve.state_info["kind"] != "fault_jump"
    for c_f in (0.1, 1.0, 10.0):
        A_cl = ss.A + B_f @ P / c_f
        w = np.linalg.eigvals(A_cl)
        assert w.real.max() < 1e-8 * np.abs(w).max()  # no growing mode (the jump states sit at 1e-9, as in A)
        y, n_zero, A_r = _steady(ve, A_cl, f)
        assert n_zero == 1
        v_f = (P @ y) / c_f
        exact = V_PL / (1 + 2 * H * c_f / ETA)
        assert np.abs(v_f[mid] / exact - 1).max() < tol
        # the same traction shears the channel: tau = eta (V_pl - v_f) / (2 H)
        np.testing.assert_allclose((P @ y)[mid], ETA * (V_PL - v_f[mid]) / (2 * H), atol=tol * ETA * V_PL / (2 * H))
        if time_check:  # from rest the loop reaches that state (slowest rate 3.8e-3: the channel's length)
            n = A_r.shape[0]
            M = np.zeros((n + 1, n + 1))
            M[:n, :n], M[:n, n] = A_r, f[keep]
            y_t = sla.expm(M * 2000.0)[:n, n]
            np.testing.assert_allclose(y_t, y[keep], atol=1e-3 * np.abs(y).max())


def test_viscous_fault_in_a_channel_takes_the_couette_share():
    """Closed loop through the slip-rate columns of B with v = tau / c_f on the fault inside the channel, V_pl
    prescribed outside it. The closed-loop matrix has no growing eigenvalue and one zero mode (the trapped
    pressure), and the steady slip rate in the middle of the channel is V_pl / (1 + 2 H c_f / eta): for H = 1,
    h = 0.5 the error is 3.5e-4 (c_f = 0.1), 2.0e-3 (1), 5.6e-3 (10) at the centre. Integrated from rest, the loop
    reaches the steady state."""
    _check_partition(1.0, 0.5, 8e-3, time_check=True)


@pytest.mark.slow
@pytest.mark.parametrize("H, h, tol", [(1.0, 0.25, 3e-3), (0.5, 0.25, 4.5e-3)])
def test_viscous_fault_in_a_channel_converges_to_the_couette_share(H, h, tol):
    """Finer meshes, at the centre. H = 1: 5.6e-3, 2.1e-3, 4.2e-4 for c_f = 10 at h = 0.5, 0.25, 0.125 (resolution),
    while c_f = 0.1 stays near 4e-4 (the caps, 8 H away: 5.6e-5 with the channel twice as long). H = 0.5:
    about 1e-4, 8e-4, 3.2e-3 at h = 0.25 and 4.4e-5, 2.6e-4, 1.3e-3 at h = 0.125 for c_f = 0.1, 1, 10 (h = 0.125 is
    not run here: about two minutes per case)."""
    _check_partition(H, h, tol)
