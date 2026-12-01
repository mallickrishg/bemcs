"""Curved (polygonal) faults: the frame of the slip-gradient continuity rows (notes/curved_faults_theory.md).

At a node shared by two slip elements the rows ask for continuous slip (global x, y) and continuous slip gradient.
In the global frame (the rows before 2026-12) the gradient rows exclude the rigid rotations of a curved polygon: a
rotation's dS/ds = omega n turns with the element. Uniform tangential slip on a curve is then represented with a
ripple, and the shear traction at element centres is first order in h. In each element's own (t, n) frame every
rigid motion of the polygon passes the rows, and the shear traction is second order.

- patch tests: rigid motions in the null space of the rows (kinks of 30 and 90 degrees); uniform tangential slip on
  a closed circle (a rigid rotation: zero stress) to round-off, against 0.92 / N in the global frame;
- small slope: the normal traction of uniform slip on y = f(x) is -mu D / (2 (1 - nu)) H[f''] (H the Hilbert
  transform), the shear O(f^2);
- convergence: crest shear on a Mexican-hat bend, elastic and in a Maxwell full space (the fault-traction states of
  `ViscoelasticOperator`: elastic rate and steady state);
- the option: `Mesh(slip_gradient_frame="global")` keeps the former rows.
"""

import warnings

import numpy as np
import pytest
from scipy.signal import hilbert

import bemcs
import bemcs.bemAssembly as GF

NU = 0.25


def _els(pts):
    els = bemcs.initialize_els()
    els.x1, els.y1, els.x2, els.y2 = pts[:-1, 0], pts[:-1, 1], pts[1:, 0], pts[1:, 1]
    bemcs.standardize_els_geometry(els, reorder=False)
    return els


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def _slip_mesh(pts, val, frame, basis="hat", **kw):
    els = _els(pts)
    n = len(els.x1)
    return bemcs.Mesh(els, bc_type=np.full((n, 2), "s"), bc_value=val(els), mu_minus=1.0, mu_plus=1.0,
                      basis={"slip": basis}, slip_gradient_frame=frame, **kw)


def _tractions(mesh, x, sel):
    """Shear and normal traction at the centres of elements `sel`, just off the -n face."""
    e = mesh.els
    nx, ny, sx, sy = e.x_normals[sel], e.y_normals[sel], e.x_shears[sel], e.y_shears[sel]
    f = bemcs.evaluate_fields(mesh, x, e.x_centers[sel] - 1e-7 * nx, e.y_centers[sel] - 1e-7 * ny,
                              geometry="planestrain", nu=NU)
    tx, ty = f["sxx"] * nx + f["sxy"] * ny, f["sxy"] * nx + f["syy"] * ny
    return tx * sx + ty * sy, tx * nx + ty * ny


def _circle(N):
    th = np.pi / 2 - 2 * np.pi * np.arange(N + 1) / N
    pts = np.c_[np.cos(th), np.sin(th)]
    pts[-1] = pts[0]
    return pts


def _tangential(els):
    v = np.zeros((len(els.x1), 2))
    v[:, 0] = 1.0
    return v


def _bend_loop(f, h, X, Xo, depth=2.0):
    """Profile y = f(x), uniform elements of length ~h on [-X, X], 8 elements on to +-Xo, and a 3-element closure
    below. Slip: tangential 1 on the profile, the uniform vector x on the closure (the block below translates; only
    the bend is stressed). Returns the points, the slip function and the number of profile elements."""
    xf = np.r_[np.linspace(-Xo, -X, 9)[:-1], np.linspace(-X, X, int(round(2 * X / h)) + 1), np.linspace(X, Xo, 9)[1:]]
    pts = np.r_[np.c_[xf, f(xf)], [[Xo, -depth], [-Xo, -depth], [-Xo, 0.0]]]
    nf = len(xf) - 1

    def val(els):
        v = np.zeros((len(els.x1), 2))
        v[:nf, 0] = 1.0
        c = slice(nf, None)
        v[c, 0], v[c, 1] = els.x_shears[c], els.x_normals[c]
        return v
    return pts, val, nf


def _mexican_hat(x, A=0.2, w=1.0, X=5.0):
    return np.where(np.abs(x) > X, 0.0, A * (1 - x**2 / w**2) * np.exp(-x**2 / (2 * w * w)))


def _crest(x, values):
    o = np.argsort(x)
    return np.interp(0.0, x[o], values[o])


# ----------------------------------------------------------------------------
# patch tests
# ----------------------------------------------------------------------------


def _coefficients_of(els, field):
    """Quadratic-slip element coefficients of a linear slip field (global x, y), exact on every element."""
    M, _ = GF.slip_node_matrices(els, geometry="planestrain", reference="global")
    vals = np.zeros(6 * len(els.x1))
    for e in range(len(els.x1)):
        for k, s in enumerate((-1.0, 0.0, 1.0)):
            x = els.x_centers[e] + s * els.half_lengths[e] * els.x_shears[e]
            y = els.y_centers[e] + s * els.half_lengths[e] * els.y_shears[e]
            vals[2 * (3 * e + k):2 * (3 * e + k) + 2] = field(x, y)
    return np.linalg.solve(M, vals)


MOTIONS = {"translation": lambda x, y: (0.7, -0.3), "rotation": lambda x, y: (-(y - 0.2), x + 0.1),
           "dilatation": lambda x, y: (x, y)}


@pytest.mark.parametrize("angle", [30.0, 90.0])
def test_rigid_motions_pass_the_local_frame_rows_at_kinks(angle):
    """A chain with one kink: every rigid motion (and a uniform dilatation) satisfies the local-frame overlap rows;
    the global-frame rows admit the translation only."""
    a = np.deg2rad(angle)
    pts = np.array([[-2.0, 0.0], [-1.0, 0.0], [0.0, 0.0], [np.cos(a), np.sin(a)], [2 * np.cos(a), 2 * np.sin(a)]])
    els = _els(pts)
    for frame in ("local", "global"):
        A, info = GF.continuity_rows(els, kind="slip", geometry="planestrain", gradient_frame=frame)
        inner = info["node_type"] == "overlap"
        for name, field in MOTIONS.items():
            r = np.abs(A[inner] @ _coefficients_of(els, field)).max()
            if frame == "local" or name == "translation":
                assert r < 1e-13, (frame, name, r)
            else:
                assert r > 0.1, (frame, name, r)


@pytest.mark.parametrize("basis", ["hat", "quadratic"])
def test_uniform_tangential_slip_on_a_circle_is_a_stress_free_rotation(basis):
    """Exact: zero stress. Local frame: round-off at every N. Global frame: shear 0.92 / N at the centres
    (first order), normal traction exact."""
    for N in (16, 64):
        mesh = _slip_mesh(_circle(N), _tangential, "local", basis)
        tau, sig = _tractions(mesh, _quiet(bemcs.solve, mesh, geometry="planestrain", nu=NU), np.arange(N))
        assert np.abs(tau).max() < 1e-10 and np.abs(sig).max() < 1e-10
        mesh = _slip_mesh(_circle(N), _tangential, "global", basis)
        tau, sig = _tractions(mesh, _quiet(bemcs.solve, mesh, geometry="planestrain", nu=NU), np.arange(N))
        np.testing.assert_allclose(np.abs(tau).max() * N, 0.93, rtol=0.03)
        assert np.abs(sig).max() < 1e-10


def test_the_circle_in_a_maxwell_full_space_does_not_relax():
    """The rotation is stress free at all times: no displacement change (both faces viscous)."""
    N = 32
    mesh = _slip_mesh(_circle(N), _tangential, "local", rheology={"eta_minus": np.ones(N), "eta_plus": np.ones(N)})
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU)
    du = ve.displacement_change(ve.initial_state(), [1.0, 10.0], np.array([0.3, 1.6]), np.array([0.2, 0.4]))
    assert np.abs(du).max() < 1e-10


# ----------------------------------------------------------------------------
# small slope
# ----------------------------------------------------------------------------


def test_small_slope_normal_traction_is_the_hilbert_transform_of_the_curvature():
    """y = A cos(2 pi x) exp(-x^2 / 2), A = 0.005, unit tangential slip: sigma_n = -mu / (2 (1 - nu)) H[f''] to
    first order in A (measured 2.3e-3 relative at h = 0.025, halving with A); shear is O(A^2), 1.3e-2 of it."""
    A = 0.005

    def f(x):
        return np.where(np.abs(x) > 6, 0.0, A * np.cos(2 * np.pi * x) * np.exp(-x**2 / 2))
    xx = np.linspace(-40, 40, 2**16, endpoint=False)
    dx = xx[1] - xx[0]
    Hfpp = np.imag(hilbert(np.gradient(np.gradient(f(xx), dx), dx)))
    pts, val, nf = _bend_loop(f, 0.025, 6.0, 8.0)
    mesh = _slip_mesh(pts, val, "local")
    sel = np.arange(nf)
    tau, sig = _tractions(mesh, _quiet(bemcs.solve, mesh, geometry="planestrain", nu=NU), sel)
    xc = mesh.els.x_centers[sel]
    ref = -np.interp(xc, xx, Hfpp) / (2 * (1 - NU))
    m = np.abs(xc) < 3
    assert np.abs(sig - ref)[m].max() < 4e-3 * np.abs(ref).max()
    assert np.abs(tau[m]).max() < 2e-2 * np.abs(ref).max()


# ----------------------------------------------------------------------------
# convergence on a bend
# ----------------------------------------------------------------------------


def _elastic_crest(h, frame):
    pts, val, nf = _bend_loop(_mexican_hat, h, 5.0, 7.0)
    mesh = _slip_mesh(pts, val, frame)
    sel = np.arange(nf)
    tau, _ = _tractions(mesh, _quiet(bemcs.solve, mesh, geometry="planestrain", nu=NU), sel)
    return _crest(mesh.els.x_centers[sel], tau)


def test_mexican_hat_crest_shear_converges_second_order():
    """Crest shear (converged -0.03466): local frame -0.03459, -0.03465, -0.03466 at h = 0.1, 0.05, 0.025; global
    frame -0.03959, -0.03723, -0.03597 (first order, 7.4 % off at h = 0.05)."""
    loc = np.array([_elastic_crest(h, "local") for h in (0.1, 0.05, 0.025)])
    glo = np.array([_elastic_crest(h, "global") for h in (0.1, 0.05)])
    ref = loc[-1]
    assert np.abs(loc[:2] - ref).max() < 3e-3 * abs(ref)
    assert abs(glo[1] - ref) > 5e-2 * abs(ref)
    assert 1.6 < (glo[0] - ref) / (glo[1] - ref) < 2.4  # first order


def _ve_crest(h, frame):
    pts, val, nf = _bend_loop(_mexican_hat, h, 5.0, 7.0)
    n = len(pts) - 1
    mesh = _slip_mesh(pts, val, frame, rheology={"eta_minus": np.ones(n), "eta_plus": np.ones(n)})
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU)
    v = ve.input_vector(mesh.bc_value)
    keep = ve.state_info["kind"] != "fault_jump"  # steady state: A y = -G v without the fault-jump states and the
    U, s, Vt = np.linalg.svd(ve.A[np.ix_(keep, keep)])  # zero mode (the pressure trapped inside the loop)
    k = s > 1e-10 * s[0]
    y_ss = np.zeros(ve.n_y)
    y_ss[keep] = -Vt[k].T @ ((U[:, k].T @ (ve.G @ v)[keep]) / s[k])
    f = ve.fault
    el = ve.state_info["element"][f[::2] // 2]
    x = ve.state_info["x"][f[::2] // 2]
    on = el < nf
    e = mesh.els
    out = []
    for Y in (ve.G @ v, y_ss):
        tau = Y[f[::2]] * e.x_shears[el] + Y[f[1::2]] * e.y_shears[el]
        out.append(_crest(x[on], tau[on]))
    return np.array(out)


def test_mexican_hat_in_a_maxwell_full_space_fault_tractions_converge():
    """Fault-traction states (elastic rate G v, steady state): local frame -0.03433, -0.03459, -0.03465 and
    -0.05132, -0.05184, -0.05195 at h = 0.2, 0.1, 0.05 (second order); global frame at h = 0.1 -0.03959, -0.05666
    (14 % and 9 % off)."""
    loc = np.array([_ve_crest(h, "local") for h in (0.2, 0.1, 0.05)])
    d = np.abs(np.diff(loc, axis=0))
    assert (d[0] > 3 * d[1]).all()
    assert (np.abs(loc[1] - loc[2]) < 3e-3 * np.abs(loc[2])).all()
    glo = _ve_crest(0.1, "global")
    assert (np.abs(glo - loc[2]) > 8e-2 * np.abs(loc[2])).all()


# ----------------------------------------------------------------------------
# the option
# ----------------------------------------------------------------------------


def test_the_frame_option():
    pts = _circle(12)
    assert _slip_mesh(pts, _tangential, None).slip_gradient_frame == GF.DEFAULT_SLIP_GRADIENT_FRAME == "auto"
    with pytest.raises(ValueError, match="slip_gradient_frame"):
        _slip_mesh(pts, _tangential, "x")
    # straight runs: both frames give the same hats
    els = _els(np.c_[np.linspace(0, 3, 7), 0.5 * np.linspace(0, 3, 7)])
    T = [GF.hat_coefficients(els, geometry="planestrain", gradient_frame=f) for f in ("local", "global")]
    np.testing.assert_allclose(T[0], T[1], atol=1e-12)
    # curved: they differ, and each lies in the null space of its own rows
    els = _els(_circle(12))
    for frame in ("local", "global"):
        A, _ = GF.continuity_rows(els, kind="slip", geometry="planestrain", gradient_frame=frame)
        Tf = GF.hat_coefficients(els, geometry="planestrain", gradient_frame=frame)
        np.testing.assert_allclose(A @ Tf.reshape(Tf.shape[0] * 2, -1), 0, atol=1e-12)
