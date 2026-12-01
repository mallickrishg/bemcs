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


def _ve_crest(h, frame, fault_states="point"):
    pts, val, nf = _bend_loop(_mexican_hat, h, 5.0, 7.0)
    n = len(pts) - 1
    mesh = _slip_mesh(pts, val, frame, rheology={"eta_minus": np.ones(n), "eta_plus": np.ones(n)})
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU, fault_states=fault_states)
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


@pytest.mark.slow
def test_mexican_hat_in_a_maxwell_full_space_fault_tractions_converge():
    """Fault-traction states (elastic rate G v, steady state), read at element centres (fault_states="point", so
    the test isolates the slip-gradient frame): local frame -0.03433, -0.03459, -0.03465 and -0.05132, -0.05184,
    -0.05195 at h = 0.2, 0.1, 0.05 (second order); global frame at h = 0.1 -0.03959, -0.05666 (14 % and 9 % off).
    The default element-mean states (fault_states="mean"): local -0.03493, -0.03478, -0.03470 and -0.05221,
    -0.05211, -0.05202 (pre-asymptotic, 0.08 % and 0.14 % from the point value at h = 0.05); the means also
    rescue the global rows on this even mesh (-0.03459, -0.05175 at h = 0.1)."""
    loc = np.array([_ve_crest(h, "local") for h in (0.2, 0.1, 0.05)])
    d = np.abs(np.diff(loc, axis=0))
    assert (d[0] > 3 * d[1]).all()
    assert (np.abs(loc[1] - loc[2]) < 3e-3 * np.abs(loc[2])).all()
    glo = _ve_crest(0.1, "global")
    assert (np.abs(glo - loc[2]) > 8e-2 * np.abs(loc[2])).all()
    mean = _ve_crest(0.05, "local", "mean")
    assert (np.abs(mean - loc[2]) < 2e-3 * np.abs(loc[2])).all()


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


def _ve_flank(h, fault_states):
    """Non-uniform slip V = 1 + 0.5 exp(-x^2) on the Mexican hat in a Maxwell full space: steady fault-state shear
    and normal traction at x = 0.6 (curvature and dV/ds both non-zero there)."""
    pts, _, nf = _bend_loop(_mexican_hat, h, 5.0, 7.0)
    n = len(pts) - 1

    def val(els):
        v = np.zeros((len(els.x1), 2))
        v[:nf, 0] = 1 + 0.5 * np.exp(-els.x_centers[:nf] ** 2)
        c = slice(nf, None)
        v[c, 0], v[c, 1] = els.x_shears[c], els.x_normals[c]
        return v
    mesh = _slip_mesh(pts, val, None, rheology={"eta_minus": np.ones(n), "eta_plus": np.ones(n)})
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU, fault_states=fault_states)
    v = ve.input_vector(mesh.bc_value)
    keep = ve.state_info["kind"] != "fault_jump"
    y = np.zeros(ve.n_y)
    y[keep] = np.linalg.lstsq(ve.A[np.ix_(keep, keep)], -(ve.G @ v)[keep], rcond=1e-10)[0]
    f = ve.fault
    el = ve.state_info["element"][f[::2] // 2]
    x = ve.state_info["x"][f[::2] // 2]
    on = el < nf
    e = mesh.els
    tx, ty = y[f[::2]], y[f[1::2]]
    tau, sig = tx * e.x_shears[el] + ty * e.y_shears[el], tx * e.x_normals[el] + ty * e.y_normals[el]
    o = np.argsort(x[on])
    return np.array([np.interp(0.6, x[on][o], tau[on][o]), np.interp(0.6, x[on][o], sig[on][o])])


@pytest.mark.slow
def test_mean_fault_states_make_the_normal_traction_second_order_under_varying_slip():
    """fault_states="mean": steady normal traction 0.60053, 0.60377, 0.60459 at h = 0.1, 0.05, 0.025 (differences
    ratio 3.9); the default point states 0.59763, 0.60236, 0.60389 (ratio 3.1, an O(h) term from the kinks under
    the varying slip). Shear agrees to 2e-5 at h = 0.025."""
    m = np.array([_ve_flank(h, "mean") for h in (0.1, 0.05, 0.025)])
    d = np.abs(np.diff(m[:, 1]))
    assert d[0] > 3.6 * d[1]
    p = _ve_flank(0.025, "point")
    assert abs(p[0] - m[2, 0]) < 1e-3 * abs(m[2, 0])  # shear: the same to second order
    assert abs(p[1] - m[2, 1]) > 0.5 * abs(m[2, 1] - m[1, 1])  # normal: the point states lag (first order)
    with pytest.raises(ValueError, match="fault_states"):
        _ve_flank(0.2, "centre")


def test_auto_frame_is_local_only_at_prescribed_slip_nodes():
    """slip_gradient_frame="auto" (default): a circular fault ("s") gets the local rows at every node; the same circle
    as a free surface ("t", solved slip) keeps the global rows, unchanged from before. Corner detection (used by
    `chord_angles` and the irregular-mesh warning): the 4 corners of a square, none on a regular polygon."""
    pts = _circle(24)
    els = _els(pts)

    def T(bc, frame):
        m = bemcs.Mesh(els, bc_type=np.full((24, 2), bc), bc_value=np.zeros((24, 2)), mu_minus=1.0, mu_plus=1.0,
                       basis={"slip": "hat"}, slip_gradient_frame=frame)
        return m.transform("slip", geometry="planestrain")
    np.testing.assert_array_equal(T("s", "auto"), T("s", "local"))
    np.testing.assert_array_equal(T("t", "auto"), T("t", "global"))
    assert np.abs(T("s", "local") - T("s", "global")).max() > 1e-3
    # a square loop of prescribed slip, 4 elements per side: the 4 corners are global, the rest straight
    s = np.linspace(0, 1, 5)[:-1]
    sq = np.r_[np.c_[s, 0 * s], np.c_[1 + 0 * s, s], np.c_[1 - s, 1 + 0 * s], np.c_[0 * s, 1 - s], [[0.0, 0.0]]]
    corners = sorted(map(tuple, GF.slip_gradient_corners(_els(sq))))
    assert corners == [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
    assert len(GF.slip_gradient_corners(els)) == 0  # a regular polygon: a resolved curve


# ----------------------------------------------------------------------------
# backward compatibility: files, pickles and calls of the former convention
# ----------------------------------------------------------------------------


def test_meshes_and_files_of_the_former_convention_still_work(tmp_path):
    """A mesh file and a connectivity file written as before (no new columns) load and solve; the explicit-
    connectivity hats equal the one-ring hats under every frame; a Mesh pickled before the option existed (no
    slip_gradient_frame attribute) solves with the default; slip_gradient_frame="global" reproduces the former
    rows exactly (A and solution)."""
    import pickle

    import pandas as pd
    pts = _circle(20)
    els = _els(pts)
    n = 20
    val = _tangential(els)
    ref = bemcs.Mesh(els, bc_type=np.full((n, 2), "s"), bc_value=val, mu_minus=1.0, mu_plus=1.0,
                     basis={"slip": "hat"})
    x_ref = _quiet(bemcs.solve, ref, geometry="planestrain", nu=NU)
    # files without any new column
    ref.connectivity_table("slip", geometry="planestrain").to_csv(tmp_path / "conn.csv", index=False)
    pd.DataFrame({"x1": els.x1, "z1": els.y1, "x2": els.x2, "z2": els.y2, "mu_minus": 1.0, "mu_plus": 1.0,
                  "BC_type_1": "s", "value_1": val[:, 0], "BC_type_2": "s", "value_2": val[:, 1]}
                 ).to_csv(tmp_path / "mesh.csv", index=False)
    m = bemcs.Mesh.from_csv(tmp_path / "mesh.csv", basis={"slip": "hat"},
                            connectivity={"slip": tmp_path / "conn.csv"})
    np.testing.assert_allclose(_quiet(bemcs.solve, m, geometry="planestrain", nu=NU), x_ref, atol=1e-12)
    # a mesh pickled before 2026-12: no attribute
    old = pickle.loads(pickle.dumps(ref))
    del old.slip_gradient_frame
    old._cache = {}
    np.testing.assert_allclose(_quiet(bemcs.solve, old, geometry="planestrain", nu=NU), x_ref, atol=1e-12)
    # the former rows, exactly
    g = bemcs.Mesh(els, bc_type=np.full((n, 2), "s"), bc_value=val, mu_minus=1.0, mu_plus=1.0,
                   basis={"slip": "quadratic"}, slip_gradient_frame="global")
    A, _ = g.continuity_operator(geometry="planestrain")
    A_old, _ = GF.continuity_rows(els, kind="slip", geometry="planestrain", gradient_frame="global")
    np.testing.assert_array_equal(A, A_old)


# ----------------------------------------------------------------------------
# uneven and graded meshes (notes/curved_faults_theory.md C.7)
# ----------------------------------------------------------------------------


def _uneven_circle_els(N, kind, seed=1):
    """Polygon inscribed in the unit circle: element angles even, random (neighbour ratio up to 3) or smoothly
    graded (lengths 1 +- 0.75 cos, ratio 7 around the circle); clockwise from the top (normals out)."""
    w = {"even": np.ones(N), "jitter": np.random.default_rng(seed).uniform(1, 3, N),
         "graded": 1 + 0.75 * np.cos(np.linspace(0, 2 * np.pi, N, endpoint=False))}[kind]
    th = np.pi / 2 - 2 * np.pi * np.r_[0, np.cumsum(w)] / w.sum()
    pts = np.c_[np.cos(th), np.sin(th)]
    pts[-1] = pts[0]
    return _els(pts), 2 * np.pi * w / w.sum()


def test_uneven_circle_needs_chord_values():
    """Uniform tangential slip on an uneven circle: the plain values are not a rigid rotation of the polygon
    (each chord needs cos(phi_e / 2)) and the shear is first order (9.5e-2, 2.0e-2 at N = 16, 64), with an
    IrregularCurvedFaultWarning; `chord_slip` gives 1.1e-3, 9.7e-6 (its angles are exact to O(phi^3))."""
    for N, plain_min, chord_max in ((16, 5e-2, 2e-3), (64, 1e-2, 3e-5)):
        els, phi = _uneven_circle_els(N, "jitter")
        np.testing.assert_allclose(GF.chord_angles(els), phi, rtol=1e-2)
        v = np.c_[np.ones(N), np.zeros(N)]
        for vals, check in ((v, lambda e: e > plain_min), (bemcs.chord_slip(els, v), lambda e: e < chord_max)):
            mesh = bemcs.Mesh(els, bc_type=np.full((N, 2), "s"), bc_value=vals, mu_minus=1.0, mu_plus=1.0)
            with pytest.warns(bemcs.IrregularCurvedFaultWarning):
                x = bemcs.solve(mesh, geometry="planestrain", nu=NU)
            assert check(np.abs(_tractions(mesh, x, np.arange(N))[0]).max())


def _gabor(x):
    return np.where(np.abs(x) > 3, 0.0, 0.2 * np.cos(2 * np.pi * x) * np.exp(-2 * x**2))


def _gabor_shear(h, kind, chord=False, seed=2):
    """Gabor bend (lambda = 1, A = 0.2, r = 0.5), unit tangential slip, nodes even, jittered (+-30 % of h) or
    smoothly graded (x = 3 (0.6 u + 0.4 u^2)); shear at the centres of the bend elements."""
    u = np.linspace(0, 1, int(round(3 / h)) + 1)
    xr = 3 * (0.6 * u + 0.4 * u**2) if kind == "graded" else 3 * u
    if kind == "jitter":
        j = np.random.default_rng(seed).uniform(-0.3, 0.3, len(xr)) * h
        j[[0, -1]] = 0
        xr = xr + j
    xr = np.r_[xr, np.linspace(3, 5, 9)[1:]]
    xf = np.r_[-xr[:0:-1], xr]
    pts = np.r_[np.c_[xf, _gabor(xf)], [[5, -2], [-5, -2], [-5, 0]]]
    nf = len(xf) - 1

    def val(els):
        v = np.zeros((len(els.x1), 2))
        v[:nf, 0] = 1.0
        if chord:
            v[:nf] = bemcs.chord_slip(els, v)[:nf]
        c = slice(nf, None)
        v[c, 0], v[c, 1] = els.x_shears[c], els.x_normals[c]
        return v
    mesh = _slip_mesh(pts, val, None)
    sel = np.arange(nf)
    tau, _ = _tractions(mesh, _quiet(bemcs.solve, mesh, geometry="planestrain", nu=NU), sel)
    return mesh.els.x_centers[sel], tau


@pytest.mark.slow
def test_gabor_on_graded_and_jittered_meshes():
    """Max shear error over |x| < 2 against the even h = 0.0125 solve. Smoothly graded, plain values: 0.84, 0.20 %
    at h = 0.05, 0.025 (second order; the former global rows 27, 14 %). Jittered: plain values do not converge
    (12, 17 %: the error scales with the jitter, not with h), `chord_slip` values do (11, 4.0 %)."""
    xr, tr = _gabor_shear(0.0125, "even")
    sc = np.abs(tr[np.abs(xr) < 2]).max()

    def err(*a, **k):
        x, t = _gabor_shear(*a, **k)
        m = np.abs(x) < 2
        return np.abs(t - np.interp(x, xr, tr))[m].max() / sc
    g = [err(h, "graded") for h in (0.05, 0.025)]
    assert g[1] < 4e-3 and g[0] > 3 * g[1]
    plain = err(0.025, "jitter")
    chord = [err(h, "jitter", chord=True) for h in (0.05, 0.025)]
    assert plain > 0.1 and chord[1] < 0.05 and chord[0] > 2 * chord[1]


@pytest.mark.parametrize("kind", ["jitter", "graded"])
def test_solved_slip_and_force_interfaces_stay_second_order_on_uneven_meshes(kind):
    """Free disk under a degree-2 load (traction rows, solved slip) against Michell, and a circular inclusion
    mu_i = 4 (force hats, mean interface rows) against the exact solution: second order on jittered and
    graded meshes too (N = 64 -> 128: disk 1.9e-3 -> 4.8e-4 jittered, 2.7e-3 -> 7.4e-4 graded; inclusion inside
    stress 2.0e-3 -> 5.4e-4, 4.9e-3 -> 1.2e-3). Only prescribed slip needs consistent values."""
    import test_circular_gravity as CG
    from meshes import INCLUSION_A, INCLUSION_MU_M, INCLUSION_NU, INCLUSION_STRESS
    from reference_solutions import circular_inclusion_planestrain
    ex = float(CG._disk_ur(2, CG.MU, 0.0))
    e_disk, e_inc = [], []
    for N in (64, 128):
        els, _ = _uneven_circle_els(N, kind, seed=3)
        rev = els  # clockwise: normals out, the inside is the -n side (as test_circular_gravity._circle)
        th_c = np.arctan2(rev.y_centers, rev.x_centers)
        tc = np.cos(2 * th_c)
        m = bemcs.Mesh(rev, bc_type=[["t", "t"]] * N, bc_value=np.column_stack([tc * rev.x_normals, tc * rev.y_normals]),
                       mu_minus=CG.MU, mu_plus=CG.MU, basis={"slip": "hat"})
        x = _quiet(bemcs.solve, m, geometry="planestrain", mu=CG.MU, nu=CG.NU)
        xo, yo = rev.x_centers * (1 - 1e-9), rev.y_centers * (1 - 1e-9)
        f = bemcs.evaluate_fields(m, x, xo, yo, geometry="planestrain", mu=CG.MU, nu=CG.NU)
        B = np.column_stack([np.ones(N)] + [fn(k * th_c) for k in range(1, 7) for fn in (np.cos, np.sin)])
        ur = (f["ux"] * np.cos(th_c) + f["uy"] * np.sin(th_c)) / np.hypot(xo, yo)
        e_disk.append(abs(np.linalg.lstsq(B, ur, rcond=None)[0][3] - ex) / abs(ex))
        # inclusion (the same clockwise polygon, radius INCLUSION_A = 1)
        mi = bemcs.Mesh(rev, bc_type=["h"] * N, mu_minus=4.0, mu_plus=INCLUSION_MU_M, basis={"force": "hat"})
        bg = bemcs.uniform_background(INCLUSION_STRESS, geometry="planestrain", mu=1.0, nu=INCLUSION_NU,
                                      mu_medium=INCLUSION_MU_M)
        xi = _quiet(bemcs.solve, mi, geometry="planestrain", mu=1.0, nu=INCLUSION_NU, background=bg)
        th = np.linspace(0.1, 2 * np.pi, 13)[:-1]
        X, Y = np.r_[0.0, 0.3 * np.cos(th), 0.6 * np.cos(th)], np.r_[0.0, 0.3 * np.sin(th), 0.6 * np.sin(th)]
        fi = bemcs.evaluate_fields(mi, xi, X, Y, geometry="planestrain", mu=1.0, nu=INCLUSION_NU, background=bg,
                                   mu_field=lambda a, b: np.where(np.hypot(a, b) < INCLUSION_A, 4.0, INCLUSION_MU_M))
        ref = circular_inclusion_planestrain(X, Y, INCLUSION_A, INCLUSION_STRESS, INCLUSION_MU_M, 4.0, INCLUSION_NU)
        e_inc.append(max(np.abs(fi[k] - ref[2 + i]).max() for i, k in enumerate(("sxx", "syy", "sxy"))))
    assert e_disk[0] > 3.2 * e_disk[1] and e_inc[0] > 3.2 * e_inc[1]


# ----------------------------------------------------------------------------
# triple junctions: rigid blocks (notes/curved_faults_theory.md C.8)
# ----------------------------------------------------------------------------

OMEGA = (0.3, -0.5, 0.8)  # rotation rates of the three blocks; outside fixed


def _three_blocks(m, curved, uneven, seed=4):
    """Disk-like region split into three blocks by branches from the centre to the boundary, all prescribed slip
    equal to the jump of the blocks' rigid rotations (outside fixed): exact stress zero everywhere. Straight:
    triangle with radii (the teammate's case); curved: unit circle with spiral branches theta = theta_k + 0.6 r^2.
    m elements per branch (3 m per boundary arc), uneven: random lengths (ratio up to 3)."""
    rng = np.random.default_rng(seed)

    def split(k):
        w = rng.uniform(1, 3, k) if uneven else np.ones(k)
        return np.r_[0, np.cumsum(w)] / w.sum()
    th0 = np.radians([90.0, 210.0, 330.0])
    segs = []
    for k in range(3):
        r = split(m)
        if curved:
            th = th0[k] + 0.6 * r**2
            P = np.c_[r * np.cos(th), r * np.sin(th)]
        else:
            P = np.outer(r, [np.cos(th0[k]), np.sin(th0[k])])
        segs.append(P[::-1] if k == 0 else P)  # one branch into the centre: 1 ends, 2 start (label_nodes)
    for k in range(3):  # boundary pieces between branch ends, clockwise (outward normals)
        a, b = th0[k] + 0.6 * curved, th0[k - 1] + 0.6 * curved - (2 * np.pi if k == 0 else 0)
        if curved:
            th = a + (b - a) * split(3 * m)
            P = np.c_[np.cos(th), np.sin(th)]
        else:
            A_, B_ = np.r_[np.cos(th0[k]), np.sin(th0[k])], np.r_[np.cos(th0[k - 1]), np.sin(th0[k - 1])]
            P = A_ + np.outer(split(3 * m), B_ - A_)
        P[0] = segs[k][-1] if k else segs[0][0]  # the branch ends, bit for bit (the nodes must coincide)
        P[-1] = segs[k - 1][-1] if (k - 1) % 3 else segs[0][0]
        segs.append(P)
    E = np.vstack([np.c_[P[:-1], P[1:]] for P in segs])
    E[np.abs(E) < 1e-14] = 0.0
    els = bemcs.initialize_els()
    els.x1, els.y1, els.x2, els.y2 = E[:, 0], E[:, 1], E[:, 2], E[:, 3]
    bemcs.standardize_els_geometry(els, reorder=False)

    from matplotlib.path import Path
    out = [segs[0][::-1]] + segs[1:3]  # branches from the centre outward
    # block k: out along branch k, the boundary from branch k to branch k + 1 (piece k + 1 reversed), back along k + 1
    blocks = [Path(np.r_[out[k], segs[3 + (k + 1) % 3][::-1][1:], out[(k + 1) % 3][::-1][1:]]) for k in range(3)]

    def block(p):  # the polygon's own blocks (chords, not the smooth curves)
        for k, path in enumerate(blocks):
            if path.contains_point(p):
                return k
        return None

    def u(p, side):  # rigid displacement at p of the block found just off p
        b = block(side)
        return np.zeros(2) if b is None else OMEGA[b] * np.r_[-p[1], p[0]]
    n = len(els.x1)
    val = np.zeros((n, 2))
    for e in range(n):
        c = np.r_[els.x_centers[e], els.y_centers[e]]
        nv, tv = np.r_[els.x_normals[e], els.y_normals[e]], np.r_[els.x_shears[e], els.y_shears[e]]
        s = u(c, c + 1e-7 * nv) - u(c, c - 1e-7 * nv)
        val[e] = s @ tv, s @ nv
    return els, val


@pytest.mark.parametrize("curved, uneven", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("basis", ["quadratic", "hat"])
def test_rigid_blocks_meeting_at_junctions_are_stress_free(curved, uneven, basis):
    """Three blocks rotating rigidly at different rates (outside fixed), separated by straight or curved branches
    meeting at four triple junctions: zero stress. New junction rows (no stretch along any branch, rotation jumps
    that close): round-off. The former Jacobian rows (slip_gradient_frame="global"), triangle with straight
    branches: 0.58, 0.42, 0.25, 0.077 at m = 2, 4, 8, 16 (first order, largest at the junctions)."""
    els, val = _three_blocks(8, curved, uneven)
    n = len(els.x1)
    P = np.array([[0.0, 0.3], [-0.3, -0.15], [0.3, -0.15], [0.03, 0.05], [0.0, 0.9], [0.5, 0.4], [0.0, 1.3]])
    out = {}
    for frame in ("auto", "global"):
        mesh = bemcs.Mesh(els, bc_type=np.full((n, 2), "s"), bc_value=val, mu_minus=1.0, mu_plus=1.0,
                          basis={"slip": basis}, slip_gradient_frame=frame)
        x = _quiet(bemcs.solve, mesh, geometry="planestrain", nu=NU)
        f = bemcs.evaluate_fields(mesh, x, P[:, 0], P[:, 1], geometry="planestrain", nu=NU)
        out[frame] = np.sqrt(f["sxx"]**2 + f["syy"]**2 + 2 * f["sxy"]**2).max()
    assert out["auto"] < 1e-9
    assert out["global"] > 1e-2


def test_closure_loop_corners_do_not_warn_but_a_jittered_bend_does():
    """The recommended way to load a bend, a closed back-slip loop with one element per closure side: its four
    90-degree corners are corners (adjacent corners must not hide each other) and the even bend gives no
    IrregularCurvedFaultWarning; the same loop with jittered bend nodes warns."""
    def loop(jitter):
        u = np.linspace(0, 3, 61)
        if jitter:
            j = np.random.default_rng(2).uniform(-0.3, 0.3, len(u)) * 0.05
            j[[0, -1]] = 0
            u = u + j
        xr = np.r_[u, np.linspace(3, 5, 9)[1:]]
        xf = np.r_[-xr[:0:-1], xr]
        pts = np.r_[np.c_[xf, _gabor(xf)], [[5, -2], [-5, -2], [-5, 0]]]
        pts[-1] = pts[0]
        nf = len(xf) - 1

        def val(els):
            v = np.zeros((len(els.x1), 2))
            v[:nf, 0] = 1.0
            c = slice(nf, None)
            v[c, 0], v[c, 1] = els.x_shears[c], els.x_normals[c]
            return v
        return _slip_mesh(pts, val, None)
    mesh = loop(False)
    corners = sorted(map(tuple, GF.slip_gradient_corners(mesh.els)))
    assert corners == [(-5.0, -2.0), (-5.0, 0.0), (5.0, -2.0), (5.0, 0.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", bemcs.IrregularCurvedFaultWarning)
        bemcs.solve(mesh, geometry="planestrain", nu=NU)
    with pytest.warns(bemcs.IrregularCurvedFaultWarning):
        bemcs.solve(loop(True), geometry="planestrain", nu=NU)


@pytest.mark.parametrize("curved", [False, True])
def test_rigid_blocks_in_a_maxwell_full_space_do_not_relax(curved):
    """The three rigid blocks with every element viscous on both sides: no stress, so the fault-traction states
    are zero and nothing relaxes (rotation rows: 1e-12; the former Jacobian rows: fault tractions 0.23 / 0.43 and
    a spurious displacement change 1.7e-3 / 1.4e-3, straight / curved)."""
    els, val = _three_blocks(8, curved, False)
    n = len(val)
    mesh = bemcs.Mesh(els, bc_type=np.full((n, 2), "s"), bc_value=val, mu_minus=1.0, mu_plus=1.0, basis={"slip": "hat"},
                      rheology={"eta_minus": np.ones(n), "eta_plus": np.ones(n)})
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU)
    y0 = ve.initial_state()
    du = ve.displacement_change(y0, [1.0, 10.0], np.array([0.0, 0.03, 0.0]), np.array([0.3, 0.05, 1.3]))
    assert np.abs(y0[ve.fault]).max() < 1e-9 and np.abs(du).max() < 1e-9


def test_a_curve_joining_a_straight_run_does_not_warn():
    """An arc tangent to a straight run, with a length jump at the join: the straight elements have chord factor 1
    whatever their length, so the join is a change of curvature, not mesh irregularity: no warning. An arc with
    alternating element lengths warns."""
    def mesh(alternate):
        th = np.linspace(0, np.pi / 2, 21)
        if alternate:
            th[1:-1:2] += 0.25 * (th[1] - th[0])
        arc = np.c_[np.sin(th), 1 - np.cos(th)]  # from (0, 0), tangent to the x axis there
        line = np.c_[np.linspace(-3, 0, 4)[:-1], np.zeros(3)]  # elements 1 long, the arc's 0.08
        pts = np.r_[line, arc]
        return _slip_mesh(pts, _tangential, None, basis="hat")
    with warnings.catch_warnings():
        warnings.simplefilter("error", bemcs.IrregularCurvedFaultWarning)
        bemcs.solve(mesh(False), geometry="planestrain", nu=NU)
    with pytest.warns(bemcs.IrregularCurvedFaultWarning):
        bemcs.solve(mesh(True), geometry="planestrain", nu=NU)


# ----------------------------------------------------------------------------
# collinear junctions: a splay off a straight fault (notes/curved_faults_theory.md C.8)
# ----------------------------------------------------------------------------


def _splay_disk(m, bow=0.0, uneven=False, seed=5):
    """Unit disk cut by a main fault from (-1, 0) to (1, 0) (straight, or bowed y = bow (1 - x^2)) and a splay from
    its midpoint J straight down to (0, -1); 2m elements per fault, 4m per half circle. Junctions: J (main pair
    collinear or nearly so, plus the splay) and three on the circle (circle pair nearly collinear). Blocks U (top),
    L1 (bottom left), L2 (bottom right) rotate rigidly (OMEGA), outside fixed: prescribed slip = the jumps, exact
    stress zero."""
    rng = np.random.default_rng(seed)

    def split(k):
        w = rng.uniform(1, 3, k) if uneven else np.ones(k)
        return np.r_[0, np.cumsum(w)] / w.sum()
    x = -1 + 2 * split(2 * m)
    x[m] = 0.0 if not uneven else x[m]
    main = np.c_[x, bow * (1 - x**2)]
    J = main[m].copy()
    r = split(m)
    splay = J + np.outer(r, np.r_[0.0, -1.0] - J)
    up = np.pi - np.pi * split(4 * m)  # clockwise over the top: (-1, 0) -> (1, 0)
    lo = -np.pi * split(4 * m)  # clockwise underneath: (1, 0) -> (-1, 0) through (0, -1)
    upper, lower = np.c_[np.cos(up), np.sin(up)], np.c_[np.cos(lo), np.sin(lo)]
    upper[0], upper[-1], lower[0], lower[-1] = main[0], main[-1], main[-1], main[0]
    k_bottom = np.argmin(np.hypot(lower[:, 0], lower[:, 1] + 1))
    lower[k_bottom] = splay[-1] = (0.0, -1.0)
    polylines = [main[: m + 1], main[m:], splay, upper, lower]
    E = np.vstack([np.c_[P[:-1], P[1:]] for P in polylines])
    E[np.abs(E) < 1e-15] = 0.0
    els = bemcs.initialize_els()
    els.x1, els.y1, els.x2, els.y2 = E[:, 0], E[:, 1], E[:, 2], E[:, 3]
    bemcs.standardize_els_geometry(els, reorder=False)
    from matplotlib.path import Path
    blocks = [Path(np.r_[main, upper[::-1][1:]]),  # U
              Path(np.r_[main[: m + 1], splay[1:], lower[k_bottom:][1:]]),  # L1
              Path(np.r_[main[m:], lower[1:k_bottom + 1], splay[::-1][1:]])]  # L2

    def u(p, side):
        for b, path in enumerate(blocks):
            if path.contains_point(side):
                return OMEGA[b] * np.r_[-p[1], p[0]]
        return np.zeros(2)
    n = len(els.x1)
    val = np.zeros((n, 2))
    for e in range(n):
        c = np.r_[els.x_centers[e], els.y_centers[e]]
        nv, tv = np.r_[els.x_normals[e], els.y_normals[e]], np.r_[els.x_shears[e], els.y_shears[e]]
        s = u(c, c + 1e-7 * nv) - u(c, c - 1e-7 * nv)
        val[e] = s @ tv, s @ nv
    return els, val


@pytest.mark.parametrize("bow, uneven", [(0.0, False), (0.15, False), (0.15, True)])
@pytest.mark.parametrize("basis", ["quadratic", "hat"])
def test_rigid_blocks_at_collinear_junctions(bow, uneven, basis):
    """Rigid blocks across a splay off a straight (or bowed) fault in a disk: every junction is collinear or nearly
    so, and the rows (strong stretch rows, the not-a-knot blend, rotation) keep rigid blocks exact: round-off."""
    els, val = _splay_disk(6, bow, uneven)
    n = len(els.x1)
    mesh = bemcs.Mesh(els, bc_type=np.full((n, 2), "s"), bc_value=val, mu_minus=1.0, mu_plus=1.0,
                      basis={"slip": basis})
    x = _quiet(bemcs.solve, mesh, geometry="planestrain", nu=NU)
    P = np.array([[0.0, 0.3], [-0.3, -0.3], [0.3, -0.3], [0.02, 0.0], [0.0, -0.95], [0.97, 0.02], [0.0, 1.3]])
    f = bemcs.evaluate_fields(mesh, x, P[:, 0], P[:, 1], geometry="planestrain", nu=NU)
    assert np.sqrt(f["sxx"]**2 + f["syy"]**2 + 2 * f["sxy"]**2).max() < 1e-9


def test_rigid_blocks_at_collinear_junctions_in_a_maxwell_full_space_do_not_relax():
    els, val = _splay_disk(6, 0.15)
    n = len(els.x1)
    mesh = bemcs.Mesh(els, bc_type=np.full((n, 2), "s"), bc_value=val, mu_minus=1.0, mu_plus=1.0, basis={"slip": "hat"},
                      rheology={"eta_minus": np.ones(n), "eta_plus": np.ones(n)})
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU)
    y0 = ve.initial_state()
    du = ve.displacement_change(y0, [1.0, 10.0], np.array([0.0, 0.3, -0.3]), np.array([0.3, -0.3, -0.3]))
    assert np.abs(y0[ve.fault]).max() < 1e-9 and np.abs(du).max() < 1e-9


def _splay_problem(n, basis, bow=0.0, delta=0.0, uneven=False, beta=np.radians(-60)):
    """Main fault (-1, 0) -> (1, 0) through J = 0 (bowed, or kinked at J by delta), S_t = cos^2(pi s/2)(1 + s/2): a
    non-zero along-fault gradient at J, which needs the along-fault stress jump s (the collinear free mode); splay
    from J at angle beta, length 1, S_t = 0.7 sin^2(pi r), zero value and gradient at J. Returns the network mesh and
    the two meshes whose sum is the same continuum problem (main alone, splay alone)."""
    def pts(k, seed):
        w = np.random.default_rng(seed).uniform(1, 2, k) if uneven else np.ones(k)
        return np.r_[0, np.cumsum(w)] / w.sum()
    s = np.r_[-pts(n, 1)[::-1], pts(n, 2)[1:]]
    PM = np.c_[s, bow * (1 - s**2) - bow]
    L = s < 0
    c, sn = np.cos(delta), np.sin(delta)
    PM[L] = np.c_[c * PM[L, 0] - sn * PM[L, 1], sn * PM[L, 0] + c * PM[L, 1]]
    r = pts(n, 3)
    PS = np.outer(r, [np.cos(beta), np.sin(beta)])
    PS[0] = 0.0
    sm, rs = 0.5 * (s[:-1] + s[1:]), 0.5 * (r[:-1] + r[1:])
    vm = np.c_[np.cos(np.pi * sm / 2) ** 2 * (1 + 0.5 * sm), 0 * sm]
    vs = np.c_[0.7 * np.sin(np.pi * rs) ** 2, 0 * rs]

    def mesh(P_list, v):
        E = np.vstack([np.c_[P[:-1], P[1:]] for P in P_list])
        els = bemcs.initialize_els()
        els.x1, els.y1, els.x2, els.y2 = E[:, 0], E[:, 1], E[:, 2], E[:, 3]
        bemcs.standardize_els_geometry(els, reorder=False)
        return bemcs.Mesh(els, bc_type=np.full((len(v), 2), "s"), bc_value=v, mu_minus=1.0, mu_plus=1.0,
                          basis={"slip": basis})
    return mesh([PM, PS], np.r_[vm, vs]), mesh([PM], vm), mesh([PS], vs)


_SPLAY_P = np.r_[[[0.15 * np.cos(a), 0.15 * np.sin(a)] for a in np.radians([20, 70, 110, 160, 200, 230, 330])],
                 [[0.4 * np.cos(a), 0.4 * np.sin(a)] for a in np.radians([20, 70, 110, 160, 200, 230, 330])]]


def _stress(mesh, P=_SPLAY_P):
    x = _quiet(bemcs.solve, mesh, geometry="planestrain", nu=NU)
    f = bemcs.evaluate_fields(mesh, x, P[:, 0], P[:, 1], geometry="planestrain", nu=NU)
    return np.c_[f["sxx"], f["syy"], f["sxy"]]


@pytest.mark.parametrize("basis", ["quadratic", "hat"])
def test_splay_needing_an_along_fault_stress_jump_matches_superposition(basis):
    """Collinear junction with the free mode: the network equals main-alone + splay-alone (an exact continuum
    identity). Max stress error near J relative to the n = 96 superposition, n = 8 / 16 / 32 elements per unit
    length: 5.4e-3 / 2.2e-4 / 8.5e-6, tracking the superposition's own 3.7e-3 / 4.8e-5 / 1.6e-6. The rows of
    25de1bf (no stretch on any branch) gave 5.2e-2 / 8.0e-3 / 1.1e-3."""
    _, m1, m2 = _splay_problem(64, basis)
    ref = _stress(m1) + _stress(m2)
    e = [np.abs(_stress(_splay_problem(n, basis)[0]) - ref).max() / np.abs(ref).max() for n in (8, 16)]
    assert e[1] < 1e-3 and e[0] > 10 * e[1]


def test_splay_angle_sweep_is_continuous():
    """The main fault kinked at J by delta: the stress near J varies smoothly through the blend (w = delta / 10 deg),
    with no jump at the threshold, and the network stays near the superposition for every delta."""
    vals, errs = [], []
    for d in (14.0, 10.5, 10.0, 9.5, 6.0, 3.0, 1.0, 0.0):
        net, m1, m2 = _splay_problem(16, "quadratic", delta=np.radians(d))
        s = _stress(net)
        vals.append(s[0, 2])
        ref = _stress(m1) + _stress(m2)
        errs.append(np.abs(s - ref).max() / np.abs(ref).max())
    jumps = np.abs(np.diff(vals))
    assert jumps[1] < 0.02 and jumps[2] < 0.02  # 10.5 -> 10 -> 9.5 deg: no step at the threshold
    assert max(errs) < 2e-2 and errs[-1] < 1e-3


# ----------------------------------------------------------------------------
# block networks: rigid and non-rigid block fields at corners and junctions (C.6, C.8)
# ----------------------------------------------------------------------------

_LAM = 2 * NU / (1 - 2 * NU)  # mu = 1


def _somigliana_stress(blocks, X, Y):
    """Exact stress of a slip network whose slip is the jump of u* = F_k x + c_k over polygonal blocks k (outside 0):
    by Somigliana's identity it is minus the stress of line forces sigma*_k n_out on each block's boundary plus
    sigma*_k inside block k (sigma*_k = C : sym F_k), from the line-force kernels (`get_force_kernels`), which
    share no code with the slip rows."""
    from matplotlib.path import Path
    out = np.zeros((len(X), 3))
    for poly, F, _ in blocks:
        F = np.asarray(F, float)
        e = 0.5 * (F + F.T)
        S_ = _LAM * np.trace(e) * np.eye(2) + 2 * e
        if 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]) < 0:
            poly = poly[::-1]  # counter-clockwise: outward normal (t_y, -t_x)
        els = _els(np.r_[poly, poly[:1]])
        t = (S_ @ np.c_[els.y_shears, -els.x_shears].T).T
        dens = np.c_[t[:, 0] * els.x_shears + t[:, 1] * els.y_shears, t[:, 0] * els.x_normals + t[:, 1] * els.y_normals]
        _, S, _ = _quiet(bemcs.get_force_kernels, X, Y, els, geometry="planestrain", mu=1.0, nu=NU, basis="constant")
        out -= np.einsum("oscl,sl->oc", S, dens)
        out[Path(poly).contains_points(np.c_[X, Y])] += [S_[0, 0], S_[1, 1], S_[0, 1]]
    return out


def _network(polylines, blocks, m, basis="quadratic", uneven=False, frame=None, seed=7):
    """Slip mesh on oriented polylines (node arrays), about m elements per unit length (random lengths, ratio up
    to 2, if uneven), slip = the jump of u* = F_k x + c_k between the polygonal blocks (outside 0)."""
    from matplotlib.path import Path
    rng = np.random.default_rng(seed)
    E = []
    for P in polylines:
        for a, b in zip(P[:-1], P[1:]):
            k = max(2, int(round(m * np.hypot(*(b - a)))))
            w = rng.uniform(1, 2, k) if uneven else np.ones(k)
            t = np.r_[0, np.cumsum(w)] / w.sum()
            Q = a + np.outer(t, b - a)
            Q[0], Q[-1] = a, b
            E += [np.r_[Q[i], Q[i + 1]] for i in range(k)]
    E = np.array(E)
    els = bemcs.initialize_els()
    els.x1, els.y1, els.x2, els.y2 = E[:, 0], E[:, 1], E[:, 2], E[:, 3]
    bemcs.standardize_els_geometry(els, reorder=False)
    paths = [(Path(poly), np.asarray(F, float), np.asarray(c, float)) for poly, F, c in blocks]

    def u(p, side):
        for path, F, c in paths:
            if path.contains_point(side):
                return F @ p + c
        return np.zeros(2)
    n = len(els.x1)
    val = np.zeros((n, 2))
    for e in range(n):
        c = np.r_[els.x_centers[e], els.y_centers[e]]
        nv, tv = np.r_[els.x_normals[e], els.y_normals[e]], np.r_[els.x_shears[e], els.y_shears[e]]
        s = u(c, c + 1e-7 * nv) - u(c, c - 1e-7 * nv)
        val[e] = s @ tv, s @ nv
    kw = {} if frame is None else {"slip_gradient_frame": frame}
    return bemcs.Mesh(els, bc_type=np.full((n, 2), "s"), bc_value=val, mu_minus=1.0, mu_plus=1.0,
                      basis={"slip": basis}, **kw)


def _geometry(name):
    """(oriented polylines, block polygons) for: "rectangle" (one block, four 90-degree corners); "T" (box
    [-2, 2] x [-1, 1], straight main fault y = 0, splay (0, 0) -> (0, 1): collinear junctions and corners);
    "triangle" (three radii: non-collinear junctions); "mixed" (the T with a kinked splay (0, 0) -> (0.4, 0.5) ->
    (0, 1): corners, collinear junctions and an interior kink)."""
    A = np.array
    if name == "rectangle":
        poly = A([[-1, -0.6], [-1, 0.6], [1, 0.6], [1, -0.6]], float)  # clockwise
        return [np.r_[poly, poly[:1]]], [poly]
    if name in ("T", "mixed"):
        mid = [A([0.0, 0.0]), A([0.4, 0.5]), A([0.0, 1.0])] if name == "mixed" else [A([0.0, 0.0]), A([0.0, 1.0])]
        lines = [A([[-2, 0], [0, 0]], float), A([[0, 0], [2, 0]], float), A(mid),
                 A([[-2, -1], [-2, 0]], float), A([[-2, 0], [-2, 1]], float), A([[-2, 1], [0, 1]], float),
                 A([[0, 1], [2, 1]], float), A([[2, 1], [2, 0]], float), A([[2, 0], [2, -1]], float),
                 A([[2, -1], [-2, -1]], float)]
        left = np.r_[A([[-2, 0], [-2, 1], [0, 1]], float), A(mid)[::-1][1:-1], A([[0, 0]], float)]
        right = np.r_[A(mid), A([[2, 1], [2, 0]], float)]
        below = A([[-2, 0], [2, 0], [2, -1], [-2, -1]], float)
        return lines, [left, right, below]
    if name == "triangle":
        V = A([[np.cos(a), np.sin(a)] for a in np.radians([90, 210, 330])])
        O = np.zeros(2)
        lines = [A([V[0], O]), A([O, V[1]]), A([O, V[2]]), A([V[0], V[2]]), A([V[2], V[1]]), A([V[1], V[0]])]
        return lines, [A([O, V[0], V[1]]), A([O, V[1], V[2]]), A([O, V[2], V[0]])]
    raise ValueError(name)


W_ROT = np.array([[0.0, -1.0], [1.0, 0.0]])
BLOCK_MOTIONS = {"translation": lambda k: (np.zeros((2, 2)), np.r_[0.3 - 0.2 * k, 0.1 * k - 0.4]),
           "rotation": lambda k: ((0.3 - 0.4 * k) * W_ROT, np.zeros(2)),
           "both": lambda k: ((0.5 - 0.3 * k) * W_ROT, np.r_[0.2 * k, -0.3])}
STRAINS = [np.array([[0.3, 0.2], [-0.1, -0.15]]), np.array([[-0.2, 0.1], [0.25, 0.1]]),
           np.array([[0.1, -0.3], [0.05, 0.2]])]
_PROBES = np.array([[0.07, 0.3], [-0.3, -0.15], [0.3, -0.15], [0.03, 0.05], [0.5, 0.55], [-1.2, 0.4], [0.9, -0.5],
                    [0.0, 1.2], [2.3, 0.3], [-0.6, 0.85], [0.7, 0.2]])


@pytest.mark.parametrize("motion", list(BLOCK_MOTIONS))
@pytest.mark.parametrize("name", ["rectangle", "T", "triangle", "mixed"])
@pytest.mark.parametrize("basis", ["quadratic", "hat"])
def test_rigid_blocks_translate_and_rotate_exactly(name, motion, basis):
    """Blocks translating, rotating, or both, at corners (rectangle, mixed), collinear junctions (T, mixed) and
    non-collinear junctions (triangle), even and uneven elements: zero stress to round-off. With the former
    global rows at corners: rectangle 0.15 / 3.2e-2 at m = 4 / 16, T 0.22 / 0.11 (rotation)."""
    lines, polys = _geometry(name)
    blocks = [(p, *BLOCK_MOTIONS[motion](k)) for k, p in enumerate(polys)]
    for uneven in (False, True):
        mesh = _network(lines, blocks, 4, basis, uneven)
        x = _quiet(bemcs.solve, mesh, geometry="planestrain", nu=NU)
        f = bemcs.evaluate_fields(mesh, x, _PROBES[:, 0], _PROBES[:, 1], geometry="planestrain", nu=NU)
        assert np.sqrt(f["sxx"]**2 + f["syy"]**2 + 2 * f["sxy"]**2).max() < 1e-9


def _with_deficit(mesh, a, b, amp=0.5):
    """Add a back-slip deficit amp sin^2(pi r / L) (tangential, along a -> b) on the elements of segment a -> b."""
    e = mesh.els
    L = np.hypot(*(b - a))
    d = (b - a) / L
    v = mesh.bc_value.copy()
    for k in range(len(e.x1)):
        c = np.r_[e.x_centers[k], e.y_centers[k]]
        r = (c - a) @ d
        if abs((c - a) @ np.r_[-d[1], d[0]]) < 1e-9 and 0 < r < L:
            v[k, 0] += np.sign(np.r_[e.x_shears[k], e.y_shears[k]] @ d) * amp * np.sin(np.pi * r / L) ** 2
    return bemcs.Mesh(e, bc_type=mesh.bc_type, bc_value=v, mu_minus=1.0, mu_plus=1.0, basis=mesh.basis)


@pytest.mark.parametrize("name, a, b, tol16", [
    ("rectangle", (-1.0, 0.6), (1.0, 0.6), 1e-4),
    ("triangle", (0.0, 0.0), (np.cos(np.radians(330)), np.sin(np.radians(330))), 3e-3)])
def test_block_model_with_a_locked_patch(name, a, b, tol16):
    """Blocks translating and rotating, plus a back-slip deficit 0.5 sin^2 on one fault segment ending at corners
    (rectangle) or junctions (triangle). Exact: the rigid part is stress free, so the stress is that of the deficit
    on the segment alone (n = 128). Max error at m = 8 / 16 / 32: rectangle 1.1e-3 / 4.1e-5 / 4.3e-7 (former global
    corner rows 2.3e-2 / 1.2e-3 / 2.1e-4); triangle 9.0e-3 / 1.5e-3 / 8.0e-5 (original Jacobian junction rows
    1.4e-2 / 3.4e-2 / 5.7e-3)."""
    a, b = np.asarray(a), np.asarray(b)
    lines, polys = _geometry(name)
    blocks = [(p, *BLOCK_MOTIONS["both"](k)) for k, p in enumerate(polys)]
    t = np.linspace(0, 1, 129)
    seg = _els(a + np.outer(t, b - a))
    r = np.hypot(seg.x_centers - a[0], seg.y_centers - a[1]) / np.hypot(*(b - a))
    alone = bemcs.Mesh(seg, bc_type=np.full((128, 2), "s"), bc_value=np.c_[0.5 * np.sin(np.pi * r) ** 2, 0 * r],
                       mu_minus=1.0, mu_plus=1.0)
    ref = _stress(alone, _PROBES)
    e = [np.abs(_stress(_with_deficit(_network(lines, blocks, m), a, b), _PROBES) - ref).max() / np.abs(ref).max()
         for m in (8, 16)]
    assert e[1] < tol16 and e[0] > 4 * e[1]


@pytest.mark.parametrize("name", ["rectangle", "T"])
def test_non_rigid_block_strains_converge_to_the_exact_solution(name):
    """Different uniform strain (and rotation) in every block: inadmissible at corners and junctions (traction jumps),
    so the exact stress (Somigliana, from line-force kernels) is log-singular there and no row set holds the exact
    slip. Away from the nodes the solve converges: rectangle 3.5e-2 / 1.9e-3 / 3.8e-4, T 8.6e-3 / 1.6e-3 / 3.6e-4
    at m = 8 / 16 / 32 (the original rows: 2.2e-2 / 1.1e-3 / 2.0e-4 and 4.3e-3 / 4.9e-4 / 1.2e-4; any row set that
    keeps rigid blocks exact has the null space of these, C.6, C.8)."""
    lines, polys = _geometry(name)
    blocks = [(p, STRAINS[k % 3] + (0.2 - 0.3 * k) * W_ROT, np.r_[0.1 * k, -0.2]) for k, p in enumerate(polys)]
    P = np.delete(_PROBES, 3, axis=0)
    ref = _somigliana_stress(blocks, P[:, 0], P[:, 1])
    e = [np.abs(_stress(_network(lines, blocks, m), P) - ref).max() / np.abs(ref).max() for m in (16, 32)]
    assert e[1] < 1e-3 and e[0] > 3 * e[1]
