"""The speed-ups (notes/tasks.md section 0, 3ba55f7) give the same numbers as the plain formulas they replace.

Each test keeps the slow reference (the code before the speed-up) and compares:

- `standardize_els_geometry`: vectorized against the per-element loop;
- the basis transform applied as a sparse matrix against the dense `tensordot`;
- `assemble`: the rows of slip / force density from the owner element's block against the dense node matrix, and
  the shared kernel cache against separate calls;
- `evaluate_fields`: observation points in chunks, and several solutions at once (`_stack`), against one call each;
- `ViscoelasticOperator`: the matrix-exponential fallback (one exponential of size n + 2) against the block
  exponential of size 3 n and against the modal formulas; the condition-number test against `np.linalg.cond`.
"""

import warnings

import numpy as np
import pytest
import scipy.linalg as sla

import bemcs
import bemcs.bemAssembly as ba
from bemcs.viscoelastic import _MODES_COND, _cond_below, _norm2_lower
from meshes import crossing_mesh, dundurs_mesh, layered_mesh


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


# ----------------------------------------------------------------------------
# element geometry
# ----------------------------------------------------------------------------


def _standardize_loop(els, reorder=True):
    """`bemcs.standardize_els_geometry` as the per-element loop it was."""
    for i in range(len(els.x1)):
        if (els.x2[i] < els.x1[i]) & (reorder == True):  # noqa: E712
            els.x2[i], els.x1[i] = els.x1[i], els.x2[i]
            els.y2[i], els.y1[i] = els.y1[i], els.y2[i]
        dx, dy = els.x2[i] - els.x1[i], els.y2[i] - els.y1[i]
        magnitude = np.sqrt(dx**2.0 + dy**2.0)
        els.angles = np.append(els.angles, np.arctan2(dy, dx))
        els.lengths = np.append(els.lengths, magnitude)
        els.half_lengths = np.append(els.half_lengths, 0.5 * els.lengths[i])
        els.x_centers = np.append(els.x_centers, 0.5 * (els.x2[i] + els.x1[i]))
        els.y_centers = np.append(els.y_centers, 0.5 * (els.y2[i] + els.y1[i]))
        a = els.angles[i]
        els.rot_mats = np.append(els.rot_mats, np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])).reshape(-1, 2, 2)
        els.rot_mats_inv = np.append(
            els.rot_mats_inv, np.array([[np.cos(-a), -np.sin(-a)], [np.sin(-a), np.cos(-a)]])).reshape(-1, 2, 2)
        els.x_normals = np.append(els.x_normals, -dy / magnitude)
        els.y_normals = np.append(els.y_normals, dx / magnitude)
        els.x_shears = np.append(els.x_shears, dx / magnitude)
        els.y_shears = np.append(els.y_shears, dy / magnitude)
        els.x_nodes = np.append(els.x_nodes, np.array(
            [els.x_centers[i] - (2 / 3 * dx / 2), els.x_centers[i], els.x_centers[i] + (2 / 3 * dx / 2)])).reshape(-1, 3)
        els.y_nodes = np.append(els.y_nodes, np.array(
            [els.y_centers[i] - (2 / 3 * dy / 2), els.y_centers[i], els.y_centers[i] + (2 / 3 * dy / 2)])).reshape(-1, 3)


@pytest.mark.parametrize("reorder", [True, False])
def test_vectorized_element_geometry_is_identical_to_the_loop(reorder):
    P = np.random.default_rng(0).normal(size=(4, 60)) * 10
    P[0, 2], P[1, 3] = P[2, 2], P[3, 3]  # a vertical and a horizontal element
    out = []
    for f in (_standardize_loop, bemcs.standardize_els_geometry):
        els = bemcs.initialize_els()
        els.x1, els.y1, els.x2, els.y2 = (p.copy() for p in P)
        f(els, reorder=reorder)
        out.append(els)
    assert set(out[0]) == set(out[1])
    for k in out[0]:
        np.testing.assert_array_equal(np.asarray(out[0][k]), np.asarray(out[1][k]), err_msg=k)


# ----------------------------------------------------------------------------
# kernels and assembly
# ----------------------------------------------------------------------------

MESHES = [("antiplane", None, lambda: layered_mesh(1.73, 0.2)),
          ("antiplane", None, lambda: layered_mesh(1.73, 0.2, force_basis="trapezoid")),
          ("planestrain", 0.25, lambda: dundurs_mesh("dip", 0.2, 4.0)),
          ("planestrain", 0.25, lambda: crossing_mesh(60.0, 0.2, 4.0)),
          ("planestrain", 0.25, lambda: crossing_mesh(60.0, 0.2, 4.0, force="trapezoid"))]


@pytest.mark.parametrize("geometry, nu, make", MESHES)
def test_sparse_transform_equals_the_dense_contraction(geometry, nu, make):
    mesh = _quiet(make)
    rec = ba._collocation_points(mesh)
    x, y = rec["x"] + 0.013, rec["y"] - 0.021
    U, S, _ = ba.get_kernels(x, y, mesh, geometry=geometry, nu=nu)  # sparse where the transform is sparse
    used = 0
    blocks_u, blocks_s = [], []
    for k in mesh.kinds:
        sub, _, conn = mesh.subset(k)
        used += mesh._transform_sparse(k, geometry=geometry) is not None
        Uk, Sk, _ = ba._source_kernels(k, x, y, sub, geometry, 1.0, nu, mesh.basis[k], conn, None,
                                       transform=mesh.transform(k, geometry=geometry))  # dense tensordot
        blocks_u.append(Uk), blocks_s.append(Sk)
    assert used, "no sparse transform in this mesh: the test compares nothing"
    for K, ref in ((U, np.concatenate(blocks_u, axis=1)), (S, np.concatenate(blocks_s, axis=1))):
        np.testing.assert_allclose(K, ref, rtol=0, atol=1e-13 * np.abs(ref).max())


def _density_rows_dense(mesh, geometry):
    """Slip / force density at the collocation points per unknown, from the dense node matrices (the loop that
    `assemble` had: a slice of the full block-diagonal matrix times the whole transform)."""
    from bemcs.force_hats import force_node_matrix_quadratic
    pe = 1 if geometry == "antiplane" else 2
    rec = ba._collocation_points(mesh)
    out = np.zeros((len(rec["owner"]), pe, mesh.n_columns(geometry=geometry)))
    for i in range(len(rec["owner"])):
        k, le = rec["kind"][i], int(rec["local"][i])
        sub, _, _ = mesh.subset(k)
        T = mesh.transform(k, geometry=geometry)
        T = T if pe == 1 else T.reshape(T.shape[0] * 2, -1)
        cols = mesh.columns(k, geometry=geometry)
        if k == "slip":
            M, _ = ba.slip_node_matrices(sub, geometry=geometry, reference="local")
        elif mesh.basis[k] in ba._QUADRATIC_FORCE:
            M = force_node_matrix_quadratic(sub, geometry=geometry, reference="local")
        else:
            M = ba.force_node_matrix(sub, geometry=geometry, reference="local")
        if k == "slip" or mesh.basis[k] in ba._QUADRATIC_FORCE:
            out[i][:, cols] = M[pe * (3 * le + 1): pe * (3 * le + 2)] @ T
        else:
            out[i][:, cols] = 0.5 * (M[pe * 2 * le: pe * (2 * le + 1)] + M[pe * (2 * le + 1): pe * (2 * le + 2)]) @ T
    return out


@pytest.mark.parametrize("geometry, nu, make", MESHES)
def test_density_rows_from_element_blocks_equal_the_dense_node_matrix(geometry, nu, make):
    """The "s" rows of `assemble` are the slip at the collocation points; with every row read as "s" on the slip
    elements they are the block rows. Force elements: the density part of the 'h' rows with point collocation
    (the traction part removed by a second assembly that reads tractions)."""
    mesh = _quiet(make)
    pe = 1 if geometry == "antiplane" else 2
    ref = _density_rows_dense(mesh, geometry)
    kw = dict(geometry=geometry, nu=nu, h_rows="point", t_rows="point")
    A, _, rows = _quiet(ba.assemble, mesh, _row_type="s", **kw)
    n = len(rows["_sample"]["owner"])
    got = A[: n * pe].reshape(n, pe, -1)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-14 * np.abs(ref).max())


@pytest.mark.parametrize("geometry, nu, make", MESHES[:1] + MESHES[3:4])
def test_shared_kernel_cache_gives_the_same_system(geometry, nu, make):
    mesh = _quiet(make)
    kw = dict(geometry=geometry, nu=nu)
    cache = {}
    for row_type in (None, "t"):
        A0, b0, _ = _quiet(ba.assemble, mesh, _row_type=row_type, **kw)
        A1, b1, _ = _quiet(ba.assemble, mesh, _row_type=row_type, _kernels=cache, **kw)
        np.testing.assert_array_equal(A0, A1)
        np.testing.assert_array_equal(b0, b1)
    n_sets = len(cache)
    _quiet(ba.assemble, mesh, _row_type="t", _kernels=cache, **kw)
    assert n_sets > 0 and len(cache) == n_sets  # the second pass computed no new kernels


# ----------------------------------------------------------------------------
# fields
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("gravity", [None, {"g": 1.0}])
def test_fields_in_chunks_and_stacked_equal_single_calls(monkeypatch, gravity):
    from test_gravity import _tank
    mesh, _ = _tank(4.0, 3.0, 1.0, 1.0, 2.0, 0.25, 1.0, 3.0)
    kw = dict(geometry="planestrain", mu=1.0, nu=0.25, gravity=gravity)
    x = _quiet(bemcs.solve, mesh, **kw)
    X = np.array([x, 0.3 * x[::-1], np.cos(np.arange(len(x)))])
    gx, gy = np.meshgrid(np.linspace(0.2, 3.8, 31), np.linspace(-2.9, -0.1, 23))
    one = [_quiet(bemcs.evaluate_fields, mesh, xi, gx, gy, **kw) for xi in X]
    monkeypatch.setattr(ba, "_FIELD_CHUNK_BYTES", 1.0)  # the smallest chunk (256 points; the grid has 713)
    chunked = _quiet(bemcs.evaluate_fields, mesh, x, gx, gy, **kw)
    stacked = _quiet(bemcs.evaluate_fields, mesh, X, gx, gy, _stack=True, **kw)
    for name, ref in one[0].items():
        assert chunked[name].shape == gx.shape and stacked[name].shape == (3,) + gx.shape
        tol = 1e-12 * np.abs(ref).max()
        np.testing.assert_allclose(chunked[name], ref, rtol=0, atol=tol)
        for t in range(3):
            np.testing.assert_allclose(stacked[name][t], one[t][name], rtol=0, atol=1e-12 * np.abs(one[t][name]).max())


# ----------------------------------------------------------------------------
# viscoelastic integrator
# ----------------------------------------------------------------------------


def _block_expm(A, y0, t, f):
    """State and its time integral for dy/dt = A y + f from the block exponential of size 3 n (the fallback
    as it was)."""
    n = len(A)
    B = np.zeros((3 * n, 3 * n))
    B[:n, :n], B[:n, 2 * n:], B[n:2 * n, :n] = A, np.eye(n), np.eye(n)
    Z = np.array([sla.expm(B * ti) @ np.r_[y0, np.zeros(n), f] for ti in t])
    return Z[:, :n], Z[:, n:2 * n]


@pytest.fixture(scope="module")
def burgers_layer():
    from test_viscoelastic import _layered_burgers
    ve = _quiet(bemcs.ViscoelasticOperator, _layered_burgers(0.63, 0.25, 1.0, 2.0, 0.5), geometry="antiplane")
    return ve, ve.initial_state()


@pytest.mark.parametrize("forced", [False, True])
@pytest.mark.slow
def test_matrix_exponential_fallback_equals_the_block_exponential(burgers_layer, forced):
    ve, y0 = burgers_layer
    t = np.array([0.3, 2.0, 11.0])
    f = np.linspace(0.2, -0.4, ve.n_y) if forced else None
    Y, I = ve._expm_integral(y0, t, f)
    Yr, Ir = _block_expm(ve.A, y0, t, np.zeros(ve.n_y) if f is None else f)
    np.testing.assert_allclose(Y, Yr, rtol=0, atol=1e-11 * np.abs(Yr).max())
    np.testing.assert_allclose(I, Ir, rtol=0, atol=1e-11 * np.abs(Ir).max())


def test_modal_and_exponential_paths_agree(burgers_layer):
    """`relax` and `integral` through the eigenvectors and through the fallback (forced here by the flag)."""
    ve, y0 = burgers_layer
    t = np.array([0.3, 2.0, 11.0])
    ve.modes()
    keep = ve._modes_ok
    try:
        out = []
        for ok in (True, False):
            ve._modes_ok = ok
            out.append((ve.relax(y0, t), ve.integral(y0, t)))
    finally:
        ve._modes_ok = keep
    for a, b in zip(*out):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-7 * np.abs(b).max())


def test_displacement_series_equals_one_field_evaluation_per_time(burgers_layer):
    ve, y0 = burgers_layer
    t = np.array([0.3, 2.0, 11.0])
    xo, yo = np.linspace(-3, 3, 9) + 0.0137, np.full(9, -0.071)
    du = ve.displacement_change(y0, t, xo, yo)
    xd = (ve._MinvR @ (ve._Lam @ ve.integral(y0, t).T)).T
    ref = np.array([ve._fields(x, xo, yo)["uz"] for x in xd])
    assert du.shape == ref.shape == (3, 9) and np.isfinite(ref).all() and np.abs(ref).max() > 0
    np.testing.assert_allclose(du, ref, rtol=0, atol=1e-13 * np.abs(ref).max())


def test_stability_check_and_modes_share_one_eigen_decomposition(monkeypatch):
    from test_viscoelastic_ps import _viscous_tank
    calls = []
    eig = np.linalg.eig
    monkeypatch.setattr(np.linalg, "eig", lambda a: (calls.append(1), eig(a))[1])
    ve = _quiet(bemcs.ViscoelasticOperator, _viscous_tank(0.5, 0.5), geometry="planestrain", nu=0.25)
    ve.modes(), ve.check_stability(), ve.relax(ve.initial_state(), [1.0])
    assert len(calls) == 1


def test_condition_test_matches_numpy_cond():
    rng = np.random.default_rng(3)
    for trial in range(120):
        n = int(rng.integers(2, 60))
        U, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        V, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        # condition numbers over 1e5..1e11, every third within 25 % of the limit
        k = 10 ** rng.uniform(5, 11) if trial % 3 else _MODES_COND * 10 ** rng.uniform(-0.1, 0.1)
        sv = np.geomspace(1, 1 / k, n) if trial % 2 else np.r_[np.ones(n - 1), 1 / k]
        T = (U * sv) @ V.conj().T
        assert _cond_below(T, np.linalg.inv(T), _MODES_COND) == (np.linalg.cond(T) < _MODES_COND)
        lo, exact = _norm2_lower(T), np.linalg.norm(T, 2)
        assert 0.97 * exact < lo <= exact * (1 + 1e-12)
