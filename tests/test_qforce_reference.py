"""Line-force kernels against the independent adaptive-quadrature reference
(tests/reference_qforce.py), close to the nodes and on the element.

Part 1 checks the reference itself against the existing closed-form linear/constant
kernels. Part 2 (quadratic) runs once the package exposes basis="quadratic" in
get_force_kernels; it is skipped before that.
"""

import warnings

import numpy as np
import pytest

import bemcs
import reference_qforce as R

MU, NU = 1.3, 0.3
W = 1.0
ANGLES = [0.0, np.pi / 6, -0.7]
ANTIPLANE_SIGN = -1.0  # package antiplane force = - physical body force (measured 2026-11-30)


def _element(theta):
    els = bemcs.initialize_els()
    els.x1, els.y1 = np.array([0.0]), np.array([0.0])
    els.x2, els.y2 = np.array([2 * W * np.cos(theta)]), np.array([2 * W * np.sin(theta)])
    bemcs.standardize_els_geometry(els, reorder=False)
    return els, (els.x_centers[0], els.y_centers[0], W, theta)


def _points(el):
    """Observation points in local (s, d): near both nodes at 1e-6..1e-3 L, on the element, far."""
    L = 2 * W
    pts = []
    for eps in (1e-6, 1e-5, 1e-4, 1e-3):
        for sg in (-1, 1):
            pts += [(W + eps * L, 0.0), (W - eps * L, sg * 0.5 * eps * L), (W, sg * eps * L),
                    (-W - 0.3 * eps * L, sg * eps * L), (-W + eps * L, sg * eps * L)]
    pts += [(0.3, 1e-9), (0.3, -1e-9), (-0.55, 1e-7), (0.3, 0.5), (2.5, -1.0), (0.0, 3.0)]
    pts = np.array(pts)
    t, n = R._frame(el[3])
    return (pts, el[0] + pts[:, 0] * t[0] + pts[:, 1] * n[0],
            el[1] + pts[:, 0] * t[1] + pts[:, 1] * n[1])


def _rel(got, want):
    return (np.abs(got - want).max(axis=0) / np.abs(want).max(axis=0)).max()


def _check_planestrain(basis, shapes, theta, use_numba, tol):
    els, el = _element(theta)
    _, xo, yo = _points(el)
    U, S, _ = bemcs.get_force_kernels(xo, yo, els, geometry="planestrain", mu=MU, nu=NU,
                                      basis=basis, use_numba=use_numba)
    for j, sh in enumerate(shapes):
        dens = lambda s, sh=sh: sh(s, W)  # noqa: E731
        for l in range(2):
            want = R.planestrain_line_force(el, xo, yo, dens if l == 0 else None,
                                            dens if l == 1 else None, MU, NU)
            got = np.concatenate([U[:, j, :, l].T, S[:, j, :, l].T])
            assert _rel(got, want) < tol, (basis, j, l)


def _check_antiplane(basis, shapes, theta, use_numba, tol):
    els, el = _element(theta)
    _, xo, yo = _points(el)
    U, S, _ = bemcs.get_force_kernels(xo, yo, els, geometry="antiplane", mu=MU, basis=basis,
                                      use_numba=use_numba)
    for j, sh in enumerate(shapes):
        want = ANTIPLANE_SIGN * R.antiplane_line_force(el, xo, yo, lambda s, sh=sh: sh(s, W), MU)
        got = np.concatenate([U[:, j, :].T, S[:, j, :].T])
        assert _rel(got, want) < tol, (basis, j)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


# ---------------------------------------------------------------------------
# part 1: the reference against the existing linear and constant kernels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theta", ANGLES)
@pytest.mark.parametrize("basis", ["linear", "constant"])
@pytest.mark.slow
def test_reference_matches_linear_planestrain(theta, basis):
    _check_planestrain(basis, R.RAMPS if basis == "linear" else [R.CONSTANT], theta, False, 1e-7)


@pytest.mark.parametrize("theta", ANGLES)
@pytest.mark.parametrize("basis", ["linear", "constant"])
def test_reference_matches_linear_antiplane(theta, basis):
    _check_antiplane(basis, R.RAMPS if basis == "linear" else [R.CONSTANT], theta, False, 1e-7)


def test_reference_point_force_equilibrium():
    th = np.linspace(0, 2 * np.pi, 2001)[:-1]
    r = 0.7
    for F in ((1.0, 0.0), (0.0, 1.0)):
        f = R.kelvin_point(r * np.cos(th), r * np.sin(th), *F, MU, NU)
        tx = f[2] * np.cos(th) + f[4] * np.sin(th)
        ty = f[4] * np.cos(th) + f[3] * np.sin(th)
        np.testing.assert_allclose([tx.mean() * 2 * np.pi * r, ty.mean() * 2 * np.pi * r],
                                   [-F[0], -F[1]], atol=1e-12)


# ---------------------------------------------------------------------------
# part 2: quadratic force kernels (skipped until basis="quadratic" exists)
# ---------------------------------------------------------------------------


def _has_quadratic():
    els, _ = _element(0.0)
    try:
        bemcs.get_force_kernels(np.array([0.0]), np.array([2.0]), els, geometry="antiplane",
                                mu=1.0, basis="quadratic", use_numba=False)
    except Exception:
        return False
    return True


needs_quadratic = pytest.mark.skipif(not _has_quadratic(), reason="no quadratic force basis yet")

# Node layout of the package's quadratic force element: values at x1 (s = -w), midpoint, x2
# (force_quadratic module docstring, lead commit 6f8f290).
QUADRATIC_SHAPES = R.QUAD_ENDS


@needs_quadratic
@pytest.mark.parametrize("theta", ANGLES)
@pytest.mark.slow
def test_quadratic_planestrain_matches_reference(theta):
    _check_planestrain("quadratic", QUADRATIC_SHAPES, theta, False, 1e-7)


@needs_quadratic
@pytest.mark.parametrize("theta", ANGLES)
def test_quadratic_antiplane_matches_reference(theta):
    _check_antiplane("quadratic", QUADRATIC_SHAPES, theta, False, 1e-7)


@needs_quadratic
@pytest.mark.numba
@pytest.mark.parametrize("geometry", ["planestrain", "antiplane"])
def test_quadratic_numba_matches_numpy(geometry):
    els, el = _element(np.pi / 6)
    _, xo, yo = _points(el)
    kw = dict(geometry=geometry, mu=MU, basis="quadratic")
    if geometry == "planestrain":
        kw["nu"] = NU
    a = bemcs.get_force_kernels(xo, yo, els, use_numba=False, **kw)
    b = bemcs.get_force_kernels(xo, yo, els, use_numba=True, **kw)
    for x, y in zip(a[:2], b[:2]):
        np.testing.assert_allclose(y, x, rtol=1e-13, atol=1e-13 * np.abs(x).max())


@needs_quadratic
@pytest.mark.parametrize("theta", ANGLES)
def test_quadratic_sums_to_linear_and_constant(theta):
    """Sum of the three shapes = constant; node-weighted sums reproduce the linear ramps."""
    els, el = _element(theta)
    _, xo, yo = _points(el)
    for geometry, kw in (("planestrain", {"nu": NU}), ("antiplane", {})):
        q = bemcs.get_force_kernels(xo, yo, els, geometry=geometry, mu=MU, basis="quadratic",
                                    use_numba=False, **kw)
        lin = bemcs.get_force_kernels(xo, yo, els, geometry=geometry, mu=MU, basis="linear",
                                      use_numba=False, **kw)
        z = np.array([-1.0, 0.0, 1.0])  # QUADRATIC_SHAPES nodes in s/w
        for A, B in zip(q[:2], lin[:2]):
            const = A.sum(axis=1)
            np.testing.assert_allclose(const, B.sum(axis=1), rtol=1e-9, atol=1e-11 * np.abs(B).max())
            ramp0 = np.tensordot((1 + z) / 2, A, axes=([0], [1]))
            np.testing.assert_allclose(ramp0, B[:, 0], rtol=1e-9, atol=1e-11 * np.abs(B).max())


@needs_quadratic
@pytest.mark.parametrize("s", [-0.9, -0.2, 0.0, 0.6])
def test_quadratic_traction_jump_and_equilibrium(s):
    """t(+) - t(-) = -F(s) on the element; div(sigma) = 0 off it (plane strain)."""
    theta = 0.4
    els, el = _element(theta)
    t, n = R._frame(theta)
    coef = np.array([[0.7, -1.1], [0.2, 0.5], [-0.4, 0.9]])  # (node, direction t/n)

    def field(x, y):
        U, S, _ = bemcs.get_force_kernels(np.asarray(x), np.asarray(y), els, geometry="planestrain",
                                          mu=MU, nu=NU, basis="quadratic", use_numba=False)
        u = np.einsum("ojcl,jl->co", U, coef)
        sg = np.einsum("ojcl,jl->co", S, coef)
        return np.concatenate([u, sg])

    Ft = sum(coef[k, 0] * QUADRATIC_SHAPES[k](s, W) for k in range(3))
    Fn = sum(coef[k, 1] * QUADRATIC_SHAPES[k](s, W) for k in range(3))
    jump = R.traction_jump_planestrain(field, el, s, h=1e-9)
    np.testing.assert_allclose(jump, -(Ft * t + Fn * n), atol=1e-6)
    xo = np.array([el[0] + 0.3 * n[0], el[0] + 1.5 * t[0] - 0.2 * n[0]])
    yo = np.array([el[1] + 0.3 * n[1], el[1] + 1.5 * t[1] - 0.2 * n[1]])
    np.testing.assert_allclose(R.divergence_planestrain(field, xo, yo, h=1e-3), 0, atol=1e-7)
    np.testing.assert_allclose(R.strain_compatibility_planestrain(field, xo, yo, MU, NU), 0, atol=1e-7)
