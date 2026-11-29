"""Closed traction-only loops (a cavity in an infinite medium): slip elements alone (a double layer)
cannot carry a net force or torque, so `solve` adds point sources inside the loop
(`completion_sources`) and warns (`NetLoadWarning`). Self-equilibrated loads need no source."""
import warnings

import numpy as np
import pytest

import bemcs
from bemcs import bemAssembly as ba
from meshes import _els

NU = 0.25


def _hole(n):
    th = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    x1, y1 = np.cos(th), np.sin(th)
    return _els(x1, y1, np.roll(x1, -1), np.roll(y1, -1))


def _mesh(els, value):
    n = len(els.x_centers)
    return bemcs.Mesh(els, bc_type=["t"] * n, bc_value=value, mu_minus=1.0, mu_plus=1.0, basis={"slip": "hat"})


def _ring(r, m=400):
    th = (np.arange(m) + 0.5) * 2 * np.pi / m
    return r * np.cos(th), r * np.sin(th), np.cos(th), np.sin(th), 2 * np.pi * r / m


def _outward(els):
    return np.sign(np.mean(els.x_normals * els.x_centers + els.y_normals * els.y_centers))


def test_antiplane_cavity_with_a_net_force():
    """Uniform wall traction t on a hole of radius a: u = (t a / mu) ln r (with the sign of the normals);
    the slip-only solve has no solution (residual 1), the completed one converges."""
    errs = []
    for n in (64, 128):
        els = _hole(n)
        mesh = _mesh(els, np.ones(n))
        with pytest.warns(bemcs.NetLoadWarning):
            x = bemcs.solve(mesh, geometry="antiplane", mu=1.0)
        X, Y, *_ = _ring(2.0)
        f = bemcs.evaluate_fields(mesh, x, X, Y, geometry="antiplane", mu=1.0, mu_field=1.0)
        s = _outward(els)
        ex_x, ex_y = X / (4 * s), Y / (4 * s)
        errs.append(max(np.abs(f["sxz"] - ex_x).max(), np.abs(f["syz"] - ex_y).max()) / np.abs(ex_x).max())
    assert errs[1] < 1e-3 and errs[1] < errs[0] / 2


def test_planestrain_cavity_with_a_net_torque():
    """Uniform tangential wall traction: sigma_rt = tau a^2 / r^2 outside. Without the point rotation
    the solve reported a 1e-12 residual and gave zero stress outside."""
    n = 128
    els = _hole(n)
    mesh = _mesh(els, np.column_stack([-els.y_normals, els.x_normals]))
    with pytest.warns(bemcs.NetLoadWarning):
        x = bemcs.solve(mesh, geometry="planestrain", mu=1.0, nu=NU)
    X, Y, c, s, _ = _ring(2.0)
    f = bemcs.evaluate_fields(mesh, x, X, Y, geometry="planestrain", mu=1.0, nu=NU, mu_field=1.0)
    srt = 0.25
    ex = {"sxx": -2 * srt * s * c, "syy": 2 * srt * s * c, "sxy": srt * (c * c - s * s)}
    err = max(np.abs(f[k] - ex[k]).max() for k in ex) / max(np.abs(ex[k]).max() for k in ex)
    assert err < 1e-3


def test_planestrain_cavity_with_a_net_force_is_in_equilibrium():
    """Uniform x-traction on the wall: the force through a circle around the cavity equals the net wall
    load (a double layer alone transmits none)."""
    n = 128
    els = _hole(n)
    mesh = _mesh(els, np.column_stack([np.ones(n), np.zeros(n)]))
    with pytest.warns(bemcs.NetLoadWarning):
        x = bemcs.solve(mesh, geometry="planestrain", mu=1.0, nu=NU)
    X, Y, cx, cy, ds = _ring(2.0)
    f = bemcs.evaluate_fields(mesh, x, X, Y, geometry="planestrain", mu=1.0, nu=NU, mu_field=1.0)
    Fx = np.sum((f["sxx"] * cx + f["sxy"] * cy) * ds)
    Fy = np.sum((f["sxy"] * cx + f["syy"] * cy) * ds)
    F_wall = np.sum(np.hypot(els.x2 - els.x1, els.y2 - els.y1))
    assert abs(_outward(els) * Fx / F_wall - 1) < 1e-3
    assert abs(Fy / F_wall) < 1e-3


@pytest.mark.parametrize("geometry", ["antiplane", "planestrain"])
def test_self_equilibrated_cavity_loads_need_no_source(geometry):
    n = 64
    els = _hole(n)
    th = np.arctan2(els.y_centers, els.x_centers)
    if geometry == "antiplane":
        value = np.cos(2 * th)
    else:
        value = np.column_stack([np.cos(2 * th) * els.x_normals, np.cos(2 * th) * els.y_normals])
    mesh = _mesh(els, value)
    assert ba.completion_sources(mesh, geometry=geometry, mu=1.0, nu=NU) == []
    with warnings.catch_warnings():
        warnings.simplefilter("error", bemcs.NetLoadWarning)
        warnings.simplefilter("error", bemcs.InconsistentSystemWarning)
        bemcs.solve(mesh, geometry=geometry, mu=1.0, nu=NU)


def test_completion_source_lies_inside_a_non_convex_cavity():
    """An L-shaped cavity, whose centroid is outside it: the source is placed inside."""
    xv = np.array([0.0, 2.0, 2.0, 0.4, 0.4, 0.0])
    yv = np.array([0.0, 0.0, 0.4, 0.4, 2.0, 2.0])
    # a thin L: the area centroid (0.66, 0.66) falls outside
    xs, ys = ba._interior_point(xv, yv)
    assert bemcs.inpolygon(np.array([xs]), np.array([ys]), xv, yv)[0]


def test_inconsistent_least_squares_warns():
    A = np.array([[1.0, 0.0], [0.0, 0.0]])
    with pytest.warns(bemcs.InconsistentSystemWarning):
        ba._linear_solve(A, np.array([1.0, 1.0]), "auto", stacklevel=1)


def test_viscoelastic_operator_warns_about_a_net_load():
    """The operator adds no completion sources: a net load on a closed traction loop warns."""
    n = 48
    els = _hole(n)
    mesh = bemcs.Mesh(els, bc_type=["t"] * n, bc_value=np.ones(n), mu_minus=1.0, mu_plus=1.0,
                      basis={"slip": "hat"}, rheology={"eta_minus": 1.0, "eta_plus": 1.0})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ve = bemcs.ViscoelasticOperator(mesh)
    with pytest.warns(bemcs.NetLoadWarning):
        ve.initial_state()
