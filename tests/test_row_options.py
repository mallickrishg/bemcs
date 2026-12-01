"""The force basis and row rule options of `solve` and the viscoelastic operators (user decision 2026-12-01):

- trapezoids with centre collocation (h_rows=None resolves to "point"; "mean" / "all" raise);
- quadratic force hats with centre collocation (h_rows="point", t_rows="point": first order at kinks and junctions,
  `PointRowsWarning`);
- quadratic force hats with element-mean rows: "mean" (the default, means within MEAN_REACH of a singular node and
  centre rows on straight runs) or "all" (every row a mean).

Stiff inclusion mu_i / mu_m = 100 (notes/quadratic_forces_theory.md Q.3, review M1): hats with point rows are first order and
contrast-amplified; mean rows are second order.
"""

import warnings

import numpy as np
import pytest

import bemcs
from meshes import INCLUSION_A as A, INCLUSION_MU_M as MU_M, INCLUSION_NU as NU
from meshes import INCLUSION_STRESS as STRESS, inclusion_mesh
from reference_solutions import inclusion_stress_closed_form
from test_ve_density_jump import G, NU as NU_T, _surface, _tank

MU_I = 100.0


def _centre_stress_error(n, force_basis, **rows):
    mesh = inclusion_mesh(n, MU_I, force_basis=force_basis)
    bg = bemcs.uniform_background(STRESS, geometry="planestrain", mu=1.0, nu=NU, mu_medium=MU_M)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = bemcs.solve(mesh, geometry="planestrain", mu=1.0, nu=NU, background=bg, **rows)
        f = bemcs.evaluate_fields(mesh, x, np.array([0.0]), np.array([0.0]), geometry="planestrain", mu=1.0, nu=NU,
                                  mu_field=lambda x_, y_: np.where(np.hypot(x_, y_) < A, MU_I, MU_M), background=bg)
    exact = inclusion_stress_closed_form(STRESS, MU_M, MU_I, NU)
    got = np.array([f[k][0] for k in ("sxx", "syy", "sxy")])
    return np.abs(got - exact).max() / np.abs(exact).max()


def test_trapezoids_take_centre_rows_only():
    mesh = inclusion_mesh(32, 4.0, force_basis="trapezoid")
    kw = dict(geometry="planestrain", mu=1.0, nu=NU)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x0 = bemcs.solve(mesh, **kw)
        x1 = bemcs.solve(mesh, h_rows="point", **kw)
    np.testing.assert_array_equal(x0, x1)
    for rule in ("mean", "all"):
        with pytest.raises(ValueError, match="needs the force hats"):
            bemcs.solve(mesh, h_rows=rule, **kw)


def test_point_rows_on_hats_warn_near_kinks_and_default_rows_do_not():
    mesh = inclusion_mesh(32, 4.0)
    kw = dict(geometry="planestrain", mu=1.0, nu=NU)
    with pytest.warns(bemcs.PointRowsWarning, match="h_rows"):
        bemcs.solve(mesh, h_rows="point", **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error", bemcs.PointRowsWarning)
        bemcs.solve(mesh, **kw)
        bemcs.solve(mesh, h_rows="all", **kw)


@pytest.mark.parametrize("rule", ["sideways", "Mean"])
def test_unknown_row_rules_raise(rule):
    with pytest.raises(ValueError, match="must be"):
        bemcs.solve(inclusion_mesh(16, 4.0), geometry="planestrain", mu=1.0, nu=NU, h_rows=rule)


def test_the_three_force_options_on_a_stiff_inclusion():
    """Centre stress, measured (n = 64 / 128 / 256): trapezoids 2.8e-1 / 1.7e-1 / 8.9e-2 (first order); hats with point
    rows 3.4e-1 / 1.7e-1 / 8.5e-2 (first order); hats with mean rows ("mean" = "all" here: every element is near a
    kink) 7.8e-2 / 1.9e-2 / 4.7e-3 (second order)."""
    e = {key: [_centre_stress_error(n, fb, **rows) for n in (64, 128)]
         for key, fb, rows in (("trap", "trapezoid", {}), ("point", "hat", {"h_rows": "point"}),
                               ("mean", "hat", {}), ("all", "hat", {"h_rows": "all"}))}
    assert e["mean"][0] / e["mean"][1] > 3.5  # second order
    assert e["point"][0] / e["point"][1] < 2.5 and e["trap"][0] / e["trap"][1] < 2.5  # first order
    assert e["mean"][1] < e["point"][1] / 5 and e["mean"][1] < e["trap"][1] / 5
    np.testing.assert_allclose(e["all"], e["mean"], rtol=1e-10)


@pytest.mark.parametrize("rows", [dict(h_rows="point", t_rows="point"), dict(h_rows="all", t_rows="all")])
def test_plane_strain_ve_with_gravity_takes_the_row_options(rows):
    """Two-Maxwell-layer tank with a density step (test_ve_density_jump): every rule gives a stable operator and the
    relaxed surface of the default rows to a fraction of a per cent at h = 0.25 (straight interface, corners at the
    walls)."""
    mesh = _tank(0.25, 1.0, 1.2, lid_viscous=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = bemcs.ViscoelasticOperator(mesh, geometry="planestrain", nu=NU_T, gravity={"g": G})
        ve = bemcs.ViscoelasticOperator(mesh, geometry="planestrain", nu=NU_T, gravity={"g": G}, **rows)
    assert np.linalg.eigvals(ve.A).real.max() < 1e-8
    t = np.array([0.0, 200.0])
    u0, u1 = _surface(ref, t), _surface(ve, t)
    assert np.abs(u1 - u0).max() < 5e-3 * np.abs(u0).max()
    if rows["h_rows"] == "point":
        with pytest.warns(bemcs.PointRowsWarning):
            bemcs.ViscoelasticOperator(mesh, geometry="planestrain", nu=NU_T, gravity={"g": G}, **rows)


def test_plane_strain_ve_on_trapezoids():
    mesh = _tank(0.25, 1.0, 1.2, lid_viscous=True)
    mesh = bemcs.Mesh(mesh.els, labels=mesh.labels, bc_type=mesh.bc_type, bc_value=mesh.bc_value,
                      mu_minus=mesh.mu_minus, mu_plus=mesh.mu_plus, basis={"slip": "hat", "force": "trapezoid"},
                      rheology=mesh.rheology, density=mesh.density)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ve = bemcs.ViscoelasticOperator(mesh, geometry="planestrain", nu=NU_T, gravity={"g": G})
        with pytest.raises(ValueError, match="needs the force hats"):
            bemcs.ViscoelasticOperator(mesh, geometry="planestrain", nu=NU_T, gravity={"g": G}, h_rows="mean")
    assert np.isfinite(ve.A).all()


def test_antiplane_ve_takes_the_row_options():
    """Maxwell inclusion (antiplane): "all" equals the default on a closed loop (every element is near a kink); point
    rows give a stable operator with a slightly different spectrum and warn."""
    from meshes import INCLUSION_MU_M as MU_M_AP
    m0 = inclusion_mesh(48, 3.0)
    mesh = bemcs.Mesh(m0.els, bc_type=m0.bc_type, mu_minus=3.0, mu_plus=MU_M_AP, basis={"force": "hat"},
                      rheology={"eta_minus": np.full(48, 1.0)})
    spec = {}
    for key, rows in (("mean", {}), ("all", {"h_rows": "all"}), ("point", {"h_rows": "point"})):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ve = bemcs.ViscoelasticOperator(mesh, geometry="antiplane", **rows)
        assert any(issubclass(x.category, bemcs.PointRowsWarning) for x in w) == (key == "point")
        spec[key] = np.sort(np.linalg.eigvals(ve.A).real)
    np.testing.assert_allclose(spec["all"], spec["mean"], rtol=1e-9, atol=1e-12)
    assert spec["point"].max() < 1e-8 and not np.allclose(spec["point"], spec["mean"], rtol=1e-4)
