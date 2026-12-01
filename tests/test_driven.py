"""Bodies driven by a prescribed force or torque, reaction sources and truncated plates
(notes/viscoelastic_theory.md 5.7 and 6.2; tests D6 and D8).

- resultant rows (`driven=`): the rigid motion of the driven elements is an unknown, its resultant given;
- reaction sources: a region held only through displacement rows (the inside of a rigid core) receives
  the transmitted load through a point source whose amplitude is appended to x;
- D6: an elastic shell driven along strike over a Maxwell annulus around a fixed core moves at the
  closed-form Couette drag rate, and has no relaxed state;
- D8: a viscous interface ending at a truncation warns; with clamped plate ends the relaxed plate
  tapers linearly to the ends at every mesh extent (the ends act at leading order).
"""

import warnings

import numpy as np
import pytest

import bemcs
from bemcs import bemAssembly as ba
from meshes import LAYERED_H, _els, layered_mesh

NU = 0.25
R1, R2, R3 = 0.5, 1.0, 1.4  # core, annulus / shell interface, outer (driven) surface


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def _circle(n, r, clockwise):
    th = np.linspace(0, 2 * np.pi, n + 1)[:-1] * (-1 if clockwise else 1)
    x, y = r * np.cos(th), r * np.sin(th)
    return x, y, np.roll(x, -1), np.roll(y, -1)


def _ring(n, eta=None):
    """A fixed core (radius R1, 'u' with its -n side outside), an interface at R2 ('h', equal moduli), and an
    outer surface at R3 ('u', -n side inside: the shell), to be driven. With eta: Maxwell annulus R1 < r < R2."""
    parts = [_circle(n // 2, R1, False), _circle(n, R2, True), _circle(int(1.4 * n), R3, True)]
    nc, ni, no = (len(p[0]) for p in parts)
    x1, y1, x2, y2 = (np.concatenate(v) for v in zip(*parts))
    bc = np.r_[["u"] * nc, ["h"] * ni, ["u"] * no]
    kw = {}
    if eta is not None:
        inf = np.inf
        # the -n side of the core and of the interface is the annulus
        kw["rheology"] = {"eta_minus": np.r_[np.full(nc, eta), np.full(ni, eta), np.full(no, inf)]}
    mesh = bemcs.Mesh(_els(x1, y1, x2, y2), labels=np.where(bc == "h", "f", "s"), bc_type=bc,
                      bc_value=np.zeros(len(bc)), mu_minus=1.0, mu_plus=1.0,
                      basis={"slip": "hat", "force": "hat"}, **kw)
    return mesh, np.arange(nc + ni, nc + ni + no)


# ----------------------------------------------------------------------------
# elastic: resultant rows and reaction sources
# ----------------------------------------------------------------------------


def test_driven_shell_around_a_fixed_core_antiplane():
    """Force F along strike on the outer surface, core fixed: u = F ln(r / R1) / (2 pi mu) between them, so
    the surface moves by F ln(R3 / R1) / (2 pi mu). The load reaches the core through a reaction line force
    (appended to x). Second order: 1.5e-2, 3.7e-3, 9.2e-4 for n = 32, 64, 128."""
    F = 0.3
    errs = []
    for n in (32, 64):
        mesh, outer = _ring(n)
        x, rig = bemcs.solve(mesh, geometry="antiplane", mu=1.0, driven=[{"elements": outer, "force": F}],
                             return_driven=True)
        assert len(x) == mesh.n_columns(geometry="antiplane") + 1 and len(ba.reaction_sources(mesh, geometry="antiplane")) == 1
        exact = F / (2 * np.pi) * np.log(R3 / R1)
        errs.append(abs(rig[0]["translation"] / exact - 1))
    xo, yo = np.array([0.75, 1.2, -0.9]), np.array([0.0, 0.1, 0.3])
    u = bemcs.evaluate_fields(mesh, x, xo, yo, geometry="antiplane", mu=1.0)["uz"]
    np.testing.assert_allclose(u, F / (2 * np.pi) * np.log(np.hypot(xo, yo) / R1), rtol=2e-2)
    assert errs[1] < 5e-3 and errs[1] < errs[0] / 3


def test_rigid_core_turned_by_a_torque_planestrain():
    """A rigid circular core (radius a) in an infinite medium, driven by a torque T, translations held:
    rotation T / (4 pi mu a^2), u_theta = T / (4 pi mu r) outside (1.4e-3 at n = 64)."""
    a, T, n = 1.0, 0.5, 64
    core = _circle(n, a, clockwise=False)  # normal into the core: its -n side is the medium
    mesh = bemcs.Mesh(_els(*core), bc_type=["u"] * n, bc_value=np.zeros((n, 2)), mu_minus=1.0, mu_plus=1.0,
                      basis={"slip": "hat"})
    x, rig = bemcs.solve(mesh, geometry="planestrain", mu=1.0, nu=NU, driven=[{"elements": np.arange(n), "torque": T}],
                         return_driven=True)
    assert rig[0]["translation"] is None
    assert abs(rig[0]["rotation"] / (T / (4 * np.pi * a**2)) - 1) < 3e-3
    th = np.array([0.3, 2.0, 4.1])
    f = bemcs.evaluate_fields(mesh, x, 2 * np.cos(th), 2 * np.sin(th), geometry="planestrain", mu=1.0, nu=NU)
    ut = -f["ux"] * np.sin(th) + f["uy"] * np.cos(th)
    np.testing.assert_allclose(ut, T / (4 * np.pi * 2.0), rtol=3e-3)


@pytest.mark.parametrize("spec, geometry, match", [
    ({"elements": [10], "force": 1.0}, "antiplane", "no displacement condition"),
    ({"elements": [40], "torque": 1.0}, "antiplane", "no torque"),
    ({"elements": [40]}, "antiplane", "give the force"),
    ({"elements": [40], "force": 1.0, "speed": 2.0}, "antiplane", "unknown key"),
    ({"elements": [999], "force": 1.0}, "antiplane", "mesh rows"),
])
def test_driven_input_errors(spec, geometry, match):
    mesh, _ = _ring(16)
    with pytest.raises(ValueError, match=match):
        _quiet(bemcs.solve, mesh, geometry=geometry, mu=1.0, driven=[spec])


def test_driven_groups_must_not_overlap():
    mesh, outer = _ring(16)
    with pytest.raises(ValueError, match="another group"):
        _quiet(bemcs.solve, mesh, geometry="antiplane", mu=1.0,
               driven=[{"elements": outer[:5], "force": 1.0}, {"elements": outer[3:], "force": 1.0}])


def test_driven_elements_must_sample_an_elastic_side():
    mesh, outer = _ring(16, eta=1.0)
    core = np.arange(8)  # the core loop (n // 2 elements): its sampled side is the viscous annulus
    with pytest.raises(NotImplementedError, match="viscous side"):
        _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane", driven=[{"elements": core, "force": 1.0}])


# ----------------------------------------------------------------------------
# D6: driven shell over a Maxwell annulus (circular Couette flow)
# ----------------------------------------------------------------------------


def test_driven_shell_over_a_maxwell_annulus_moves_at_the_couette_rate():
    """A constant force F along strike on an elastic shell (R2 < r < R3) over a Maxwell annulus (R1 < r < R2)
    around a fixed core. The annulus stress F / (2 pi r) is statically determined, so the shell moves at the
    steady drag rate F ln(R2 / R1) / (2 pi eta) from the start, and keeps moving: there is no relaxed state.
    The rate of the uniform interface-traction mode, zero exactly, carries the first-order error of
    interface relaxation rates (as in the inclusion test): +0.023, +0.011 for n = 32, 64."""
    F, eta = 0.3, 1.0
    exact = F * np.log(R2 / R1) / (2 * np.pi * eta)
    top = []
    for n in (32, 64):
        mesh, outer = _ring(n, eta=eta)
        ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane", driven=[{"elements": outer, "force": F}])
        y0 = ve.initial_state()
        rate = ve.rigid_rate(y0)[0]["translation"]
        assert abs(rate / exact - 1) < (3e-2 if n == 32 else 1e-2)
        top.append(np.sort(np.linalg.eigvals(ve.A).real)[-1])
        with pytest.raises(FloatingPointError):
            ve.asymptote(y0)  # no relaxed state
    assert 0 < top[1] < 0.6 * top[0] < 0.02
    # the resultant is an input: its rate drives the state like the prescribed rows
    assert list(ve.inputs["type"][-1:]) == ["force"]
    ss = ve.state_space()
    assert ss.input_labels[-1] == ("force", -1, 0) and ss.B.shape[1] == len(ve.inputs["row"])


# ----------------------------------------------------------------------------
# D8: truncated plates
# ----------------------------------------------------------------------------


def _plate(D, h, L, ends=None, m=4, force_basis="hat"):
    """The layered geometry (one modulus), a Maxwell half-space below the interface, and optionally end
    elements closing the plate at both ends ('t' free or 'u' clamped)."""
    m0 = layered_mesh(D, h, L=L, lopsided=True)
    e0 = m0.els
    typ = m0.bc_type[:, 0]
    x1, y1, x2, y2 = (np.asarray(v, float) for v in (e0.x1, e0.y1, e0.x2, e0.y2))
    if ends is not None:
        z = np.linspace(0, -LAYERED_H, m + 1)
        right, left = max(x1.max(), x2.max()), min(x1.min(), x2.min())
        # right end downward and left end upward: normals out of the plate, -n side inside
        x1, x2 = np.r_[x1, np.full(m, right), np.full(m, left)], np.r_[x2, np.full(m, right), np.full(m, left)]
        y1, y2 = np.r_[y1, z[:-1], z[::-1][:-1]], np.r_[y2, z[1:], z[::-1][1:]]
        typ = np.r_[typ, [ends] * (2 * m)]
    els = _els(x1, y1, x2, y2)
    below = (typ == "s") & (els.y_centers < -LAYERED_H) & (np.abs(els.x_centers) < 1e-9)
    hh = typ == "h"
    kw = dict(labels=np.where(hh, "f", "s"), bc_type=typ,
              bc_value=np.r_[m0.bc_value[:, 0], np.zeros(len(typ) - m0.n_els)], mu_minus=1.0, mu_plus=1.0,
              basis={"slip": "quadratic", "force": force_basis},
              rheology={"eta_minus": np.where(hh | below, 1.0, np.inf), "eta_plus": np.where(below, 1.0, np.inf)})
    mesh = _quiet(bemcs.Mesh, els, **kw)  # force hats: cut at the crossings by default
    if force_basis == "trapezoid":
        mesh = _quiet(bemcs.Mesh, els, connectivity={"force": mesh.split_force_trapezoids()}, **kw)
    return mesh


@pytest.mark.parametrize("ends, warns", [(None, True), ("t", False), ("u", False)])
def test_viscous_interface_ending_at_a_truncation_warns(ends, warns):
    mesh = _plate(1.63, 0.1, 10.0, ends)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        bemcs.ViscoelasticOperator(mesh, geometry="antiplane")
    assert any(issubclass(w.category, bemcs.TruncatedPlateWarning) for w in rec) == warns


def test_clamped_plate_ends_act_at_leading_order():
    """A fault cutting an elastic plate over a Maxwell half-space, plate ends clamped. After relaxation the
    base carries no shear, so the plate halves, which would offset rigidly by +-s(H)/2 with free ends,
    taper linearly to the clamped ends: u(L/2) / u(4) = 0.655, 0.637 and u(3L/4) / u(4) = 0.418, 0.425 for
    L = 30, 60. The end condition changes the answer at leading order at every mesh extent."""
    ratios = []
    # OPEN (notes/tasks.md section 0, junction family): where the interface ends at a clamped end wall over the viscous
    # half-space, force hats give a growing mode (rate 0.18-0.22, at any end refinement); trapezoids are stable on
    # this coarse mesh only (refined ends, h_max = 1 / 0.5: rates 0.023 / 0.077). Kept on trapezoids until the
    # junction is treated.
    for L in (30.0, 60.0):
        ve = _quiet(bemcs.ViscoelasticOperator, _plate(1.63, 0.1, L, "u", force_basis="trapezoid"), geometry="antiplane")
        xs = np.array([4.0, L / 2, 3 * L / 4])
        yo = np.full_like(xs, -1e-9)
        u = ve.elastic_displacement(xs, yo) + ve.relaxed_displacement_change(ve.initial_state(), xs, yo)
        ratios.append(u[1:] / u[0])
    np.testing.assert_allclose(ratios[0], ratios[1], atol=0.03)
    assert 0.55 < ratios[1][0] < 0.75 and 0.35 < ratios[1][1] < 0.5


@pytest.mark.parametrize("ends, warns", [("u", True), ("t", False)])
def test_interface_ending_on_a_clamped_tip_warns(ends, warns):
    """An interface ending exactly on the open tip of a clamped end wall (inside the Maxwell half-space): the
    operator can grow there (force hats: 0.19 at every refinement; notes/tasks.md section 0), so it warns."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        bemcs.ViscoelasticOperator(_plate(1.63, 0.1, 10.0, ends), geometry="antiplane")
    assert any(issubclass(w.category, bemcs.ClampedTipWarning) for w in rec) == warns
