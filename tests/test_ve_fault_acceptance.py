r"""Acceptance of the plane-strain viscoelastic operator with an embedded fault in the lid tank: a box W x D with an
elastic lid of thickness H over a Maxwell (or Burgers) layer, roller walls, clamped base and free top, with a dipping
fault (35 degrees, cos^2 slip taper, optionally with opening) either inside the lid (placement A) or inside the
viscous layer (placement B) or crossing the lid base (placement C: its junction with the interface makes a 35 degree
wedge, where the pressure samples must stay inside their zone). With or without gravity, A must have no growing
eigenvalue (viscoelastic_theory.md 3.5a)."""
import warnings

import numpy as np
import pytest

import bemcs
import test_gravity
from meshes import _els

W, D, H = 8.0, 4.0, 1.0
DIP = np.deg2rad(35.0)
FAULT = {"A": ((W / 2 - 0.35, -0.65), 0.30), "B": ((W / 2, -2.2), 0.70), "C": ((W / 2, -H), 0.80)}  # centre, half length


def _lid_tank_fault(place, kind, h, burgers=False):
    """Mesh of the lid tank (test_gravity._tank) with a fault of placement `place` added."""
    m0, _ = test_gravity._tank(W, D, H, 1.0, 1.0, h)
    e0, nb = m0.els, m0.n_els
    lab0 = np.asarray(m0.labels)
    (cx, cy), a = FAULT[place]
    n_f = max(6, int(round(2 * a / h)))
    F = np.array([cx, cy])[None] + np.linspace(-a, a, n_f + 1)[:, None] * np.array([np.cos(DIP), np.sin(DIP)])[None]
    uu = np.linspace(-1, 1, n_f + 1)
    s = np.cos(0.5 * np.pi * 0.5 * (uu[:-1] + uu[1:])) ** 2
    els = _els(np.r_[e0.x1, F[:-1, 0]], np.r_[e0.y1, F[:-1, 1]], np.r_[e0.x2, F[1:, 0]], np.r_[e0.y2, F[1:, 1]])
    N = nb + n_f
    lab = np.r_[lab0, ["s"] * n_f]
    inter = lab == "f"
    fault = np.r_[np.zeros(nb, bool), np.ones(n_f, bool)]
    bc = np.r_[np.asarray(m0.bc_type).reshape(nb, 2), np.array([["s", "s"]] * n_f)]
    val = np.r_[np.zeros((nb, 2)), np.column_stack([s, 0.4 * s if kind == "opening" else 0 * s])]
    below = (els.y_centers < -H - 1e-9) & ~inter
    vm, vp = inter | below, below & fault  # viscous on the '-' side of the interface and below it; both faces
    rh = {"eta_minus": np.where(vm, 1.0, np.inf), "eta_plus": np.where(vp, 1.0, np.inf)}
    if burgers:
        rh.update(mu_K_minus=np.where(vm, 1.0, np.inf), eta_K_minus=np.where(vm, 0.1, np.inf),
                  mu_K_plus=np.where(vp, 1.0, np.inf), eta_K_plus=np.where(vp, 0.1, np.inf))
    dens = {"rho_minus": np.ones(N), "rho_plus": np.where(inter | fault, 1.0, 0.0)}
    kw = dict(labels=lab, bc_type=bc.astype(str), bc_value=val, mu_minus=1.0, mu_plus=1.0,
              basis={"slip": "hat", "force": "trapezoid"}, rheology=rh, density=dens)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = bemcs.Mesh(els, **kw)
        return bemcs.Mesh(els, connectivity={"force": m.split_force_trapezoids()}, **kw)


@pytest.mark.parametrize("burgers", [False, True], ids=["maxwell", "burgers"])
@pytest.mark.parametrize("g", [0.0, 0.05], ids=["no_gravity", "gravity"])
@pytest.mark.parametrize("kind", ["shear", "opening"])
@pytest.mark.parametrize("place", ["A", "B", "C"])
def test_fault_in_the_lid_tank_has_no_growing_mode(place, kind, g, burgers):
    """h = 0.2: max Re eig <= 1e-8 max |eig| (largest seen 1.4e-9 relative to max |eig| ~ 1e2), and no
    SpuriousGrowthWarning."""
    mesh = _lid_tank_fault(place, kind, 0.2, burgers)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ve = bemcs.ViscoelasticOperator(mesh, geometry="planestrain", nu=0.25, gravity={"g": g} if g else None)
    ev = np.linalg.eigvals(ve.A).real
    assert ev.max() <= 1e-8 * np.abs(ev).max(), ev.max()
    assert not any(issubclass(r.category, bemcs.SpuriousGrowthWarning) for r in rec)
