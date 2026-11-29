"""Plane-strain viscoelastic operator (viscoelastic_theory.md section 3, stage 5): compressible elastic part,
incompressible viscous flow, pressure states and the pressure layer.

- circular Maxwell and Burgers inclusions under remote stress: the uniform interior stress against the
  correspondence principle with the bulk modulus held fixed (Muskhelishvili inclusion with kappa_i(s) from
  nu_i(s), Talbot inversion), for the traction and pressure states.
"""

import warnings

import mpmath as mp
import numpy as np
import pytest

import bemcs
from meshes import inclusion_mesh

NU, MU_I, MU_M = 0.27, 3.0, 1.0
S_INF = np.array([0.4, -0.1, 0.25])


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def _interior(t, mu_tilde):
    """Interior stress (sxx, syy, sxy, szz) at t after a step remote stress, inclusion modulus mu_tilde(s), fixed
    bulk modulus, elastic matrix."""
    km = 3 - 4 * NU
    K_i = MU_I * 2 * (1 + NU) / (3 * (1 - 2 * NU))

    def F(s, which):
        mut = mu_tilde(s)
        nut = (3 * K_i - 2 * mut) / (2 * (3 * K_i + mut))
        kt = 3 - 4 * nut
        Rm = mut * (km + 1) / (2 * mut + MU_M * (kt - 1))
        Rd = mut * (km + 1) / (MU_M + km * mut)
        m, d = Rm * (S_INF[0] + S_INF[1]) / 2, Rd * (S_INF[0] - S_INF[1]) / 2
        return {"sxx": m + d, "syy": m - d, "sxy": Rd * S_INF[2], "szz": nut * 2 * m}[which] / s
    with mp.workdps(15):
        return np.array([float(mp.invertlaplace(lambda s: F(s, k), t, method="talbot"))
                         for k in ("sxx", "syy", "sxy", "szz")])


def _errors(n, rheology, mu_tilde, times):
    m0 = inclusion_mesh(n, MU_I)
    mesh = bemcs.Mesh(m0.els, bc_type=m0.bc_type, mu_minus=MU_I, mu_plus=MU_M, basis={"force": "trapezoid"},
                      rheology=rheology)
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="planestrain", nu=NU)
    bg = bemcs.uniform_background(tuple(S_INF), geometry="planestrain", nu=NU, mu_medium=MU_M)
    y0 = ve.initial_state(background=bg)
    e = ve.state_info["element"]
    nx, ny = mesh.els.x_normals[e], mesh.els.y_normals[e]
    out = []
    for t, y in zip(times, ve.relax(y0, times)):
        r = _interior(t, mu_tilde)
        ref = np.column_stack([r[0] * nx + r[2] * ny, r[2] * nx + r[1] * ny])
        p = (r[0] + r[1] + r[3]) / 3
        out.append((np.abs(y[ve.traction].reshape(-1, 2) - ref).max() / np.abs(ref).max(),
                    np.abs(y[ve.pressure] - p).max() / abs(p)))
    return np.array(out)


def test_maxwell_inclusion_relaxes_like_the_correspondence_solution():
    """Maxwell inclusion (mu = 3, eta = 1) in an elastic matrix: tractions and pressures follow the reference
    through the relaxation, first order in h (relative to the largest value: traction 2.2e-2 then 1.1e-2,
    pressure 4e-2 then 2e-2)."""
    times = [0.1, 0.3, 1.0, 3.0]
    mt = lambda s: MU_I * s / (s + MU_I)  # noqa: E731
    e48, e96 = (_errors(n, {"eta_minus": 1.0}, mt, times) for n in (48, 96))
    assert e96[:, 0].max() < 1.5e-2 and e96[:, 1].max() < 3e-2
    assert (e96.max(axis=0) < 0.65 * e48.max(axis=0)).all()


def test_burgers_inclusion_relaxes_like_the_correspondence_solution():
    times = [0.2, 1.0, 4.0]
    mt = lambda s: 1 / (1 / MU_I + 1 / s + 1 / (2.0 + 0.5 * s))  # noqa: E731
    e48 = _errors(48, {"eta_minus": 1.0, "mu_K_minus": 2.0, "eta_K_minus": 0.5}, mt, times)
    assert e48[:, 0].max() < 2.5e-2 and e48[:, 1].max() < 2e-2  # 1.7e-2, 1.5e-2


def test_plane_strain_needs_nu():
    m0 = inclusion_mesh(24, MU_I)
    mesh = bemcs.Mesh(m0.els, bc_type=m0.bc_type, mu_minus=MU_I, mu_plus=MU_M, basis={"force": "trapezoid"},
                      rheology={"eta_minus": 1.0})
    with pytest.raises(ValueError, match="needs nu"):
        bemcs.ViscoelasticOperator(mesh, geometry="planestrain")
