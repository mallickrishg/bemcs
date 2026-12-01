"""Domains inferred from the mesh (notes/viscoelastic_theory.md section 6.2, tests D1 to D4).

- D1: `mesh.domain()` classifies pieces, regions, bodies and rigid-body null modes;
- D2: gauge rows for free bodies: a well-conditioned bordered system whose solution equals the
  least-squares one up to a rigid motion;
- D3: the compatibility of the data (net loads; cavities are in `test_cavity_completion.py`);
- D4: the viscoelastic operator of a free Maxwell disk does not depend on the gauge.
"""

import warnings

import numpy as np
import pytest

import bemcs
from bemcs import bemAssembly as ba
from meshes import _els, inclusion_mesh, layered_mesh

NU = 0.25
N_RIGID = {"antiplane": 1, "planestrain": 3}


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def _circle(n, r=1.0, clockwise=True, centre=(0.0, 0.0)):
    th = np.linspace(0, 2 * np.pi, n + 1)[:-1] * (-1 if clockwise else 1)
    x, y = centre[0] + r * np.cos(th), centre[1] + r * np.sin(th)
    return x, y, np.roll(x, -1), np.roll(y, -1)


def _box(m=8, clockwise=True):
    corners = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]])
    if not clockwise:
        corners = corners[::-1]
    p = np.concatenate([corners[k] + np.linspace(0, 1, m + 1)[:-1, None] * (corners[(k + 1) % 4] - corners[k])
                        for k in range(4)])
    q = np.roll(p, -1, axis=0)
    return p[:, 0], p[:, 1], q[:, 0], q[:, 1]


def _line(x0, y0, x1, y1, m):
    t = np.linspace(0, 1, m + 1)
    x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
    return x[:-1], y[:-1], x[1:], y[1:]


def _mesh(parts, bcs, labels=None, **kw):
    x1, y1, x2, y2 = (np.concatenate(v) for v in zip(*parts))
    bc = np.concatenate([[b] * len(p[0]) for p, b in zip(parts, bcs)])
    if labels is None:
        labels = np.where(bc == "h", "f", "s")
    return bemcs.Mesh(_els(x1, y1, x2, y2), labels=labels, bc_type=bc, bc_value=np.zeros(len(bc)),
                      mu_minus=1.0, mu_plus=1.0, **kw)


# ----------------------------------------------------------------------------
# D1: classification
# ----------------------------------------------------------------------------


def _summary(d):
    return (d.n_pieces, len(d.regions), sum(r.bounded for r in d.regions), len(d.bodies), d.n_modes)


CASES = {
    # name: (builder, (pieces, regions, bounded regions, bodies), null modes per rigid-body count)
    "fault in a full space": (lambda: _mesh([_line(-1, 0, 1, 0, 10)], ["s"]), (1, 1, 0, 1), 0),
    "truncated half-space (fault crossing an interface)": (lambda: layered_mesh(1.63, 0.1, L=30.0), (1, 1, 0, 1), 0),
    "clamped box (u, inside sampled)": (lambda: _mesh([_box()], ["u"]), (1, 2, 1, 2), 0),
    "free disk": (lambda: _mesh([_circle(24)], ["t"]), (1, 2, 1, 2), 1),
    "annulus (two free loops)": (lambda: _mesh([_circle(24), _circle(16, 0.5)], ["t", "t"]), (2, 3, 2, 3), 2),
    "inclusion (h)": (lambda: inclusion_mesh(24, 3.0), (1, 2, 1, 1), 0),
    "free box cut by an interface": (lambda: _mesh([_box(), _line(-1, 0, 1, 0, 8)], ["t", "h"]), (1, 3, 2, 2), 1),
    "free disk with a fault inside": (lambda: _mesh([_circle(24), _line(-0.5, 0, 0.5, 0, 6)], ["t", "s"]),
                                      (2, 2, 1, 2), 1),
}


@pytest.mark.parametrize("geometry", ["antiplane", "planestrain"])
@pytest.mark.parametrize("name", list(CASES))
def test_classification(name, geometry):
    build, counts, per_rigid = CASES[name]
    mesh = _quiet(build)
    d = mesh.domain(geometry=geometry)
    assert _summary(d) == counts + (per_rigid * N_RIGID[geometry],)
    assert sum(not r.bounded for r in d.regions) == 1
    assert "null mode" in str(d)


def test_displacement_condition_pins_the_side_it_is_sampled_on():
    """'u' rows sample the -n side: a clockwise loop (normal out) pins the inside, a counter-clockwise loop
    pins the outside and leaves the inside free in the representation. With side=+1 it is the other way."""
    cw, ccw = _mesh([_circle(24)], ["u"]), _mesh([_circle(24, clockwise=False)], ["u"])
    assert cw.domain(geometry="antiplane").n_modes == 0
    assert ccw.domain(geometry="antiplane").n_modes == 1
    assert cw.domain(geometry="antiplane", side=1).n_modes == 1
    assert ccw.domain(geometry="antiplane", side=1).n_modes == 0


def test_partial_pins_leave_the_remaining_rigid_modes():
    """Plane strain: a normal-displacement roller on two opposite elements of a free disk removes one
    translation and the rotation is still free, so two modes remain; three non-concurrent normal pins
    remove all three."""
    n = 24
    x1, y1, x2, y2 = _circle(n)
    bc = np.array([["t", "t"]] * n, dtype=object)
    for e in (0, n // 2):  # two opposite elements, normal (radial) displacement held
        bc[e] = ["t_local", "u_local"]
    mesh = bemcs.Mesh(_els(x1, y1, x2, y2), labels="slip", bc_type=bc.astype(str), bc_value=np.zeros((n, 2)),
                      mu_minus=1.0, mu_plus=1.0)
    assert mesh.domain(geometry="planestrain").n_modes == 2  # tangential translation and rotation
    for e in (n // 4,):
        bc[e] = ["u_local", "u_local"]  # held in both directions
    mesh = bemcs.Mesh(_els(x1, y1, x2, y2), labels="slip", bc_type=bc.astype(str), bc_value=np.zeros((n, 2)),
                      mu_minus=1.0, mu_plus=1.0)
    assert mesh.domain(geometry="planestrain").n_modes == 0


def test_crossing_elements_without_a_shared_node_split_the_plane():
    """Two segments crossing at an interior point (no node there), and a box crossed by a line ending
    outside it: the crossings are found, so the box is cut into two bounded regions."""
    d = _mesh([_line(-1, 0, 1, 0, 1), _line(0, -1, 0, 1, 1)], ["s", "s"]).domain(geometry="antiplane")
    assert d.n_pieces == 1 and d.pieces[0]["junctions"] == 1 and len(d.regions) == 1
    d = _mesh([_box(), _line(-1.5, 0.1, 1.5, 0.1, 7)], ["t", "s"]).domain(geometry="antiplane")
    assert sum(r.bounded for r in d.regions) == 2
    assert len([b for b in d.bodies if b.bounded]) == 1  # the prescribed-slip cut glues the two halves


def test_material_sides_from_the_property_files():
    """A cavity: density outside only, so the hole is void and the medium is material. Without a density
    file the hole is unknown (a traction boundary carries its properties on both sides by convention)."""
    n = 24
    x1, y1, x2, y2 = _circle(n)  # clockwise: the inside is the -n side
    kw = dict(bc_type=["t"] * n, bc_value=np.zeros(n), mu_minus=1.0, mu_plus=1.0)
    rho = {"element": np.arange(n), "side": ["plus"] * n, "rho": [2.7] * n}
    d = bemcs.Mesh(_els(x1, y1, x2, y2), density=rho, **kw).domain(geometry="antiplane")
    hole = [r for r in d.regions if r.bounded][0]
    medium = [r for r in d.regions if not r.bounded][0]
    assert (hole.material, medium.material) == ("void", "material")
    d = bemcs.Mesh(_els(x1, y1, x2, y2), **kw).domain(geometry="antiplane")
    assert {r.material for r in d.regions} == {"unknown"}
    # an interface has material on both sides
    d = inclusion_mesh(24, 3.0).domain(geometry="antiplane")
    assert {r.material for r in d.regions} == {"material"}


def test_region_points_lie_inside():
    mesh = _mesh([_circle(24), _circle(16, 0.5)], ["t", "t"])
    for r in mesh.domain(geometry="antiplane").regions:
        if r.bounded:
            rad = np.hypot(*r.point)
            assert (0.5 < rad < 1.0) if r.area > 1.5 else (rad < 0.5)


# ----------------------------------------------------------------------------
# D2: gauge rows
# ----------------------------------------------------------------------------


def _free_disk(geometry, n=64):
    x1, y1, x2, y2 = _circle(n)  # clockwise: normal out of the disk
    els = _els(x1, y1, x2, y2)
    phi = np.arctan2(els.y_centers, els.x_centers)
    if geometry == "antiplane":
        val = np.cos(2 * phi)
    else:  # normal traction cos(2 phi): self-equilibrated
        val = np.column_stack([np.cos(2 * phi) * els.x_normals, np.cos(2 * phi) * els.y_normals])
    return bemcs.Mesh(els, bc_type=["t"] * n, bc_value=val, mu_minus=1.0, mu_plus=1.0, basis={"slip": "hat"})


@pytest.mark.parametrize("geometry", ["antiplane", "planestrain"])
def test_gauged_free_disk(geometry):
    mesh = _free_disk(geometry)
    kw = dict(geometry=geometry, mu=1.0, nu=NU)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no NetLoadWarning, no InconsistentSystemWarning
        x, (A, b, rows) = bemcs.solve(mesh, return_system=True, **kw)
    x_ls = bemcs.solve(mesh, solver="lstsq", **kw)
    border = ba.gauge_border(mesh, geometry=geometry, rows=rows)
    assert len(border[2]) == N_RIGID[geometry]
    Ab, s = ba._bordered(A, border)
    assert np.linalg.cond(A) > 1e10 and np.linalg.cond(Ab) < 1e3
    assert np.linalg.norm(A @ x - b) < 1e-10 * np.linalg.norm(b)
    np.testing.assert_allclose(border[0] @ x, 0, atol=1e-12 * np.abs(x).max())  # the gauge holds
    th = np.linspace(0, 6, 9)
    xo, yo = 0.5 * np.cos(th), 0.5 * np.sin(th)
    f, g = (bemcs.evaluate_fields(mesh, v, xo, yo, **kw) for v in (x, x_ls))
    sk, uk = (("sxz", "syz"), ("uz",)) if geometry == "antiplane" else (("sxx", "syy", "sxy"), ("ux", "uy"))
    scale = max(np.abs(f[k]).max() for k in sk)
    for k in sk:
        np.testing.assert_allclose(f[k], g[k], atol=3e-10 * scale)  # zero components agree to ~1e-10
    du = np.column_stack([f[k] - g[k] for k in uk]).ravel()
    if geometry == "antiplane":
        rigid = np.ones((len(xo), 1))
    else:
        rigid = np.zeros((2 * len(xo), 3))
        rigid[0::2, 0], rigid[1::2, 1], rigid[0::2, 2], rigid[1::2, 2] = 1, 1, -yo, xo
    c = np.linalg.lstsq(rigid, du, rcond=None)[0]
    np.testing.assert_allclose(du, rigid @ c, atol=1e-10 * scale)  # differ by a rigid motion only


def test_gauge_rows_are_not_used_without_free_bodies():
    mesh = inclusion_mesh(24, 3.0)
    _, (A, b, rows) = _quiet(bemcs.solve, mesh, geometry="antiplane", mu=1.0, return_system=True,
                             background=bemcs.uniform_background((0.0, 1.0), geometry="antiplane", mu_medium=1.0))
    assert ba.gauge_border(mesh, geometry="antiplane", rows=rows) is None


# ----------------------------------------------------------------------------
# D3: compatibility
# ----------------------------------------------------------------------------


def test_unbalanced_load_on_a_free_body_warns():
    """The load columns of the border absorb data with no equilibrium solution; above 5e-2 of the data
    that is reported (InconsistentSystemWarning)."""
    with pytest.warns(bemcs.InconsistentSystemWarning, match="not in equilibrium"):
        ba._warn_unbalanced(np.array([0.5, 0.0]), np.array([1.0, 0.0]), None, [(0, 0)], stacklevel=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ba._warn_unbalanced(np.array([1e-3, 0.0]), np.array([1.0, 0.0]), None, [(0, 0)], stacklevel=1)


@pytest.mark.parametrize("geometry", ["antiplane", "planestrain"])
def test_free_disk_with_a_net_load_warns(geometry):
    """A net force on a free disk has no equilibrium solution: `solve` warns (NetLoadWarning, with the net
    values) and still returns a finite answer through the gauged system."""
    n = 48
    x1, y1, x2, y2 = _circle(n)
    els = _els(x1, y1, x2, y2)
    val = np.ones(n) if geometry == "antiplane" else np.column_stack([np.ones(n), np.zeros(n)])
    mesh = bemcs.Mesh(els, bc_type=["t"] * n, bc_value=val, mu_minus=1.0, mu_plus=1.0, basis={"slip": "hat"})
    with pytest.warns(bemcs.NetLoadWarning, match="net force"):
        x = bemcs.solve(mesh, geometry=geometry, mu=1.0, nu=NU)
    assert np.isfinite(x).all()


# ----------------------------------------------------------------------------
# D4: viscoelastic, gauge independence
# ----------------------------------------------------------------------------


def test_free_maxwell_disk_relaxation_is_gauge_independent(monkeypatch):
    """A free elastic disk (traction-free boundary) with a Maxwell inclusion and a fault slipping once in the
    elastic part: the relaxing stresses do not depend on how the rigid motion of the disk is fixed (gauge
    rows here, the truncated pseudo-inverse without them), and displacements differ by a uniform motion only.
    A itself differs between the two: a single relaxation column (a unit force at one interface point) has a
    net force that a free body cannot carry, and the two methods drop it differently. Physical states have
    no net relaxation force up to discretisation, so their responses agree: 7e-5 at n = 48, 5e-10 at n = 96."""
    n, m, k = 96, 48, 16
    parts = [_circle(n), _circle(m, 0.3, centre=(0.4, 0.0)), _line(-0.75, 0.05, -0.25, -0.05, k)]
    x1, y1, x2, y2 = (np.concatenate(v) for v in zip(*parts))
    els = _els(x1, y1, x2, y2)
    xc = np.asarray(els.x_centers)[n + m:]
    slip = np.r_[np.zeros(n + m), np.cos(np.pi * (xc + 0.5) / 0.5) ** 2]
    bc = np.r_[["t"] * n, ["h"] * m, ["s"] * k]
    eta_minus = np.r_[np.full(n, np.inf), np.ones(m), np.full(k, np.inf)]  # clockwise: inside is -n
    mesh = bemcs.Mesh(els, labels=np.where(bc == "h", "f", "s"), bc_type=bc, bc_value=slip, mu_minus=1.0,
                      mu_plus=1.0, basis={"slip": "hat", "force": "hat"}, rheology={"eta_minus": eta_minus})
    assert mesh.domain(geometry="antiplane").n_modes == 1
    gauged = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane")
    assert gauged.border is not None
    monkeypatch.setattr(ba, "gauge_border", lambda *a, **k: None)
    pinv = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane")
    assert pinv.border is None
    th = np.linspace(0.2, 6, 7)
    xo, yo = -0.1 + 0.8 * np.cos(th) * 0.9, 0.8 * np.sin(th) * 0.9
    t = [0.5, 3.0]
    out = []
    for ve in (gauged, pinv):
        Y = ve._expm_integral(ve.initial_state(), t, None)[1]  # the same integrator for both
        xd = (ve._MinvR @ (ve._Lam @ Y.T)).T
        out.append([ba.evaluate_fields(mesh, v, xo, yo, geometry="antiplane", mu=ve.mu0, completion=False)
                    for v in xd])
    for fg, fp in zip(*out):
        scale = max(np.abs(fp["sxz"]).max(), np.abs(fp["syz"]).max())
        assert scale > 1e-3
        for key in ("sxz", "syz"):
            np.testing.assert_allclose(fg[key], fp[key], atol=1e-8 * scale)
        du = fg["uz"] - fp["uz"]
        np.testing.assert_allclose(du, du.mean(), atol=1e-8 * scale)


def test_block_cut_out_by_crossing_elements_is_free_only_with_nodes_at_the_crossings():
    """Three cracks crossing pairwise cut out a triangle. Crossing inside elements, the triangle's sides are
    parts of elements that extend beyond it, so a rigid jump of the block is not in the slip space: nearly
    free, no null mode and no gauge (test_crossing_cracks). With nodes at the crossings it is exactly free."""
    A, B, C = np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([0.5, 0.8])
    lines = [(P - 0.5 * (Q - P), Q + 0.5 * (Q - P)) for P, Q in ((A, B), (B, C), (C, A))]
    parts = [_line(*p, *q, 1) for p, q in lines]
    d = _mesh(parts, ["t"] * 3).domain(geometry="antiplane")
    block = [b for b in d.bodies if b.bounded]
    assert len(block) == 1 and block[0].cut and d.n_modes == 0
    assert "nearly free" in str(d)
    # the same cracks with nodes at the crossings: three elements per crack, the middle one a side
    parts = []
    for (p, q), (P, Q) in zip(lines, ((A, B), (B, C), (C, A))):
        pts = [p, P, Q, q]
        parts.append(tuple(np.array(v) for v in zip(*[(a[0], a[1], b[0], b[1]) for a, b in zip(pts[:-1], pts[1:])])))
    d = _mesh(parts, ["t"] * 3).domain(geometry="antiplane")
    block = [b for b in d.bodies if b.bounded]
    assert len(block) == 1 and not block[0].cut and d.n_modes == 1


# ----------------------------------------------------------------------------
# property checks (note 6.1): warnings with the cause and the fix, never rewrites
# ----------------------------------------------------------------------------


def _issues(mesh, geometry="antiplane"):
    from bemcs.domain import property_issues
    return property_issues(mesh, _quiet(mesh.domain, geometry=geometry))


def _interface_mesh(mu_minus, mu_plus, **kw):
    """A free surface (t) over an interface (h), both on [-2, 2], 8 elements each."""
    s, h = _line(-2, 0, 2, 0, 8), _line(-2, -1, 2, -1, 8)
    x1, y1, x2, y2 = (np.r_[a, b] for a, b in zip(s, h))
    bc = np.r_[["t"] * 8, ["h"] * 8]
    return bemcs.Mesh(_els(x1, y1, x2, y2), labels=np.where(bc == "h", "f", "s"), bc_type=bc,
                      bc_value=np.zeros(16), mu_minus=mu_minus, mu_plus=mu_plus, **kw)


def test_consistent_meshes_raise_no_property_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", bemcs.MeshPropertyWarning)
        _interface_mesh(np.r_[np.ones(8), np.full(8, 4.0)], np.ones(16)).domain(geometry="antiplane")
        layered_mesh(1.63, 0.1, L=30.0).domain(geometry="antiplane")
        inclusion_mesh(24, 3.0).domain(geometry="planestrain")


def test_inconsistent_modulus_along_a_chain_warns():
    """One interface element with its moduli swapped: the materials above and below it disagree with its
    neighbours at both of its nodes."""
    mu_m, mu_p = np.r_[np.ones(8), np.full(8, 4.0)], np.ones(16)
    mu_m[12], mu_p[12] = 1.0, 4.0
    mesh = _interface_mesh(mu_m, mu_p)
    with pytest.warns(bemcs.MeshPropertyWarning, match="different shear modulus.*element 12"):
        mesh.domain(geometry="antiplane")


def test_fault_with_a_property_jump_needs_an_interface():
    """A fault with different viscosity on its two sides warns unless force elements lie on it."""
    f = _line(-1, 0, 1, 0, 4)
    rh = {"element": [0, 1, 2, 3], "side": ["minus"] * 4, "model": ["maxwell"] * 4, "eta_M": [1.0] * 4}
    mesh = bemcs.Mesh(_els(*f), bc_type=["s"] * 4, bc_value=np.zeros(4), mu_minus=1.0, mu_plus=1.0, rheology=rh)
    assert any("also an interface" in m for m in _issues(mesh))
    x1, y1, x2, y2 = (np.r_[a, a] for a in f)
    bc = np.r_[["s"] * 4, ["h"] * 4]
    mesh = bemcs.Mesh(_els(x1, y1, x2, y2), labels=np.where(bc == "h", "f", "s"), bc_type=bc, bc_value=np.zeros(8),
                      mu_minus=1.0, mu_plus=1.0, rheology={"element": list(range(8)), "side": ["minus"] * 8,
                                                           "model": ["maxwell"] * 8, "eta_M": [1.0] * 8})
    assert not any("also an interface" in m for m in _issues(mesh))


def test_traction_boundary_with_rheology_on_one_side_warns():
    rh = {"element": list(range(8)), "side": ["minus"] * 8, "model": ["maxwell"] * 8, "eta_M": [1.0] * 8}
    mesh = _interface_mesh(np.r_[np.ones(8), np.full(8, 4.0)], np.ones(16), rheology=rh)  # surface, below only
    msgs = _issues(mesh)
    assert any("traction element(s) [0, 1, 2, 3, 4, 5, 6, 7]" in m for m in msgs)
    rh = {"element": list(range(8)) * 2, "side": ["minus"] * 8 + ["plus"] * 8, "model": ["maxwell"] * 16,
          "eta_M": [1.0] * 16}
    mesh = _interface_mesh(np.r_[np.ones(8), np.full(8, 4.0)], np.ones(16), rheology=rh)
    assert not any("traction element" in m for m in _issues(mesh))


@pytest.mark.parametrize("offset, warns", [(0.05, True), (0.4, False)])
def test_fault_element_crossed_near_its_centre_by_a_viscosity_contrast(offset, warns):
    """A vertical fault through a viscous interface: the interface crosses fault element 2 at `offset`
    element lengths from its centre. Near the centre the hat centre samples an ambiguous viscosity."""
    h = 0.25
    zf = np.arange(0, -1.01, -h)
    zf = zf - (zf[2] + zf[3]) / 2 - 0.5 + offset * h  # element 2 centred offset * h above z = -0.5
    fault = (np.zeros(len(zf) - 1), zf[:-1], np.zeros(len(zf) - 1), zf[1:])
    inter = _line(-2, -0.5, 2, -0.5, 8)
    x1, y1, x2, y2 = (np.r_[a, b] for a, b in zip(fault, inter))
    nf = len(zf) - 1
    bc = np.r_[["s"] * nf, ["h"] * 8]
    eta_f = np.where(0.5 * (zf[:-1] + zf[1:]) < -0.5, 1.0, np.inf)
    mesh = bemcs.Mesh(_els(x1, y1, x2, y2), labels=np.where(bc == "h", "f", "s"), bc_type=bc,
                      bc_value=np.zeros(nf + 8), mu_minus=1.0, mu_plus=1.0,
                      rheology={"eta_minus": np.r_[eta_f, np.ones(8)], "eta_plus": np.r_[eta_f, np.full(8, np.inf)]})
    c2 = 0.5 * (zf[2] + zf[3])
    assert zf[3] < -0.5 < zf[2] and abs(c2 + 0.5 - offset * h) < 1e-12  # the interface crosses element 2
    found = any("crossed near their centre" in m for m in _issues(mesh))
    assert found == warns


def _layered_roller_tank(eta_lid, eta_base, wrong_wall=False):
    """A 4 x 2 box, lid 0.5 thick over a base, roller walls ('t_local', 'u_local'), clamped bottom, interface 'h';
    every boundary side carries its material's rheology on both sides (the both-sides convention)."""
    W, D, H, m = 4.0, 2.0, 0.5, 4
    parts = [(_line(0, 0, W, 0, m), "top", 0), (_line(W, 0, W, -H, m), "wall", 0), (_line(W, -H, W, -D, m), "wall", 1),
             (_line(W, -D, 0, -D, m), "bottom", 1), (_line(0, -D, 0, -H, m), "wall", 1), (_line(0, -H, 0, 0, m), "wall", 0),
             (_line(0, -H, W, -H, m), "inter", None)]
    x1, y1, x2, y2 = (np.concatenate(v) for v in zip(*[p for p, _, _ in parts]))
    kind = np.concatenate([[k] * m for _, k, _ in parts])
    layer = np.concatenate([[-1 if j is None else j] * m for _, _, j in parts])
    eta = np.array([eta_lid, eta_base])
    bc = np.array([["t", "t"]] * len(kind), dtype=object)
    bc[kind == "wall"] = ["t_local", "u_local"]
    bc[kind == "bottom"] = ["u", "u"]
    bc[kind == "inter"] = ["h", "h"]
    em = np.where(kind == "inter", eta[1], eta[np.maximum(layer, 0)])
    ep = np.where(kind == "inter", eta[0], em)
    if wrong_wall:
        em[2 * m] = ep[2 * m] = eta[0]  # a base wall element with the lid's viscosity
    return bemcs.Mesh(_els(x1, y1, x2, y2), labels=np.where(kind == "inter", "f", "s"), bc_type=bc.astype(str),
                      bc_value=np.zeros((len(kind), 2)), mu_minus=1.0, mu_plus=1.0,
                      rheology={"eta_minus": em, "eta_plus": ep})


def test_layers_meeting_a_roller_wall_raise_no_property_warning():
    """Two layers with different viscosity meet the roller walls at the interface. The sector outside the walls
    is not a material: it was compared (only pure-traction boundaries were skipped), so a correct layered tank
    warned, and following the warning's both-sides advice was what made it warn. A genuinely wrong wall element
    still warns."""
    assert not any("bounding one material" in m for m in _issues(_layered_roller_tank(np.inf, 1.0), "planestrain"))
    assert not any("bounding one material" in m for m in _issues(_layered_roller_tank(1.0, 3.0), "planestrain"))
    assert any("bounding one material" in m for m in _issues(_layered_roller_tank(np.inf, 1.0, wrong_wall=True),
                                                             "planestrain"))
