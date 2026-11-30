"""Companion property files of a mesh: rheology (element, side, model, eta_M, mu_K, eta_K) and density
(element, side, rho), long format keyed to mesh rows (viscoelastic_theory.md section 6.1).

- every validation error, in memory and from a file;
- the long format expands to the same per-element arrays as the per-element dict;
- `Mesh.from_csv(..., rheology=, density=)` with files, and the writers `rheology_table` / `density_table`;
- an antiplane viscoelastic case (elastic lid over a Burgers / Maxwell half-space, fault through the
  interface) built from files gives the same operator and response as the in-memory input.
"""

import os
import warnings

import numpy as np
import pandas as pd
import pytest

import bemcs
from bemcs.bemAssembly import DENSITY_KEYS, RHEOLOGY_KEYS
from meshes import LAYERED_H, layered_mesh


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def _chain(n=4):
    """n force ('h') elements on a line."""
    x = np.arange(n + 1, dtype=float)
    els = bemcs.initialize_els()
    els.x1, els.x2, els.y1, els.y2 = x[:-1], x[1:], np.zeros(n), np.zeros(n)
    bemcs.standardize_els_geometry(els, reorder=False)
    return els


def _mesh(rheology=None, density=None, n=4):
    return bemcs.Mesh(_chain(n), bc_type=["h"] * n, mu_minus=1.0, mu_plus=2.0, rheology=rheology,
                      density=density)


RHEO = pd.DataFrame({
    "element": [0, 0, 2],
    "side": ["minus", "plus", "plus"],
    "model": ["maxwell", "burgers", "burgers"],
    "eta_M": [5.0, 6.0, 7.0],
    "mu_K": [np.nan, 3.0, 4.0],
    "eta_K": [np.nan, 0.5, 0.6],
})


# ----------------------------------------------------------------------------
# expansion to per-element arrays
# ----------------------------------------------------------------------------


def test_long_format_expands_to_the_per_element_arrays():
    inf = np.inf
    expected = {
        "eta_minus": [5.0, inf, inf, inf], "eta_plus": [6.0, inf, 7.0, inf],
        "mu_K_minus": [inf] * 4, "mu_K_plus": [3.0, inf, 4.0, inf],
        "eta_K_minus": [inf] * 4, "eta_K_plus": [0.5, inf, 0.6, inf],
    }
    ref = _mesh(rheology=expected).rheology
    for table in (RHEO, RHEO.to_dict("list"), {k: list(v) for k, v in RHEO.items()}):
        rh = _mesh(rheology=table).rheology
        assert set(rh) == set(RHEOLOGY_KEYS)
        for k in RHEOLOGY_KEYS:
            np.testing.assert_array_equal(rh[k], ref[k])
    # a Maxwell table may leave out the Kelvin columns; an empty table is all elastic
    rh = _mesh(rheology={"element": [1], "side": ["minus"], "model": ["maxwell"], "eta_M": [2.0]}).rheology
    assert rh["eta_minus"][1] == 2.0 and np.isinf(rh["eta_minus"][[0, 2, 3]]).all()
    rh = _mesh(rheology=RHEO.iloc[:0]).rheology
    assert all(np.isinf(rh[k]).all() for k in RHEOLOGY_KEYS)
    # case and spaces in side / model are tolerated
    rh = _mesh(rheology={"element": [3], "side": [" Plus"], "model": ["Maxwell "], "eta_M": [1.5]}).rheology
    assert rh["eta_plus"][3] == 1.5


def test_density_expands_to_the_per_element_arrays():
    d = _mesh(density={"element": [0, 2, 2], "side": ["minus", "minus", "plus"], "rho": [3.3, 2.7, 1.0]}).density
    assert set(d) == set(DENSITY_KEYS)
    np.testing.assert_array_equal(d["rho_minus"], [3.3, 0, 2.7, 0])
    np.testing.assert_array_equal(d["rho_plus"], [0, 0, 1.0, 0])
    d2 = _mesh(density={"rho_minus": [3.3, 0, 2.7, 0], "rho_plus": [0, 0, 1.0, 0]}).density
    for k in DENSITY_KEYS:
        np.testing.assert_array_equal(d[k], d2[k])
    assert _mesh().density is None and _mesh().rheology is None


def test_writers_round_trip():
    m = _mesh(rheology=RHEO, density={"element": [1], "side": ["plus"], "rho": [2.5]})
    t = m.rheology_table()
    assert list(t.columns) == ["element", "side", "model", "eta_M", "mu_K", "eta_K"]
    assert t["model"].tolist() == ["maxwell", "burgers", "burgers"]
    assert t["mu_K"].isna().tolist() == [True, False, False]
    m2 = _mesh(rheology=t, density=m.density_table())
    for k in RHEOLOGY_KEYS:
        np.testing.assert_array_equal(m.rheology[k], m2.rheology[k])
    for k in DENSITY_KEYS:
        np.testing.assert_array_equal(m.density[k], m2.density[k])
    assert len(_mesh().rheology_table()) == 0 and len(_mesh().density_table()) == 0


# ----------------------------------------------------------------------------
# validation errors
# ----------------------------------------------------------------------------


def _row(**kw):
    r = {"element": [0], "side": ["minus"], "model": ["maxwell"], "eta_M": [1.0], "mu_K": [np.nan],
         "eta_K": [np.nan]}
    r.update({k: [v] for k, v in kw.items()})
    return r


@pytest.mark.parametrize("table, match", [
    (_row(element=4), "out of range"),
    (_row(element=-1), "out of range"),
    (_row(element=1.5), "must be an integer"),
    (_row(element="a"), "must be an integer"),
    (_row(side="top"), "side must be 'minus' or 'plus'"),
    (_row(model="kelvin"), "unknown model"),
    (_row(eta_M=np.nan), "'maxwell' needs eta_M"),
    (_row(mu_K=1.0), "'maxwell' does not use mu_K"),
    (_row(eta_K=1.0), "'maxwell' does not use eta_K"),
    (_row(model="burgers", mu_K=1.0), "'burgers' needs eta_K"),
    (_row(model="burgers", eta_K=1.0), "'burgers' needs mu_K"),
    (_row(model="burgers", eta_M=np.nan, mu_K=1.0, eta_K=1.0), "'burgers' needs eta_M"),
    (_row(eta_M=-1.0), "positive"),
    (_row(eta_M=0.0), "positive"),
    (_row(eta_M=np.inf), "finite"),
    ({"element": [0, 0], "side": ["plus", "plus"], "model": ["maxwell"] * 2, "eta_M": [1.0, 2.0]},
     "listed more than once"),
    ({"element": [0], "model": ["maxwell"], "eta_M": [1.0]}, "missing column"),
    ({"element": [0], "side": ["minus"], "eta_M": [1.0]}, "missing column"),
    ({**_row(), "viscosity": [1.0]}, "unknown column"),
])
def test_rheology_table_errors(table, match):
    with pytest.raises(ValueError, match=match):
        _mesh(rheology=table)


@pytest.mark.parametrize("table, match", [
    ({"element": [9], "side": ["minus"], "rho": [1.0]}, "out of range"),
    ({"element": [0], "side": ["up"], "rho": [1.0]}, "side must be"),
    ({"element": [0], "side": ["minus"], "rho": [-1.0]}, "non-negative"),
    ({"element": [0], "side": ["minus"], "rho": [np.nan]}, "finite"),
    ({"element": [1, 1], "side": ["plus", "plus"], "rho": [1.0, 1.0]}, "listed more than once"),
    ({"element": [0], "side": ["minus"]}, "finite"),  # rho column missing: no value
    ({"element": [0], "side": ["minus"], "rho": [1.0], "eta_M": [1.0]}, "unknown column"),
    ({"rho_top": 1.0}, "density keys"),
    ({"rho_minus": -1.0}, "non-negative"),
])
def test_density_table_errors(table, match):
    with pytest.raises(ValueError, match=match):
        _mesh(density=table)


@pytest.mark.parametrize("rheology, match", [
    ({"viscosity": 1.0}, "rheology keys"),
    ({"eta_minus": -1.0}, "positive"),
    ({"eta_minus": 1.0, "mu_K_minus": 1.0}, "only one of mu_K_minus / eta_K_minus"),
    ({"mu_K_plus": 1.0, "eta_K_plus": 1.0}, "Kelvin element but no eta_plus"),
])
def test_per_element_dict_errors(rheology, match):
    with pytest.raises(ValueError, match=match):
        _mesh(rheology=rheology)


def test_file_errors_name_the_line(tmp_path):
    p = os.path.join(tmp_path, "rheology.csv")
    with open(p, "w") as f:
        f.write("element,side,model,eta_M,mu_K,eta_K\n0,minus,maxwell,1,,\n1,plus,maxwell,2,3,\n")
    with pytest.raises(ValueError, match=r"rheology.csv: line\(s\) \[3\]: model 'maxwell' does not use mu_K"):
        _mesh(rheology=p)
    with pytest.raises(ValueError, match=r"rheology table: row\(s\) \[1\]"):
        _mesh(rheology=pd.read_csv(p))


def test_mesh_file_rheology_columns_are_an_error(tmp_path):
    p = os.path.join(tmp_path, "mesh.csv")
    with open(p, "w") as f:
        f.write("x1,z1,x2,z2,BC_type,value,mu_minus,mu_plus,eta_minus\n-1,0,0,0,h,0,1,3,5\n0,0,1,0,h,0,1,3,7\n")
    with pytest.raises(ValueError, match="companion files"):
        bemcs.Mesh.from_csv(p)


# ----------------------------------------------------------------------------
# from_csv with companion files
# ----------------------------------------------------------------------------


def test_from_csv_reads_the_companion_files(tmp_path):
    mesh_path = os.path.join(tmp_path, "mesh.csv")
    with open(mesh_path, "w") as f:
        f.write("x1,z1,x2,z2,BC_type,value,mu_minus,mu_plus\n")
        for i in range(4):
            f.write(f"{i},0,{i + 1},0,h,0,1,2\n")
    rh_path, rho_path = os.path.join(tmp_path, "rheology.csv"), os.path.join(tmp_path, "density.csv")
    RHEO.to_csv(rh_path, index=False)
    with open(rho_path, "w") as f:
        f.write("element,side,rho\n3,plus,2.5\n")
    m = bemcs.Mesh.from_csv(mesh_path, rheology=rh_path, density=rho_path)
    ref = _mesh(rheology=RHEO, density={"rho_plus": [0, 0, 0, 2.5]})
    for k in RHEOLOGY_KEYS:
        np.testing.assert_array_equal(m.rheology[k], ref.rheology[k])
    for k in DENSITY_KEYS:
        np.testing.assert_array_equal(m.density[k], ref.density[k])
    # the elastic mesh file alone is unchanged: no rheology, no density
    m = bemcs.Mesh.from_csv(mesh_path)
    assert m.rheology is None and m.density is None


# ----------------------------------------------------------------------------
# a viscoelastic case from files
# ----------------------------------------------------------------------------


def _layered_in_memory(D, h, L):
    """Elastic lid over a viscoelastic half-space, fault through the interface: the half-space side of
    the interface is Burgers, the fault elements below the interface are Maxwell (both sides)."""
    m0 = layered_mesh(D, h, L=L, force_basis="trapezoid")  # VE on hats: after the rebase
    typ = m0.bc_type[:, 0]
    below = (typ == "s") & (m0.els.y_centers < -LAYERED_H)
    hh = typ == "h"
    inf = np.inf
    rh = {"eta_minus": np.where(hh, 1.0, np.where(below, 2.0, inf)), "eta_plus": np.where(below, 2.0, inf),
          "mu_K_minus": np.where(hh, 1.5, inf), "eta_K_minus": np.where(hh, 0.6, inf)}
    mesh = bemcs.Mesh(m0.els, labels=m0.labels, bc_type=typ, bc_value=m0.bc_value[:, 0],
                      connectivity={"force": m0.connectivity["force"]}, mu_minus=m0.mu_minus,
                      mu_plus=m0.mu_plus, basis=m0.basis, rheology=rh)
    return mesh, below, hh


def test_layered_viscoelastic_case_from_files(tmp_path):
    mesh, below, hh = _layered_in_memory(1.63, 0.1, 30.0)
    els = mesh.els
    mesh_path = os.path.join(tmp_path, "mesh.csv")
    pd.DataFrame({"x1": els.x1, "z1": els.y1, "x2": els.x2, "z2": els.y2, "label": mesh.labels,
                  "BC_type": mesh.bc_type[:, 0], "value": mesh.bc_value[:, 0],
                  "mu_minus": mesh.mu_minus, "mu_plus": mesh.mu_plus}).to_csv(mesh_path, index=False)
    conn_path = os.path.join(tmp_path, "force.csv")
    mesh.connectivity_table("force", geometry="antiplane", bc=False).to_csv(conn_path, index=False)
    # the rheology file written by hand (not by rheology_table)
    rh_path = os.path.join(tmp_path, "rheology.csv")
    with open(rh_path, "w") as f:
        f.write("element,side,model,eta_M,mu_K,eta_K\n")
        for e in np.flatnonzero(hh):
            f.write(f"{e},minus,burgers,1.0,1.5,0.6\n")
        for e in np.flatnonzero(below):
            f.write(f"{e},minus,maxwell,2.0,,\n{e},plus,maxwell,2.0,,\n")
    from_file = bemcs.Mesh.from_csv(mesh_path, basis=mesh.basis, connectivity={"force": conn_path},
                                    rheology=rh_path)
    for k in RHEOLOGY_KEYS:
        np.testing.assert_array_equal(from_file.rheology[k], mesh.rheology[k])
    # the written table reads back to the same arrays too
    mesh.rheology_table().to_csv(rh_path, index=False)
    again = bemcs.Mesh.from_csv(mesh_path, basis=mesh.basis, connectivity={"force": conn_path}, rheology=rh_path)
    for k in RHEOLOGY_KEYS:
        np.testing.assert_array_equal(again.rheology[k], mesh.rheology[k])

    a = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane")
    b = _quiet(bemcs.ViscoelasticOperator, from_file, geometry="antiplane")
    np.testing.assert_array_equal(a.A, b.A)
    np.testing.assert_array_equal(a.G, b.G)
    xo = np.linspace(-3.0, 3.0, 7)
    yo = np.full_like(xo, -1e-9)
    ua = a.displacement_change(a.initial_state(), [0.5, 4.0], xo, yo)
    ub = b.displacement_change(b.initial_state(), [0.5, 4.0], xo, yo)
    np.testing.assert_array_equal(ua, ub)
    assert np.abs(ua).max() > 1e-3  # the case does relax


# ----------------------------------------------------------------------------
# from_csv(reorder=True): flipped elements keep their materials
# ----------------------------------------------------------------------------


def test_reorder_swaps_the_sides_of_flipped_elements_and_warns(tmp_path):
    mesh_path = os.path.join(tmp_path, "mesh.csv")
    with open(mesh_path, "w") as f:  # element 1 runs right to left (x2 < x1)
        f.write("x1,z1,x2,z2,BC_type,value,mu_minus,mu_plus\n0,0,1,0,h,0,1,2\n2,0,1,0,h,0,3,4\n2,0,3,0,h,0,1,2\n")
    rh = {"element": [1, 1], "side": ["minus", "plus"], "model": ["maxwell", "burgers"], "eta_M": [5.0, 6.0],
          "mu_K": [np.nan, 7.0], "eta_K": [np.nan, 8.0]}
    rho = {"element": [1], "side": ["minus"], "rho": [2.5]}
    with pytest.warns(bemcs.ReorderedElementsWarning, match=r"element\(s\) \[1\].*reorder=False"):
        m = bemcs.Mesh.from_csv(mesh_path, rheology=rh, density=rho, reorder=True)
    assert m.els.x1[1] == 1.0 and m.els.x2[1] == 2.0
    np.testing.assert_array_equal(m.mu_minus, [1, 4, 1])
    np.testing.assert_array_equal(m.mu_plus, [2, 3, 2])
    assert (m.rheology["eta_minus"][1], m.rheology["eta_plus"][1]) == (6.0, 5.0)
    assert (m.rheology["mu_K_minus"][1], m.rheology["eta_K_minus"][1]) == (7.0, 8.0)
    assert np.isinf(m.rheology["mu_K_plus"][1])
    assert (m.density["rho_minus"][1], m.density["rho_plus"][1]) == (0.0, 2.5)
    # reorder=False (the default): nothing flipped, no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", bemcs.ReorderedElementsWarning)
        m = bemcs.Mesh.from_csv(mesh_path, rheology=rh, density=rho)
    np.testing.assert_array_equal(m.mu_minus, [1, 3, 1])
    assert m.rheology["eta_minus"][1] == 5.0 and m.density["rho_minus"][1] == 2.5


def test_reorder_flags_a_partly_flipped_loop(tmp_path):
    """A clockwise circle: half its elements have x2 < x1, so reorder leaves mixed orientations."""
    from meshes import inclusion_mesh

    els = inclusion_mesh(12, 3.0).els
    mesh_path = os.path.join(tmp_path, "mesh.csv")
    pd.DataFrame({"x1": els.x1, "z1": els.y1, "x2": els.x2, "z2": els.y2, "BC_type": "h", "value": 0.0,
                  "mu_minus": 3.0, "mu_plus": 1.0}).to_csv(mesh_path, index=False)
    with pytest.warns(bemcs.ReorderedElementsWarning, match="head to head or tail to tail"):
        _quiet_except_reorder(bemcs.Mesh.from_csv, mesh_path, reorder=True, basis={"force": "hat"})


def _quiet_except_reorder(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("always", bemcs.ReorderedElementsWarning)
        return f(*a, **k)


def test_reorder_gives_the_same_viscoelastic_operator(tmp_path):
    """The layered case with the free surface and the interface written right to left (x2 < x1) and
    their sides swapped in the file: reorder=True flips them back and gives the same operator, with no
    mixed-orientation message."""
    mesh, below, hh = _layered_in_memory(1.63, 0.1, 30.0)
    els = mesh.els
    rev = mesh.bc_type[:, 0] != "s"  # free surface and interface
    sw = lambda a, b: np.where(rev, b, a)  # noqa: E731
    mesh_path = os.path.join(tmp_path, "mesh.csv")
    pd.DataFrame({"x1": sw(els.x1, els.x2), "z1": sw(els.y1, els.y2), "x2": sw(els.x2, els.x1),
                  "z2": sw(els.y2, els.y1), "label": mesh.labels, "BC_type": mesh.bc_type[:, 0],
                  "value": mesh.bc_value[:, 0], "mu_minus": sw(mesh.mu_minus, mesh.mu_plus),
                  "mu_plus": sw(mesh.mu_plus, mesh.mu_minus)}).to_csv(mesh_path, index=False)
    conn_path = os.path.join(tmp_path, "force.csv")
    mesh.connectivity_table("force", geometry="antiplane", bc=False).to_csv(conn_path, index=False)
    t = mesh.rheology_table()
    t.loc[rev[t["element"]], "side"] = t.loc[rev[t["element"]], "side"].map({"minus": "plus", "plus": "minus"})
    rh_path = os.path.join(tmp_path, "rheology.csv")
    t.to_csv(rh_path, index=False)
    with pytest.warns(bemcs.ReorderedElementsWarning) as rec:
        b = _quiet_except_reorder(bemcs.Mesh.from_csv, mesh_path, basis=mesh.basis,
                                  connectivity={"force": conn_path}, rheology=rh_path, reorder=True)
    assert not any("head to head" in str(w.message) for w in rec)
    for k in RHEOLOGY_KEYS:
        np.testing.assert_array_equal(b.rheology[k], mesh.rheology[k])
    np.testing.assert_array_equal(b.mu_minus, mesh.mu_minus)
    va = _quiet(bemcs.ViscoelasticOperator, mesh, geometry="antiplane")
    vb = _quiet(bemcs.ViscoelasticOperator, b, geometry="antiplane")
    np.testing.assert_allclose(vb.A, va.A, rtol=0, atol=1e-12 * np.abs(va.A).max())
    np.testing.assert_allclose(vb.G, va.G, rtol=0, atol=1e-12 * np.abs(va.G).max())


# ----------------------------------------------------------------------------
# closed (simply connected) loops from files: elastic mesh, rheology and density
# ----------------------------------------------------------------------------
# Two loops with their boundary-condition labels: an interface ('h', a Burgers inclusion of modulus 3
# and density 3 in a medium of modulus 1 and density 1) and a free hole ('t', a Maxwell medium with
# density 2.7 outside, void inside; modulus and rheology on both sides, as for any 't' boundary). Each is
# written clockwise (normal out of the loop: the minus side is inside) and counter-clockwise (plus side
# inside; the same segments, each reversed in place), the files naming the sides of the elements as written.

LOOP_N = 24
LOOP = {
    "h": {"mu": (3.0, 1.0), "rho": (3.0, 1.0), "basis": {"force": "trapezoid"},  # VE on hats: after the rebase
          "rheology": ("burgers", 2.0, 1.5, 0.6), "outside_rheology": None},
    "t": {"mu": (1.0, 1.0), "rho": (None, 2.7), "basis": {"slip": "hat"},
          "rheology": ("maxwell", 2.0, None, None), "outside_rheology": ("maxwell", 2.0, None, None)},
}


def _write_loop(tmp_path, bc, orientation, label_column):
    """Mesh, rheology and density files of a circle (radius 1). Returns the three paths."""
    c = LOOP[bc]
    th = -np.linspace(0, 2 * np.pi, LOOP_N + 1)[:-1]
    x1, y1 = np.cos(th), np.sin(th)
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    if orientation == "ccw":  # the same segments, each reversed in place
        x1, y1, x2, y2 = x2, y2, x1, y1
    # the side facing the inside of the circle
    nx, ny = -(y2 - y1), x2 - x1  # bemcs normal: the tangent turned counter-clockwise
    out = nx * (x1 + x2) + ny * (y1 + y2) > 0
    inside = np.where(out, "minus", "plus")
    outside = np.where(out, "plus", "minus")
    mu_in, mu_out = c["mu"]
    tab = pd.DataFrame({"x1": x1, "z1": y1, "x2": x2, "z2": y2, "BC_type": bc, "value": 0.0,
                        "mu_minus": np.where(out, mu_in, mu_out), "mu_plus": np.where(out, mu_out, mu_in)})
    if bc == "t":  # an antiplane traction 0.4 * n_y on the hole, n out of the hole (into the material)
        ym, rm = 0.5 * (y1 + y2), np.hypot(0.5 * (x1 + x2), 0.5 * (y1 + y2))
        tab["value"] = 0.4 * ym / rm
        tab["value"] *= np.where(out, 1.0, -1.0)  # bemcs 't' is sigma.n with the element's own normal
    if label_column:
        tab.insert(4, "label", "f" if bc == "h" else "s")
    paths = [os.path.join(tmp_path, f"{bc}_{orientation}_{k}.csv") for k in ("mesh", "rheology", "density")]
    tab.to_csv(paths[0], index=False)
    rows = []
    for sides, r in ((inside, c["rheology"]), (outside, c["outside_rheology"])):
        if r is not None:
            rows += [(e, sides[e], *r) for e in range(LOOP_N)]
    pd.DataFrame(rows, columns=["element", "side", "model", "eta_M", "mu_K", "eta_K"]).to_csv(paths[1], index=False)
    rho_in, rho_out = c["rho"]
    rows = [(e, s[e], r) for s, r in ((inside, rho_in), (outside, rho_out)) if r is not None for e in range(LOOP_N)]
    pd.DataFrame(rows, columns=["element", "side", "rho"]).to_csv(paths[2], index=False)
    return paths


def _inside_side(mesh):
    """Boolean per element: the minus side faces the inside of the circle."""
    e = mesh.els
    return e.x_normals * e.x_centers + e.y_normals * e.y_centers > 0


def _assert_materials_in_place(mesh, bc):
    """Every property sits on the side of the material it belongs to, whatever the orientation."""
    c = LOOP[bc]
    m_in = _inside_side(mesh)
    mu_in = np.where(m_in, mesh.mu_minus, mesh.mu_plus)
    mu_out = np.where(m_in, mesh.mu_plus, mesh.mu_minus)
    np.testing.assert_array_equal(mu_in, c["mu"][0])
    np.testing.assert_array_equal(mu_out, c["mu"][1])
    rh = mesh.rheology
    for key, j in (("eta", 1), ("mu_K", 2), ("eta_K", 3)):
        val_in = np.where(m_in, rh[key + "_minus"], rh[key + "_plus"])
        val_out = np.where(m_in, rh[key + "_plus"], rh[key + "_minus"])
        exp_in = c["rheology"][j] if c["rheology"][j] is not None else np.inf
        r_out = c["outside_rheology"]
        exp_out = np.inf if r_out is None or r_out[j] is None else r_out[j]
        np.testing.assert_array_equal(val_in, exp_in)
        np.testing.assert_array_equal(val_out, exp_out)
    rho_in = np.where(m_in, mesh.density["rho_minus"], mesh.density["rho_plus"])
    rho_out = np.where(m_in, mesh.density["rho_plus"], mesh.density["rho_minus"])
    np.testing.assert_array_equal(rho_in, c["rho"][0] or 0.0)
    np.testing.assert_array_equal(rho_out, c["rho"][1] or 0.0)


def _loop_response(mesh, bc):
    """Elastic field (outside, and inside for the inclusion) and the viscoelastic relaxation."""
    kw = dict(geometry="antiplane")
    bg = bemcs.uniform_background((0.0, 0.7), geometry="antiplane", mu_medium=1.0) if bc == "h" else None
    xo, yo = np.array([1.6, -1.3, 0.2, 2.2]), np.array([0.4, -1.1, 1.9, -0.3])
    if bc == "h":
        xo, yo = np.r_[xo, 0.3, -0.2], np.r_[yo, 0.1, -0.5]
    x = _quiet(bemcs.solve, mesh, background=bg, **kw)
    u = _quiet(bemcs.evaluate_fields, mesh, x, xo, yo, background=bg, **kw)["uz"]
    ve = _quiet(bemcs.ViscoelasticOperator, mesh, **kw)
    lam = np.sort(np.linalg.eigvals(ve.A).real)
    y0 = ve.initial_state(background=bg)
    du = ve.displacement_change(y0, [0.5, 3.0], xo, yo)
    return u, lam, du


@pytest.mark.parametrize("label_column", [False, True])
@pytest.mark.parametrize("bc", ["h", "t"])
def test_closed_loop_from_files_in_either_orientation(tmp_path, bc, label_column):
    """reorder=False: a closed loop read from files is used as written, clockwise or counter-clockwise; the
    property files put every material on its side, and both orientations give the same elastic field and
    the same viscoelastic response."""
    meshes = {}
    for orientation in ("cw", "ccw"):
        mesh_path, rh_path, rho_path = _write_loop(tmp_path, bc, orientation, label_column)
        with warnings.catch_warnings():
            warnings.simplefilter("error", bemcs.ReorderedElementsWarning)
            m = _quiet_except_reorder(bemcs.Mesh.from_csv, mesh_path, basis=LOOP[bc]["basis"],
                                      rheology=rh_path, density=rho_path)
        assert (m.labels == ("f" if bc == "h" else "s")).all()
        assert (m.bc_type == bc).all()
        if bc == "h":
            assert len(m.force_open_ends) == 0 and len(m.force_junctions) == 0  # closed: no open force ends
        else:  # closed: every slip element is the centre of a hat with two neighbours
            conn = m.patch_connectivity("slip")
            assert len(conn) == LOOP_N and (conn[:, :3] >= 0).all()
        _assert_materials_in_place(m, bc)
        meshes[orientation] = m
    assert _inside_side(meshes["cw"]).all() and not _inside_side(meshes["ccw"]).any()
    (ua, la, da), (ub, lb, db) = (_loop_response(meshes[o], bc) for o in ("cw", "ccw"))
    scale = np.abs(ua).max()
    assert scale > 1e-3
    np.testing.assert_allclose(ub, ua, rtol=0, atol=1e-10 * scale)
    np.testing.assert_allclose(lb, la, rtol=0, atol=1e-8 * np.abs(la).max())
    np.testing.assert_allclose(db, da, rtol=0, atol=1e-8 * max(np.abs(da).max(), 1e-12))


@pytest.mark.parametrize("orientation", ["cw", "ccw"])
@pytest.mark.parametrize("bc", ["h", "t"])
def test_closed_loop_reorder_keeps_materials_and_flags_mixed_orientation(tmp_path, bc, orientation):
    """reorder=True on a closed loop: about half its elements have x2 < x1 in either orientation, so the
    loop is left with mixed orientations, which the warning says; the swapped sides still put the modulus,
    the viscous parameters and the density on the side of their material."""
    mesh_path, rh_path, rho_path = _write_loop(tmp_path, bc, orientation, label_column=True)
    with pytest.warns(bemcs.ReorderedElementsWarning, match="head to head or tail to tail") as rec:
        m = _quiet_except_reorder(bemcs.Mesh.from_csv, mesh_path, basis=LOOP[bc]["basis"], rheology=rh_path,
                                  density=rho_path, reorder=True)
    assert "reorder=False" in str(rec[0].message)
    assert (m.els.x2 >= m.els.x1).all()
    m_in = _inside_side(m)
    assert m_in.any() and not m_in.all()  # mixed
    _assert_materials_in_place(m, bc)
