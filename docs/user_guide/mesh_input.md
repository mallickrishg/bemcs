# Mesh input and boundary conditions

A model is a `bemcs.Mesh`: element geometry, a boundary condition on every element, and the shear modulus on each
side. Build it in Python, or read it from CSV files: a mesh file and, optionally, a connectivity file for the slip
hats and companion tables for viscous parameters and densities.

## Boundary condition types

| Type | Prescribes | Components | Allowed on |
| --- | --- | --- | --- |
| `"s"` | slip at the element centre | local $(t, n)$ | slip elements |
| `"u"` (alias `"u_global"`) | displacement | global $(x, y)$; antiplane $z$ | slip and force elements |
| `"u_local"` | displacement | local (shear, normal); antiplane $z$, same as `"u"` | slip and force elements |
| `"t"` (alias `"t_global"`) | traction | global $(x, y)$; antiplane $\sigma \cdot n$ | slip and force elements |
| `"t_local"` | traction | local (shear, normal) | slip and force elements |
| `"h"` | a material interface (no value) | both | force elements |

The aliases `"u_global"` and `"t_global"` are stored, and written back to files, as `"u"` and `"t"`.

In plane strain each element can have a different type for each of its two components; pass `bc_type` and
`bc_value` with shape `(n_els, 2)`. Column 0 is $x$ for global types and shear (along the element) for local types;
column 1 is $y$ for global types and normal for local types:

| Column | Global types (`"u"`, `"t"`) | Local types (`"s"`, `"u_local"`, `"t_local"`) | CSV columns |
| --- | --- | --- | --- |
| `bc_type[:, 0]`, `bc_value[:, 0]` | $x$ | shear $t$ | `BC_type_1`, `value_1` |
| `bc_type[:, 1]`, `bc_value[:, 1]` | $y$ | normal $n$ | `BC_type_2`, `value_2` |

The CSV column names count from 1, but the array columns count from 0: `BC_type_1` is column 0.

Local and global types can be mixed across the two components. For example, a **roller** (no shear traction, no
normal displacement) is

```python
bc_type[e] = ["t_local", "u_local"]   # column 0: shear traction; column 1: normal displacement
bc_value[e] = [0.0, 0.0]
```

`"h"` must be on both components.

Displacement conditions on slip elements are sampled on the $-n$ side (see {doc}`solving`). On the boundary of a
body, orient the elements so that their $-n$ side faces the inside of the body.

Tractions are **true tractions**: they use the modulus on the side where they are sampled (`mu_minus` by default).

## Shear moduli on each side

Every element needs `mu_minus` and `mu_plus`:

- **Interface (`"h"`) elements:** the two materials. They may be equal when only the viscosity or the density
  jumps across the interface.
- **Traction (`"t"`, `"t_local"`) elements, such as a free surface:** the modulus of the material that boundary
  belongs to, on both sides. It must match the adjacent interface side.
- **Slip and displacement (`"s"`, `"u"`, `"u_local"`) elements:** not used by the rows or by `Mesh.modulus_at`, but
  required; use the surrounding modulus.

The reference modulus `mu` of the kernels is arbitrary and optional (default 1). The moduli of the interface and
traction elements also tell `evaluate_fields` which material each observation point is in (`Mesh.modulus_at`). Check the
setup with `bemcs.plot_mesh`: every closed polygon of `"t"` and `"h"` elements should enclose one uniform modulus.

## Building a mesh in Python

```python
mesh = bemcs.Mesh(
    els,                         # standardized element geometry
    basis={"slip": "hat"},       # or "quadratic" (default); force "hat" (default)
    bc_type=bc_type,             # (n_els,) or (n_els, 2) strings
    bc_value=bc_value,           # (n_els,) or (n_els, 2) floats
    mu_minus=mu_minus,           # (n_els,)
    mu_plus=mu_plus,             # (n_els,)
    rheology=None,               # optional: viscous parameters per element side (below)
    density=None,                # optional: densities per element side, for gravity (below)
)
```

Elements with `bc_type` `"h"` become force elements; all others are slip elements. To put a displacement or
traction condition on a force element instead (for example a boundary that carries a line force rather than slip),
pass `labels=` (`"s"` or `"f"` per element), give the mesh file a `label` column, or list the element in a force
connectivity file.

## CSV format

`bemcs.Mesh.from_csv(path)` reads one row per element. Columns:

- geometry: `x1, z1, x2, z2`;
- moduli: `mu_minus, mu_plus`;
- optional `label`: `s` (slip) or `f` (force);
- boundary conditions (optional when the connectivity files carry them), one of:
  - **plane strain, per component:** `BC_type_1, value_1, BC_type_2, value_2` (columns 0 and 1 of `bc_type` and
    `bc_value`, see above);
  - **antiplane:** `BC_type, value`;
  - **shorthand, same type on both components:** `BC_type, value[, value2]` (`value` is column 0, `value2`
    column 1).

Coordinates are divided by `length_scale=` (for example `1e3` to convert metres to kilometres).

```text
x1,z1,x2,z2,mu_minus,mu_plus,BC_type_1,value_1,BC_type_2,value_2
-1.0,0.0,-0.9,0.0,1.0,1.0,t_local,1.0,t_local,0.0
...
```

## Connectivity files

By default `Mesh` builds its patches itself: one one-ring hat per non-tip slip element (`basis={"slip": "hat"}`)
and one force hat per force element. Force hats always follow the mesh topology and take no connectivity. To choose
the slip patches yourself, pass `connectivity` (a force connectivity file applies to the older
`basis={"force": "trapezoid"}` only):

```python
mesh = bemcs.Mesh.from_csv(
    "mesh.csv",
    basis={"slip": "hat"},
    connectivity={"slip": "slip_connectivity.csv"},
)
```

Each value can be a CSV path, a pandas DataFrame with the same columns, or an int array (element indices only, no
boundary conditions). Give either kind, or both.

### Element columns

One row per patch. `e1, e2, e3[, e4, ...]` are 0-based element indices (rows of the mesh file); `e2` is the centre
of the patch.

- **Slip hats:** `e1` and `e3` are the neighbours of `e2` at its start and end node. When `e2` touches a triple
  junction (for example a fault that breaks the free surface), `e4` is the third branch. The row is the one-ring
  hat of `e2`.
- **Force trapezoids** (`basis={"force": "trapezoid"}` only): exactly three columns, `e1, e2, e3`, along the
  chain. More columns raise a `ValueError`.
- `-1` (or an empty cell) means "no element". It is used in `e4` on ordinary rows of a file that also has junction
  rows; `e1` to `e3` must be real elements. Extra columns that are `-1` on every row are dropped.

With a header row, columns are found by name (`e1`, `e2`, ... and the boundary-condition columns). Without one,
every column is an element index: 3 columns, or 4 or more when there are junction rows.

### Boundary conditions in the connectivity file

A connectivity file with a header can also carry the boundary conditions, with the same columns as a mesh file:
`BC_type_1, value_1, BC_type_2, value_2` (plane strain), or `BC_type, value[, value2]` (antiplane, or the same
type on both components). Each row's condition is imposed at the centre of its `e2`.

- Elements in slip rows become slip elements; elements in force rows become force elements.
- Elements that are the centre of no row (tips, trapezoid ends) get no condition row.
- The mesh file can then leave out its boundary-condition columns. Its `label` column is needed only for an
  element that is in no row at all, for example a force element outside every trapezoid (it carries no force).
  Without a label, `Mesh` raises a `ValueError` naming the element.
- If you also give per-element `bc_type` / `bc_value`, they must agree with the rows at the centres.
- An element that is the centre of two rows raises a `ValueError`.

```text
e1,e2,e3,e4,BC_type_1,value_1,BC_type_2,value_2
0,1,2,-1,s,1.0,s,0.0
1,2,3,-1,s,1.0,s,0.0
2,3,4,9,s,1.0,s,0.0
...
```

### Example: a triple junction

Each row is one hat, and its condition is imposed at the centre of its own `e2`. A triple junction therefore needs
no condition of its own: the junction conditions (slip conservation and gradient compatibility) are built into the
hats. Each element that touches the junction has its own row, with the third branch in `e4` and its own condition.
Branches with different condition types can meet at a junction.

In Figure 1 a main fault A-B, with a splay C, has 4 elements per branch. A has prescribed slip (`s`), B a local
traction (`t_local`) and C a global traction (`t`). The slip connectivity file is:

```text
e1,e2,e3,e4,BC_type_1,value_1,BC_type_2,value_2
0,1,2,-1,s,1.0,s,0.0
1,2,3,-1,s,1.0,s,0.0
2,3,4,8,s,1.0,s,0.0
3,4,5,8,t_local,0.0,t_local,0.0
4,5,6,-1,t_local,0.0,t_local,0.0
5,6,7,-1,t_local,0.0,t_local,0.0
3,8,9,4,t,0.0,t,0.0
8,9,10,-1,t,0.0,t,0.0
9,10,11,-1,t,0.0,t,0.0
```

- **Junction rows** (centres 3, 4 and 8): `e1` and `e3` are the neighbours at the centre's start and end node, and
  `e4` is the other branch at the junction (8 for A and B, 4 for C).
- **Ordinary rows:** `e4` is `-1`.
- **Tips** (0, 7 and 11) have no row and no condition. Their slip tapers to zero, set by the neighbouring hat.
  A branch of a single element, with one end at the junction and the other open, is a tip too: it gets no row.

```{figure} ../figures/junction_connectivity.png
:width: 100%

**Figure 1. Connectivity rows at a triple junction.** (a) The mesh, coloured by the boundary condition of each
element's row; tips (grey) have no row. The junction (diamond) has no row of its own. (b-d) The three rows that
touch the junction: the support of each hat in colour, its centre `e2` drawn thicker. Each row carries the
condition of its own centre element.
```

To write such a file, build the mesh with per-element `bc_type` and `bc_value` and use `connectivity_table` (below).
The figure and table come from `docs/figures/make_mesh_figures.py`.

### Starting from the default layout

Write the default patches of a mesh to a file and edit them:

```python
table = mesh.connectivity_table("slip", geometry="planestrain")   # bc=True adds the BC columns
table.to_csv("slip_connectivity.csv", index=False)
```

- `mesh.patch_connectivity(kind)`: the rows in use (given or default), `-1` padded.
- `bemcs.one_ring_connectivity(els)`: the default hat rows, one per non-tip element, 4 wide at junctions.
- `bemcs.bemAssembly.one_ring_support(els, e)`: the hat row of one element.
- `mesh.split_force_trapezoids()`: trapezoid rows with the stride restarted at the break points of the force
  chains ({doc}`bases`).

## Rheology and density tables

Viscous parameters and densities are not mesh columns. They go in companion tables keyed to the mesh rows, in the
same long format: one row per **element side**.

```python
mesh = bemcs.Mesh.from_csv("mesh.csv", rheology="rheology.csv", density="density.csv")
mesh = bemcs.Mesh(els, ..., rheology=rheology_table, density=density_table)
```

```text
element,side,model,eta_M,mu_K,eta_K          element,side,rho
12,minus,maxwell,1e19,,                      12,minus,3300
12,plus,burgers,1e19,3e10,1e17               12,plus,2700
```

| Table | Columns | Sides not listed | Used by |
| --- | --- | --- | --- |
| `rheology` | `element`, `side`, `model` (`maxwell` or `burgers`), `eta_M`, `mu_K`, `eta_K` | elastic | `ViscoelasticOperator` ({doc}`viscoelastic`) |
| `density` | `element`, `side`, `rho` | void (density 0) | gravity ({doc}`gravity`) |

- `element` is the 0-based row of the mesh file; `side` is `minus` or `plus`.
- Each table is a CSV path, a pandas DataFrame, or a dict of columns.
- A missing required value, a value the model does not use, a side listed twice, an element out of range, an
  unknown column, model or side is an error that names the file line or table row.
- `mesh.rheology_table()` and `mesh.density_table()` write the tables back.
- The tables are stored as per-element arrays in `mesh.rheology` and `mesh.density`.

**Which sides to list.** Follow the convention of the shear moduli:

- interface (`"h"`) elements: each side that is viscous, and the density of each side;
- traction and displacement boundaries: the rheology of their material on both sides; the density on the material
  side only (the outside is void, or an ocean with its own density);
- faults (`"s"`): the rheology and density of the material on each side.

**Reordering.** `Mesh.from_csv(reorder=True)` swaps the end points of every element with `x2 < x1`, which
reverses its normal. The element keeps its row, and its sides are swapped with it, so moduli, rheology and
densities stay with their material. Boundary values are not changed, so `from_csv` warns
(`ReorderedElementsWarning`) and lists the elements. The default, `reorder=False`, flips nothing.

## Checks on a mesh

`Mesh` and `solve` warn about layouts that are known to cause trouble. They never change the mesh: each message
names the elements and a fix.

| Warning | Raised at | Meaning |
| --- | --- | --- |
| `MeshGapWarning` | `Mesh(...)` | two end points nearly coincide but are not identical. They are treated as two open tips, which turns a closed loop into an open chain. Make the coordinates identical. |
| `IrregularCurvedFaultWarning` | `solve`, curved prescribed-slip fault | two prescribed-slip elements meet at a kink with a length ratio above 1.25. Plain slip values on such a mesh are not the sampling of one smooth slip, and the fault tractions do not converge. Grade the element lengths smoothly, or give the values as `bemcs.chord_slip(els, values)`. |
| `HatConnectivityWarning` | `Mesh(...)`, slip `"hat"` with explicit connectivity | a non-tip slip element is the centre of no row, a row is centred on a tip element, or a row does not hold all neighbours of its centre (for example a junction row without `e4`). `bemcs.bemAssembly.hat_connectivity_issues(els, conn)` returns the same problems as a list. |
| `OverlapRefinementWarning` | `Mesh(...)` | a fault lies on an interface and a slip node inside the overlap is not a force node. Use an integer number of force elements per slip element. |
| `ReorderedElementsWarning` | `Mesh.from_csv(reorder=True)` | elements were reversed; check the boundary values. |
| `MeshPropertyWarning` | `mesh.domain(...)`, which `solve` and the viscoelastic operators call | element sides facing one material carry different properties; a fault on a property jump has no interface on it; a traction boundary has different rheology on its two sides; a fault element is crossed near its centre by a viscosity contrast. |
| `CollocationProximityWarning` | `solve` | a collocation point lies close to an element of another chain ({doc}`solving`). |
| `CrossingRefinementWarning` | `solve` | a fault crosses an interface whose elements are not finer than the fault elements ({doc}`bases`). |
| `TrapezoidCrossingWarning`, `PinnedForceWarning` | `solve`, trapezoids only | a trapezoid spans a break point; an interior force node is covered by no trapezoid ({doc}`bases`). |

`print(mesh.domain(geometry="planestrain"))` summarises what the mesh describes: connected pieces, regions
(bounded or not, material or void), bodies, and the rigid-body modes that `solve` will gauge.
