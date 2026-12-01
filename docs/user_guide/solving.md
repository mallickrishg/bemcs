# Solving and using the solution

## `bemcs.solve`

```python
x = bemcs.solve(mesh, geometry="planestrain", nu=0.25)
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `geometry` | required | `"antiplane"` or `"planestrain"` |
| `nu` | none | uniform Poisson's ratio; required in plane strain |
| `mu` | `None` | reference shear modulus of the kernels. Leave it out: the solution in true units does not depend on it. The default is 1, or the `mu` recorded by `background`. `assemble`, `evaluate_fields`, `plot_fields` and `get_kernels` take the same default. |
| `background` | `None` | a known field in the reference medium, for example a remote stress from `bemcs.uniform_background(stress, geometry=..., mu_medium=...)`, where `stress` is the true remote stress in the material of modulus `mu_medium`. Boundary and interface conditions then apply to the total field. Pass the same `background` to `evaluate_fields` to get total fields. |
| `gravity` | `None` | plane strain: a gravity dict ({doc}`gravity`) |
| `h_rows`, `t_rows` | `None`, `"mean"` | where interface rows and traction rows are sampled (below) |
| `side`, `dr` | `-1`, `1e-9` | when a condition has to be sampled off the element (below): the side, $-n$ or $+n$, and the distance in element lengths |
| `driven` | `None` | bodies driven by a prescribed force or torque (below) |
| `solver` | `"auto"` | `"auto"`, `"lu"` or `"lstsq"` (below) |
| `proximity_tol` | `0.1` | distance, in element lengths, below which a collocation point close to another element warns; `None` disables the check |
| `use_numba` | `None` | numba kernels when numba is installed; `False` forces plain numpy |
| `return_system`, `return_info`, `return_driven` | `False` | also return the linear system `(A, b, rows)`, a `CoefficientLayout` describing every entry of `x`, and the rigid motion of each driven body |

`bemcs.assemble` takes the same arguments and returns `(A, b, rows)` without solving.

### The linear solver

With `solver="auto"` a square system is solved by LU factorisation.

- **Free bodies.** A bounded body whose boundary carries tractions only can move rigidly: one null mode in
  antiplane, up to three in plane strain. `solve` finds these bodies from the mesh topology (`mesh.domain`) and
  adds one gauge row per mode, which sets the rigid motion to zero, so the system stays regular. Data with no
  equilibrium on such a body (a net force or torque) raise an `InconsistentSystemWarning`.
- **Anything else that is singular** falls back to least squares, which returns the minimum-norm solution.

`solver="lstsq"` always uses least squares (slower, no gauge rows); `solver="lu"` never falls back.

### Cavities with a net load

A closed loop of traction-only slip elements, such as a pressurised cavity, is represented by displacement
discontinuities, which carry no net force or torque. When the prescribed tractions have a net load, `solve` puts a
point source inside the loop that carries it (`bemcs.completion_sources`) and issues a `NetLoadWarning`, since the
mesh does not say whether the loop is a cavity or a body. `evaluate_fields` adds the field of that source by
default (`completion=True`).

### Driven bodies

To drive a body by a force or torque instead of a displacement, give its displacement-condition elements in
`driven`:

```python
x, rigid = bemcs.solve(mesh, geometry="planestrain", nu=0.25, return_driven=True,
                       driven=[{"elements": core, "force": (0.0, -1.0), "torque": None}])
```

The displacement of those elements becomes the given values plus an unknown rigid motion, fixed by the net load.
`"force"` is a scalar in antiplane and `(Fx, Fy)` in plane strain; `"torque"` (plane strain) is taken about
`"centre"`. `None` holds that motion instead.

### General and reduced forms

The slip basis of the mesh picks the formulation:

- `basis={"slip": "quadratic"}` (general form): three coefficients per element and direction, plus continuity rows
  at every node.
- `basis={"slip": "hat"}` (reduced form): one one-ring hat per non-tip element and direction; continuity holds by
  construction.

They give the same solution. The reduced form is smaller and better conditioned.

### Which rows are written

- one boundary-condition row per direction at the centre of every non-tip slip element (general form) or hat
  element (reduced form);
- one interface row per direction and force element (force hats) or per trapezoid (at the centre of its middle
  element), sampled by the row rule below;
- in the general form, the continuity rows.

### Choosing the force basis and the row rule

`solve` and both viscoelastic operators take `h_rows` (interface rows) and `t_rows` (traction rows on slip
elements):

| Force basis | `h_rows` | Rows | Accuracy |
|---|---|---|---|
| `"hat"` (default) | `None` / `"mean"` (default) | element means within 2 element lengths of a kink, junction, tip or crossing; centre elsewhere | second order on curved interfaces and at junctions; exact centre rows on straight runs (flat free surfaces, centre-valued loads) |
| `"hat"` | `"all"` | every row an element mean | second order; slightly worse than `"mean"` on flat free surfaces with gravity, whose loads are centre values |
| `"hat"` | `"point"` | every row at the element centre | best on straight interfaces; first order at kinks and junctions, with the error multiplied by the stiffness contrast (`PointRowsWarning`) |
| `"trapezoid"` | `None` / `"point"` | centre of each trapezoid's middle element (`"mean"`, `"all"` raise) | first order; the error grows with the stiffness contrast |

Why means: on a polygon (a curved interface meshed with straight elements) a continuous force or slip density leaves
a log-singular stress at every node where the elements bend. At an element's centre these add up to an O(h) error,
which an interface row multiplies by the contrast; their mean over the element is exact. A stiff inclusion at 100:1
(centre stress, 64 / 128 / 256 elements): trapezoids 28 / 17 / 9 %, hats with point rows 34 / 17 / 8 %, hats with
mean rows 7.8 / 1.9 / 0.5 %. `t_rows` applies the same rule to traction rows on slip elements (a free surface or
cavity that bends) for any force basis; pure centre collocation is `h_rows="point", t_rows="point"`.

Keep the defaults unless you are reproducing older results. The bases are described in {doc}`bases` and the
derivation of the mean rows is in {doc}`../theory/force_hats`.

### Where conditions are sampled

Each condition row evaluates the kernels at its collocation point. Some quantities jump across an element:

- **Force elements:** displacement is continuous; traction jumps by the force density.
- **Slip elements:** displacement jumps by the slip. Traction on the element's own plane is continuous, but the
  stress tensor jumps (the stress along the element changes with the slip gradient), so traction on any other plane
  jumps too.

`solve` therefore samples exactly on the element, where the kernels take the continuous value, unless the row needs
a quantity that jumps there. In that case the point moves `dr` element lengths to side `side`. The moved cases are:

| Row | Where it lies | Sampled |
| --- | --- | --- |
| displacement (`"u"`, `"u_local"`) | on a slip element | on side `side` |
| traction or interface (`"t"`, `"t_local"`, `"h"`) | on a force element (its own or a coincident one) | on side `side` |
| traction (`"t"`, `"t_local"`) | on a slip element at an angle to its own element, e.g. where one crack passes through another's collocation point | on side `side` |
| traction on a slip element, e.g. a free surface | on its own element | on the element |
| displacement on a force element | on its own element | on the element |
| prescribed slip (`"s"`) | | no kernel is sampled |

Interface (`"h"`) rows are therefore always one-sided. This is intrinsic: the interface condition uses the modulus
on the sampled side, $\kappa = \mu_{\mathrm{side}}(1/\mu_- - 1/\mu_+)$ (see {doc}`heterogeneous`). An
element-mean row is the mean over 8 points along the element, sampled on the same side.

`evaluate_fields` does not move points: an observation point exactly on an element gets the two-sided average of
any quantity that jumps there. A point exactly on a node of a slip element (a free-surface node, say) returns `nan`;
move it just inside the material.

### Warnings from `solve`

| Warning | Meaning |
| --- | --- |
| `CollocationProximityWarning` | a collocation point lies close to an element of another chain (next section) |
| `PointRowsWarning` | `h_rows="point"` or `t_rows="point"` next to a kink, junction, tip or crossing |
| `CrossingRefinementWarning` | a fault crosses an interface whose elements are not finer than the fault's |
| `TrapezoidCrossingWarning`, `PinnedForceWarning` | trapezoids only ({doc}`bases`) |
| `NetLoadWarning` | a closed traction-only loop carries a net load; a point source was added |
| `InconsistentSystemWarning` | the data have no equilibrium solution on a free body, or the least-squares fallback left a large residual |
| `MeshPropertyWarning` | the material properties around a node are inconsistent ({doc}`mesh_input`) |
| `GravityGeometryWarning`, `GravityInstabilityWarning` | with gravity ({doc}`gravity`) |

### Proximity warning

If a collocation point lies within `proximity_tol` element lengths (default 0.1) of another element that is not a
neighbour, for example where one crack crosses another next to an element centre, `solve` issues a
`CollocationProximityWarning`. The condition at that point is ambiguous or poorly resolved. Move the nearby node,
or put a node at the crossing. `bemcs.close_collocation_points` lists the offending points.

## Using the solution

The coefficient vector `x` is ordered slip then force; within each, by source (element or patch, then basis node),
then direction ($t$, $n$ in plane strain). Use the helpers rather than indexing it directly:

```python
# Slip (or force) along the elements, at n_eval points per element
xe, ye, slip = mesh.values_on_elements(x, "slip", geometry="planestrain", frame="local")
# slip[:, 0] is shear (t), slip[:, 1] normal (n); with frame="global", x and y

# Displacements and stresses at arbitrary points
fields = bemcs.evaluate_fields(mesh, x, x_obs, y_obs, geometry="planestrain", nu=0.25)
fields["sxy"]

# Plot on a regular grid
fig, axes, grid = bemcs.plot_fields(
    mesh, x, geometry="planestrain", nu=0.25, xlim=(-2, 2), ylim=(-2, 2),
)
```

`evaluate_fields` and `plot_fields` return **true stresses** by default: each observation point takes the shear
modulus of the region it lies in, from `mesh.modulus_at(x, y)`. Displacements need no scaling. Choose otherwise with
`mu_field`:

- `None` (default): from the mesh. A mesh without moduli gives reference-medium stresses.
- a number, or a callable `mu_field(x, y)`: the true modulus at the points.
- `"reference"`: the unscaled stresses of the reference medium.

`Mesh.modulus_at(x, y)` finds the nearest interface (`"h"`) or traction (`"t"`, `"t_local"`) element and returns its
`mu_minus` or `mu_plus`, depending on which side of it the point lies. At a shared node it uses the element making the
smallest angle with the point, and a point exactly on an element gets `mu_minus`. The moduli of `"s"`, `"u"` and
`"u_local"` elements are ignored, since `solve` does not use them either. So the regions must be closed by `"h"`, `"t"`
and `"t_local"` elements, as `plot_mesh` checks.

### Plotting on a grid

`plot_fields` evaluates the fields on a regular grid with `evaluate_fields` and draws one filled-contour panel per
component, with the mesh on top. It returns `(fig, axes, fields)`; `axes[i, 0]` is panel `i`, so you can add to the
plots.

- **`n=(nx, ny)` is the number of grid points**, not the spacing: the spacing is `(xlim[1] - xlim[0]) / (nx - 1)` in
  $x$, and likewise in $y$. Use the same spacing in both, since the panels have an equal aspect ratio.
- **`mask(X, Y)` returns True where the fields are plotted.** For example `mask=lambda X, Y: Y < 0` hides
  everything above a flat free surface. The mask affects the plots only.
- **`fields`** holds every field of the geometry and every `derived` quantity on the whole grid, unmasked, plus the
  grid coordinates `"x"` and `"y"`.
- **`derived={name: function}`** adds quantities computed from the fields, for example
  `{"pressure": lambda f: (1 + nu) * (f["sxx"] + f["syy"]) / 3}`; list the name in `components` to plot it.
- **Background fields are not added.** A remote field passed to `solve` as `background` is not included; for total
  fields call `evaluate_fields(..., background=bg)`.
- **Memory:** every grid point is evaluated against every unknown at once, about 40 bytes per point per unknown in
  plane strain (24 in antiplane). For 9000 points and 1000 unknowns that is about 360 MB. For larger grids, call
  `evaluate_fields` on parts of the grid in turn.
- Grid points on or very close to an element can show spikes (displacement jumps across slip elements, traction
  across force elements, and stress is singular at element ends). Mask them, or shift the grid so that no grid line
  runs exactly along an element.

## Lower-level API

`bemcs.get_kernels`, `get_slip_kernels` and `get_force_kernels` return displacement and stress kernels for any
basis at arbitrary observation points, with a `KernelInfo` describing the array layout. `traction_kernels` and
`kernel_matrix` build traction rows and flattened matrices from them. Use these to assemble custom systems, for
example with friction. See the {doc}`../api`.
