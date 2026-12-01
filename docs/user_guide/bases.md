# Bases: slip hats, force hats, trapezoids

Every element carries a few coefficients (three per quadratic slip or force element and direction). A **basis**
combines them into the unknowns of the solve. Choose it with `Mesh(basis={"slip": ..., "force": ...})`.

| Source | Basis | Unknowns | Notes |
| --- | --- | --- | --- |
| slip | `"quadratic"` (default) | 3 per element and direction | General form: continuity of slip and slip gradient is imposed by extra rows. |
| slip | `"hat"` | 1 per non-tip element and direction | Reduced form: one-ring hats satisfy continuity by construction. Same solution as `"quadratic"`, smaller and better conditioned. Required by `get_greens_functions`. |
| force | `"hat"` (default) | 1 per force element and direction | Quadratic hats: a $C^1$ piecewise-quadratic force density along each chain of force elements, free at chain ends, cut at junctions and fault crossings. |
| force | `"trapezoid"` | 1 per 3-element patch and direction | The older, piecewise-linear basis. Still accepted. First order where the force density varies, and the error is multiplied by the stiffness contrast. |

The lower-level kernel functions (`get_slip_kernels`, `get_force_kernels`) also accept the element bases
themselves (`"quadratic"`, `"linear"`, `"constant"`); see {doc}`../kernels`. `solve` uses the bases in the table.

## Slip hats

A **one-ring hat** belongs to one slip element. It is non-zero on that element and its immediate neighbours (every
element that shares one of its end nodes), equals 1 at its own element centre, and goes to zero with zero slope at
the edge of that neighbourhood.

- On a straight run it spans three elements.
- At a triple junction the neighbourhood includes both other branches, so the hat satisfies the junction
  conditions (slip conservation and the gradient conditions) by construction.
- Tip elements carry no hat. They only taper the slip of their neighbour's hat to zero.

`Mesh` builds the hats from the mesh topology. To choose them yourself, pass a slip connectivity (see
{doc}`mesh_input`). The construction is in {doc}`../theory/continuous_sources`.

## Force hats (the default)

Force elements carry a line force with a quadratic density. Along each **chain** of force elements, the hats are
the quadratic B-splines of the chain, in arc length: the hat of an element spans that element and its two
neighbours and has unit value at its own centre. Inside a chain the force hats are the same functions as the slip
hats.

Two things differ from slip:

- **Chain ends are free.** The force density is not zero where an interface ends on a wall, a free surface,
  another interface or a mesh truncation. The end value is extrapolated from the nearest hats, so the basis
  contains every quadratic up to the end of a chain of three or more elements (every linear function on two
  elements, a constant on one).
- **Chains are cut where the force density can jump.** Each side of a cut is a free end.

Force hats follow the mesh topology and take no connectivity file.

### Where chains are cut

| Break point | Where | How to list them |
| --- | --- | --- |
| Fault crossing | a fault crosses an interface | `mesh.fault_crossings` |
| End of a slip/force overlap | a traction crack or boundary lying on an interface ends (a prescribed-slip fault tapers smoothly and needs no cut) | included in `mesh.trapezoid_restart_points()` |
| Force junction | three or more force elements meet, for example a layer interface meeting a vertical contact | `mesh.force_junctions`, `bemcs.force_junctions(els, labels)` |
| Open force end | a force chain ends on a traction boundary, for example a free surface | `mesh.force_open_ends` |

`mesh.trapezoid_restart_points()` returns all of them (the name is historical: the trapezoid layout restarts at
the same points).

In plane strain, also refine the force elements around a fault crossing, for example 4 times finer within about
one fault length of it. `solve` issues a `CrossingRefinementWarning` when the interface elements at a crossing are
not finer than the fault elements.

Where a fault lies **on** an interface (coincident slip and force elements), make every slip node inside the
overlap a force node too: an integer number of force elements per slip element. Otherwise `Mesh` issues an
`OverlapRefinementWarning`.

### Rows that go with force hats

Each force hat has one interface row per direction. By default the row is the **mean of the interface condition
over the element** near kinks, junctions, tips and crossings, and the value at the element centre elsewhere. This
is the `h_rows` argument of `solve`; see {doc}`solving`. The reason is in {doc}`../theory/force_hats`.

## Trapezoids (optional)

```python
mesh = bemcs.Mesh(els, basis={"slip": "hat", "force": "trapezoid"}, ...)
```

A trapezoid spans three force elements: unit force on its middle element, falling linearly to zero over the two
outer ones. Trapezoids are centred on every other element along a chain, so neighbours share one element.

Use them only to reproduce older results. Their limits:

- **Accuracy.** A trapezoid layout cannot represent a linear force density. At a stiff/soft interface the
  resulting error is first order in the element length and is multiplied by the stiffness contrast. For a stiff
  circular inclusion at 100:1 the stress at its centre is 9 % off at 256 elements with trapezoids and 0.5 % with
  force hats and the default rows (see {doc}`../theory/force_hats`).
- **Rows.** Only centre collocation is available: `h_rows` must be `None` or `"point"`.
- **Odd counts.** Stride-2 trapezoids cover every interior node of a segment with an odd number of elements. With
  an even number, the node next to one end is left uncovered and its force is pinned to zero. `solve` then issues
  a `PinnedForceWarning`. Use an odd count between break points (refining by 3 keeps it odd), or the force hats.
- **Crossings.** A trapezoid that spans a break point misrepresents the force there
  (`TrapezoidCrossingWarning`). The default layout restarts at the break points; with your own connectivity,
  start from `mesh.split_force_trapezoids()`.

A force connectivity (rows `e1, e2, e3`, exactly three columns) applies to trapezoids only; the format is in
{doc}`mesh_input`.

## Which basis should I use?

- **Slip:** `"hat"` for production runs and for Green's functions. `"quadratic"` gives the same answer and is
  useful when you want the element coefficients and the continuity rows explicitly.
- **Force:** `"hat"`, with the default rows.
