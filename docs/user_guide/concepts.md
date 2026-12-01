# Concepts

## Geometries

`bemcs` solves 2-D linear elasticity in two geometries, chosen with the `geometry=` argument:

- `"antiplane"`: one displacement component $u_z$ out of the plane; stresses $\sigma_{xz}$, $\sigma_{yz}$.
- `"planestrain"`: in-plane displacements $u_x$, $u_y$; stresses $\sigma_{xx}$, $\sigma_{yy}$, $\sigma_{xy}$, with
  a uniform Poisson's ratio `nu`.

## Elements and source types

A mesh is a set of straight line elements. Each element is a source of one of two types:

**Slip elements** carry a displacement discontinuity (slip). Faults, cracks, and boundaries where displacement or
traction is prescribed are slip elements. Slip varies quadratically along each element.

**Force elements** carry a line force. They represent material interfaces: a jump in shear modulus is replaced by
an equivalent force on the interface, so the homogeneous-medium kernels can be used everywhere. The same elements
carry the sources of viscous flow and the buoyancy of density interfaces. Force varies quadratically along each
element.

By default an element with boundary condition `"h"` (a material interface) is a force element and every other
element is a slip element ({doc}`mesh_input` says how to choose otherwise).

## Bases

Element coefficients are combined into the unknowns of the solve through a basis. The defaults are the general
quadratic form for slip and one quadratic hat per element for force:

| Source | Default | Alternative |
| --- | --- | --- |
| slip | `"quadratic"`: 3 coefficients per element and direction, with continuity rows | `"hat"`: one one-ring hat per non-tip element and direction; the same solution, smaller |
| force | `"hat"`: one quadratic hat per element and direction | `"trapezoid"`: the older piecewise-linear basis |

{doc}`bases` describes them and says which to use.

## Material properties live on element sides

A region has no entry of its own. Its properties are given on the sides of the elements that bound it:

| Property | Where | Used by |
| --- | --- | --- |
| shear modulus | `mu_minus`, `mu_plus` of every element | all solvers |
| viscosity (Maxwell, Burgers) | a rheology table, one row per viscous element side | `ViscoelasticOperator` |
| density | a density table, one row per element side with material | gravity |
| Poisson's ratio | one number, `nu`, an argument of the solver | plane strain |

`mesh.domain(geometry=...)` reads the regions and bodies from the mesh and checks that the element sides around
each node agree; `print` it for a summary.

## Orientation and sign conventions

- Each element runs from node 1 `(x1, y1)` to node 2 `(x2, y2)`. Its unit tangent points from node 1 to node 2.
- The unit normal is the tangent rotated by +90 degrees.
- The **-n side** of an element is the side opposite its normal; the **+n side** is the side its normal points to.
  `mu_minus` and `mu_plus` are the shear moduli on those two sides.
- Local components are written $(t, n)$: along the tangent and along the normal. Global components are $(x, y)$.
- Reversing an element's orientation flips its tangent and normal, so local slip and traction values, and the
  roles of `mu_minus` and `mu_plus`, change sign or swap with it.

Use `bemcs.plot_mesh(mesh)` to draw the elements with their normals and the moduli on each side.

## Nodes: tips, overlaps and triple junctions

Where elements meet, `bemcs` imposes conditions on slip (handled automatically from the mesh topology):

- **Overlap node** (two elements): slip and slip gradient are continuous.
- **Open node** (fault tip): **clamped**, slip and slip gradient are zero. The element at a tip carries no boundary
  condition of its own; it only tapers the slip to zero. Extend a fault by one element beyond the region where
  you need to prescribe conditions.
- **Triple junction** (three elements): slip is conserved (the slip entering the junction equals the slip leaving
  it) and the slip gradients satisfy compatibility conditions. One branch must point into the junction and two out
  of it, or two in and one out. A junction where all three elements start, or all three end, is rejected with an
  error that names the elements; reverse one branch (and flip its boundary values) to fix it.
- Four or more elements at one node are not supported.
