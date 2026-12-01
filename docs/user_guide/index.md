# User guide

Read the pages in order for a first model. Each one stands alone as a reference afterwards.

| Page | What it covers |
| --- | --- |
| {doc}`concepts` | geometries, slip and force elements, orientation and sign conventions, nodes |
| {doc}`mesh_input` | boundary conditions, shear moduli, mesh files, connectivity files, rheology and density tables |
| {doc}`bases` | slip hats, quadratic force hats, trapezoids as an option, where force chains are cut |
| {doc}`solving` | `solve`, the row rules, free bodies, using and plotting the solution |
| {doc}`heterogeneous` | material interfaces and piecewise-uniform elastic media |
| {doc}`gravity` | flat and circular gravity, self-gravity, density input |
| {doc}`viscoelastic` | Maxwell and Burgers regions: the operator, its states, relaxation in time, fault laws |
| {doc}`greens_functions` | displacements, stresses and fault tractions for unit slip, for inversions and earthquake-cycle models |

A typical workflow:

1. Build the element geometry and a `bemcs.Mesh` with boundary conditions and moduli ({doc}`mesh_input`).
2. Check it: `bemcs.plot_mesh(mesh)` and `print(mesh.domain(geometry=...))`.
3. Solve: `bemcs.solve` for an elastic problem, `bemcs.get_greens_functions` for unit-slip responses, or
   `bemcs.ViscoelasticOperator` for relaxation in time.
4. Evaluate: `mesh.values_on_elements`, `bemcs.evaluate_fields`, `bemcs.plot_fields`.
5. Refine the mesh and compare. Read {doc}`../limitations` for what only refinement reveals.

```{toctree}
:maxdepth: 2
:hidden:

concepts
mesh_input
bases
solving
heterogeneous
gravity
viscoelastic
greens_functions
```
