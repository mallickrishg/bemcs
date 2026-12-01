# User guide

- {doc}`concepts`: geometries, element types, bases, orientation and sign conventions.
- {doc}`mesh_input`: boundary conditions, shear moduli, mesh files and connectivity files.
- {doc}`solving`: `solve`, where conditions are sampled, and evaluating and plotting the solution.
- {doc}`heterogeneous`: material interfaces and piecewise-uniform elastic media.
- {doc}`greens_functions`: displacements, stresses and fault tractions for unit slip on each part of a fault, for
  inversions and earthquake-cycle models.

Before trusting a result, read {doc}`../limitations`: what bemcs refuses, what it warns about, and what only mesh
refinement reveals, for elastic, viscoelastic and gravity problems.

```{toctree}
:maxdepth: 2
:hidden:

concepts
mesh_input
solving
heterogeneous
greens_functions
```
