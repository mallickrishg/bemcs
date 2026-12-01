# bemcs

**B**oundary **E**lement **M**ethod with **C**ontinuous **S**ources: 2-D boundary value problems (antiplane and
plane strain) for geophysics, in which only the boundaries are meshed: faults, free surfaces and material
interfaces.

It is built from two kinds of source, both continuous across element nodes:

- **quadratic slip elements**, whose slip and slip gradient are continuous, so the singular stresses of
  neighbouring elements cancel;
- **quadratic line-force elements**, which represent everything that a homogeneous medium lacks: contrasts of
  shear modulus, viscous flow and buoyancy all become forces on interfaces.

## What it does

| | Antiplane | Plane strain |
| --- | --- | --- |
| Faults, cracks, free surfaces, kinks and triple junctions | yes | yes |
| Piecewise-uniform shear modulus | yes | yes |
| Green's functions for slip inversions and earthquake-cycle models | yes | yes |
| Maxwell and Burgers viscoelasticity, as a small linear model in time | yes | yes |
| Gravity: flat, radial, self-gravity | no effect | yes |

The full list, with what warns and what is refused, is in {doc}`capabilities`.

## Where to start

- **New here?** {doc}`getting_started`: install and run a first solve.
- **What can it do?** {doc}`capabilities`.
- **Setting up a model?** The {doc}`user_guide/index`: conventions, meshes and boundary conditions, bases, the
  solver, heterogeneous materials, gravity, viscoelasticity, Green's functions.
- **Want the maths?** {doc}`theory/index`.
- **Which kernels exist?** {doc}`kernels`.
- **Before trusting a result:** {doc}`limitations`.
- **Learning by example?** {doc}`examples_index`, run on every build.
- **Looking up a function?** {doc}`api`.

```{toctree}
:maxdepth: 2
:hidden:

getting_started
capabilities
user_guide/index
theory/index
kernels
limitations
api
examples_index
```
