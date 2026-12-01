# Theory

One idea runs through every page: keep the kernels of a **homogeneous elastic full space**, and represent
everything else by sources on boundaries.

| Page | Boundary source | What it represents |
| --- | --- | --- |
| {doc}`continuous_sources` | quadratic slip, continuous with its gradient across nodes | faults, cracks, free surfaces and walls, without singular stresses at element ends |
| {doc}`heterogeneous` | a line force on each interface | a jump of shear modulus, in one reference medium |
| {doc}`force_hats` | quadratic force hats; element-mean rows | second-order accuracy at interfaces, independent of the stiffness contrast |
| {doc}`viscoelastic` | the same line forces, with states; in plane strain a pressure layer | Maxwell and Burgers flow as a linear state-space model |
| {doc}`gravity` | displacement-dependent tractions on density surfaces | buoyancy and self-gravity, as changes from a hydrostatic state |

The functions that implement each source are listed in {doc}`../kernels`.

```{toctree}
:maxdepth: 2
:hidden:

continuous_sources
heterogeneous
force_hats
viscoelastic
gravity
```
