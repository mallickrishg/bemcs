# What bemcs can do

`bemcs` solves 2-D boundary value problems on meshes of straight line elements. Only boundaries are meshed:
faults, free surfaces, material interfaces. This page lists what is supported, what warns, and what is refused.

**Legend**

- **yes**: supported and tested.
- **warns**: runs, with a named warning that says what to change.
- **refused**: raises an error.
- **no**: not available.
- **n/a**: does not apply.

## Elastic problems

| Feature | Antiplane | Plane strain | Notes |
| --- | --- | --- | --- |
| Faults and cracks with prescribed slip, displacement or traction | yes | yes | {doc}`user_guide/mesh_input` |
| Mixed conditions per component (for example a roller) | n/a | yes | one condition type per component |
| Kinks and triple junctions | yes | yes | four or more slip elements at one node: refused |
| Free surfaces and topography | yes | yes | traction-free slip elements |
| Fault tips | clamped | clamped | slip and slip gradient go to zero; no crack-tip singularity |
| Piecewise-uniform shear modulus | yes | yes | interface (`"h"`) elements; one Poisson's ratio everywhere |
| Fault crossing an interface | yes | yes, warns unless refined | `CrossingRefinementWarning` |
| Fault lying on an interface | yes | yes | `OverlapRefinementWarning` unless slip nodes are force nodes |
| Remote (background) stress | yes | yes | `uniform_background` |
| Free bodies (traction conditions all round) | yes | yes | rigid modes are gauged automatically |
| Cavity with a net load | warns | warns | a point source is added (`NetLoadWarning`) |
| Bodies driven by a force or torque | force | force and torque | `solve(driven=...)` |
| Green's functions for unit slip | yes | yes | {doc}`user_guide/greens_functions` |
| Spatially varying Poisson's ratio | n/a | no | `nu` is one number for the whole model |

## Gravity

| Feature | Antiplane | Plane strain | Notes |
| --- | --- | --- | --- |
| Flat gravity, uniform $g$ | n/a (refused) | yes | {doc}`user_guide/gravity` |
| Radial gravity, $g(r)$ or from the mesh densities | n/a | yes | disks and annuli |
| Self-gravity | n/a | yes, circular domains only | warns on an unbounded region |
| Free surface, ocean as an outside density | n/a | yes | a static load; no meshed fluid layer |
| Density interfaces | n/a | yes | warns when steeper than 30 degrees or ending at a bare tip (`GravityGeometryWarning`) |
| Denser material above lighter | n/a | warns | `GravityInstabilityWarning`; elastic solves are fine |
| Fault inside uniform density | n/a | yes | no gravity term |
| Fault on a density interface | n/a | refused | |

## Viscoelasticity

| Feature | Antiplane | Plane strain | Notes |
| --- | --- | --- | --- |
| Maxwell and Burgers regions | yes | yes | {doc}`user_guide/viscoelastic` |
| Interfaces with a rheology contrast | yes | yes | equal moduli allowed |
| Traction boundaries of a viscous region | yes | yes | |
| Fault with prescribed slip inside a viscous region | yes | yes | plane strain: the pressure jumps across the fault |
| Fault with prescribed slip on an interface with a rheology contrast | yes | yes | coincident slip and interface elements sharing nodes; plane strain: tractions at `fault_on_interface` |
| Traction crack inside a viscous region | not treated as a crack | refused | prescribe slip instead |
| Closed-form relaxation (`relax`, `displacement_change`) | yes | yes | |
| Relaxed end state (`asymptote`) | yes | yes; raises when there is no finite relaxed state | |
| `state_space` (matrices with velocity outputs) | yes | yes | plane strain: outputs interleaved (ux, uy per point) |
| `background_rate` (remote stress rate) | yes | yes | plane strain: (sxx, syy, sxy); not verified with gravity |
| Background stress in the initial state | yes | yes | `initial_state(background=...)` |
| Driven bodies | yes | yes | refused when the driven elements sample a viscous side |
| Gravity | n/a | yes: flat, radial, self-gravity | |
| Stability check of the operator | no | yes | `SpuriousGrowthWarning` |
| Viscous region open at a mesh truncation | warns | warns | `TruncatedPlateWarning` |
| Interface ending on the open tip of a clamped boundary | warns | warns | `ClampedTipWarning` |
| Elements longer than the gap to a facing surface | no check | warns | `ThinLayerResolutionWarning` |
| Poisson's ratio 1/2 | n/a | refused | the elastic part stays compressible |
| Power-law bulk rheology | no | no | mesh a shear zone as a fault with your own law |

## Bases and rows

| Choice | Options | Default |
| --- | --- | --- |
| Slip basis | `"quadratic"` (general form), `"hat"` (reduced form) | `"quadratic"` |
| Force basis | `"hat"` (quadratic hats), `"trapezoid"` | `"hat"` |
| Interface rows, `h_rows` | `"mean"`, `"all"`, `"point"` | `"mean"` for force hats, `"point"` for trapezoids |
| Traction rows on slip elements, `t_rows` | `"mean"`, `"all"`, `"point"` | `"mean"` |
| Kernel backend | numba, numpy | numba when installed |

See {doc}`user_guide/bases` and {doc}`user_guide/solving`.

## Outputs

| Output | Function |
| --- | --- |
| Slip or force along the elements | `Mesh.values_on_elements` |
| Displacement and true stress anywhere | `evaluate_fields`, `plot_fields` |
| Green's functions and fault traction kernels | `get_greens_functions` |
| Regions, bodies and rigid modes of a mesh | `Mesh.domain` |
| Viscoelastic states, displacements and velocities in time | `ViscoelasticOperator` |
| Kernels for custom systems | {doc}`kernels` |

## Not in scope

- 3-D problems.
- Volume sources and smoothly varying moduli: materials are piecewise uniform.
- Crack-tip singular elements.
- Nonlinear fault laws: `bemcs` provides the linear operators, and the law is yours.

The accuracy and the conditions of each feature are in {doc}`limitations`.
