# Kernels reference

A kernel gives the displacement and stress at observation points for a unit source in a **homogeneous full
space** with reference shear modulus `mu` (and Poisson's ratio `nu` in plane strain). Free surfaces, interfaces,
viscosity and gravity are all built from these full-space kernels by the solver; none of them is a kernel
argument.

Most users never call a kernel directly: `solve`, `evaluate_fields`, `get_greens_functions` and
`ViscoelasticOperator` do it. This page lists what exists, for building custom systems and for reading the code.

## The families at a glance

| Family | Source on a straight element | Geometries | Function | Used by |
| --- | --- | --- | --- | --- |
| Quadratic slip | displacement discontinuity with 3 coefficients per direction (slip at $s = -2w/3,\ 0,\ +2w/3$) | antiplane, plane strain | `bemcs.bemAssembly.element_kernels_slip` | every slip element: faults, cracks, free surfaces, walls |
| Quadratic line force | force density with 3 nodal values per direction (start node, midpoint, end node) | antiplane, plane strain | `bemcs.force_quadratic.element_kernels_force_quadratic` | force hats (the default force basis) |
| Linear line force | force density with 2 linear ramps per direction | antiplane, plane strain | `bemcs.bemAssembly.element_kernels_force` | trapezoids; the `"linear"` and `"constant"` force bases; the fault layer of the plane-strain viscoelastic operator |
| Pressure layer ($H$ kernels) | double layer of $[\mathcal P]$ and single layer of $[\partial_n\mathcal P]$, quadratic densities | plane strain | `bemcs.pressure_layer.element_kernels_pressure_q` | plane-strain viscoelasticity: the pressure-gradient body force of viscous flow |
| Quadratic Kelvin line force (pressure-layer module) | the plane-strain quadratic line force, from the same moments | plane strain | `bemcs.pressure_layer.element_kernels_line_force_q` | the line force $\mu_0[\mathcal P]\,\mathbf n$ that the operator takes out of the pressure layer on mesh boundaries |
| Scalar Laplace layers | single and double layer of $G = -\ln r/(2\pi)$ | scalar | `bemcs.pressure_layer.laplace_q` (quadratic), `laplace_element_integrals` (linear ramps) | the Dirichlet-to-Neumann map of the pressure; the self-gravity potential |
| Point sources | a point (line) force; in plane strain also a point rotation | antiplane, plane strain | `bemcs.kelvin_point_source_disp`, `kelvin_point_source_stress`, `laplacian_pointforce_disp`, `laplacian_pointforce_sx`, `laplacian_pointforce_sy` | completion sources of cavities with a net load; reaction sources of held bodies |
| Triangle force | uniform body force on a triangle | antiplane, plane strain | `bemcs.displacements_stresses_triangle_force_antiplane`, `..._planestrain` | stand-alone; not used by `solve` (needs `quadpy`) |
| Uniform background | a uniform remote stress with its displacement | antiplane, plane strain | `bemcs.uniform_background` | `solve(background=...)`, `initial_state(background=...)` |

The theory behind each family: slip and force in {doc}`theory/continuous_sources` and {doc}`theory/force_hats`;
the pressure layer in {doc}`theory/viscoelastic`; the self-gravity potential in {doc}`theory/gravity`.

## Kernels through a basis

The element kernels above are combined into the unknowns of a solve by a basis transform ({doc}`user_guide/bases`).
Three functions return kernels for a chosen basis:

| Function | Sources | `basis` |
| --- | --- | --- |
| `bemcs.get_kernels(x_obs, y_obs, mesh, geometry=..., mu=1.0, nu=None)` | every source of a `Mesh`, slip first, then force | the mesh's bases |
| `bemcs.get_slip_kernels(x_obs, y_obs, els, geometry=..., mu=..., basis="quadratic")` | slip on all elements of `els` | `"quadratic"` (3 per element), `"constant"` (1 per element), `"hat"` |
| `bemcs.get_force_kernels(x_obs, y_obs, els, geometry=..., mu=..., basis="hat")` | line force on all elements of `els` | `"hat"`, `"quadratic"` (3 nodal values per element), `"linear"` (2 ramps), `"constant"`, `"trapezoid"` |

Each returns `(U, S, info)`:

| Array | Antiplane | Plane strain |
| --- | --- | --- |
| `U` (displacement) | `(n_obs, n_src, 1)`: $u_z$ | `(n_obs, n_src, 2, 2)`: $[u_x, u_y] \times [t, n]$ |
| `S` (stress) | `(n_obs, n_src, 2)`: $[\sigma_{xz}, \sigma_{yz}]$ | `(n_obs, n_src, 3, 2)`: $[\sigma_{xx}, \sigma_{yy}, \sigma_{xy}] \times [t, n]$ |

The last plane-strain axis is the direction of the source in its element's local frame: shear $t$ or normal $n$.
`info` is a `KernelInfo` that describes every axis and source coefficient; `print(info)` summarises it.

Two helpers turn these arrays into rows of a system:

- `bemcs.traction_kernels(S, nx, ny, sx=None, sy=None)`: the traction $\sigma\cdot n$ on planes with unit normal
  `(nx, ny)`, global, or local when the tangent `(sx, sy)` is given;
- `bemcs.kernel_matrix(K)`: flattens a kernel array into a matrix block, rows by observation point then component,
  columns by source then direction.

Stresses are those of the **reference medium**. In a heterogeneous model the true stress at a point is the
reference stress times $\mu(\mathbf x)/\mu_0$; `evaluate_fields` does this scaling.

## Slip kernels

- Slip on an element is quadratic. The three shape functions equal 1 at one of $s = -2w/3,\ 0,\ +2w/3$ and 0 at
  the other two.
- The kernels are closed forms, expanded about the nearest element end, so they stay accurate to the float64
  limit close to nodes: at a distance $d$ from a node of an element of length $L$ the relative rounding error is
  about $10^{-16}\,L/d$.
- The stress of a single element is singular at its ends. The singular parts cancel between neighbouring
  co-planar elements when slip and slip gradient are continuous, which the bases enforce.

## Line-force kernels

- **Antiplane:** the integral of $\ln r/(2\pi\mu)$ against the force density (the convention is
  $\mu\nabla^2 u = f\,\delta$).
- **Plane strain:** the integral of the Kelvin solution.
- Across a force element the traction jumps by the force density, and the displacement is continuous.
- A point exactly on an element gets the average of the two sides.
- The quadratic kernels use closed-form element moments within 4 half-lengths of the element and 16-point
  Gauss-Legendre quadrature beyond.

With nodal values $(0, 1/2, 1)$ and $(1, 1/2, 0)$ the quadratic kernels reproduce the two linear ramps.

## Viscoelastic kernels (plane strain)

Antiplane viscoelasticity needs **no new kernel**: its sources are line forces on interfaces, which the force
kernels already give. Plane strain adds the following.

| Piece | What it represents | Function |
| --- | --- | --- |
| Pressure layer | the displacement and stress of the body force $\mu_0\nabla\mathcal P$ of viscous flow, as layers on the surfaces where $\mathcal P$ jumps: $u_i = \mu_0\int([\mathcal P]\,\partial_{n'}H_i - H_i\,[\partial_{n'}\mathcal P])\,dS'$ with $H_i = c\,r_i\ln r$, $c = (1-2\nu)/(8\pi\mu_0(1-\nu))$ | `element_kernels_pressure_q` (quadratic); `element_kernels_pressure` (linear ramps, kept as an independent check) |
| Trace of the pressure | continuous piecewise-quadratic values of $\mathcal P$ along each face, from the pressure samples | `run_trace` |
| Dirichlet-to-Neumann map | the normal derivative $\partial_n\mathcal P$ on the boundary of a viscous region from samples of the harmonic $\mathcal P$ inside it | `dtn_two_point`, `dtn_one_point`, with `laplace_q` |
| Fault layer | a line force on a fault inside viscous material whose two faces relax differently (moduli that differ across the fault) | linear line-force kernels (`element_kernels_force`) |
| Element moments | $\int s^k\,\phi(x-s, y)\,ds$ for $\phi \in \{\ln r,\ t\ln r,\ y\ln r\}$ and their derivatives; the building blocks of the quadratic line force and the pressure layer | `bemcs.pressure_layer.moments` |

All of these live in `bemcs.pressure_layer` unless noted. Layouts: column `3 e + j` for node `j` of element `e`
(0: start node, 1: midpoint, 2: end node); `U` is `(n_obs, 3 n_els, 2, 2)` = $[u_x, u_y] \times$ [double, single]
and `S` is `(n_obs, 3 n_els, 3, 2)`.

The **pressure states** themselves use no new kernel: the reference mean stress comes from the slip and force
stress kernels, $(1+\nu)(\sigma_{xx} + \sigma_{yy})/3$.

## Gravity

Gravity adds no elastic kernel. Its rows use the displacement kernels above at the collocation points. Two
pieces are specific to it:

- **The gauge length.** With gravity every displacement kernel is measured against $\ln(r/r_0)$, with $r_0$ the
  `"gauge_length"` of the gravity dict ({doc}`user_guide/gravity`).
- **Self-gravity.** The potential of the displaced surface mass is a logarithmic single layer
  (`laplace_element_integrals`).

## Sources that complete the representation

Slip elements alone cannot represent every load. `solve` adds a few point sources and constraint rows by itself
({doc}`user_guide/solving`):

| Piece | When | Function |
| --- | --- | --- |
| Completion sources | a closed loop of traction-only slip elements carries a net force or torque (a loaded cavity): a point force, and in plane strain a point rotation, inside the loop | `bemcs.completion_sources` |
| Gauge rows | a bounded body with traction conditions only can move rigidly: one row per rigid mode sets it to zero, and one load column absorbs data with no equilibrium | `bemcs.bemAssembly.gauge_border` |
| Reaction sources | a region enclosed by displacement conditions only: a point source inside carries the load the held boundary transmits | `bemcs.bemAssembly.reaction_sources` |
| Driven-body rows | a body driven by a prescribed force or torque: an unknown rigid motion and a resultant row | `bemcs.bemAssembly.driven_border` |

## Backends

The slip, line-force and quadratic pressure-layer kernels each have a numba and a plain-numpy implementation of
the same formulas. `use_numba=None` (the
default) uses numba when it is installed, unless the environment variable `BEMCS_NUMBA=0`; `use_numba=False`
forces numpy. The first numba call compiles and caches.
