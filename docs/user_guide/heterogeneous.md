# Heterogeneous materials

`bemcs` handles **piecewise-uniform** elastic media: regions of uniform shear modulus separated by sharp
interfaces, with a uniform Poisson's ratio. Each interface is meshed with force elements (`bc_type` `"h"`), and the
jump in modulus is replaced by an equivalent line force on the interface. The kernels stay those of a homogeneous
reference medium.

## Setting up an interface

1. Mesh the interface with elements whose `bc_type` is `"h"`.
2. Give each interface element the two moduli: `mu_minus` on its -n side and `mu_plus` on its +n side.
3. Give every traction boundary (for example a free surface) the modulus of the material it bounds, on both sides.
4. Check with `bemcs.plot_mesh(mesh)`: every closed polygon of `"t"` and `"h"` elements should enclose one uniform
   modulus.

The force is represented by quadratic hats, one per interface element: a $C^1$ piecewise-quadratic force density
along each chain of interface elements, with the kernels of a quadratic line force. Every chain end is free. Where
a fault crosses the interface, or where interfaces meet (a force junction, for example a layer interface meeting a
vertical contact), the chain is cut and each side gets its own free force value. See {doc}`bases`.

The interface condition is imposed as a mean over the element near kinks, junctions, tips and crossings, and at
the element centre elsewhere, which keeps polygonal (curved) interfaces second order. See {doc}`solving`.

**Interfaces ending on boundaries.** An interface that ends on a wall or a free surface converges at second
order with the default rows, independently of the modulus contrast: a stiff lid over a layer 1000 times softer is
within 0.4 % at $h = 0.1$. **Known limitation:** with a viscoelastic region below, an interface that ends exactly
on the open tip of a clamped (`"u"`) boundary inside continuous material can give the operator a spurious growing
mode. End the interface one element short of the clamped boundary, or carry the boundary through.

## What is solved

With uniform $\nu$, the true traction $t = \mu\, C \cdot n$ is continuous across an interface. In the reference
medium $\mu_0$ this requires an interface line force

$$
F = \mu_0\, t \left(\frac{1}{\mu_-} - \frac{1}{\mu_+}\right).
$$

Sampling the reference traction $(S_{\mathrm{ref}} \cdot n)$ on one side gives
$F = \kappa\,(S_{\mathrm{ref}} \cdot n)_{\mathrm{side}}$ with $\kappa = \mu_{\mathrm{side}}(1/\mu_- - 1/\mu_+)$
(`bemcs.interface_kappa`). Both sides give the same solution. See {doc}`../theory/heterogeneous` for the
derivation.

## Stresses in each material

The solve works in the reference medium, whose stresses are the true stresses divided by $\mu/\mu_0$.
`evaluate_fields` and `plot_fields` undo this by default: each point takes the modulus of the region it lies in
(`Mesh.modulus_at`, from the interface and traction elements), so the returned stresses are true stresses in every
material. Pass `mu_field="reference"` for the reference-medium stresses (see {doc}`solving`).

## Accuracy

With the defaults (force hats, element-mean rows) the solution is second order in the element length, on straight
and curved interfaces and where an interface meets a wall, and the error does not grow with the stiffness
contrast.

| Case | Error |
| --- | --- |
| Stiff circular inclusion, 100:1, stress at its centre, 64 / 128 / 256 elements | 7.8 / 1.9 / 0.5 % |
| Stiff lid over a soft layer in a tank with roller walls, 100:1, $\nu = 0.25$, $h$ = 0.1 / 0.05 / 0.025 | 0.13 / 0.03 / 0.01 % |

Trapezoids, or force hats with `h_rows="point"`, are first order at kinks and junctions, and the interface
condition multiplies that error by the contrast (9 % and 8 % for the inclusion at 256 elements). See
{doc}`../theory/force_hats` and {doc}`../limitations`.

## Faults that reach or cross an interface

- **Slip:** a node shared by a slip element and an interface element is an open node for the fault: its slip
  tapers to zero there unless the fault continues on the other side.
- **Force:** the interface chain is cut at a fault crossing, and the force density takes a free value on each
  side.
- **Refine** the interface around a crossing in plane strain, for example 4 times finer within about one fault
  length of it; `solve` warns otherwise (`CrossingRefinementWarning`).
- **A fault lying on an interface** needs an integer number of interface elements per fault element
  (`OverlapRefinementWarning`).
- Stress is singular where a fault crosses a material contrast.

## Interfaces without a modulus contrast

An `"h"` element may have equal moduli on its two sides. It then carries no elastic force, but it marks a boundary
between regions that differ in viscosity ({doc}`viscoelastic`) or in density ({doc}`gravity`).
