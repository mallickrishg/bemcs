# Known limitations

What bemcs cannot do, or does less accurately, and how each case shows up:

- **Refused:** `solve` or the operator raises an error.
- **Warned:** a named warning says what is wrong and how to change the mesh.
- **Silent:** nothing warns. Check these by refining the mesh.

The supported features are listed in {doc}`capabilities`. Each warning class is documented in the {doc}`api`.

## Geometry and the elastic solution

**Singularities at kinks and junctions.** Singular stresses cancel exactly only where neighbouring elements are
co-planar. At kinks and triple junctions a weak logarithmic singularity remains, set by the angle between the
elements. A stress that grows as you approach such a node is this geometric singularity, not numerical noise.
Refining the mesh reduces the angles and therefore the singularity.

**Triple-junction orientation.** One branch must point into a junction and two out, or the reverse. Junctions
where all three branches start, or all three end, are rejected. Nodes shared by four or more elements are not
supported.

**Fault tips are clamped.** Slip and slip gradient go to zero at tips, so crack-tip singularities are not
represented, and tip elements carry no boundary condition.

**Collocation points near another crack.** When a collocation point lies within about 0.1 element lengths of an
element of another crack, the condition there is ambiguous (stress jumps across a slipping crack) or poorly
resolved, and the solution can change erratically with small changes to the mesh. `solve` warns about these cases.

**Crack tangles that enclose blocks.** If cracks cut out a closed, traction-free block, the block can move almost
freely and slips are very large. That is the geometry, not the numerics.

**Narrow wedges with opening allowed.** Two nearly parallel branches at a junction (angle below about 10 degrees)
have a near-null mode in which the thin wedge between them slides as a block. With opening (normal slip) allowed,
the system is then poorly conditioned whatever the basis.

**Interface accuracy depends on the force basis and the row rule** (see {doc}`user_guide/solving`).
- **Default (quadratic force hats with element-mean rows):** second order, including on curved interfaces and
  where an interface meets a roller wall.
- **Trapezoids, or hats with point rows:** first order at kinks and junctions, and the interface condition
  multiplies that error by the stiffness contrast. A stiff inclusion at 100:1 has a 9 % stress error at 256
  elements, against 0.5 % with the default. Hats with point rows raise `PointRowsWarning`.

**Extreme contrast with Poisson's ratio near zero.** At 1000:1 and $\nu = 0$, the error where an interface meets a
wall converges more slowly than second order (0.04 % at element length 0.025 of the layer thickness). Silent.

**Material model.** Piecewise-uniform shear modulus with a uniform Poisson's ratio. Spatially varying Poisson's
ratio is not supported.

## Viscoelasticity and gravity

How to set these problems up is in {doc}`user_guide/viscoelastic` and {doc}`user_guide/gravity`; the formulation
is in {doc}`theory/viscoelastic` and {doc}`theory/gravity`.

### Refused

- **A fault on a density interface** (a prescribed-slip element with different densities on its two sides). Where
  the densities are equal, the gravity terms on the two faces cancel. Where they differ, they leave a jump in the
  gravity-corrected traction that depends on the slip. That condition has not been derived. Keep faults off
  density interfaces.
- **Traction cracks inside viscous material** (a traction element with viscous material and density on both
  sides). The physics is that of a fault. The obstacle is the state-space form: an unknown crack slip makes the
  pressure-layer input depend on the state rates. Instead, prescribe slip on the fault mesh and close the loop
  with your own friction or creep law through `ViscoelasticOperator.state_space` (antiplane and plane strain;
  see {doc}`user_guide/viscoelastic`).
- **A driven body whose elements sample a viscous side.** Drive the body through an elastic part, such as an
  elastic shell around the viscous region.
- **Plane-strain viscoelasticity needs $\nu < 1/2$.** The elastic part stays compressible, and only the viscous
  flow is incompressible.

### Warned

- **`ClampedTipWarning`:** an interface ends exactly on the open tip of a clamped (`'u'`) boundary that stops
  inside continuous material. This gives a spurious growing mode at every refinement. Stop the interface one
  element short of the wall, or give the wall's ends a traction condition.
- **`TruncatedPlateWarning`:** a viscous region, or a plate over one, ends at a truncation. A relaxed plate then
  carries its force to the end without decay, so the end condition acts at leading order. The pressure layer of an
  open region also drops its far boundary. That is harmless only when the viscous pressure decays faster than
  $1/r$, so sources with a net volume (opening slip) or a net load drift. Close the region where you can;
  otherwise extend the mesh far from the sources and grade it down toward the truncation.
- **`GravityGeometryWarning`:** flat gravity assumes a hydrostatic background, which needs level density
  boundaries. It fires for density interfaces steeper than 30 degrees and for density interfaces that end at a
  bare tip.
- **`GravityInstabilityWarning`:** a denser layer over a lighter one can be Rayleigh–Taylor unstable, and growth
  is then physical. An elastic layer above can hold it.
- **`ThinLayerResolutionWarning`, `SpuriousGrowthWarning`:** elements longer than the gap to a facing surface,
  or coarse elements at open chain ends, give spurious growing modes. Refine to element length at most the gap,
  and grade open ends to about a fifth of it.

### Silent: check by refinement

- **Opening slip in a closed viscous region** leaves a trapped pressure that never relaxes (the elastic part is
  compressible, and without gravity or a free surface nothing lets the volume out). It converges, but at late
  times the corners of the region make it first order: 0.8 % and 0.4 % at element lengths 0.1 and 0.05 for a
  fault on the side of a sealed rectangle, against 0.1 % or less before the pressure dominates.
- **Corners and dip changes of viscous regions** are first order. Grade the mesh toward them.
- **Modes whose exact relaxation rate is zero** can carry a small first-order error of either sign, which shows as
  a slow spurious growth in long runs under a constant load. Example: the uniform interface traction of a shell
  driven over a Maxwell annulus, +0.023 and +0.011 with 32 and 64 elements. It shrinks with refinement.
- **Very coarse truncated half-spaces** (meshes that already warn) can keep small spurious growing modes, at rates
  around $10^{-4}$.
- **The pressure layer** (the viscous pressure gradient carried across faults and boundaries) is checked to
  first order against exact solutions for a uniform Maxwell medium.
- **No restoring force without gravity.** A viscous region under a load that is not self-equilibrated creeps
  without bound when gravity is off: linearly in time, through zero eigenvalues. On a truncated half-space the
  creep rate grows like the logarithm of the mesh half-width (1.20 to 2.10 for half-widths 10 to 160 under a
  localized surface load), so the late response measures the mesh, not the physics. With gravity the same meshes
  settle to isostasy.
- **Late times with gravity on a truncated mesh** are limited by the truncation: doubling the mesh extent halved
  the error of a fault below a free surface.
- **The relaxed end state.** `asymptote` and `relaxed_displacement_change` raise when a zero mode appears to carry
  relaxation, which happens for some closed plane-strain regions with displacement-held boundaries. Use
  `displacement_change` at a late time instead.

### Model scope

- **Linear rheologies only:** Maxwell and Burgers. Power-law bulk rheology breaks the boundary-only reduction.
  A localized power-law shear zone can be meshed as a fault with your own law.
- **One Poisson's ratio for the elastic response and the relaxed fluid.** Problems whose exact relaxed state needs
  two different values cannot be modelled exactly. Example: an elastic lid over a viscous half-space.
- **Gravity:** uniform flat $g$, or radial gravity and self-gravity in circular domains.
- **Changes only:** prescribed tractions and displacements are changes from a hydrostatic background. Terms that
  need an absolute prestress are dropped.
- **Oceans:** a density outside the free surface is a static load. A meshed fluid layer is not supported.
