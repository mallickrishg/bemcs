# Heterogeneous elasticity: equivalent body forces

## Equivalent body force

For an isotropic medium with uniform Poisson's ratio $\nu$ and spatially varying shear modulus $\mu(\mathbf{x})$,
plane-strain Hooke's law is

$$
\sigma_{ij} = 2\mu\,\varepsilon_{ij} + \frac{2\mu\nu}{1-2\nu}\,\delta_{ij}\,\varepsilon_{kk}.
$$

Writing equilibrium for this medium and moving the terms that contain $\nabla\mu$ to the right-hand side gives the
equations of a *homogeneous* medium loaded by an equivalent body force. For a piecewise-uniform medium,
$\nabla\mu$ is non-zero only on the interfaces, so the body force collapses to a line force on each interface, and
only the interfaces need to be meshed. In antiplane strain the same argument applies to the single displacement
component $u_z$.

## Sharp-interface condition

Let $C = 2\varepsilon + \frac{2\nu}{1-2\nu}\operatorname{tr}(\varepsilon) I$, so that $\sigma = \mu C$. The true
traction $t = \mu\, C \cdot n$ is continuous across an interface. In a reference medium of modulus $\mu_0$ the
interface must carry the line force

$$
F = \mu_0\, t \left(\frac{1}{\mu_-} - \frac{1}{\mu_+}\right),
$$

where $\mu_-$ and $\mu_+$ are the moduli on the $-n$ and $+n$ sides. The reference traction
$S_{\mathrm{ref}} \cdot n$ jumps across the interface, so it must be sampled on one side. Sampling on the side with
modulus $\mu_{\mathrm{side}}$ gives

$$
F = \kappa\, (S_{\mathrm{ref}} \cdot n)_{\mathrm{side}}, \qquad
\kappa = \mu_{\mathrm{side}}\left(\frac{1}{\mu_-} - \frac{1}{\mu_+}\right),
$$

that is $\kappa = 1 - \mu_-/\mu_+$ on the $-n$ side and $\kappa = \mu_+/\mu_- - 1$ on the $+n$ side
(`bemcs.interface_kappa`). Both choices give the same solution.

## Linear system

The unknowns are the slip coefficients $s$ and the force coefficients $f$. The rows are:

- **slip (`"s"`) rows:** slip at an element centre equals the prescribed value;
- **displacement (`"u"`) and traction (`"t"`) rows:** sampled on the element where the quantity is continuous
  there, and just off it on one side where it jumps; tractions are true tractions,
  $(\mu_{\mathrm{side}}/\mu_0)\, S \cdot n$;
- **interface (`"h"`) rows:** the force density minus $\kappa$ times the sampled reference traction equals zero,
  with contributions from both slip and force sources. The row is taken at the element centre on straight runs and
  as a mean over the element near kinks, junctions, tips and crossings ({doc}`force_hats`);
- **continuity rows:** in the general form only.

## One reference medium for everything

The same device carries the rest of the physics. Any effect that can be written as a body force in the reference
medium, and that vanishes inside regions of uniform material, becomes a source on the interfaces:

- a jump of shear modulus: the line force above;
- viscous flow of a Maxwell or Burgers region: a line force whose rate depends on boundary states, and in plane
  strain a pressure layer ({doc}`viscoelastic`);
- gravity: a buoyancy force on density interfaces and a restoring traction on free surfaces ({doc}`gravity`).

The elastic system matrix is assembled once and serves all three.

## Validation

The test suite checks:

- no contrast gives no interface force;
- very stiff and very compliant inclusions reproduce rigid-boundary and free-surface solutions;
- true traction is continuous across interfaces at collocation points;
- the solution does not depend on the sampled side;
- reversing or mirroring the problem gives identical or mirrored fields;
- in antiplane, the exact bimaterial image solution, with second-order convergence;
- in plane strain, circular inclusions and layered tanks over a range of contrasts and Poisson's ratios, with
  second-order convergence ({doc}`force_hats` lists the measured errors).
