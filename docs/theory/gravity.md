# Gravity with relative changes

Gravity applies to plane strain. In antiplane strain the displacement is along strike, with no vertical or radial
component and no density change, so gravity has no effect.

## Background state

The background is hydrostatic: a pressure $p_0$ in a gravity field $\mathbf g = -g\,\hat{\mathbf e}$, with
$\nabla p_0 = -\rho_0\,g\,\hat{\mathbf e}$.

- **Flat:** $\hat{\mathbf e}$ is the upward unit vector and $g$ is constant.
- **Circular:** $\hat{\mathbf e} = \hat{\mathbf r}$, radial from a centre, and $g = g(r)$.

Everything below is a **change** from this state. Absolute stresses in the Earth are poorly known, and the model
needs none: only the densities and $g$.

## Incremental equations

Write $u_g = \mathbf u\cdot\hat{\mathbf e}$ for the vertical or radial displacement. The linearised static
equation for the incremental stress $\tau$ (the constitutive stress, elastic or viscoelastic) is

$$
\nabla\cdot\tau - \nabla(\rho_0\,g\,u_g) + g\,\hat{\mathbf e}\,\nabla\cdot(\rho_0\mathbf u) - \rho_0\nabla\phi_1 = 0,
\qquad \nabla^2\phi_1 = -4\pi G\,\nabla\cdot(\rho_0\mathbf u),
$$

with $\phi_1$ the change of the gravitational potential (self-gravity). The three gravity terms are the advection
of the hydrostatic prestress, the weight of the density change, and self-gravity.

## Modified stress

In a region of uniform density, the first and last gravity terms are a gradient. Define

$$
\chi = \rho_0\,(g\,u_g + \phi_1),\qquad \sigma' = \tau - \chi\,I .
$$

The equation becomes $\nabla\cdot\sigma' = -\rho_0\,g\,(\nabla\cdot\mathbf u)\,\hat{\mathbf e}$. The right-hand
side is dropped: its relative size is $\rho_0 g L/K$, and it does not grow as a viscous region relaxes, because
the bulk modulus $K$ does not relax. Then **$\sigma'$ obeys the ordinary equations** in each region, and the
existing kernels apply. Gravity is left on the surfaces only.

## One law on every surface

The physical traction $\tau\cdot\mathbf n$ is continuous across welded surfaces, so

$$
[\sigma'\cdot\mathbf n] = -[\chi]\,\mathbf n = -\big(g\,[\rho_0 u_g] + [\rho_0]\,\phi_1\big)\,\mathbf n ,
$$

with $[\cdot]$ the jump from the $-n$ to the $+n$ side.

| Surface | Condition |
| --- | --- |
| Free surface (outside empty) | $\sigma'\cdot\mathbf n = -\rho_0\,(g\,u_g + \phi_1)\,\mathbf n$ on the solid side: a restoring traction proportional to the displacement. An ocean outside uses $\rho_0 - \rho_w$. |
| Density interface (welded) | a line force $-[\rho_0]\,(g\,u_g + \phi_1)\,\mathbf n$. It follows the vertical (radial) displacement and acts along the normal. |
| Fault in uniform density | no term: $[\sigma'\cdot\mathbf n] = 0$. |

**Why a fault carries no term.** Fault faces in contact meet at the same point in space, not at the same material
point: the facing material came from a point that differs by the slip. Continuity of the total stress at the
contact then gives, at equal material points, a jump of the physical traction $\rho_0\,g\,s_g\,\mathbf n$, the
prestress difference of the facing material. That equals $[\chi]\,\mathbf n$, so $\sigma'$ is continuous. An
opening fault is treated alike: its gap is filled with the surrounding material at hydrostatic pressure.

Uniform density does not switch gravity off: the free surface remains.

Sign check: a level free surface raised by $u_g > 0$ feels a downward traction $\rho_0\,g\,u_g$.

## In the linear system

The surface law is linear in the unknowns through the displacement at the collocation points, which the existing
kernels give.

- **Traction boundaries between different densities:** the row adds $(\rho_m - \rho_o)\,g\,u_g\,\mathbf n$, with
  $u_g$ sampled on the denser side $m$.
- **Density interfaces:** the `"h"` row adds the line force $(\mu_0/\mu_\mp)\,g\,[\rho]\,u_g\,\mathbf n$, with
  $\mu_\mp$ the modulus of the side that is not sampled.

So the elastic matrix becomes an elastic-gravitational matrix, assembled and factored once. `evaluate_fields`
returns the physical stress $\tau = \sigma' + \rho\,(g\,u_g + \phi_1)\,I$.

**Free bodies.** Buoyancy resists the rigid motions that move a density boundary vertically. Only the other rigid
modes are gauged: the horizontal translation, for a body with a density contrast all round.

**The reference length of the logarithm.** In 2-D the displacement of a source with a net force grows like
$\ln r$ and is defined up to a constant. Gravity reads absolute displacements, so with gravity every displacement
kernel uses $\ln(r/r_0)$ with a gauge length $r_0$ (default: 10 times the mesh diameter). Closed meshes are not
affected. On a truncated half-space the solution is stable once $r_0$ is at least a quarter of the mesh extent.

## Flat domains

$g$ is constant and self-gravity is off. Its size relative to buoyancy is about 2 % at a wavelength of 1000 km,
where the flat geometry is itself the larger error, and a truncated surface mesh would not conserve the displaced
mass.

Buoyancy relative to elastic stiffness is $\rho_0 g L/\mu$: about 1 % at 10 km and 10 % at 100 km in elastic rock,
and dominant where a viscous region has relaxed. Without gravity an elastic plate over a relaxed fluid has no
vertical support; with gravity the relaxed state is isostatic.

## Circular domains

- **Background field:** a profile $g(r)$, or the field of the mesh densities, $g(r) = 2Gm(r)/r$ with $m(r)$ the
  mass per unit length inside radius $r$.
- **Self-gravity matters.** At harmonic degree $n$ its size relative to buoyancy is of order $1/n$. For a uniform
  disk of radius $R$, a surface displacement $u_r\cos n\theta$ feels the restoring traction

  $$
  -\rho_0\,g(R)\Big(1 - \frac1n\Big)\,u_r\cos n\theta .
  $$

  Degree 1, a rigid translation, is free only with self-gravity.
- **No new boundary-value problem.** $\phi_1$ is a free-space potential of known sources:

  $$
  \phi_1(\mathbf x) = 2G\oint\sigma_m(\boldsymbol\xi)\,\ln|\mathbf x-\boldsymbol\xi|\,ds_\xi,
  \qquad \sigma_m = -[\rho_0 u_n],
  $$

  the surface mass on the displaced density surfaces. Its kernel is the logarithmic single layer.
- **A cylinder, not a sphere.** In 2-D gravity falls as $1/r$ outside the mass, so the responses are Earth-like in
  kind but are not Earth's Love numbers.

## What is neglected

- **Interior compressibility terms:** the force $\rho_0 g(\nabla\cdot\mathbf u)\hat{\mathbf e}$ and the interior
  mass change, of relative size $\rho_0 g L/K$.
- **Density gradients inside a region:** density is piecewise constant, like the shear modulus.
- **Non-hydrostatic prestress**, and terms of the form background stress times strain. They need the absolute
  background stress, which is rarely known.
- **Self-gravity in flat domains.**

**Level density boundaries.** The background is hydrostatic only if density boundaries are level (flat) or
circular. A steep density boundary with a free normal traction cannot carry the lateral difference of background
pressure, and an interface that stops at a bare tip implies a vertical density step there. Neither is
hydrostatic; `GravityGeometryWarning` flags both.

## Checks

From the development log:

| Case | Error |
| --- | --- |
| Gaussian load on a truncated elastic half-space, against the Fourier integral | 4e-5 |
| Disk under a degree-$n$ load with circular gravity, against the analytic ratio, 256 elements | 2e-4 ($n$ = 2), 4e-6 ($n$ = 4) |
| Self-gravity potential of a degree-$n$ surface mass, 128 elements | 2.5e-3 |
| Maxwell disk with self-gravity, 64 / 128 elements (force hats) | 6.0e-3 / 1.5e-3 |
| Rayleigh-Taylor growth rate of an inverted density step (exact 0.12928), $h$ = 0.2 / 0.1 / 0.05 | 0.1295 / 0.1293 / 0.1293 |
