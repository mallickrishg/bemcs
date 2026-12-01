# Viscoelasticity as a boundary-only state-space model

## The idea

In a region of uniform material, the viscous strain of a linear Maxwell or Burgers body has no divergence once
equilibrium is used, up to a pressure-gradient term in plane strain. Its effect on the elastic reference medium is
therefore an extra source on **boundaries only**:

- interfaces where the rheology jumps;
- traction boundaries of a viscous region;
- in plane strain, every surface across which the pressure jumps, including faults inside the region.

These sources depend linearly on a few **boundary states**: tractions, pressures, and their Kelvin-filtered
versions. The rates of the states come from the elastic system matrix, which viscosity does not change. The result
is a linear model

$$
\dot{\mathbf y} = \mathbf A\,\mathbf y + \mathbf B\,\mathbf u ,
$$

driven by the rates $\mathbf u$ of all prescribed data. It can be solved in closed form by eigen-decomposition, or
handed to any ODE integrator together with a nonlinear fault law.

## Rheology

The total strain is $\varepsilon = \varepsilon^e + \varepsilon^M + \varepsilon^K$. The elastic part follows Hooke's
law with shear modulus $\mu$ and bulk modulus $K$. The Maxwell dashpot (viscosity $\eta_M$) and the Kelvin element
(modulus $\mu_K$, viscosity $\eta_K$) carry **deviatoric** strain only. With $s$ the deviatoric stress:

$$
\dot\varepsilon^M = \frac{s}{2\eta_M},\qquad
\dot\varepsilon^K = \frac{s - s_K}{2\eta_K},\qquad
\dot s_K = \frac{s - s_K}{\tau_K},\qquad \tau_K = \frac{\eta_K}{\mu_K},
$$

where $s_K = 2\mu_K\varepsilon^K$ is the Kelvin-filtered deviatoric stress.

- **Burgers:** all three parameters.
- **Maxwell:** no Kelvin element.
- **Elastic:** both off.

The rates used below are $\alpha_M = \mu/\eta_M$ and $\alpha_K = \mu/\eta_K$. For a traction $\mathbf t$ and a
pressure $p$ on one side of an element, with filtered versions $\mathbf t_K$ and $p_K$, define the
**relaxation rates**

$$
\boldsymbol\rho = (\alpha_M+\alpha_K)\,\mathbf t - \alpha_K\,\mathbf t_K,
\qquad
\pi = (\alpha_M+\alpha_K)\,p - \alpha_K\,p_K ,
$$

the rates at which viscous flow removes deviatoric stress. For Maxwell, $\boldsymbol\rho = \alpha\,\mathbf t$ and
$\pi = \alpha\,p$. The filtered states obey $\dot{\mathbf t}_K = (\mathbf t - \mathbf t_K)/\tau_K$ and
$\dot p_K = (p - p_K)/\tau_K$.

**Changes, not absolute values.** The reference state is hydrostatic and fully relaxed. The states are changes
from it, caused by the user's slip, loads and boundary data. No absolute stress is needed.

## Antiplane strain

Antiplane has no pressure and no normal traction. Split the displacement gradient into an elastic and a viscous
part, $\nabla u = \sigma/\mu + \mathcal V$, with $\dot{\mathcal V} = \boldsymbol\rho/\mu$. Inside a uniform region
$\nabla\cdot\sigma = 0$, and the Kelvin filter keeps that property, so $\nabla\cdot\mathcal V = 0$: the interior
carries no force. Only interfaces do, from the jump of the normal component:

$$
F = \mu_0\,t\left(\frac1{\mu_-}-\frac1{\mu_+}\right) + \mu_0\big(\mathcal V_n^- - \mathcal V_n^+\big).
$$

The first term is the elastic interface force of {doc}`heterogeneous`. The second is new.

**Rows in rate form.** Let $\dot T_\sigma$ be the rate of the reference traction sampled on side $\sigma$. Then

$$
\dot t = \frac{\mu_\sigma}{\mu_0}\dot T_\sigma - \rho_\sigma,
\qquad
\dot F - \kappa_\sigma\dot T_\sigma = \frac{\mu_0}{\mu_\mp}\big(\rho_- - \rho_+\big),
$$

with $\mu_\mp$ the modulus of the side that is not sampled.

- **Interface (`"h"`) rows** keep the elastic left-hand side. The viscous term moves to the right-hand side.
- **Traction (`"t"`) rows on a viscous side** become
  $(\mu_\sigma/\mu_0)\,\dot T_\sigma = \dot t_{\mathrm{given}} + \rho_\sigma$.
- **Slip (`"s"`) and displacement (`"u"`) rows** are unchanged.

**A fault inside a uniform viscous region** generates no force: the viscosity does not jump across it and the
traction is continuous. The fault enters only through its slip rate, and its tractions are states.

## State equations

Stack the states as $\mathbf y = [\mathbf t;\ \mathbf t_K]$ and write the relaxation rates as
$\mathbf r = \boldsymbol\Lambda\,\mathbf y$. Let

- $\mathbf M$ be the elastic system matrix, factored once;
- $\mathbf R$ map relaxation rates to the right-hand sides of the rows above;
- $\mathbf C$ sample the true traction rate $(\mu_\sigma/\mu_0)\dot T_\sigma$ at the state points;
- $\mathbf S$ select the relaxation of the sampled side;
- $\mathbf K$ be the Kelvin filter.

The rates of the unknowns of `solve` are $\dot{\mathbf x} = \mathbf M^{-1}(\dot{\mathbf b} + \mathbf R\,\mathbf r)$,
with $\dot{\mathbf b}$ the rates of the prescribed data, so

$$
\dot{\mathbf y} = \underbrace{\big[(\mathbf C\mathbf M^{-1}\mathbf R - \mathbf S)\boldsymbol\Lambda + \mathbf K\big]}_{\mathbf A}\,\mathbf y
 + \underbrace{\mathbf C\mathbf M^{-1}}_{\mathbf G}\,\dot{\mathbf b}.
$$

The initial state is the elastic response to the initial data, with the Kelvin states at zero.

**A closed-form check.** For a circular Burgers inclusion in an elastic matrix of modulus $\mu_m$, the operator
acts on one angular mode as a scalar, with $\beta = \mu_m/(\mu_i+\mu_m)$. The eigenvalues of $\mathbf A$ solve

$$
\lambda^2 + \left[\beta(\alpha_M+\alpha_K) + \frac1{\tau_K}\right]\lambda + \frac{\beta\alpha_M}{\tau_K} = 0,
$$

which are the zeros given by the correspondence principle. For Maxwell this is the single rate
$\lambda = -\beta\alpha$.

## Plane strain

### Compressible elastic, incompressible viscous

The viscous strain is deviatoric in three dimensions, so $\varepsilon^v_{zz} = -(\varepsilon^v_{xx}+\varepsilon^v_{yy})$
is not zero. The elastic response keeps its bulk modulus ($\nu < 1/2$); only the viscous flow is incompressible.
The mean stress is $p = K\theta$ exactly, with $\theta$ the in-plane dilatation.

Write $\mathcal V_{ij} = 2\varepsilon^v_{ij}$ for the in-plane block. Its rate is

$$
\dot{\mathcal V}_{ij} = \frac{\rho_{ij} - \pi\,\delta_{ij}}{\mu}.
$$

### A pressure-gradient body force

In a uniform region the stress terms have no divergence, which leaves a **pressure gradient** as the equivalent
body force rate:

$$
\dot f_i = \mu_0\,\partial_i\mathcal P,\qquad
\mathcal P = \frac{\pi}{\mu} .
$$

$\mathcal P$ is **harmonic** in each uniform region, if it is at the start. That holds for an elastic start with
no body force and for any state this model produces.

### The pressure layer

A body force that is the gradient of a harmonic field does not need a volume mesh. Green's second identity turns
its displacement into integrals over the surfaces $\Gamma$ where $\mathcal P$ jumps:

$$
\dot u_i^{\mathrm{vol}}(\mathbf x) = \mu_0\sum_\Gamma\int_\Gamma
\Big([\mathcal P]\,\partial_{n'}H_i - H_i\,[\partial_{n'}\mathcal P]\Big)\,dS',
\qquad
H_i = \frac{1-2\nu}{8\pi\mu_0(1-\nu)}\,r_i\ln r ,
$$

with $[\cdot]$ the jump from the $-n$ to the $+n$ side and $r_i = x_i - x_i'$. This is the **pressure layer**: a
double layer of $[\mathcal P]$ and a single layer of $[\partial_n\mathcal P]$, on interfaces, on the boundaries of
viscous regions, and on both faces of faults inside them.

In the code:

- **Densities.** Both are continuous piecewise quadratics along each face, built from the pressure states. The
  pressure is sampled half an element length inside each side (`pressure_offset`), because the stress exactly on
  an element next to a line force is under-resolved at every element size.
- **The normal derivative** comes from a Dirichlet-to-Neumann map of each viscous region: Green's identity for the
  harmonic $\mathcal P$, written at the pressure samples and at their feet on the boundary.
- **The kernels** are closed-form element moments, shared with the quadratic line force ({doc}`force_hats`).

The factor $1 - 2\nu$ in $H_i$ would remove the layer in the limit $\nu \to 1/2$. That limit drops the term the
model needs, and is not offered.

### The pressure obeys a local law

The viscous pressure source acts on the dilatation locally, so the pressure state needs no new kernel:

$$
\dot p_\sigma = \frac{\mu_\sigma}{\mu_0}\,\hat p_\sigma - g_\nu\,\pi_\sigma,\qquad
g_\nu = \frac{1+\nu}{3(1-\nu)},
$$

where $\hat p_\sigma$ is the reference pressure rate from the slip and line-force unknowns only.

### Rows and states

With $\mathbf t$ the true traction vector, the traction rate on side $\sigma$ is

$$
\dot{\mathbf t} = \frac{\mu_\sigma}{\mu_0}\dot T_\sigma - \boldsymbol\rho_\sigma + \pi_\sigma\,\mathbf n ,
$$

where $\dot T_\sigma$ now includes the pressure layer. The rows follow the antiplane pattern:

- **interface rows:** the elastic left-hand side, with the jump of the deviatoric relaxation,
  $(\mu_0/\mu_\mp)\big[(\boldsymbol\rho - \pi\mathbf n)_- - (\boldsymbol\rho - \pi\mathbf n)_+\big]$, on the right;
- **traction rows on a viscous side:**
  $(\mu_\sigma/\mu_0)\,\dot T_\sigma = \dot{\mathbf t}_{\mathrm{given}} + \boldsymbol\rho_\sigma - \pi_\sigma\mathbf n$.

At each collocation point that touches viscous material the states are the traction vector, and one pressure, one
Kelvin traction and one Kelvin pressure per viscous side. The system closes as in antiplane. The matrix
$\mathbf M$ is still the elastic one: the pressure layer enters only as extra right-hand-side columns.

### Faults inside a viscous region

In plane strain a fault in a uniform viscous region is **not** passive.

- **The pressure jumps across it.** For tangential slip $s(\ell)$ along a planar fault,

  $$
  [\dot p] = 2\mu g_\nu\,\partial_\ell v - g_\nu[\pi],
  $$

  with $v$ the slip rate. The jump is driven by the slip-rate **gradient**, which the smooth hats represent. After
  the slip stops, it decays as $e^{-g_\nu\alpha t}$ for Maxwell.
- **Both faces carry the pressure layer.** Each face is its own trace, never averaged across the fault.
- **The normal traction relaxes toward the pressure**, not to zero; the shear traction relaxes to zero.
- **Where the moduli differ across the fault**, the two faces relax differently, and the jump of their viscous
  strain is an extra line force on the fault (the *fault layer*), carried by linear ramps.

The operator keeps, at each fault point, a traction vector, the pressure and Kelvin states of each viscous face,
and the jump of the traction across the fault.

## Gravity in the operator

Gravity ({doc}`gravity`) adds displacement-dependent tractions on density surfaces. They enter the elastic matrix
once, so $\mathbf M$ becomes an elastic-gravitational matrix and the equations above keep their form. One state is
added: across a density interface the modified traction jumps, and a viscous side other than the sampled one
relaxes under the traction plus that jump, so the jump is a state (`"density_jump"`).

Without gravity, a relaxed viscous region under a load that is not self-equilibrated has nothing to stop it: it
creeps linearly in time, through zero eigenvalues. With gravity the relaxed state is isostatic.

## Coupling to a fault law

`bemcs` builds every linear part of the mechanics once, as matrices. Everything nonlinear stays in the user's
right-hand side.

| `bemcs` (linear, assembled once) | User (nonlinear, every call) |
| --- | --- |
| geometry, moduli, free surfaces, interfaces | friction law and its state evolution |
| Maxwell and Burgers relaxation | radiation damping |
| gravity | pore pressure, healing |
| the elastic response to slip and loads | which faults creep, lock or open; the loading history |

- **Inputs:** the rates of every prescribed row, and optionally a remote stress rate.
- **States:** the tractions at fault, interface and viscous traction points (and the plane-strain pressures),
  then the Kelvin states.
- **Outputs:** velocities at observation points, $\mathbf C\mathbf y + \mathbf D\mathbf u$.

Because the fault tractions are states, at a given instant they do not depend on the slip rate at that instant.
The response to any slip history is the convolution

$$
\mathbf y_f(t) = \mathbf P_f\,e^{\mathbf A t}\,\mathbf y(0) + \int_0^t \mathbf P_f\,e^{\mathbf A (t-t')}\,\mathbf B_v\,\mathbf v(t')\,dt',
$$

which the state vector computes without storing history. At $t = 0$ the kernel is the elastic stiffness; its decay
is the relaxation.

**Time stepping.** The eigenvalues of $\mathbf A$ can span many decades (the Kelvin rate of a Burgers body is
fast), and friction is stiff too. Use an implicit method, or advance the linear part exactly in modal coordinates.
For constant rates the solution is a sum of exponentials, which `relax`, `integral` and `displacement_change`
evaluate in closed form.

## What is guaranteed and what is checked

Collocation has no discrete energy identity, so $\mathbf A$ is not negative semi-definite by construction.

- **Structural:** the relaxed hydrostatic state of a closed viscous region is an exact null vector of $\mathbf A$.
- **Resolution-dependent:** modes whose exact rate is zero or small carry a first-order error of either sign.
- **Checked:** the plane-strain operator computes its eigenvalues at construction and warns
  (`SpuriousGrowthWarning`) about a growing mode, with its location and likely cause. Eigenvalues are never
  clamped, since that would hide defects.

Measured accuracy (the development log; force hats with default rows):

| Case | Error |
| --- | --- |
| Antiplane fault in an elastic layer over a Maxwell half-space (Savage-Prescott), $h$ = 0.1 / 0.05 | 4.8e-5 / 4.4e-5 |
| Elastic lid over a Maxwell layer in a closed tank: slowest relaxation rate, $h$ = 0.1 / 0.05 / 0.025 | +1.09 / +0.23 / +0.07 % |
| Fault in a closed viscous tank, $h$ = 0.1 | 2.4e-3 to 4.0e-3 |
| Light lid over a Maxwell layer with gravity, late time, $h$ = 0.2 / 0.1 / 0.05 | 0.03 / 0.01 / 0.00 % |
| Dense lid over a Maxwell layer with gravity, late time, $h$ = 0.2 / 0.1 / 0.05 | 0.64 / 0.15 / 0.06 % |
| Elastic ring over a Maxwell core, circular gravity, 64 / 128 elements | 2.3e-3 / 5.3e-4 |

The limits of the method are listed in {doc}`../limitations`.
