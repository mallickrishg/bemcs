# Viscoelasticity (linear Maxwell and Burgers) and gravity as a boundary-only problem

*Governing equations in rate form, gravity (flat and circular domains), the operator that `bemcs` provides
and how a user couples it to a nonlinear fault law, mesh input, implementation on the heterogeneous-elastic
solver, tests, and open issues. Antiplane and plane strain are implemented, with gravity (flat, radial,
self-gravity) in plane strain. Since 2026-12-01 the force basis is quadratic hats with element-mean rows
(`quadratic_forces_theory.md`); trapezoids remain an option, tents are removed. Sections below that describe
trapezoids are the development history; the user-facing description is in `docs/`.*

---

## 0. Idea in one paragraph

For piecewise-uniform materials, the viscous strain of a linear Maxwell or Burgers body is divergence-free
in the interior of each region, once equilibrium is used, up to a pressure-gradient term in plane strain.
The viscous effect is therefore an extra source on **boundaries only**: interfaces where the rheology
jumps, and (in plane strain) every surface across which the pressure jumps, which includes faults inside
the region. The sources depend linearly on a handful of **boundary states** (tractions, pressures, and
their Kelvin-filtered versions). Their rates come from the elastic system matrix, which viscosity does not
change. Gravity (plane strain only) is also a boundary effect: buoyancy, and self-gravity in closed
domains, act on surfaces where density jumps and enter the elastic matrix once, as displacement-dependent
tractions. The result is a small linear state-space model

$$
\dot{\mathbf y} = \mathbf A\mathbf y + \mathbf B\mathbf u,
$$

driven by the rates $\mathbf u$ of all prescribed data (slip rates, loading). It can be solved in closed
form by eigen-decomposition, or embedded in any ODE integrator together with a nonlinear fault law, which
the user supplies (section 5).

![Sources and boundaries: a fault crossing an elastic lid into a viscous region](figures/viscoelastic_sources.svg)

*Figure 1. Where each source lives. Slip (blue) is on the fault everywhere, and a deep creeping dislocation
(green, dashed) loads it. The interface carries the line force $\dot F'$ (red) and, in plane strain, a pressure
layer (amber). Inside the viscous region the fault also carries a pressure layer on both faces. Dots are
the state points (tractions, pressures and Kelvin-filtered states). The free surface has no relaxation, and
the elastic lid has no interior source.*

---

## 1. Rheology and notation

Total strain is $\varepsilon = \varepsilon^e + \varepsilon^M + \varepsilon^K$. The elastic part follows
Hooke's law with shear modulus $\mu$ and bulk modulus $K$. The Maxwell dashpot (viscosity $\eta_M$) and
the Kelvin element (modulus $\mu_K$, viscosity $\eta_K$) carry **deviatoric** strain only. With
$s = \sigma - pI$ the deviatoric stress and $p = \sigma_{kk}/3$ the mean stress:

$$
\dot\varepsilon^M = \frac{s}{2\eta_M},\qquad
\dot\varepsilon^K = \frac{s - s_K}{2\eta_K},\qquad
\dot s_K = \frac{s - s_K}{\tau_K},\quad s_K(0)=0,\quad \tau_K = \frac{\eta_K}{\mu_K},
$$

where $s_K = 2\mu_K\varepsilon^K$ is the **Kelvin-filtered deviatoric stress**. Hence

$$
2\dot\varepsilon^v = \frac{s}{\eta_M} + \frac{s - s_K}{\eta_K}.
$$

Only two rheologies are offered, Maxwell and Burgers, through one code path:

- **Burgers:** all three parameters $\eta_M$, $\mu_K$, $\eta_K$ (it contains the standard linear solid
  as the limit $\eta_M\to\infty$).
- **Maxwell:** no Kelvin element ($1/\eta_K = 0$, so $s_K$ never enters).
- **Elastic:** both off.

Rates used throughout (all have units of 1/time):

$$
\alpha_M = \frac{\mu}{\eta_M},\qquad \alpha_K = \frac{\mu}{\eta_K},\qquad \tau_K = \frac{\eta_K}{\mu_K}.
$$

Each side of an interface carries its own parameters: $\mu_\pm,\ \eta_{M\pm},\ \mu_{K\pm},\ \eta_{K\pm}$ (and
$\rho_\pm$ for gravity). Section 6 gives the input format. The reference medium of the kernels is $\mu_0$
with the uniform Poisson's ratio $\nu$ of the elastic solver.

**Relaxation rates.** For a traction vector $\mathbf t$ and its filtered version $\mathbf t_K$ on a side, and
for the pressure $p$ and its filtered version $p_K$, define the stress rates

$$
\boldsymbol\rho = (\alpha_M+\alpha_K)\mathbf t - \alpha_K\mathbf t_K,
\qquad
\pi = (\alpha_M+\alpha_K)p - \alpha_Kp_K .
$$

They are the rates at which viscous flow removes deviatoric stress. For Maxwell, $\boldsymbol\rho = \alpha\mathbf t$
and $\pi = \alpha p$. The filtered states obey

$$
\dot{\mathbf t_K} = \frac{\mathbf t - \mathbf t_K}{\tau_K},\qquad
\dot p_K = \frac{p - p_K}{\tau_K}.
$$

**Laplace-domain modulus** (for the correspondence principle in the tests). For a step load the shear
response is that of an elastic body with

$$
\tilde\mu(s) = \left[\frac1\mu + \frac1{\eta_M s} + \frac1{\mu_K+\eta_K s}\right]^{-1},
$$

and with $K$ unchanged, $\tilde\nu(s)$ follows from $K$ and $\tilde\mu(s)$. For Maxwell this reduces to
$\mu s/(s+\alpha)$. The creep function is $J(t) = 1/\mu + t/\eta_M + (1-e^{-t/\tau_K})/\mu_K$.

**Reference state: changes, not absolute values.** Absolute stresses in the Earth are poorly known, so
the default model needs none. The reference state is hydrostatic and fully relaxed: zero deviatoric
stress in viscous regions. The states are **changes** from it, caused by the user's slip, loads and
boundary data. Absolute values enter in only two places, both optional:

- **A background deviatoric stress in a viscous region** relaxes, so it drives flow. A poorly known
  background therefore biases the result, and the default is none (`initial_state(..., background=)`
  takes one when it is known).
- **The fault law** may need absolute normal stress (rate-and-state friction). That background is a
  constant in the user's right-hand side; `bemcs` supplies only the changes.

In elastic regions a background stress has no effect on the linear response. Gravity needs only the
densities and $g$, not absolute stresses (section 4). Terms of the form background stress times strain are
dropped (section 4.6).

---

## 2. Antiplane strain

Antiplane uses the code's convention $\sigma = (\sigma_{xz},\sigma_{yz}) = \mu\nabla u$. There is no pressure
and no normal traction. The traction on an element is the scalar $t = \sigma\cdot\mathbf n$. Gravity has no
effect: the displacement is along strike and has no vertical or radial component (section 4.1).

### 2.1 Equivalent force

Split $\nabla u = \sigma/\mu + \mathcal V$, where $\mathcal V$ is the viscous part, with

$$
\dot{\mathcal V} = \frac{\sigma}{\eta_M} + \frac{\sigma-\sigma_K}{\eta_K} = \frac{\boldsymbol\rho}{\mu},
\qquad \dot\sigma_K = \frac{\sigma-\sigma_K}{\tau_K}.
$$

The reference medium satisfies $\mu_0\nabla^2 u + f = 0$, so $f = -\nabla\cdot(\mu_0\sigma/\mu + \mu_0\mathcal V)$.
Inside a uniform region $\nabla\cdot\sigma = 0$. Since $\sigma_K$ is a filter of $\sigma$ with uniform
$\tau_K$, also $\nabla\cdot\sigma_K = 0$. So $\nabla\cdot\mathcal V = 0$, and the interior force vanishes.
Only the **interfaces** carry force, from the jump of the normal component:

$$
F = \mu_0t\left(\frac1{\mu_-}-\frac1{\mu_+}\right) + \mu_0\big(\mathcal V_n^- - \mathcal V_n^+\big).
$$

Traction $t$ is continuous across the interface, but $\mathcal V_n$ is not: the Kelvin state depends on the
side. So **each side of an interface carries its own Kelvin traction** $t_{K\pm}$.

### 2.2 Rate-form rows

Let $\dot S$ be the rate of the reference-medium stress (from slip, from force, and from loading), and
$\dot T_\sigma$ its traction $\dot S\cdot\mathbf n$ sampled on side $\sigma$ (one of $-$, $+$). The true traction
rate and the force rate are

$$
\dot t = \frac{\mu_\sigma}{\mu_0}\dot T_\sigma - \rho_\sigma,
\qquad
\dot F = \kappa_\sigma\dot T_\sigma + \frac{\mu_0}{\mu_\mp}\big(\rho_- - \rho_+\big),
$$

with $\kappa_\sigma$ = `interface_kappa` and the rate $\rho_\sigma$ built from the Kelvin state on side
$\sigma$. The interface (`'h'`) rows therefore keep the elastic left-hand side, and the viscous term moves
to the right-hand side:

$$
\dot F - \kappa_\sigma\dot T_\sigma = \frac{\mu_0}{\mu_\mp}\big(\rho_- - \rho_+\big).
$$

The row is independent of the sampled side. Traction (`'t'`) rows on viscoelastic sides become

$$
\frac{\mu_\sigma}{\mu_0}\dot T_\sigma = \dot t_{\mathrm{given}} + \rho_\sigma .
$$

A traction-free surface has $\dot t_{\mathrm{given}}=0$ and $t=0$, so it has no relaxation term. Slip
(`'s'`) rows are unchanged, with $\dot a = v$ on the right. Displacement (`'u'`) rows are unchanged too:
the elastic rate problem there is driven by $\dot u_{\mathrm{given}}$ alone, and the traction on a viscous
side of a `'u'` boundary relaxes but is an output, not a source, so it is not a state.

### 2.3 State equations

Let $\mathbf y = [\mathbf t;\ \mathbf t_K]$ be the stacked states, with the Kelvin tractions one per
viscoelastic side. Write $\mathbf r = \boldsymbol\Lambda\mathbf y$ for the relaxation rates above, and let

- $\mathbf M$: the elastic system matrix, factored once;
- $\mathbf R$: maps relaxation rates to the right-hand sides of the rows above;
- $\mathbf C$: samples $(\mu_\sigma/\mu_0)\dot T_\sigma$ at the state points;
- $\mathbf S$: the selection that removes the relaxation from the sampling side;
- $\mathbf K$: the Kelvin filter, $(\mathbf t - \mathbf t_K)/\tau_K$.

The unknown rates are $\dot{\mathbf{x}}=\mathbf{M}^{-1}(\dot{\mathbf b}+\mathbf{R}\mathbf{r})$, and so

$$
\dot{\mathbf y} = \big[(\boldsymbol\Gamma - \mathbf S)\boldsymbol\Lambda + \mathbf K\big]\mathbf y +
  \mathbf C\mathbf M^{-1}\dot{\mathbf b}, \qquad \boldsymbol\Gamma = \mathbf C\mathbf M^{-1}\mathbf R
$$

with $\dot{\mathbf b}$ the rates of all prescribed data. Call the bracket $\mathbf A$ and the forcing
$\mathbf B\mathbf u$.

- **Maxwell limit:** $\mathbf y = \mathbf t$ and $\mathbf A = \boldsymbol\Gamma D_\alpha - D_\alpha$.
- **Initial state:** $\mathbf t(0)$ is the elastic response to the initial loading, and
  $\mathbf t_K(0)=0$.

**A closed-form check: the Burgers inclusion.** For a circular inclusion in an elastic matrix
($\mu_m$), the interface operator acts on one angular mode as a scalar, with
$\beta = \mu_m/(\mu_i+\mu_m)$. The eigenvalues of $\mathbf A$ solve

$$
\lambda^2 + \left[\beta(\alpha_M+\alpha_K) + \frac1{\tau_K}\right]\lambda + \frac{\beta\alpha_M}{\tau_K} = 0,
$$

and these are exactly the zeros of $\mu_m + \tilde\mu_i(s)$ from the correspondence principle. For Maxwell
it is the single root $\lambda = -\beta\alpha$. Burgers has two relaxation times.

### 2.4 Faults embedded in a uniform region

The fault enters only through its slip rate. The viscosity does not jump across it, and traction is
continuous across it, so $\nabla\cdot\sigma = 0$ holds through the fault in the distributional sense. No
force is generated at the fault, for Maxwell or Burgers. Tractions at the fault points are elements of
$\mathbf y$. A locked fault in a uniform Maxwell or Burgers region therefore has no viscous source: the
surface displacement stays at its coseismic value while stress relaxes everywhere (antiplane dislocation
displacements do not depend on the shear modulus).

A fault that crosses an $\eta$-interface is split at the crossing (`fault_crossings`). A hat centre that
falls on the crossing is warned about, never moved.

---

## 3. Plane strain

Gravity adds displacement-dependent tractions on density surfaces; it is treated separately in section 4
and does not change anything in this section.

### 3.1 Deviatoric structure

The viscous strain is deviatoric in three dimensions: $\varepsilon^v_{zz} = -(\varepsilon^v_{xx}+\varepsilon^v_{yy})\neq 0$.
Plane strain fixes the total $\varepsilon_{zz}=0$, so $\sigma_{zz}$ evolves, and $\sigma_{zz}$ never needs to be
tracked because $\sigma_{zz} = 3p - \sigma_{xx}-\sigma_{yy}$. The in-plane stress is

$$
\sigma_{ij} = 2\mu(\varepsilon_{ij}-\varepsilon^v_{ij}) + \lambda\theta\delta_{ij},\qquad i,j\in\lbrace x,y\rbrace,
\qquad \theta = \varepsilon_{xx}+\varepsilon_{yy},
$$

and the mean stress is $p = K\theta$ exactly, since the viscous strain is trace-free. With uniform $\nu$ the
true pressure is the scaled reference pressure, $p = (\mu/\mu_0)p_{\mathrm{ref}}$.

Write $\mathcal V_{ij} = 2\varepsilon^v_{ij}$ for the in-plane block. Its rate is

$$
\dot{\mathcal V_{ij}} = \frac{\rho_{ij} - \pi\delta_{ij}}{\mu},
$$

with the relaxation rates of section 1, now with $\rho_{ij}$ built from the filtered stress
$\sigma_K = \text{filter}(\sigma)$ and $\pi$ from $p$ and $p_K = \text{filter}(p)$.

### 3.2 Equivalent force and harmonic pressure

The reference equation is $\nabla\cdot(\mathbf C_0:\varepsilon) + \mathbf f = 0$ with
$\mathbf C_0:\varepsilon = (\mu_0/\mu)\sigma + \mu_0\mathcal V$, so $\mathbf f = -\nabla\cdot[(\mu_0/\mu)\sigma + \mu_0\mathcal V]$.
In a uniform region, $\nabla\cdot\sigma = 0$ and $\nabla\cdot\sigma_K=0$, which leaves a **pressure gradient**
only:

$$
\dot f_i = \mu_0\partial_i\mathcal{P},\qquad
\mathcal{P} = \frac{\pi}{\mu} = \Big(\frac1{\eta_M}+\frac1{\eta_K}\Big)p - \frac{p_K}{\eta_K}.
$$

**The pressure is harmonic.** Take the divergence of the Navier equation. In a uniform region,

$$
(\lambda+2\mu)\nabla^2\theta = 2\mu\partial_i\partial_j\varepsilon^v_{ij}.
$$

The rate of the right side is a linear functional of the history of $-\nabla^2 p$, because
$\partial_i\partial_j\sigma_{ij}=0$ and $\partial_i\partial_j\sigma_{K,ij}=0$. For Maxwell,
$\nabla^2\dot\theta = -g_\nu\alpha\nabla^2\theta$, with $g_\nu = (1+\nu)/(3(1-\nu))$. Therefore
$\nabla^2 p$ stays zero if it is zero at the start. This holds for an elastic start with no body force,
and for any state produced by this model. **For a user-supplied initial state, the assumption is that the
interior pressure is harmonic** (documented; the solver cannot check it).

### 3.3 The distributional gradient: no extra normal force, a local pressure law

Extend $\mathcal{P}$ by zero outside viscous material. The force rate is then the full **distributional**
gradient $\mu_0\nabla\mathcal P_{\mathrm{dist}}$. It contains the volume term in each region, and a line
force $\mu_0[\mathcal{P}]\mathbf n$ on every surface where $\mathcal{P}$ jumps: interfaces, faults inside
the region, and free surfaces (where it jumps to zero). Writing the total force as

$$
\dot{\mathbf f_{\mathrm{total}}} = \dot F'\delta_I + \mu_0\nabla\mathcal P_{\mathrm{dist}},
$$

the line-force unknowns of the solver are $\dot F'$ (the elastic-contrast and shear parts), and the
pressure part is **not** a separate normal line force. A $G_{ik}n_k$ term that appears when Green's
identity is applied region by region cancels against the pressure part of the line force, as follows.

**Dilatation.** The dilatation of the reference medium obeys $(\lambda_0+2\mu_0)\nabla^2\dot\theta = -\nabla\cdot\dot{\mathbf f}$,
and since $\nabla\cdot(\mu_0\nabla\mathcal P_{\mathrm{dist}}) = \mu_0\nabla^2\mathcal P_{\mathrm{dist}}$,

$$
\dot\theta = \dot\theta^{(\text{slip},\dot F')} - \frac{\mu_0}{\lambda_0+2\mu_0}\mathcal P_{\mathrm{dist}} .
$$

The viscous pressure source acts on the dilatation **locally**. With $p = (\mu_\sigma/\mu_0)K_0\theta$, this gives

$$
\dot p_\sigma = \frac{\mu_\sigma}{\mu_0}\hat p_\sigma - g_\nu\pi_\sigma,\qquad
g_\nu = \frac{1+\nu}{3(1-\nu)}
$$

where $\hat p_\sigma$ is the reference pressure rate from slip and from $\dot F'$ **only**, computed with
the existing kernels, and $\pi_\sigma$ is the relaxation rate on that side. The pressure state therefore
needs no new kernels: it is the existing pressure kernel plus a local relaxation term.

**Displacement.** A pure-gradient force in the reference medium gives the irrotational field
$\dot{\mathbf u}^{\mathrm{vol}} = \nabla\Phi$, with $\nabla^2\Phi = -\frac{\mu_0}{\lambda_0+2\mu_0}\mathcal P_{\mathrm{dist}}$,
that is, a Newtonian (logarithmic) potential of $\mathcal{P}$. Because $\mathcal{P}$ is harmonic in each
region, Green's second identity turns it into integrals over the surfaces $\Gamma$ where $\mathcal{P}$ jumps:

$$
\dot u_i^{\mathrm{vol}}(\mathbf x) = \mu_0\sum_\Gamma\int_\Gamma
\Big([\mathcal{P}]\partial_{n'}H_i - H_i[\partial_{n'}\mathcal{P}]\Big) dS',
\qquad
H_i = \frac{1-2\nu}{8\pi\mu_0(1-\nu)}r_i\ln r,\quad r_i = x_i - x_i',
$$

with $[\cdot]$ the jump from the $-n$ to the $+n$ side. A free surface is one-sided, with the outside
value of $\mathcal{P}$ equal to zero. The coefficient equals $\mu_0/(4\pi(\lambda_0+2\mu_0))$, matching the
potential form. The kernel obeys $\nabla'^2H_i = \partial G_{ik}/\partial x_k'$ in 2-D (using
$\nabla^2(x_i\ln r) = 2x_i/r^2$). Stresses follow from $\sigma_{ij} = 2\mu_0\partial_i\partial_j\Phi + \lambda_0\theta\delta_{ij}$,
which has $1/r$ and (for the double layer) hypersingular terms, handled like the existing slip kernels.

**Compressible elastic, incompressible viscous.** The elastic response keeps its bulk modulus
($\nu < 1/2$); only the viscous flow is incompressible, because the viscous strain is deviatoric. That
is why the viscous source has a pressure-gradient part: the extra body force $\mu_0\nabla\mathcal P$
carried by the pressure layer above. $H_i$ carries the factor $1-2\nu$, so the layer would vanish in the
limit $\nu \to 1/2$, but that limit drops exactly the term the model needs and is **not** a target. The
first plane-strain viscoelastic stage therefore has both the pressure states and the pressure layer.

### 3.4 Interface and traction rows

Let $\mathbf t$ be the true traction vector (continuous across an interface), with $\boldsymbol\rho_\sigma$
and $\pi_\sigma$ the relaxation rates on side $\sigma$. The true traction rate is

$$
\dot{\mathbf t} = \frac{\mu_\sigma}{\mu_0}\dot T_\sigma - \boldsymbol\rho_\sigma + \pi_\sigma\mathbf n .
$$

The interface rows for the line-force unknowns $\dot F'$ become

$$
\dot F' - \kappa_-\dot T_- = \frac{\mu_0}{\mu_+}\big(\boldsymbol\rho_- - \boldsymbol\rho_+\big) + \mu_0\kappa_-\mathcal P_-\mathbf n,
$$

$$
\dot F' - \kappa_+\dot T_+ = \frac{\mu_0}{\mu_-}\big(\boldsymbol\rho_- - \boldsymbol\rho_+\big) + \mu_0\kappa_+\mathcal P_+\mathbf n,
$$

which are equivalent (given the reference-traction jump $-(\dot F' + \mu_0[\mathcal{P}]\mathbf n)$ across the
line force). Here $\dot S$ contains slip, $\dot F'$, loading, **and the pressure layer** $\dot u^{\mathrm{vol}}$
of section 3.3. Traction rows become

$$
\frac{\mu_\sigma}{\mu_0}\dot T_\sigma = \dot{\mathbf t_{\mathrm{given}}} + \boldsymbol\rho_\sigma - \pi_\sigma\mathbf n .
$$

### 3.5 State equations

At each collocation point that touches viscous material, the states are the total traction vector, and one
pressure, one Kelvin traction and one Kelvin pressure for each viscous side:

$$
\dot{\mathbf t} = \frac{\mu_\sigma}{\mu_0}\dot T_\sigma - \boldsymbol\rho_\sigma + \pi_\sigma\mathbf n,\qquad
\dot p_\sigma = \frac{\mu_\sigma}{\mu_0}\hat p_\sigma - g_\nu\pi_\sigma,
$$

$$
\dot{\mathbf t_{K\sigma}} = \frac{\mathbf t - \mathbf t_{K\sigma}}{\tau_{K\sigma}},\qquad
\dot p_{K\sigma} = \frac{p_\sigma - p_{K\sigma}}{\tau_{K\sigma}} .
$$

The system closes as in section 2.3, with $\mathbf y$ containing $\mathbf t$, $p$, $\mathbf t_K$ and $p_K$.
For Maxwell the Kelvin states drop out. The matrix $\mathbf M$ is unchanged by viscosity: the pressure
layer enters only as additional columns of the right-hand side.

### 3.5a Built (stage 5)

`ViscoelasticOperator(mesh, geometry="planestrain", nu=..., gravity=...)` (`bemcs/viscoelastic_ps.py`), with
the pressure layer in `bemcs/pressure_layer.py`.

- **Pressure-layer kernels, densities, DtN map: revised in 3.5b** (quadratic elements, closed-form moments,
  face-wise traces, the two-point DtN). As first built: linear ramps, node averages of the samples, the DtN
  identity at the boundary with the samples read as boundary values (first order, and not convergent on
  irregular meshes, 3.5b).
- **The DtN map.** Green's identity, at points just inside the zone (no principal values), with a zero-flux row:
  exact for a bounded zone and for a decaying field in an unbounded one, and it removes the degeneracy of a
  boundary of logarithmic capacity 1 (a unit circle). The unknown $\partial_nP$ needs an injective basis:
  averaging point values to nodes cannot see a checkerboard, and the first-kind equation then fails.
- **Pressure sampling.** The pressure states are sampled half an element length into each side: on the
  element, the tangential stress next to a line-force layer is 3.5 % low for every $h$. Since 3.5b the layer
  and the traction law read these samples where they are (the boundary value from the DtN trace).
- **Free surfaces.** The layer's line force $\mu_0[P]\mathbf n$ makes the reference traction jump across a
  viscous free surface, so traction rows read the layer on the material side. On the element they read
  the mean of the two faces, and relaxation ran at about half speed.
- **Boundaries on viscous material.** Points on free surfaces, walls and clamped boundaries carry traction
  and pressure states. The relaxation enters only their traction components.
- **Checks.**
  - C3: Maxwell and Burgers inclusions under remote stress, against the correspondence principle at fixed
    bulk modulus (traction and pressure states, first order).
  - G2: a Maxwell tank with gravity (0.4 %).
  - G4: an elastic layer over Maxwell with gravity (0.1 %).
  - Both tanks relax toward isostasy.
- **Growing modes, found and fixed (2026-11-29).** An elastic lid over a Maxwell zone had a positive
  eigenvalue with **and without** gravity: G4 without gravity 0.016, 0.011, 0.0073 for $h = 0.1$, 0.05, 0.025,
  blowing up after $t \approx 30$ while the reference levels off. With gravity it was $7.7\times10^{-3}$. Long
  plate-flexure runs diverged. An earlier version of this section said that without gravity there is no
  positive eigenvalue and blamed the averaged corner node value of $P$; both were wrong.
  - **The mode.** A nearly uniform 3-D isotropic stress of the whole zone, $\mathbf t = s\mathbf n$, $P = s$. Its
    deviatoric part is zero, so its exact rate is zero in a confined zone (walls, base and top held) and small
    under a lid. A fully confined zone had the eigenvalue $7.7\times10^{-4}$, $1.6\times10^{-3}$,
    $1.1\times10^{-3}$ ($h = 0.2$, 0.1, 0.05), and a Maxwell inclusion about $4\times10^{-4}$.
  - **Cause 1: the layer's jump on mesh boundaries.** For uniform $P$ the layer is the line force
    $\mu_0[P]\mathbf n$ around the zone. Its field is the Hessian of a polygon's potential, log-singular at
    corners ($\sigma_{xy}$ of $-0.41$ beside a corner, $-1.03$ at it). On a mesh boundary the rows prescribe
    material-side traction or displacement, so in the continuum a line force on the boundary changes nothing;
    discretely the hat slip had to cancel the corner singularity and could not. $\mathbf A\mathbf y_{iso}$ was
    0.2 to 0.3 at the corner elements, against $3\times10^{-6}$ elsewhere.
    - **Fix:** the jump line force is dropped on mesh-boundary elements (`_layer_kernels`). Interfaces and
      faults keep it: there it is a real interior force.
    - Its pressure, a line-force kernel, is removed from $\hat p$ (the local law counts the whole layer).
    - Confined zone: $\mathbf A\mathbf y_{iso}$ at round-off, top eigenvalue $10^{-9}$.
  - **Cause 2: pinned interface nodes.**
    - With an even number of interface elements between two breaks, or an odd closed loop, the stride-2
      trapezoids leave one interior node uncovered. The force is pinned to zero there, and the layer's
      interface values ($P$ through the trapezoid amplitudes) cannot reproduce a uniform $P$.
    - **Fix:** `trapezoid_connectivity` adds a node hat $[a, a, b]$ at such a node, collocated at the free
      centre of $a$. The layer also takes the mean of the neighbouring values at any node left uncovered.
    - Without the hat the pinned node doubled the relaxed flexure of a plate, and a soft core in a disk was
      4 to 7 % off.
    - A node next to a tapered chain tip is left alone: the zero is intended there, and a hat destabilized a
      truncated antiplane plate.
  - **After fixes 1 and 2:** every eigenvalue of the lid tanks is at round-off, for odd and even counts, with and
    without gravity. G4 without gravity: 0.4 % at $t = 30$, 3 % at $t = 100$. With gravity: 0.15 % to
    $t = 300$ (`test_isotropic_state_of_a_confined_zone_does_not_relax`,
    `test_lid_over_maxwell_without_gravity_stays_bounded`,
    `test_lid_over_maxwell_with_gravity_settles_to_isostasy`).
  - **Cause 3, interfaces: the isotropic part entered twice.** On an interface the relaxation also entered
    twice: $\boldsymbol\rho$ through the `'h'` rows into $\dot F'$ (trapezoids), and $-\mu_0\mathcal P\mathbf n$
    through the layer's jump (element ramps). The two bases differ, which left the hydrostatic state of a closed
    viscous core with a growing rate: G7 ring $5.7\times10^{-4}$, falling only like $h$.
    - **Fix (from session ve-instability):** the interface jump is dropped from the layer as well. The `'h'`
      rows carry the whole line force, with right-hand side the jump of the deviatoric traction,
      $(\mu_0/\mu_{opp})[(\boldsymbol\rho - \pi\mathbf n)_- - (\boldsymbol\rho - \pi\mathbf n)_+]$, and the
      $\kappa\mathcal P\mathbf n$ term goes.
    - The jump's pressure is uniform inside any polygon, so the cancellation with the local law is exact.
    - G7: top eigenvalue $3\times10^{-16}$, error 2.3 % (N = 64) and 1.6 % (N = 128) at $t = 1000$.
    - Faults keep their jump.
  - **Cause 4, truncated half-spaces with gravity: the logarithm's reference length.** Displacements of a
    source with a net force (or a net Burgers vector) grow like $a_j\ln r$, defined up to a constant. Gravity
    reads absolute displacements. With the mesh unit as reference, a downward net force on the lid base lifts
    the surface beyond $r = 1$, and the Robin rows feed that back: a growing rate of about $\rho gL/(4\eta)$
    (0.097 at $L = 30\alpha$). Rescaling all lengths showed the gauge dependence (diagnosed by session
    ve-instability).
    - **Fix:** with gravity every displacement kernel uses $\ln(r/r_0)$, with the gauge length $r_0$ (key
      `gauge_length` of the gravity dict, default 10 times the mesh diameter). Stable once $r_0 \gtrsim L/4$.
    - $a_j$ comes from scaling, not from far-field evaluation, where the kernels lose precision:
      $U_s(s\mathbf x) = s^p(U(\mathbf x) + a\ln s)$, with $p = 0$ for slip and $p = 1$ for forces and the
      layer.
    - Closed meshes are unaffected; their solution absorbs the translation. A free surface whose slip tapers
      at its tips has $a_j = 0$ (G1 unchanged).
    - Truncated lid over a Maxwell half-space, $L = 30\alpha$: every eigenvalue negative. Against the exact
      layered solution: 1.9 %, 3.8 %, 5.0 %, 5.0 % at $t/\tau$ = 0.1, 1, 10, 100 ($h = 0.1$); 2.6 % at
      $h = 0.025$. `test_truncated_lid_over_a_maxwell_half_space_with_gravity`.
    - Without gravity the open lid has no relaxed state (displacement $\propto t$, question 16).
  - **Truncation ends.** Coarse elements where a lid ends at a truncation carry a growing mode, without gravity
    too. Grading to about $H/5$ at the ends removes it (`TruncatedPlateWarning` says so); extending the mesh far
    from the sources is the main advice.
  - **What is guaranteed, and what is checked (decision 2026-11-29, user).**
    - **Structural:** the relaxed hydrostatic state of a closed zone is an exact null vector (causes 1 and 3).
      The net-force translation is consistent with gravity (cause 4).
    - **Resolution-dependent:** collocation has no discrete energy identity, so $\mathbf A$ is not similar to a
      negative semi-definite matrix by construction. The remaining defects are $O(h)$ errors on modes whose
      continuum rate is zero or small, plus under-resolution.
    - **Resolution rules:**
      - gauge length $r_0 \gtrsim L/4$ (the default, 10 mesh diameters, is safe);
      - at an open lid end, elements no longer than $2H$, or graded to about $H/5$; without gravity also keep
        the far elements at most $H$ (session ve-instability's matrix: graded ends with far elements of $4H$
        leave modes of $10^{-4}$, below $1/\tau$; at $H$ none);
      - elements no longer than the gap to a facing surface (a lid's thickness), and about a fifth of it at open
        chain ends. Without gravity, point collocation on longer elements cannot follow the facing fields:
        element length $4\times$ the gap gave $+1.4\times10^{-2}$; at most the gap with graded ends, none.
        Session ve-instability found no structural fix; switching off the $[P]$ double layer removes the mode, so
        it is that layer's under-resolution. `ThinLayerResolutionWarning` checks the rule at construction.
        - **Tried, not adopted:** averaging the layer's kernels over the receiving element (3 Gauss points) on rows
          off the viscous zone relaxes the interior rule to about $2\times$ the gap: $L = 78$, far elements $4H$,
          graded ends went from $+1.9\times10^{-4}$ to $+1.8\times10^{-5}$, and far elements of $2H$ to stable.
          Ungraded ends are unchanged ($+1.3\times10^{-2}$).
        - It was not adopted: it is not structural, and it mixes element-averaged layer rows with point-collocated
          ones, at three times the layer cost. The consistent version is Galerkin rows (question 18);
      - grade toward corners and sharp dip changes;
      - extend half-space meshes far from the sources.
    - **Checks:**
      - `check_stability` runs at construction (default up to 3000 states). It warns with
        `SpuriousGrowthWarning`, giving the rate, where the eigenvector loads, and the likely cause (gauge
        length, an open end, a corner).
      - An inverted density step raises `GravityInstabilityWarning` instead: Rayleigh-Taylor growth is
        physical.
      - No clamping of eigenvalues: it would hide defects.
    - **DtN of an open zone (audit of the one-point map, before 3.5b).** The DtN map of a circle is second order and positive
      semi-definite. On an open truncated line it has one negative eigenvalue: $-0.10$, $-0.0135$, $-0.0023$
      for $L = 10$, 40, 160, independent of $h$. That is the logarithmic capacity of a segment longer than one
      mesh unit: there the double layer vanishes at the collocation points, so $D$ is the inverse of an
      indefinite log single layer. Gauging that single layer made the coupled operator slightly worse, so
      `dtn` is left as is.
- **Corner accuracy (not stability; the one-point map, superseded by 3.5b: $\partial_nP$ at corners is now first
  order, $[P]$ second).** The node value of $P$ on a free surface is the mean of the neighbouring
  centres, which carries an $O(h)$ error across a corner for a smooth $P$. The DtN map turns that into an
  $O(1)$ error in $\partial_nP$ on the corner elements (about 1.5 against values up to 4.9, for any $h$).
  Extrapolating along each side ($1.5P(c_1) - 0.5P(c_2)$) stops convergence: the true pressure is not smooth
  at a corner.
  - **Angle.** With $\mathbf u_1, \mathbf u_2$ the directions from the corner node to the two neighbouring
    centres, the averaged node value misses $P$ by about $\frac{h}{4}\nabla P\cdot(\mathbf u_1 + \mathbf u_2)$,
    and $|\mathbf u_1 + \mathbf u_2| = 2|\cos(\varphi/2)|$ for an interior angle $\varphi$. Measured on a
    polygon with a smooth $P$, the node error follows that factor exactly and is first order; the
    $\partial_nP$ error does not fall with $h$ and grows with the departure from $180°$, worst for sharp
    convex corners (0.19 at $30°$, 0.12 at $90°$, 0.012 at $170°$; re-entrant corners somewhat less).
  - **Refinement toward corners** (sides graded from $h/4$ or $h/16$ at the corners, ratio 1.3) does not
    reduce the $O(1)$ $\partial_nP$ error, which is scale-free: an $O(h_c)$ node error over an element of
    length $h_c$; the error then sits on a short element. It barely helps opening slip without gravity (4.5 % against 5.9 % at
    $h = 0.05$).
  - **Locality.** For a surface load the corner error does not stop convergence anywhere: the displacement
    error is largest near the corner (about twice the interior value) and halves with $h$ at every distance.
    It spreads across the region only where the corner pressure is large (opening slip, 3 to 7 %).
  - **Decision (2026-11-29).** Grade meshes toward the corners of viscous regions and wherever the boundary
    dip changes sharply (as for elastic corners, the Rybicki example), to be written into the user docs.
    No Laplace-transform route and no $\nu = 1/2$ route (section 8, item 14).
- **Relaxed state.** `asymptote` refuses the plane-strain tanks: it reads some of their many zero modes as
  relaxing (for example reaction tractions at displacement-held points). The late-time state is the check:
  the Maxwell tank reaches isostasy, $-q/(\rho g)$, to $3\times10^{-6}$ at $t = 300$.
- **Not yet.** `state_space` and `background_rate` in plane strain; operator tests with an unbounded
  (truncated) viscous zone; G3 (needs `asymptote` past the corner mode); faults inside viscous regions
  (stage 7, refused).

### 3.5b Review of the pressure layer and its sampling (2026-11-30)

An independent review of section 3.3's conversion and of the fault pressure sources (3.6), with new kernels and
a new sampling of $P$. Tests: `tests/test_pressure_layer_quadratic.py` and `tests/test_pressure_layer.py`; operator checks updated in place.

- **The conversion is right.** Re-derived: $\nabla^2\Phi = -\mu_0\mathcal P/(\lambda_0+2\mu_0)$,
  $r_i/r^2 = \tfrac12\nabla'^2(r_i\ln r)$, Green's second identity per region; coefficient
  $(1-2\nu)/(8\pi\mu_0(1-\nu))$ and the sign of $[\cdot]$ as in 3.3. The kernels match quadrature ($10^{-12}$), their
  stresses finite differences ($10^{-10}$); a disk holding $P = 1$ is exact, and the double layer of a uniform
  $P$ is exactly the line force $\mu_0[P]\mathbf n$ (also for $\mu_0 \ne 1$). The fault law 3.6 (a) re-derived:
  $[p] = 2\mu g_\nu(\partial_\ell s + [\varepsilon^v_{nn}])$, its rate form, and $[\partial_np] = 0$ for planar
  tangential slip.
- **Singularities.** The double layer's stress kernel is $O(1/r)$ (a line force): bounded at a node for a
  continuous $[P]$ on a straight line, log-singular where $[P]$ jumps and at a geometric kink (as trapezoid
  forces). The single layer's stress is bounded for any $[\partial_nP]$, piecewise constant included. With the
  line force dropped on mesh boundaries (3.5a), the remaining volume part is bounded at a corner. No
  higher-order basis is needed for singularity: continuity of $[P]$ is.
- **Kernels on quadratic elements** (`pressure_layer.element_kernels_pressure_q`, `laplace_q`,
  `element_kernels_line_force_q`). Every kernel is a combination of element moments
  $\int_{-w}^{w}s^k\phi(x-s,y)\,ds$, $k\le2$, $\phi\in\{\ln r, t\ln r, y\ln r\}$ and derivatives to second order:
  closed form near the element (`_pressure_moments.py`, generated by `_pressure_moments_gen.py` from the
  primitives $\int t^j\ln r\,dt$, $j\le3$, verified by differentiation; endpoint-factored, so $10^{-13}$ at
  $10^{-5}$ of an element from a node, where the linear-ramp forms lose $2\times10^{-8}$), and 16-point
  Gauss-Legendre of the same integrands beyond four half-lengths, where the closed forms cancel two large
  primitives ($10^{-6}$ at $R/w \approx 600$; the linear-ramp kernels lose $10^{-9}$ to $10^{-6}$ from
  $R/w \approx 6\times10^3$ to $6\times10^4$). Densities are quadratic per element with nodal values at
  $x_1$, midpoint, $x_2$; shared node values make them continuous.
- **Sampling: traces, runs, faces.** The pressure states sample $P$ `pressure_offset` (0.5) element lengths
  into each side. Each zone's boundary trace $P_b$ and flux $q = \partial_{n_{out}}P$ are continuous piecewise
  quadratics through one unknown each per sample (`run_trace`: per element the parabola through the three
  nearest samples in arclength, nodes the mean of the two neighbouring parabolas), on **runs**: two element sides
  are neighbours at a node when they bound the same angular sector there. So a fault face joins the surface it
  meets on that side; **the two faces of a fault never join, and $P$ is never averaged across a fault**; at a
  tip each face's trace ends one-sided. Runs break where the boundary turns by more than 25°: $q$ jumps at a
  corner, $P$ is shared there (the mean of the two one-sided extrapolations), and no parabola spans it.
  Interfaces sample at trapezoid centres and node hats; elements without a sample take the trace.
- **The two-point DtN** (`dtn_two_point`). Green's identity holds exactly at the samples (where $P$ is known) and
  at their feet on the boundary (where $P_b$ is unknown): $2n$ rows for $n$ values of $P_b$ and $n$ of $q$, no
  Taylor shift. Reading the samples as boundary values, as before, was an $O(h\,\partial_nP)$ error in the data
  of a first-kind equation: first order on a circle and **not convergent on an irregular mesh** (node means of
  samples at unequal spacing give an $O(h)$ error that alternates from node to node, which the DtN map
  amplifies). Coincident faces see only $q_+ + q_-$, the $[\partial_nP]$ the layer needs.
- **Coincident samples.** At a right-angle corner the samples of the two corner elements land on the same point,
  and the sample rows lose rank there (near-right angles nearly). The Taylor relation $P_b - \text{off}\,q = P_s$ is
  added with weight $\beta = 10^{-2}$: $O(h^2)$ wrong, it decides only the directions the exact rows leave free
  (insensitive to $\beta$ from $10^{-3}$ to 1). Unjittered $4\times3$ box: $q$ at the corners from $O(1)$ (1.7, 0.92,
  0.57) to first order ($4.4\times10^{-2}$, $2.2\times10^{-2}$, $1.1\times10^{-2}$ for $h$ = 0.2, 0.1, 0.05).
- **Boundary pressure in the traction law.** The traction relaxation $\dot{\mathbf t} = \ldots - \boldsymbol\rho
  + \pi\mathbf n$ (3.4) needs $\pi$ at the boundary point; it read the sample. Now $\pi_b = \mu P_b$ from the
  zone's trace (in `St` and the right-hand sides of the rows); the local pressure law keeps the sample, where the
  state is. A uniform $P$ maps to itself, so the hydrostatic null vector stays exact. With the old DtN the two
  errors had the same sign and partly cancelled; with only the DtN fixed, G2 got worse (0.9 %); with both,
  everything below improved.
- **A bug: the dropped line force lacked $\mu_0$.** The boundary line force removed from the layer (3.5a cause
  1) was built with density $[P]$, not $\mu_0[P]$ (force kernels are per unit physical force): right only for
  $\mu_0 = 1$, which every test used. At $\mu_0 = 7$ the confined zone's isotropic state had
  $\mathbf A\mathbf y_{iso} = 0.2$ and a growing eigenvalue $6.6\times10^{-4}$. Fixed; the operator's
  eigenvalues now agree for $\mu_0$ = 1 and 7 to $10^{-9}$ (tanks with and without gravity, inclusions, faults;
  `test_operator_does_not_depend_on_the_reference_modulus`).
- **Results** (one-point map before, now):
  - DtN alone: circle $2.0\times10^{-2} \to 1.7\times10^{-5}$ ($N = 256$, second order); jittered square, away
    from corners, $O(1)$ (no convergence) $\to 1.8\times10^{-7}$; slit with a jump in $P$ (a fault),
    $[\partial_nP]$: $0.14 \to 4.8\times10^{-6}$, also for a jump that does not vanish at the tips.
  - Layer of a disk holding $P = r^2\cos2\theta$, displacement and stress: $2.5\times10^{-2} \to 3.2\times10^{-4}$
    ($N = 256$; first to second order).
  - Operator densities: inclusion $[P]$ $2.7\times10^{-2} \to 4.8\times10^{-4}$, $\partial_nP$ (midpoints)
    $6.4\times10^{-2} \to 6.5\times10^{-4}$; tank medians $\partial_nP$ $2.7\times10^{-3} \to 1.3\times10^{-6}$.
  - Fault in a clamped Maxwell disk ($s = 0.3$, $h$ = 0.2, 0.1, 0.05): planar $1.7\times10^{-1}$, $7.8\times10^{-2}$,
    $4.0\times10^{-2}$ $\to$ $7.2\times10^{-3}$, $5.1\times10^{-3}$, $4\times10^{-4}$; opening $0.28$, $0.16$, $0.09$
    $\to$ $1.5\times10^{-2}$, $5.0\times10^{-3}$, $4\times10^{-4}$.
  - Viscous tank resolvent ($h = 0.1$, $s$ = 0.3, 0.05): with gravity $5.3\times10^{-3}$, $8.1\times10^{-3}$ $\to$
    $8.6\times10^{-4}$, $5.2\times10^{-4}$; without $7.5\times10^{-3}$, $9.9\times10^{-3}$ $\to$
    $4.4\times10^{-3}$, $5.7\times10^{-3}$ (the corners dominate without gravity).
  - Growing modes removed: a gauge length of 1 at $L = 10\alpha$ ($4.3\times10^{-3} \to -3.4\times10^{-3}$; it
    still grows at $L = 20\alpha$), coarse lid ends at $L = 15\alpha$ ($2.2\times10^{-2} \to -7.9\times10^{-4}$;
    still at $L = 40\alpha$, $8.4\times10^{-3}$), the graded $L = 40\alpha$ lid ($8\times10^{-5} \to
    -1.4\times10^{-4}$). The runtime check still catches what remains.
- **Samples in wedges** (a fault crossing the lid base, "case C", 2026-11-30). A 35° fault through the
  interface leaves an acute wedge of viscous material between its lower face and the lid base.
  - The problem: half an element in from the first element on either side is across the fault, or up in the
    elastic lid. There neither the pressure state nor the zone's Green identity holds.
  - Effect: with the two-point map that gave growing modes, +0.34 ($h = 0.2$) and +0.35 ($h = 0.1$), localized at
    the junction. The one-point map (HEAD) was stable but leaked $O(h)$: the viscous part of the fault relaxed to
    0.62 then 0.23 against an exact 0.
  - The fix (`_sample_offsets`): each sample sits at `pressure_offset` element lengths, or at half the distance to
    the first element its inward normal meets, whichever is nearer. Elsewhere the offset is unchanged: at a
    right-angle corner the ray runs along the other side.
  - Tank: all 48 cases are stable (A/B/C × shear/opening × Maxwell/Burgers × $h$ = 0.2, 0.1 × $g$ = 0, 0.05).
  - Half-space C against the layered reference (errors at $t/\tau_M$ = 0.5, 2, 10, 50, 200, normalized by the
    reference at $t = 0$, as in the HEAD table):

    | Case | $h$ | Errors | HEAD |
    |---|---|---|---|
    | shear, $g = 0.05$ | 0.1 | 0.016, 0.048, 0.077, 0.082, 0.082 | 0.023, 0.075, 0.43, 0.85, 0.88 |
    | shear, $g = 0.05$ | 0.05 | 0.006, 0.017, 0.036, 0.047, 0.071 | |
    | opening, $g = 0.05$ | 0.1 | 0.015, 0.044, 0.087, 0.11, 0.11 | 0.16, 0.20, 0.82, 1.76, 1.83 |
    | opening, $g = 0.05$ | 0.05 | 0.005, 0.014, 0.033, 0.046, 0.047 | |

  - Without gravity at $t = 200\tau_M$ ($h = 0.1$): shear 0.77 (HEAD 3.4), opening 0.97 (HEAD 16). Both are still
    large: the late response grows to 4.8 and 2.5 times the initial one, and the late-time lid flexure without
    gravity is near-degenerate (G4 slow pole, 3.5b).
  - `test_fault_crossing_the_lid_base_is_stable`.
  - `ThinLayerResolutionWarning` no longer counts a wedge as a thin layer. Pairs within 3 element lengths of a
    node shared by the two chains are skipped; a narrow wedge still warns farther out.
- **Open.**
  - G4 without gravity at late times: 1.9 % at $t = 30$ ($h = 0.1$; 1.0 % before). Its slowest decay rate is
    $4.91\times10^{-3}$, $4.74\times10^{-3}$, $4.59\times10^{-3}$ ($h$ = 0.1, 0.05, 0.025) against the exact pole
    $3.967\times10^{-3}$: 24 %, 20 %, 16 %. The one-point map had 28 % and 19 %, and matched at $t = 30$ by a
    cancellation. Diagnosis (2026-11-30): this is a stiffness-contrast amplification, not a VE or pressure-layer
    defect.
    - The relaxed state is right. At $t = 10^4$ the deviatoric tractions are zero and $P$ is uniform, with no drift
      and no growing mode.
    - The pole error is the relaxed-stiffness error. The relaxed deflection is 19.6 % and 16.5 % too small
      ($h$ = 0.1, 0.05), matching the pole error. It does not depend on `pressure_offset` (0.25, 0.5 and 1 agree to
      1 %).
    - Contrast drives it. At the pole $\tilde\mu(s^*) = s^*/(1+s^*)$, so the lid ($\mu = 1$) sits on a material
      $1/|\tilde\mu^*| \approx 250$ times softer. A thicker lid has a faster pole and less contrast. $H = 1$ (contrast
      48) gives 2.8 %, 2.6 %; $H = 1.5$ (32) gives $-0.8$ %, $0.05$ %
      (`test_lid_slow_pole_at_moderate_contrast`).
    - The purely elastic analogue shows the same error. A lid over a layer with $\mu_2 = 0.01$ (same $\nu$, no VE)
      is 19.5 %, 10 %, 5.5 % too stiff, and at $\mu_2 = 10^{-3}$ 43 %, 23 %, 12 %. The lid alone is the other way,
      too soft by 16 %, 7.8 %, 3.8 %. So the excess stiffness comes from the soft–stiff interface. Its first-order
      error sits where the interface meets the walls (`test_gravity.py`), scaled by the contrast.
    - Fixed-$K$ fluid (nearly incompressible at the pole) converges more slowly than the fixed-$\nu$ analogue.
      Corner-local refinement (elements $h/4$ within 0.5 of the corners, $h = 0.1$ elsewhere) gives 12.4 %, better
      than uniform $h = 0.025$. A Chebyshev-graded or a middle-only refinement is worse (49 %, 42 %): the pole is
      sensitive to abrupt size ratios.
    - This is a near-degenerate pole. Any $O(h)$ stiffness error at the interface is multiplied by
      $\mu_{\rm lid}/|\tilde\mu^*|$. With gravity the buoyancy restoring force removes the degeneracy (0.15 %).
      A W = 30 tank without gravity relaxes to about 1/5 of the thin-plate amplitude at $h = 0.2$.
    - **Cause (elastic, found 2026-11-30, two sessions cross-checked).** It is not a skin. The soft layer's own
      response is exact; it receives only about 80 % of the load because the lid plus the interface are too stiff.
      The single-reference-medium formulation makes the interface force $F \approx \mu_0 t(1/\mu_2-1/\mu_1)$
      cancel, inside the lid, the large fields of the soft region's sources, so any $O(h)$ error in $F$ reaches the
      lid times the contrast. There are two independent $O(h)$ sources:
      1. **Trapezoid force basis (interior).** Flat middles cannot represent a linear $F$. On a straight interface
         with prescribed $F_n$, the collocated shear traction is biased by
         $\approx -0.56\,\frac{1-2\nu}{2(1-\nu)}\,h\,F_n'$, the same on both sides (the Hilbert coupling of the
         line-force kernel; the ratios 1 : 0.67 : 0.18 at $\nu$ = 0, 0.25, 0.45 match exactly). The 'h' row
         multiplies it by $\kappa\approx 99$: a spurious tangential membrane. At the lid base the shear is 1.8× the
         exact value.
      2. **Interface–wall junctions.** The force layer ends abruptly, and its log-singular end stress is not
         cancelled by the wall hats. The lid carries about 6 % of the load through the wall at $h = 0.1$ (exact 0).
         This part depends on $\nu$, and grading toward the junction cures it (19.5 % → 10 % at $h = 0.1$).
      - Contrast scaling (trapezoids, the exact/bemcs amplitude minus 1, $h$ = 0.1 / 0.05): 2.5 / 1.1 % at
        $\mu_2 = 0.1$, 24 / 12 % at 0.01, 74 / 31 % at $10^{-3}$. A stiff circular inclusion (100:1, no walls)
        is also first order (17 % stress inside at 256 elements).
      - Scripts and data: side-session notes `elastic_contrast/findings.md` and `stiff_lid_crosscheck.md`.
    - **Decision (user, 2026-11-30): switch entirely to quadratic hat forces** (one hat per element, like slip:
      C¹, reproducing linear and quadratic $F$, with junctions handled as for slip). The work goes on branch
      `quadratic-forces`, followed by a return to this problem to re-measure the pole, the elastic analogue and
      the W = 30 tank. The end/junction rule for forces (a nonzero $F$ at a wall) needs its own free-end variant.
  - Half-space constant 1.7 % error at $t/\tau = 0.1$: **closed**. It was the reference's $k$ grid; a grid twice as
    fine gives 0.48 %, and bemcs is unchanged (gate_report_c1.md).
  - No gravity, half-space $L = 1000$ with HMAX = 100 (a mesh that already warns): growing modes went from 3 to 32
    (+6e-4) after the case-C sample clipping. **Open.**
  - The lid tank's zero eigenvalue moved from 1e-13 to 2e-9 after the case-C fix. **Open** (watch it).
  - **Density jump on an internal VE interface: fixed 2026-11-30.**
    - **The jump.** Across a welded density interface $\tau\cdot\mathbf n$ is continuous, so
      $[\sigma'\cdot\mathbf n] = \mathbf J = -[\rho](gu_g+\phi_1)\mathbf n$.
    - **What was wrong.** The operator has one traction state per interface point, sampled on `side`, and used it
      for the relaxation of both sides. That is right only where $\sigma'\cdot\mathbf n$ is continuous (equal
      densities, or one viscous side that is the sampled side).
    - **Symptoms.**
      - Two Maxwell layers with $\rho$ 0.5 over 1 drifted to 41 % at $t/\tau = 20$, independent of $h$.
      - An inverted step did not grow.
      - An elastic lid over Maxwell with the interface normal pointing into the viscous layer was 80 % wrong late.
    - **Fix.** As at faults, $\mathbf J$ is a state, and the far side relaxes under $\mathbf t \pm \mathbf J$.
      - Its rate is $-[\rho]\,\dot\chi\,\mathbf n$.
      - $\chi = gu_e + \phi_1$ comes from the sources: the rows' own `chi_h` from `assemble`, including the
        reaction columns. It also comes from the pressure layer (per $\pi$) and the fault line force (per $\rho$).
      - The initial value is the elastic $\chi$.
    - **Results.**
      - Two Maxwell layers relax to isostasy, $u_y = -q/(\rho_{lid}g)$.
      - Inverted-step growth rates 0.1284 / 0.1289 at $h$ = 0.2 / 0.1 against 0.1293 (fixed-$K$ propagator).
      - The orientation no longer matters.
      - `tests/test_ve_density_jump.py`; the testing session's report is `density_jump_matrix.md`.
    - **Formulation choice.** Keep one unknown line force per interface, with the elastic-contrast, buoyancy and
      viscous terms derived and assembled separately.
  - $\partial_nP$ at corners is first order (it was $O(1)$); grading toward corners (3.5a decision) helps now.

### 3.6 Faults inside the viscoelastic region

A fault in a uniform region has no $\eta$ jump, but in plane strain it is **not** passive: the pressure
jumps across it, and the pressure layer acts on both faces. Two quantities change.

**(a) The pressure jump across the fault.** For a planar fault with tangential slip $s(\ell)$, local
analysis (traction continuous, $[u_t] = s$, $[\varepsilon_{tt}] = \partial_\ell s$, $[\varepsilon_{zz}]=0$) gives

$$
[p] = 2\mu g_\nu\big(\partial_\ell s + [\varepsilon^v_{nn}]\big),\qquad
2[\dot\varepsilon^v_{nn}] = -\frac{[p]}{\eta_M} - \frac{[p]-[p_K]}{\eta_K},
$$

since $s_{nn}$ is continuous only through the traction and $p$ jumps. In rate form, with $[\pi]$ the jump
of the relaxation rate:

$$
[\dot p] = 2\mu g_\nu\partial_\ell v - g_\nu[\pi],\qquad
[\dot p_K] = \frac{[p] - [p_K]}{\tau_K}
$$

(the coefficient $2\mu g_\nu$ is the elastic jump, and the decay rate for Maxwell is
$g_\nu\alpha = 3K\alpha/(3K+4\mu)$). This is the local law of section 3.3 evaluated on the two faces, so
the BEM reproduces it automatically, and it is a **test**. Three things follow.

- The jump is driven by the slip-rate **gradient** $\partial_\ell v$, so smooth slip matters: the one-ring
  hats have continuous gradient, and the jump is representable.
- After the slip stops, $[p]$ relaxes on a locked fault: Maxwell with one exponential, Burgers with two
  (the eigenvalues of the 2 by 2 matrix with rows $(-g_\nu(\alpha_M+\alpha_K),\ g_\nu\alpha_K)$ and
  $(1/\tau_K,\ -1/\tau_K)$).
- The jump sources a **normal line force** on the fault, $\mu_0[\mathcal{P}]\mathbf n$, which is the
  fault-face part of the pressure layer. Elastically the fault has no such force.

**(b) The fault-normal traction.** The normal component of the true traction relaxes toward the pressure:

$$
\dot t_n = \frac{\mu_\sigma}{\mu_0}\dot T_{\sigma n} - \rho_n + \pi_\sigma,
\qquad \dot t_t = \frac{\mu_\sigma}{\mu_0}\dot T_{\sigma t} - \rho_t,
$$

so the shear traction relaxes to zero but the normal traction relaxes toward the (side-dependent)
pressure. On the two faces the traction must agree, which requires

$$
\frac{\mu}{\mu_0}[\dot T_n] = -[\pi],
$$

and this is exactly what the line force $-\mu_0[\mathcal{P}]$ gives, since $\pi = \mu\mathcal{P}$ and $\mu$ is
continuous across the fault. So the formulation satisfies it identically, and sampling either face
gives the same $\dot t_n$ (the side-independence test). Consequences for fault laws:

- **The effective normal stress** $-t_n$ changes by viscous flow (and by gravity, section 4.2), in
  addition to the elastic response to slip, so a fault law that uses normal stress must take $t_n$ from
  the state vector.
- Fault shear traction $t_t$ relaxes with $\rho_t$, and its stiffness to slip is the elastic one at
  $t=0^+$ and decreases afterwards.

**(c) Jump of the normal derivative.** The Green's-identity formula also needs $[\partial_n\mathcal{P}]$.
For a planar fault with purely tangential slip in a uniform region, $[\partial_n p]=0$ at all times
(Maxwell and Burgers): it is zero at $t=0^+$, because the elastic dislocation pressure is a pure
double layer, and its rate is homogeneous in $[\partial_n p]$ itself. With a normal (opening) slip
component, or a curved fault, $[\partial_n p]\ne 0$ and it comes from the Dirichlet-to-Neumann
(DtN) map of each region: harmonic $p$ in the region with Dirichlet data on **all** its boundary,
including both faces of every fault. Curvature also adds terms of order (curvature)$\times s$ to the jump
relations of (a).

**(d) Faults in antiplane** have none of this: no pressure, no normal traction (section 2.4).

**(e) Where the face tractions differ** (moduli that differ across the fault), the two faces relax
differently, and the jump of their viscous strain is an extra line force on the fault,
$\mu_0(\boldsymbol\rho_-/\mu_- - \boldsymbol\rho_+/\mu_+)$: the jump of $\mathcal V\cdot\mathbf n$ without its pressure
part, which the pressure layer carries. It is zero when the traction is continuous. Gravity adds no jump on
a fault in uniform density (section 4.2, revised in stage 8). The former fault term $-\rho g[u_y]\mathbf n$ did
add one, and then this line force was essential: without it the correspondence error was 90 to 110 %.

**(f) A fault lying on an interface** (elastic over viscous, or two viscous materials; built 2026-12-04,
`tests/test_ve_fault_on_interface.py`). The mesh is the elastic bimaterial one: prescribed-slip elements
covered by coincident force (`'h'`) elements. Nothing new is needed, and the fault terms of (a) to (e) must
**not** be added.

- **The interface condition does not see the slip.** Split the reference strain into the slip's delta
  function, $\tfrac12(\mathbf s\otimes\mathbf n + \mathbf n\otimes\mathbf s)\delta_\Gamma$, and a regular part,
  $\mathbf C_0:\varepsilon_{\mathrm{reg}} = (\mu_0/\mu)\sigma + \mu_0\mathcal V$ on each side. The slip elements
  carry the delta function. The line force is the jump of the regular part,
  $F = -[(\mu_0/\mu)\sigma\cdot\mathbf n + \mu_0\mathcal V\cdot\mathbf n]$. A slipping fault is welded in traction:
  $\mathbf t = \sigma\cdot\mathbf n$ is continuous whatever the slip. So $F$ is the expression of an interface
  without slip, and the rows of section 3.4 hold unchanged, with $\dot S$ now including the slip rate.
- **States.** One traction vector per interface point (continuous, so it serves both faces and is what a
  fault law reads), a pressure and Kelvin states per viscous side. No jump state $J$: the traction does not
  jump.
- **What the fault terms become.** The fault line forces of (a) and (e), $\mu_0[\mathcal P]\mathbf n$ and
  $\mu_0(\boldsymbol\rho_-/\mu_- - \boldsymbol\rho_+/\mu_+)$, are the right-hand side of the `'h'` rows
  (section 3.4): the force unknown $\dot F'$ carries them. The pressure jump of (a), $2\mu g_\nu\partial_\ell s$
  per side, enters through $\hat p_\sigma$ of the slip kernels, sampled inside each side. Each side of the
  interface is a boundary piece of its own zone; the fault adds no faces.
- **The defect this removes.** The operator counted a covered fault element as an embedded fault as well:
  its own face states and jump state, both faces as zone boundaries, and the fault line force on top of the
  `'h'` rows. For an elastic lid over a Maxwell rectangle that gave a growing mode of rate 0.28 to 0.31
  (h = 0.2, 0.1) and displacement changes about 50 times too large, with no warning. Covered fault elements
  are now slip inputs only (`_on_interface`); `fault_on_interface` indexes the interface traction states
  under them.
- **Mesh rule.** The fault's nodes must be the interface's nodes bit for bit (`MeshGapWarning` otherwise):
  region detection uses exact coordinates, and nodes that differ by rounding split the interface into
  slivers, which changes the zones of the pressure layer (the sealed region then loses its zero mode).
- **Curved interfaces: the opening component is the turning tangent, not opening.** Tangential slip $V$ is
  prescribed in each chord's frame, the slip vector is continuous at the nodes in global components, and its
  gradient is continuous in each element's own frame (`curved_faults_theory.md` C.2). On a polygon the tangent
  turns by the kink angle $\theta$ at a node, so in the chords' frames the slip has a normal component
  $\pm V\theta/2$ at the element ends and none at the centres. That is the smooth curve's tangential slip seen
  from a straight chord, of size $O(V\kappa h)$, with no net volume. Measured on a Gaussian bump (0.2 high, 0.7
  wide) between an elastic lid and a Maxwell rectangle: end values $+0.00205$, $-0.00247$ against
  $\mp V\theta/2 = +0.00204$, $-0.00257$ ($h = 0.05$); largest value 0.039, 0.020, 0.010 at $h = 0.2, 0.1, 0.05$;
  $\sum\int S_n\,ds = 10^{-15}$. Nothing is added for it: the sealed region keeps its zero mode, the change of
  displacement converges at second order in $h$ (6.7e-3, 1.5e-3, 3.6e-4 against $h = 0.025$), and the limit of
  faults offset along the normal agrees as on a flat interface (table in `tasks.md` section 0). Slip with
  shear and true opening components and no symmetry (with and without a net volume) passes the same offset
  test from both sides, to 0.3 to 0.9 % at $d = 0.05, 0.025$ (`tasks.md` section 0).
- **Material sides on a curved interface.** Assign each element's sides from the element's own orientation,
  not by testing points against the smooth curve: chord centres lie off the curve by the sagitta, and a point
  test then gives some elements the same material on both sides (`MeshPropertyWarning`).
- **Not covered.** A fault on a density interface with gravity stays refused. Solved slip on the interface
  (a traction crack) stays refused: close the loop through `state_space`. Opening slip on the
  interface converges (Limits below; `test_opening_slip_on_an_interface`).

**Built (stage 7)** (`bemcs/viscoelastic_ps.py`, `tests/test_viscoelastic_faults.py`).

- **States.** Prescribed-slip elements with a viscous side are fault points. Each carries a traction
  vector, sampled just off its `side` face (the layers make the reference traction jump there), a pressure
  and Kelvin states per viscous face, and the jump $J = \mathbf t_+ - \mathbf t_-$. The rate of $J$ comes
  from the elastic response alone (slip, line forces), and the other
  face's traction is $\mathbf t\mp J$. Independent face tractions drift by the interpolation error of the
  pressure layer's jump, which the fault line force then amplifies; the jump state avoids that.
- **Pressure layer on faults.** Both faces are boundary pieces of the zone. Zones are grouped by region,
  because a buried fault shares no node with the rest of the boundary. Each face is its own trace (3.5b): never
  averaged across the fault, one-sided at a tip, joined to the surface it meets on that side.
- **Checks.**
  - Correspondence in a uniform Maxwell medium ($\tilde\mu(s)$, $\tilde\nu(s)$ at fixed $K$), first order:
    planar, opening and curved faults in a full space (with gravity: planar and opening); in a closed
    tank (with gravity: all three); opening and planar in a clamped disk.
  - The face law (a), reproduced without being imposed: $[p]$ decays as $e^{-g_\nu\alpha t}$ (Maxwell) and
    as the 2 by 2 Kelvin system (Burgers), to round-off.
  - Side independence.
- **Limits.**
  - ~~Opening slip in the closed tank without gravity does not converge~~ (stale since the quadratic force hats,
    the element-mean rows and the two-point DtN; remeasured 2026-12-04). The tank correspondence check for
    opening slip, $h$ = 0.2, 0.1, 0.05: without gravity 3.5e-2, 1.1e-3, 1.4e-4 (was 6.7e-2, 8.9e-2, 5.9e-2); with
    gravity 2.5e-2, 1.8e-3, 2.4e-4 (was 0.22, 0.20, 0.12). What remains: a net volume in a sealed region leaves a
    trapped uniform pressure (the zero mode), and at late times the corners make the result first order (fault
    with opening slip on the top side of a sealed Maxwell rectangle in an elastic full space, change of
    displacement between $h$ = 0.2, 0.1 and 0.1, 0.05: 2.6e-3, 7e-4 at $t = 0.5$; 9e-4, 4e-4 at $t = 10$; 8.2e-3,
    4.2e-3 at $t = 100$; with quarter-circle corners of radius 0.5: 7e-4, 5e-4, 1e-4, 3e-4 at $h$ = 0.1, 0.05).
    Not a kernel or formulation limit: the reduction to boundary terms is exact (3.5b); $\partial_nP$ comes from
    a numerical DtN map of each zone, first order at corners.
  - In an open (truncated) viscous region, the pressure layer drops the far boundary. That is harmless only
    if $P$ decays faster than $1/r$, so opening slip under a truncated free surface drifts; it warns
    (`TruncatedPlateWarning`).
  - Traction cracks inside viscous material are refused.
  - An elastic lid over a viscous half-space, and a faulted plate with gravity, cannot be checked against
    exact relaxed references: the elastic part and the relaxed fluid need different $\nu$, and the solver
    has one.

### 3.7 New kernels (plane strain)

**Basis rule.** Every new layer density is carried by a singularity-free basis, as slip and force are:
trapezoids where the density lives on interfaces, free surfaces and density surfaces, and one-ring
quadratic hats where it follows the slip of a fault. Element-wise constant or linear densities that jump
at nodes are not used: they put log or $1/r$ singularities at the nodes, the collocation points then
sample them, and the error does not fall with refinement. The kernels are derived per element (linear or
quadratic element shape functions, where they are elementary) and contracted with the basis transform,
as `basis_transform` and `_apply_transform` do for slip and force today. (Since 2026-12-01 force densities
use quadratic hats and the tents are removed; the pressure layer uses quadratic densities.)

- **Pressure layer (built, 3.5b):** displacement-rate and stress-rate kernels for a unit $[\mathcal{P}]$ double
  layer and a unit $[\partial_n\mathcal{P}]$ single layer on a quadratic element, from $H_i$ and $\partial_nH_i$
  through closed-form element moments. Both densities are continuous piecewise quadratics along each face
  (nodal values at $x_1$, midpoint, $x_2$), built from the pressure samples. On faults $[\mathcal P]$ is the
  difference of the two face traces, each from its own face's samples (the plan here was the derivative of the
  hat slip; the samples carry the viscous part of the jump too, 3.6 (a), which the slip alone does not).
- **DtN map (built, 3.5b):** the two-point map, Green's identity at the samples and at their feet.
- **Nothing new** for the pressure states themselves: $\hat p$ is the existing pressure kernel.
- **Gravity** (section 4): displacement at surface collocation points (existing kernels) and, for
  self-gravity, the logarithmic single layer, which is the antiplane line-force kernel. Its density,
  $[\rho_0]u_n$ on density surfaces, is carried by trapezoids, like the force.

---

## 4. Gravity (plane strain)

### 4.1 Background state and incremental equations

The background is hydrostatic: pressure $p_0$ in a gravity field $\mathbf g = -g\hat{\mathbf e}$, with
$\nabla p_0 = -\rho_0 g\hat{\mathbf e}$. Two geometries:

- **Flat:** $\hat{\mathbf e}$ is the vertical unit vector (up) and $g$ is constant.
- **Circular:** $\hat{\mathbf e} = \hat{\mathbf r}$, radial from a centre $\mathbf x_c$, and $g = g(r)$.

Write $u_g = \mathbf u\cdot\hat{\mathbf e}$ (the vertical or radial displacement). The linearized static
equation for the incremental Lagrangian stress $\tau$ (the constitutive stress: elastic or viscoelastic) is

$$
\nabla\cdot\tau - \nabla(\rho_0 g u_g) + g\hat{\mathbf e}\nabla\cdot(\rho_0\mathbf u) - \rho_0\nabla\phi_1 = 0,
\qquad \nabla^2\phi_1 = -4\pi G\nabla\cdot(\rho_0\mathbf u),
$$

with $\phi_1$ the perturbation of the gravitational potential (self-gravity) and $G$ the gravitational
constant. The traction $\tau\cdot\mathbf n$ is continuous across welded interfaces and zero on a free
surface without load. The three terms are the advection of the hydrostatic prestress, the weight of the
Eulerian density change $-\nabla\cdot(\rho_0\mathbf u)$, and self-gravity.

**Antiplane** has $u_g = 0$, $\nabla\cdot\mathbf u = 0$ and no density change, so gravity has no effect.

### 4.2 Modified stress and the surface law

In a region of uniform density, the first and last terms are a gradient. With

$$
\chi = \rho_0(gu_g + \phi_1),\qquad \sigma' = \tau - \chi I,
$$

the equation becomes $\nabla\cdot\sigma' = -\rho_0 g(\nabla\cdot\mathbf u)\hat{\mathbf e}$. The right side is
dropped (section 4.6): its relative size is $\rho_0 gL/K$, which does not grow as a viscous region relaxes
because $K$ does not relax (the elastic part stays compressible, section 3.3). Then $\sigma'$ obeys the ordinary
equations of each region, and **every meshed surface** carries one law, from $[\tau\cdot\mathbf n] = 0$:

$$
[\sigma'\cdot\mathbf n] = -[\chi]\mathbf n = -\big(g[\rho_0u_g] + [\rho_0]\phi_1\big)\mathbf n,
$$

with $[\cdot]$ the jump from the $-n$ to the $+n$ side and $\phi_1$ continuous.

- **Free surface** (outside empty): $\sigma'\cdot\mathbf n = -\rho_0(gu_g + \phi_1)\mathbf n$ on the solid side,
  a Winkler-type (Robin) condition. An ocean outside uses $\rho_0 - \rho_w$.
- **Density interface** (welded, $\mathbf u$ continuous): $-[\rho_0](gu_g + \phi_1)\mathbf n$. The force follows
  the vertical (radial) displacement $u_g$, not the normal displacement, and acts along the normal.
- **Fault** in uniform density: no term, $[\sigma'\cdot\mathbf n] = 0$ (revised in stage 8, open question 15).
  - **Contact.** Faces in contact meet at the same Eulerian point, not at the same reference point: the facing
    material came from a reference point that differs by the slip $\mathbf s$.
  - **Jump of $\tau$.** Continuity of the total stress at the contact gives, at equal reference points,
    $[\tau\cdot\mathbf n] = (\mathbf s\cdot\nabla\sigma_0)\cdot\mathbf n = \rho_0 g s_g\mathbf n$: the prestress
    difference of the facing material.
  - **Cancellation.** That equals $[\chi]\mathbf n = \rho_0 g[u_g]\mathbf n$ ($\phi_1$ is continuous), so
    $\sigma'$ is continuous.
  - **Opening.** An opening fault is treated alike: its gap is filled with the surrounding material at its
    hydrostatic pressure, with no mass anomaly and no self-gravity source.
  - **Former term.** The original version of this section took $[\tau\cdot\mathbf n] = 0$ at equal reference
    points and applied the term $-\rho_0 g s_g\mathbf n$. With it, a buried fault in a relaxed fluid had no
    static state (isotropic $\sigma'$ cannot jump inside one fluid region) and drifted linearly in time.
- **Uniform density does not switch gravity off:** the free surface remains.
- **Physical traction.** $\tau\cdot\mathbf n = \sigma'\cdot\mathbf n + \chi\mathbf n$. Across a fault it jumps by
  $\rho_0 g s_g\mathbf n$ at equal reference points and is continuous at the contact. A fault law reads it
  on one face, which differs from the other face by that prestress offset.

Sign check: a horizontal free surface raised by $u_g > 0$ feels the traction $-\rho_0 g u_g\hat{\mathbf e}$,
downward.

### 4.3 Flat domains

$g$ is constant and self-gravity is off ($\phi_1 = 0$):

- Its size relative to buoyancy is about $G\rho\lambda/g$, roughly 2 % at a wavelength of 1000 km, where
  the flat geometry is itself the larger error.
- A truncated free-surface mesh does not conserve the anomalous mass, so the logarithmic potential would
  leave a spurious far-field tail.

Buoyancy relative to elastic stiffness is $\rho_0 gL/\mu$: about 1 % at 10 km and 10 % at 100 km in
elastic rock, and dominant where a viscous region has relaxed. Without gravity an elastic plate over a
relaxed fluid has no vertical support, so its relaxed response to any load that is not self-equilibrated is
unbounded; with gravity the relaxed state is isostatic.

### 4.4 Circular domains

The domain is a disk or annulus (a cylinder in 3-D) about a centre $\mathbf x_c$.

- **Background field:** a user profile $g(r)$, or the field of the mesh densities,
  $g(r) = 2Gm(r)/r$ with $m(r)$ the mass per unit length inside radius $r$ (circular layering).
- **Self-gravity is needed.** At harmonic degree $n$ its size relative to buoyancy is of order $1/n$.
  For a uniform disk of radius $R$, a surface displacement $u_r\cos n\theta$ carries the surface mass
  $\rho_0u_r\cos n\theta$, whose potential at the surface is $-2\pi G\rho_0Ru_r\cos n\theta/n$. With
  $g(R) = 2\pi G\rho_0R$ the surface law gives the restoring traction

$$
-\rho_0g(R)\Big(1 - \frac1n\Big)u_r\cos n\theta .
$$

  Degree 1, a rigid translation, is free only with self-gravity. In a fixed central field (no
  self-gravity) it is resisted, which is unphysical.
- **No new boundary-value problem.** $\phi_1$ solves Poisson's equation in the whole plane, not only in the
  disk, so it is a free-space convolution with known sources:

$$
\phi_1(\mathbf x) = 2G\oint\sigma_m(\boldsymbol\xi)\ln|\mathbf x-\boldsymbol\xi| ds_\xi,
\qquad \sigma_m = -[\rho_0u_n],
$$

  the Eulerian surface mass on density surfaces (and on opening faults). Continuity of $\phi_1$ and the
  jump $4\pi G\sigma_m$ of its normal derivative hold automatically. Mass conservation makes the total
  anomaly zero, so $\phi_1$ has no logarithmic growth. The kernel is the logarithmic single layer, which is
  the antiplane line-force kernel up to a constant factor (the antiplane displacement of a line force $f$
  is $-f\ln r/(2\pi\mu)$); the factor and sign are fixed by a test (section 9.6, G9). The plane-strain
  force kernels are elastic and are not used.
- **Rigid modes and loads.** An all-traction closed domain has rotation as a null mode always, and
  translation as well with self-gravity. Gauge rows and the net-force check are those of section 6.2.
- **Cylinder, not sphere.** In 2-D, gravity goes as $1/r$ outside the mass and the potential is
  logarithmic, so degree-$n$ responses are Earth-like in kind but are not Earth's Love numbers.

### 4.4a Built (stage 8)

`solve`, `evaluate_fields` and `ViscoelasticOperator` take
`gravity={"center": (xc, yc), "g": g, "self_gravity": False, "G": 6.674e-11}` (`_check_gravity`):

- **Field.** `g` is a number, a callable $g(r)$, or `"self"`: $g(r) = 2Gm(r)/r$ of the mesh densities. $m(r)$ is
  integrated from `Mesh.density_at` sampled on 8 rays. `G` is in the units of the mesh.
- **Rows.** Every flat-gravity term carries over with $u_y \to u_e = \mathbf u\cdot\hat{\mathbf r}$ and $g \to g(r)$
  at the sampled point. The Robin rows and the interface line force use $\chi/\rho = gu_e + \phi_1$
  (`_chi_rows`). The same terms reach reaction and driven sources (`row_field_values`).
- **Self-gravity** (`_self_gravity_setup`):
  - **Surface mass.** $\sigma_m = -(\rho_+u_{n+} - \rho_-u_{n-})$ is sampled at element centres on both faces of
    every density surface (faults in uniform density carry none, section 4.2).
  - **Layer.** It is carried on trapezoids, with node values averaged over elements of the same density pair,
    and its potential is $-4\pi G$ times the scalar single layer of `pressure_layer.laplace_element_integrals`.
  - **Net mass.** The volume change $-\rho_0\nabla\cdot\mathbf u$ is neglected with its weight (section 4.6).
    Mass conservation fixes its total, so minus the total surface mass is placed at the centre. Without it, a
    degree-0 load leaves a net surface mass whose potential $2GM\ln r$ depends on the length unit.
  - **Viscoelastic operator.** The pressure layer and the fault line force enter $\sigma_m$ through their own
    displacement on the density surfaces.
- **Gauge.** Radial gravity without self-gravity gauges only the modes with no radial motion of the density
  boundaries (the rotation about the centre). With self-gravity, all rigid modes are gauged.
- **Warnings** (`GravityGeometryWarning`):
  - density boundaries more than 30° from circles about the centre;
  - for `"self"`, more than 10°;
  - a centre outside material;
  - self-gravity on an unbounded material region.

Tests (`tests/test_circular_gravity.py`):

- **G9.**
  - Degree-$n$ surface mass against $-(2\pi GR/n)(r/R)^{\pm n}\cos n\theta$: second order, 2.5e-3 at $N = 128$.
  - Uniform surface mass: zero potential outside.
  - Degree-1 translation: $\chi$ cancels to 1e-3, so the translation is a null mode.
- **G5.** Ratio to the no-gravity solve against $k_n/(k_n + \rho g(1-1/n))$, Michell $k_n$: 2e-4 at $N = 256$
  ($n = 2$), 4e-6 ($n = 4$).
- **Physical stress.** $\tau_{rr}$ at the surface equals the load.
- **G6.** Maxwell disk, correspondence and Talbot: first order, 3.4e-3 at $N = 128$.
- **G7.** Elastic ring over a Maxwell core: first order, 3.6e-2, 2.1e-2, 1.1e-2 for $N = 64, 128, 256$, largest
  in the relaxed state. Its reference is a layered Michell solution, whose interface conditions were checked
  against an elastic solve with a soft core.
- **G8.**
  - In a self-gravitating disk, $\tau\cdot\mathbf n$ jumps across a fault by $\rho g[u_r]\mathbf n$ ($\sigma'$
    continuous).
  - A buried fault in a Maxwell disk relaxes to isostasy: the relaxed surface $u_r$ keeps only degree 0
    (radial gravity) or degrees 0 and 1 (self-gravity). Higher degrees fall from 1.5e-2 to below 1e-5.
- **D4.** Gauge counts of note 6.2 in the operator. A free Maxwell disk under a degree-2 load creeps
  linearly in time without gravity (steady flow, zero eigenvalues) and settles with radial gravity.
- **Consistency.** The operator's elastic state of a faulted Maxwell disk equals the solve.

Found:

- **Odd closed trapezoid chains.** A closed chain of force elements with an odd number of elements gets one
  node where two stride-2 trapezoids meet with zero force. A free disk with a soft core was 4 to 7 % off with
  no warning (tasks.md).
- **Positive eigenvalue in a ring over a Maxwell core.** One small positive eigenvalue, also without gravity,
  falling roughly like $h$ (9e-4 to 2.7e-4 for $N = 64$ to 512).
- **Buried fault in a relaxed fluid.** It drifted linearly at late times. The cause was the fault term,
  now removed (section 4.2, open question 15).
- **Background traction on density interfaces.** With gravity on, `assemble` dropped the background
  traction term of `'h'` rows on density jumps (an `elif`), a stage-4 bug, now fixed. Reaction and driven
  source columns (`row_field_values`) had no gravity terms; they now do.

### 4.5 In the operator

- **Elastic-gravitational matrix.** The jump $\mathbf J = (g[\rho_0u_g] + [\rho_0]\phi_1)\mathbf n$ is linear in
  the unknowns through $\mathbf U_g$ and $\mathbf U_n$ (displacement at the surface collocation points,
  existing kernels) and, for self-gravity, $\mathbf S_\phi$ (the dense surface-to-surface log single layer,
  on trapezoids; section 3.7).
  It enters the rows of density surfaces: as a Robin term in free-surface `'t'` rows, and as an extra
  line force in `'h'` rows. So $\mathbf M$ becomes $\mathbf M_g$, assembled and factored once.
- **No new states.** In rate form the rows contain $\dot u_g$, which the same solve gives. $\mathbf A$ and
  $\mathbf B$ are those of sections 2.3 and 3.5 with $\mathbf M_g$ in place of $\mathbf M$.
- **Initial state** is the elastic-gravitational response.
- **Fault states** are the physical tractions: the output rows add $\chi$ at the fault points.
- **Relaxed end member:** an elastic plate on a fluid foundation (isostasy). Gravity makes the relaxed far
  field decay over the flexural length instead of algebraically, so convergence in the mesh extent $L$
  should be faster than without gravity.

**Built for flat elastic domains (stage 4):** `solve(..., gravity={"g": g})` and
`evaluate_fields(..., gravity=...)`, plane strain, with the densities of the mesh (companion file). Gravity
points along $-y$.

- **The unknowns describe $\sigma'$.** Prescribed tractions are physical tractions $\tau\cdot\mathbf n$, and
  `evaluate_fields` returns $\tau = \sigma' + \rho g u_y I$, with $\rho$ from `mesh.density_at`.
- **Traction boundaries between different densities** (free surface, ocean floor): the row adds
  $(\rho_m - \rho_o)gu_y\mathbf n$. Here $u_y$ is sampled on the denser side $m$, and the void or ocean side is
  fictitious.
- **Density interfaces:** the line force $(\mu_0/\mu_{opp})g[\rho]u_y\mathbf n$ in the `'h'` rows, where
  $\mu_{opp}$ is the modulus of the side that is not sampled.
- **Faults and cracks in uniform density:** no gravity term (section 4.2, revised in stage 8). Until
  stage 8 a fault term $(\mu_0/\mu)\rho g[u_y]$ along $\mathbf n$ was added to the slip kernels, and a crack
  had a Robin term on the mean of its faces; both are removed. A fault on a density jump raises
  `NotImplementedError`.
- **Boundaries with equal densities.** A boundary between regions with the same density on both sides
  has no density contrast and gets no term, with a `GravityGeometryWarning`, since its outside is usually
  meant to be void. A prescribed-slip element with density on one side only also warns.
- **Free bodies:** buoyancy resists the rigid motions that move a density boundary vertically, so only the
  others are gauged (the horizontal translation, for a body with a density contrast all round).

**Hydrostatic background, level density boundaries.** The background is hydrostatic only if density
boundaries are level. A steep density boundary with a free normal traction cannot carry the lateral
difference of background pressure, and an interface that just stops at a bare tip implies a vertical density
step there. Neither is hydrostatic: at bare tips a truncated two-layer half-space drifts toward its ends
(surface uplift of 1.2 at the truncation). `GravityGeometryWarning` flags both. Roller walls (normal
displacement held) are fine. The jump law above, derived from $[\tau\cdot\mathbf n] = 0$, is consistent with
the governing equation across level interfaces only, which is the same restriction.

**Checks.**

- G1: a Gaussian load on a truncated half-space, against the Fourier integral, to 4e-5 (5e-6 with
  $L = 60$). An ocean outside gives $\rho - \rho_w$. $\nu = 0.49$ also matches; the kernels reject $\nu = 1/2$.
- A layer over a half-space in a closed tank (roller walls fit a $\cos kx$ mode exactly, clamped bottom),
  against a Fourier propagator: first order in $h$, 8.6e-3 at $h = 0.05$ for a light layer. This is the
  same error as in the tank with a modulus contrast and no density jump, located where the interface meets
  the walls.
- Faults: at equal reference points $\tau\cdot\mathbf n$ jumps by $\rho g[u_y]\mathbf n$ across horizontal and
  inclined faults with shear and opening slip ($\sigma'$ continuous). An opening fault wall to wall in a tank
  matches a collocation reference with that contact law (`tests/test_ve_verification.py`).
- A closed light lens under the surface tends to the two-layer reference as $1/L$ (0.017, 0.009 and 0.005
  for $L = 30$, 60 and 120), a truncation effect absent for uniform density.

### 4.6 What is neglected

- **The modified stress is not exactly elastic.** The solve treats $\sigma'$ as the elastic stress of the
  displacement, while $\sigma' = \mathbf C:\varepsilon - \chi I$. The difference is
  $O(\rho_0gL/(\lambda+2\mu))$, the same order as the next item, and the physical stress
  $\tau = \sigma' + \chi I$ of `evaluate_fields` is consistent to that order. Every reference used here shares
  this model, so no test can see it.
- **Interior compressibility terms:** the force $\rho_0g(\nabla\cdot\mathbf u)\hat{\mathbf e}$ and the interior
  mass $-\rho_0\nabla\cdot\mathbf u$, of relative size $\rho_0gL/K$ (the elastic part is compressible, so
  they are small but not zero). If needed later,
  the dilatation is harmonic in each uniform region, and Green's identity with $W = r^2(\ln r-1)/4$
  ($\nabla^2W = \ln r$) moves them to the boundaries, like the pressure layer.
- **Density gradients inside a region:** a volume source; density is piecewise constant, like $\mu$.
- **Non-hydrostatic prestress.**
- **Background stress times strain:** for example the lithostatic pressure $p_0$ acting on the different
  stretching of the two faces of a slipping fault, a traction mismatch of order $p_0\partial_\ell s$. It can
  be as large as the fault gravity term $\rho_0gs_g$ when the depth is comparable to the fault length, but
  it needs the absolute background stress, which is rarely known (section 1, reference state). It is
  dropped by default; an optional prestress term would be added only for users who supply the background.

The buoyancy terms that are kept need only densities and $g$: they are the change of the hydrostatic
reference with displacement, not an absolute stress.
- **Self-gravity in flat domains** (section 4.3).

---

## 5. The operator and its coupling to a user's fault law

### 5.1 Split of responsibility

`bemcs` builds every **linear** part of the mechanics once, as matrices. Everything **nonlinear** is in the
user's right-hand side. In control-theory terms the coupled model is a Lur'e system: a linear
time-invariant system closed by a static nonlinear feedback.

| `bemcs` (linear, assembled once) | user (nonlinear, every right-hand-side call) |
|---|---|
| geometry, heterogeneous moduli, free surfaces, interfaces | friction law and state evolution |
| Maxwell and Burgers relaxation | radiation damping |
| gravity: buoyancy, self-gravity | pore pressure, dilatancy, healing |
| instantaneous elastic response to slip and loads | which faults creep, lock or open |
| outputs: surface velocities (later stresses) | the loading history |

An elastic mesh is the special case with no relaxing states: $\mathbf y$ is the fault tractions,
$\mathbf A = 0$, and the slip-rate block of $\mathbf B$ is the elastic stiffness. The user's loop is the same
for both, and switching viscosity on is a change of input files, not of code.

![Coupling between a fault law and the viscoelastic boundary state](figures/viscoelastic_coupling.svg)

*Figure 2. The fault law returns the slip rate $\mathbf v$; the boundary state returns the fault tractions.
Both are integrated together. Loading enters as a prescribed creep rate or a far-field stress rate, and
observables are linear outputs of the state.*

### 5.2 Inputs, states, outputs

- **Inputs $\mathbf u$:** the rates of every prescribed row: fault and loading slip rates (`'s'`),
  displacement rates (`'u'`), traction rates (`'t'`, on any boundary), and the remote stress rate.
  The columns of $\mathbf B$ are elastic solves of the whole mesh with one unit rate and homogeneous
  conditions everywhere else (fixed slip, fixed displacement, fixed traction, continuous interfaces).
- **States $\mathbf y$:** the true tractions at fault, interface and viscous-traction points (and in plane
  strain the pressures and the fault normal traction), then the Kelvin states.
- **Outputs:** velocities at observation points, $\mathbf w = \mathbf C\mathbf y + \mathbf D\mathbf u$, with the
  kernels evaluated once; displacements by integrating them.

**Constant data and the initial state.** Prescribed values held constant have zero rate, so they drop out
of the dynamics: the operator is purely the homogeneous problem. They are **not** negligible: they enter
through $\mathbf y(0)$, the elastic response to all initial data. A traction held on a viscous boundary,
or stress stored in a viscous region at $t = 0$, keeps driving creep, and $\mathbf A$ relaxes it from
$\mathbf y(0)$. The states are changes from the relaxed reference (section 1); if the fault law needs
absolute stress, the user adds a constant background to $\mathbf y_f$ in their right-hand side.

**What each row type contributes.**

- `'s'`, `'u'`, `'t'`: user data, through their rates (inputs) and $\mathbf y(0)$.
- `'t'` on a viscous side: also a state (its relaxation is a source, section 2.2).
- `'u'` on a viscous side: no state (section 2.2).
- `'h'`: no user data; homogeneous continuity with the relaxation of both sides as its only right-hand
  side. Together with viscous `'t'` rows and faults inside viscous regions, these carry the memory.

### 5.3 Two-way coupling

The friction law makes stress everywhere time-dependent, but the coupling needs nothing new. At each
instant the fault is a known-slip-rate boundary (the rate the fault law returned), and the rest of the mesh
is linear, so its response to any history $\mathbf v(t)$ is a superposition. With viscosity, superposition
in time is a convolution with a time-dependent Green's function:

$$
\mathbf y_f(t) = \mathbf P_f e^{\mathbf At}\mathbf y(0) + \int_0^t\mathbf K(t-t')\mathbf v(t')dt',
\qquad \mathbf K(t) = \mathbf P_fe^{\mathbf At}\mathbf B_v,
$$

with $\mathbf P_f$ the selection of the fault rows. $\mathbf K(0)$ is the elastic stiffness and its decay is
the relaxation. The state-space model computes this convolution without storing history: $\mathbf y$ holds
the memory. The feedback reaches the user only through the fault rows of $\mathbf y$.

Because $\mathbf y_f$ is a state, at a given instant it does not depend on $\mathbf v$ at that instant. With
radiation damping, the fault law $\tau - \eta_r v = f(v,\theta)\sigma_n$ is a local scalar root-find per fault
point, never a global nonlinear solve.

### 5.4 Loading

1. **Kinematic plate motion (recommended):** prescribed creep on deep or extended `'s'` elements.
   Backslip is equivalent only when the steady plate motion it replaces is stress-free (rigid blocks);
   otherwise prescribe the actual creep.
2. **Far-field stress rate:** constant input columns. A steady stress rate drives a Maxwell region to flow
   without bound, so it is mostly for validation.
3. **Boundary velocities or tractions** (`'u'`, `'t'` rows with time-dependent values).

Relaxation after a coseismic step is the special case $\mathbf u = 0$ from $\mathbf y(0)$.

### 5.5 Time stepping

```
state = [ y (bemcs states), theta (fault-law states), optionally slip ]

tau_f  = y[fault]                            # elastic stiffness, relaxation, gravity: all included
v      = fault_law(tau_f, sigma_n, theta)    # local root-find per fault point
dy     = A @ y + B_v @ v + B_l @ u_load(t)   # dense matrix-vector products
dtheta = state_law(v, theta)
```

- **Cost.** Building $\mathbf A$, $\mathbf B$, $\mathbf C$, $\mathbf D$ is paid once; each call is a few dense
  matrix-vector products and the user's law.
- **Stiffness.** The eigenvalues of $\mathbf A$ lie in $[-\alpha_{\max}, 0]$ and can span many decades (the
  Burgers Kelvin rate is fast); friction is stiff too. Two routes use the linear structure:
  - an implicit method with the exact Jacobian $\mathbf A + \mathbf B_v(\partial\Phi/\partial\tau)\mathbf P_f$,
    where $\mathbf v = \Phi(\tau,\ldots)$ is the fault law;
  - exponential or IMEX stepping in modal coordinates ($\mathbf A = \mathbf T\Lambda\mathbf T^{-1}$): the
    linear part advances exactly as $e^{\lambda\Delta t}$, and only the fault law needs adaptive steps.
- **Closed form.** For piecewise-constant rates the solution is a sum of exponentials; each mode integrates
  to $(e^{\lambda t}-1)/\lambda$, and a zero mode (a state with no relaxation) to $t$.
- **Reduction.** The response is a Prony series. Truncating to the slowest $m$ modes, or balanced
  truncation, shrinks large systems.
- **Spin-up and restart.** For earthquake cycles $\mathbf y(0)$ needs a spin-up or a periodic steady state.
  The state vector is complete, so saving it restarts a run.
- **Coseismic phases** need no special handling in quasi-dynamic models: a large $\mathbf v$ is a large input.

### 5.6 Interface

Implemented (antiplane):

```python
ve = bemcs.ViscoelasticOperator(mesh, geometry="antiplane")
ss = ve.state_space(x_obs, y_obs, remote_mu=mu_far)   # dy/dt = A y + B u;  velocity = C y + D u
y0 = ve.initial_state(values, background)             # elastic state at t = 0+
```

- Inputs: `ve.inputs`, `ve.input_vector`, `ss.input_labels`; states: `ss.fault`, `ss.interface`,
  `ss.traction`, `ss.state_info`.
- Closed form for constant rates: `relax`, `integral`, `displacement_change(..., v=)`, `asymptote`,
  `relaxed_displacement_change`; time stepping: `rhs`, `evolve`, or any integrator on `ss`.

Planned:

- **One entry point**, `bemcs.operator(mesh, geometry=..., nu=..., gravity=..., obs=...)`, returning the same
  `StateSpace` for elastic and viscoelastic meshes.
- **Named blocks:** `ss.inputs["slip"]`, `ss.inputs["remote"]`; `ss.states["fault_shear"]`,
  `ss.states["fault_normal"]`, and the internal states a user can ignore.
- **Gravity** as an operator argument, not mesh data: `{"g": 9.8}` (flat) or
  `{"center": (0, 0), "g": profile_or_"self", "self_gravity": True}` (circular).
- `modes()` (exists), `reduce(m)`, stresses at observation points.

### 5.7 Long-range coupling and driving by force or torque

Take an elastic layer of thickness $D$ (or a shell) over a viscous half-space (or core), cut by two faults
far apart.

- **Elastic limit:** a fault's far field is dipole-like and decays as $1/r^2$, so distant faults barely
  interact.
- **Relaxed limit:** the base carries no shear, so the layer is a plate (or a shell). In a cross-section,
  equilibrium of a plate with a shear-free base gives $dN/dx = 0$ for its in-plane force $N$: **$N$ is the
  same everywhere and does not decay**. (In map view, a 3-D thin plate decays as $1/r$.) What remains
  between the faults is the rigid-body balance of the plate pieces:
  - **driven by slip** (kinematic): each piece moves rigidly if the prescribed slips are compatible (on a
    ring cut by two faults, the two slips cancel going round it); otherwise the pieces deform and a uniform
    hoop force builds up, independent of how far apart the faults are;
  - **driven by a force or a torque:** the load is carried by the shear on the locked faults, because the
    base carries none. When one fault slips, its share moves to the others at once, whatever the distance.
- **Gravity does not remove this.** Buoyancy resists vertical (radial) motion, not tangential motion: sliding
  along the plate, or rotation of the shell, which are the motions that carry this coupling.

Consequences for `bemcs`:

1. **Truncated plates.** Because $N$ does not decay, the far ends of a truncated plate over a viscous region
   act as its boundary condition at leading order, not as a $1/L$ error (the slow convergence in $L$ of the
   antiplane relaxed plate, section 9.4, is a mild case). The ends need explicit physical conditions:
   prescribed displacement, prescribed traction, or a closed shell. ~~The domain analysis warns when a plate
   over a viscous region ends at a truncation without one.~~ Built: `TruncatedPlateWarning` (operator) when
   a force element with a viscous side ends at a node no other element shares. Checked (D8): with clamped
   ends, a plate cut by a fault tapers linearly to its ends after relaxation, at every mesh extent:
   u(L/2)/u(4) is 0.655 and 0.637 for L = 30 and 60. Free halves would keep the full offset. Open ends (no
   end elements) behave like clamped ends, because beyond the truncation the full space is elastic. Free
   ends on a cut plate leave each half with a zero-stiffness mode (item 2), so their relaxed state is not
   unique.
2. **Global modes.** A shell over a relaxed core has tangential modes with no stiffness: rotation of the
   shell in a circular domain (and, in antiplane, its translation along strike). $\mathbf A$ then has zero
   or near-zero eigenvalues. Under kinematic driving they carry only rigid motion. Under a constant force or
   torque there is no relaxed state: the shell moves steadily at a rate set by the viscous drag of the
   mantle, and `asymptote` refuses the case (a zero mode carries viscous relaxation).
3. **No distance cutoff.** The long-time fault-to-fault interaction $\mathbf K(t)$ of section 5.3 does not
   decay with distance. Compressing or truncating far-field interactions, as is common for elastic
   stiffness matrices, is wrong for the viscoelastic operator.
4. **Resultant rows.** Driving a body by a constant force or torque is a mixed condition: the body's rigid
   motion is unknown, and its resultant load is prescribed. Each driven rigid mode adds one unknown (a
   translation or rotation rate of the body) and one row (net force or torque equals the given value), and
   the given resultant rates become input columns of $\mathbf B$. This is the machinery of the gauge rows
   of section 6.2 with a nonzero right-hand side: a gauge row holds a rigid motion at zero, a resultant row
   prescribes the load that drives it. Both are built in stage 3.
   ~~Built~~ as an argument, `solve(driven=...)` and `ViscoelasticOperator(driven=...)` (`driven_border`):
   per body the displacement-condition elements, a force (antiplane along z; plane strain Fx, Fy) and/or a
   torque about a centre. Modes not given are held. The resultant is the net true traction on those
   elements (element normals pointing out of the material), a midpoint sum over the elements with rows.
   `solve(return_driven=True)` returns the rigid motion; the operator adds one input per driven mode and
   `rigid_rate` gives the rates. Driven elements must sample an elastic side (a viscous one would need
   those points as states). A transmitted net load needs a point source in the region that receives it: a
   region held only through displacement rows (the inside of a fixed core) gets a reaction source, an
   unknown line force (plane strain: force and point rotation) whose amplitude is appended to x
   (`reaction_sources`, used by `evaluate_fields`). Checked: an antiplane shell driven over a fixed core
   (second order, 9e-4 at n = 128), and a plane-strain rigid core turned by a torque (rotation
   T/(4 pi mu a^2), 1.4e-3 at n = 64).

---

## 6. Mesh input and domains

### 6.1 Property files

The elastic mesh file stays as it is (geometry, labels, boundary conditions, `mu_minus`, `mu_plus`). Purely
elastic problems need nothing else. Viscoelastic properties and densities go in **companion files keyed to
the mesh rows**, like the connectivity files:

```python
mesh = bemcs.Mesh.from_csv("mesh.csv", rheology="rheology.csv", density="density.csv")
```

**Rheology file**, long format, one row per viscous element side:

```
element,side,model,eta_M,mu_K,eta_K
12,minus,maxwell,1e19,,
12,plus,burgers,1e19,3e10,1e17
13,plus,burgers,1e19,3e10,1e17
```

- `element`: the 0-based row of the mesh file (as in connectivity files). `side`: `minus` or `plus`, the
  side of the element as written in the file. `from_csv(reorder=True)` reverses every element with
  `x2 < x1` (it keeps its row) and swaps its sides with it, so the shear moduli, the viscous parameters
  and the densities stay with their material. It warns (`ReorderedElementsWarning`), lists the flipped
  elements, and says when a chain or loop is left with mixed orientations, which bemcs cannot use.
  Boundary values are not changed. For the same physics, antiplane `s`, `t` and `t_local` values and
  plane-strain `t` values change sign, while plane-strain `s` and `t_local` values do not. `u` and
  `u_local` are sampled on the minus side, which is now the other side, so no value fixes them.
  `reorder=False`, the default, flips nothing.
- `model`: `maxwell` (requires `eta_M`) or `burgers` (requires `eta_M`, `mu_K`, `eta_K`). A required value
  missing, or a value given that the model does not use, is an error rather than a silent default. Values
  are finite and positive. `side` and `model` ignore case and surrounding spaces.
- Element sides not listed are elastic. A Maxwell row has no empty Kelvin columns to fill (a table of
  Maxwell rows may leave out the Kelvin columns), and adding a Burgers region adds rows, not columns to
  every element.
- An element side listed twice, an element out of range or not an integer, an unknown model or side, or
  an unknown column is an error. Errors name the file lines (or the table rows).

**Density file** (gravity, plane strain), the same layout with `element,side,rho`. It is separate because
gravity also applies to elastic problems. Sides not listed are empty (density 0), which is what a free
surface needs on its outside; an ocean is a listed outside density.

**Python input** mirrors the files: `Mesh(..., rheology=table, density=table)` with a path, a DataFrame or
a dict of columns in the same long format. Both expand to per-element, per-side arrays, `mesh.rheology`
(`eta_M` to `eta_minus`/`eta_plus`, `mu_K` to `mu_K_minus`/`mu_K_plus`, `eta_K` to
`eta_K_minus`/`eta_K_plus`, infinite where off) and `mesh.density` (`rho_minus`, `rho_plus`, zero where
void), so assembly and `ViscoelasticOperator` do not change. A dict keyed by those array names is also
accepted (an advanced form, used by the tests); it must also describe Maxwell or Burgers bodies (a Kelvin
element needs both `mu_K` and `eta_K`, and a finite `eta`). `mesh.rheology_table()` and
`mesh.density_table()` write the long tables back, like `connectivity_table`. The mesh file no longer
reads per-element `eta_*` columns: given, they are an error that points to the companion files. The density
is used by `solve(gravity=...)` and the plane-strain operator with gravity (section 4).

**Domain-level settings are not mesh data:** $\nu$ (uniform, for now) and the gravity specification are
arguments of the operator.

**Checks** (`MeshPropertyWarning`, raised once per mesh by `mesh.domain()`, which `solve` and the
operator call; the message names the elements and the fix, and the mesh is not changed;
`bemcs.domain.property_issues`):

- ~~the elements bounding one material give it different properties~~. Built locally, not per region: an
  open chain does not separate the plane, so a truncated half-space is one region holding rock and air.
  Around every node shared by elements, the two sides that bound one angular sector face the same
  material and must agree. Coincident elements (a crack on an interface) count as one ray. A sector
  between two traction sides is skipped (outside a free surface, where the both-sides convention puts the
  material's values). Moduli are compared only on `'h'` and `'t'` elements (as `modulus_at`), rheology on
  all but `'u'` elements, densities everywhere.
- ~~a fault with different properties on its two sides~~ and no force element on it (it is then also an
  interface).
- ~~a rheology jump on a traction boundary~~: it must carry its material's rheology on both sides, since
  the operator reads the side it samples. (This also covers a viscous side facing outside a free
  surface.) ~~`'h'` accepts equal moduli~~ when $\eta$ or $\rho$ jumps (it always did; documented now).
- ~~a hat centre on an $\eta$-crossing~~: a fault element crossed within a quarter of its length from its
  centre by an interface with a viscosity jump. Crossings farther from the centre are not flagged (the
  layered tests have them and are accurate).
- in plane strain, a viscous region not closed by the mesh (the DtN map needs it): with stage 5.

### 6.2 Domains: inferred, not declared

The kernels are full-space kernels for every geometry, so a "domain type" is not an input. A half-space is a
long open free-surface chain; a box, a disk and an annulus are closed loops; a cavity is a closed loop with
material outside. What changes between them is decided by **regions**: the connected parts of the plane
left after removing the mesh, each bounded or unbounded, material or void, with its boundary conditions.

**Inferred from the mesh** (`mesh.domain(geometry=, side=)`, `bemcs/domain.py`; `print` gives a summary):

- ~~**Pieces, chains and loops.**~~ The element segments form a planar graph. It is split where an element
  passes through another element's node or crosses it without a node. Each connected piece reports its
  tips, junctions and closed loops (the cyclomatic number).
- ~~**Regions.**~~ The faces of the graph, found by walking it with the face on the left; bounded faces run
  counter-clockwise. A piece lying inside a face of another piece joins that face (point in polygon on the
  face walk). An open chain does not separate the plane, so a truncated half-space is one unbounded region
  with a cut. Every element side gets the region it faces.
- ~~**Material or void sides**~~ (`Region.material`). Densities decide when given (sides not listed are
  void). Otherwise a region is material if a non-traction element shows viscosity on that side, if it is
  bounded by an `'h'` element, or if a `'u'` row samples it, and "unknown" otherwise. A traction side is no
  evidence, because of the both-sides convention. For an elastic mesh without gravity the side does not
  change the solve.
- ~~**Bodies and null modes.**~~ A body is a set of regions glued by elements that transmit displacement
  (`'h'`, and `'s'` with a prescribed jump); a traction element glues nothing. A bounded body has rigid
  modes in the representation: one in antiplane, three in plane strain (two translations, a rotation
  about the mean of its boundary). Displacement components (`'u'`, `'u_local'`) on the sampled side remove
  the modes they constrain (a rank count, so a roller removes one). A `'u'` loop oriented with its −n side
  outward pins the outside and leaves the inside free. A cavity carries the same modes (a rigid motion of
  the fictitious inside), so material and void are gauged alike.
- **Cut-out blocks** (`Body.cut`). Cracks crossing inside elements can cut out a block. Its sides are then
  parts of elements that extend beyond it, and a rigid jump of the block is not in the slip space. The
  block is nearly free: the system is regular, with large but consistent slip, and is not gauged. With
  nodes at the crossings it is exactly free and gauged.

**Declared by the user:** the geometry (`"antiplane"` or `"planestrain"`), $\nu$, the property files, and
the gravity specification (none, flat, or radial with a centre, a profile and self-gravity). These are
physics, not topology.

**What each case needs.**

- **Unbounded regions** (faults in a full space, a truncated half-space): nothing extra. Truncation errors
  fall like $1/L$; flat gravity only; self-gravity off.
- **Bounded regions with a `'u'` boundary** (a clamped box): nothing extra.
- **Bounded regions with traction only** (a free disk, a floating box):
  - gauge rows for the null modes (zero mean translation and rotation of the boundary), added
    automatically, so no pseudo-inverse threshold is involved;
  - a compatibility check: the prescribed tractions (and loads) must have zero net force (antiplane: zero
    integral of $t$) and, in plane strain, zero net torque; `bemcs` warns with the net values.
- **Cavities:** gauge rows, and the loads on the loop must have zero net force and (plane strain) zero
  net torque. Physically a cavity can carry any load, but the slip (double-layer) representation cannot:
  its far field has no point-force or point-rotation part. Checked with a circular hole in an infinite
  medium:
  - self-equilibrated loads (antiplane $\sin\theta$ traction, plane-strain pressure) converge first order;
  - a net force fails in both geometries, with relative system residual 1 and no warning;
  - a net torque (plane strain) is worse: the residual is $10^{-12}$, but the solve excites the discrete
    rotation mode with an amplitude growing like $n$, and the stress outside the hole is zero instead of
    $a^2/r^2$.

  The discrete rotation mode is not exactly null: its singular value falls like the element size
  (0.019, 0.0096, 0.0048 for 64, 128, 256 elements), while the two translations are null to round-off.
  So null modes must be found from the topology, not from a numerical threshold.

  Implemented in `solve` (`completion_sources`, `NetLoadWarning`): the net load of each closed
  traction-only loop goes to point sources at a point inside the loop (antiplane: a line force; plane
  strain: two force components and a point rotation), with amplitudes set by equilibrium (the sources'
  tractions on the loop have the data's net force and torque). Their fields enter the right-hand side
  like a background field, and `evaluate_fields` adds them (recomputed from the boundary values), so the
  layout of the solution does not change. A cavity then converges to the exact field at second order. The
  mesh does not say which side is material, so `solve` warns in every case: for a free body a net load has
  no equilibrium solution, and the source balances it. `ViscoelasticOperator` adds no sources and warns.
  The sources are balanced with element-length weights, which differ by about 2 % from the discrete left
  null vectors of the system, so a discretisation-level residual remains (about 1e-2 on a 64-element
  circle).
- ~~**Gauge rows**~~ (`gauge_border`, in `solve` and `ViscoelasticOperator`). Each null mode of a free body
  adds a gauge row and a load column. The gauge row sets the length-weighted mean rigid-mode slip at the
  centres of the body's boundary elements to zero. The load column is a uniform rigid-mode load on the
  boundary rows. The bordered matrix is square and regular: condition number about 80 on a 64-element free
  disk, against 1e14 unbordered. Stresses equal the least-squares ones to round-off, and displacements
  differ by a rigid motion. The load multiplier is the compatibility check: above 5e-2 of the data,
  `InconsistentSystemWarning` says the data on the body are not in equilibrium. The least-squares
  fallback remains for other singular systems and for `solver="lstsq"`.
- **Operator matrix and gauge.** A single relaxation column (a unit force at one interface point) has a net
  force that a free body cannot carry. So $\mathbf A$ itself depends on how that force is dropped (border
  or pseudo-inverse), while the response of physical states agrees: 7e-5 at 48 elements, 5e-10 at 96 (free
  elastic disk with a Maxwell inclusion and a fault).
- **Repeated eigenvalues.** $\mathbf A$ has many repeated eigenvalues: zero at elastic points and held
  tractions, and one Kelvin rate per Burgers side. A round-off change in $\mathbf A$ can push the
  eigenvector condition number from 4e4 to 2e14. `relax` and `integral` then use a block matrix
  exponential (eigenvector condition number above 1e8), and `asymptote` warns.
- **Gravity in plane strain:**
  - flat gravity on a bounded region resists only vertical translation; the other modes stay gauged;
  - radial gravity without self-gravity resists both translations (unphysically for a free body), and
    rotation stays null; with self-gravity both translations are null again;
  - radial gravity requires the centre inside a bounded material region, and `g="self"` requires circular
    layering about the centre (loops close to concentric circles), since only then is the hydrostatic
    background radial; `bemcs` warns otherwise;
  - self-gravity on an unbounded region warns (the truncated mesh does not conserve mass, section 4.3).
- **Antiplane** has the same null modes and compatibility check, and no gravity.
- ~~**Bodies driven by a force or torque**~~ (section 5.7): resultant rows, one per driven rigid mode, with
  reaction sources where the load is received.
- ~~**Plates over viscous regions**~~ that end at a truncation: a warning unless the ends carry an explicit
  condition (section 5.7).

A circle needs no boundary condition "at infinity" because it is closed, exactly like a box: both are
bounded regions, and both need gauge rows only if their whole boundary is traction-only.

---

## 7. Implementation plan (one-ring hat slip, trapezoidal force)

**Unknowns and collocation stay as they are.** Slip rates sit on one-ring hats (one per non-tip slip
element and component). Force rates $\dot F'$ sit on trapezoids, with the `'h'` rows at the trapezoid
collocation points. The states live at **the same points**: tractions at every trapezoid `'h'` point and
every hat sample point that touches viscous material, with the pressure and Kelvin states per side. The
relaxation map $\mathbf R$ is a sparse selection with the weights above. New plane-strain densities
(pressure layer, self-gravity) use the same singularity-free bases (section 3.7): trapezoids on interfaces
and surfaces, hats (or their derivative) on faults.

**Code layout.**

```
bemcs/viscoelastic.py   ViscoelasticOperator (antiplane, done), StateSpace (done)
    to add: plane strain, gravity (M_g, fault term, physical fault traction), gauge rows,
            .reduce(), stresses at observation points, bemcs.operator() and named blocks
bemAssembly: assemble(..., _row_type="t") gives C (done); companion rheology and density files (done);
             pressure-layer kernels (H, dH/dn); displacement at surface collocation points; log single layer
bemcs.get_greens_functions(..., times=...)   time-dependent Green's functions as mode sums
```

**Stages.**

1. ~~Antiplane: interface rows, faults in viscous regions, Maxwell and Burgers, prescribed tractions on
   viscous boundaries, the state-space operator.~~ Done (`tests/test_viscoelastic.py`).
2. ~~**Companion files** for rheology (and density), replacing the per-element rheology columns of the mesh
   file (branch only, never released). Antiplane tests re-run from files.~~ Done
   (`tests/test_mesh_properties.py`: every validation error, expansion, writers, and a layered Burgers /
   Maxwell case from files giving the same `A`, `G` and displacements as the in-memory input). The checks
   of section 6.1 move to stage 3.
3. **Domains** (section 6.2), for elastic and viscoelastic, both geometries: ~~chains, loops and regions,
   `mesh.domain()`, automatic gauge rows for traction-only regions and cavities, the compatibility check,
   the property checks of section 6.1~~ (done: `bemcs/domain.py`, `gauge_border`, `MeshPropertyWarning`;
   `tests/test_domain.py`, D1 to D4 except the gravity part of D4, which waits for stage 8); ~~resultant
   rows for bodies driven by a force or torque, and the warning for plates over viscous regions that end at
   a truncation (section 5.7)~~ (done: `driven_border`, reaction sources, `TruncatedPlateWarning`;
   `tests/test_driven.py`, D6 and D8 in antiplane). Still open: D5 and D7 (rings with faults; both
   geometries, so after stage 5), the plane-strain halves of D6 and D8 (stage 5).
4. ~~**Plane strain elastic plus gravity, flat domains:** density input, Robin rows, the fault term. No
   viscosity. Tests G1.~~ Done (section 4.5, `tests/test_gravity.py`): Robin rows, density-interface rows,
   the fault term, physical stresses, gauge modes under gravity, `GravityGeometryWarning`.
5. ~~**Plane strain viscoelastic:** compressible elastic response ($\nu < 1/2$), incompressible viscous flow:
   pressure states and the pressure layer ($H$ kernels, section 3.3), on singularity-free bases (section
   3.7).~~ Done (section 3.5a; `tests/test_pressure_layer.py`, `tests/test_viscoelastic_ps.py`): C3, G2, G4
   (surface load). Open: G3, `state_space` / `background_rate` in plane strain, truncated viscous zones;
   C1 and C2 need faults inside viscous regions (stage 7).
6. ~~**Compressible plane strain:** pressure layer ($H$ kernels). Tests C1 to C3.~~ Merged into stage 5:
   the elastic part is never incompressible ($\nu = 1/2$ would drop the pressure-gradient force).
7. ~~**Faults inside viscous regions** (section 3.6), with the gravity fault term.~~ Done (section 3.6 (e) and
   "Built"; `tests/test_viscoelastic_faults.py`). Open: opening slip at corners and in open regions, cracks,
   references that need two values of $\nu$.
8. ~~**Circular domains:** radial $g(r)$, self-gravity, the gravity checks of section 6.2. Tests G5 to G9.~~
   Done (section 4.4a), including G8's relaxed isostasy once the fault term was removed (question 15).
9. **Operator interface and outputs:** `bemcs.operator`, named blocks, stresses at observation points,
   `reduce`, time-dependent Green's functions.
10. **Examples and docs**, only after stages 2 to 9: setup, solve, plots (no verification sections).

---

## 8. Open questions

1. **Unbounded regions in plane strain.** For a Maxwell half-space, the decay of $p$ and $\mathcal{P}$ at
   infinity is needed for the local law of section 3.3 and the boundary integrals. A uniform ambient
   in-plane stress is not hydrostatic in plane strain (the deviatoric part is nonzero), so it relaxes; that
   is consistent but must be tested.
2. **DtN or single-layer representation** of $\mathcal{P}$ for $[\partial_n\mathcal{P}]$ when the slip has a
   normal component or the fault is curved, and whether the local relation of section 3.6 (a) keeps its
   form with curvature corrections.
3. **Basis for the pressure data** on faces and interfaces: pressure jumps are proportional to
   $\partial_\ell v$ on faults, and the pressure-layer integrals need a piecewise-linear interpolation of
   $[\mathcal{P}]$. Decided: singularity-free bases (section 3.7): trapezoids on interfaces, the hat
   derivative on faults (since 2026-12-01: quadratic force hats; tents removed).
4. **Conditioning of the eigen-decomposition.** $\mathbf A$ is not symmetric. If $\mathbf T$ is
   ill-conditioned, fall back to `expm`, a Schur form, or the ODE solver. Eigenvalues are real and
   non-positive in every antiplane test; plane strain and gravity are open.
5. **Kelvin states per side** double the Kelvin storage at interfaces. Sides with equal Kelvin parameters
   can share one state.
6. **Nonlinear (power-law) bulk rheology** breaks the boundary-only reduction (the effective $\eta$ varies in
   space), so it is out of scope; localized power-law shear zones can be meshed as faults with a
   user law $v = A\tau^n$.
7. **Optional prestress terms** (section 4.6): if a user supplies an absolute background, how large the
   dropped background-times-strain terms are in practice (for example $p_0\partial_\ell s$ at faults inside
   relaxed regions), to decide whether an option is worth offering.
8. **Degree-1 gauge** in circular domains: which boundary carries the gauge rows by default, and how the
   choice shows in outputs (displacements relative to the centre of mass or to the outer surface).
9. **Water layers:** an ocean as a density outside the free surface is a static load approximation; a
   meshed fluid layer is not planned.
10. **Cavity completion sources:** where to place the interior point sources (the centroid is enough for
    a convex cavity; a non-convex one needs a point inside), and how they interact with the gravity rows.
11. **Truncated plates:** recognized by a viscous interface ending at a free node (built, item 1 of 5.7).
    Open: whether the warning should also say how far the relaxed plate force reaches with the given end
    conditions.
12. **Zero rates carrying the first-order rate error.** A mode whose exact rate is zero (the uniform
    interface traction of a shell driven over a Maxwell annulus, D6) gets the first-order error of interface
    relaxation rates, with either sign: +0.023 and +0.011 for 32 and 64 elements, a slow spurious growth.
    It converges like the inclusion eigenvalues. A long integration under a constant load needs a fine
    enough mesh.
13. ~~**Incompressible kernels.**~~ Not needed: the elastic part is compressible ($\nu < 1/2$) and only the
    viscous flow is incompressible (section 3.3). The kernels' rejection of $\nu = 1/2$ is correct.
14. **Per-region $\nu$ (not planned).**
    - **Why it isn't an equivalent force.** A contrast in $\mu$ or $\eta$ becomes a force proportional to the
      traction. A contrast in $\nu$ (in $\lambda$ at fixed $\mu$) gives the force $-\nabla(\Delta\lambda\theta)$ plus
      $\Delta\lambda\theta\mathbf n$ on the interface. That is still a gradient of a harmonic field, but its density,
      the dilatation, is an unknown of the solve (the traction does not determine it), so it would enter the
      matrix with a DtN map in every such region.
    - **Laplace route.** For the same reason a correspondence-principle route in plane strain, where $\tilde\nu(s)$
      varies by region, was not adopted. mbem (`brendanjmeade/mbem`, `docs/viscoelastic.md` sections 5 and 6)
      has per-region kernels for it: real-$s$ elastic states, a fixed-pole Prony fit, and a fault-only state
      space with a fix for growing modes. Its fault reduction remains a possible antiplane tool.
    - **A possible hybrid.** Decompose the domain only where $\nu$ changes. Each subdomain has its own
      reference medium and keeps the equivalent forces for $\mu$, $\eta$, gravity and the pressure layer inside
      it; across a shared boundary, displacement continuity and traction equilibrium couple the two sides,
      each with its own layers. Every source and row then belongs to a subdomain.

15. ~~**Is the gravity fault term right?**~~ No. Removed in stage 8: faults in uniform density carry no
    gravity term, and a buried fault then relaxes (6e-3 change per decade at late times, from linear
    drift of order 1). The finding as recorded: a buried fault in a self-gravitating Maxwell disk
    drifts linearly at late times, and the operator has zero eigenvalues that the slip excites. Without
    gravity it relaxes.
    - **No relaxed state.** A relaxed fluid region has isotropic $\sigma'$, uniform in a connected region. A
      buried fault inside it cannot carry the jump $[\sigma'\cdot\mathbf n] = -\rho_0 g s_g\mathbf n$ of section 4.2.
    - **The contact argument.** Faces in contact meet at the same Eulerian point, not at the same reference point.
      Their reference points differ by the slip, so continuity of the total stress at the contact gives
      $[\tau\cdot\mathbf n] = (\mathbf s\cdot\nabla\sigma_0)\cdot\mathbf n = \rho_0 g s_g\mathbf n$ at the same
      reference point. That cancels $[\chi]$, so $[\sigma'\cdot\mathbf n] = 0$. Gravity would then act only on
      density surfaces, and a uniform fluid could relax to hydrostatic equilibrium.
    - **Literature.** Dahlen and Tromp's linearized condition for a slipping boundary has the same
      prestress-times-slip term.
    - **What changed.**
      - The fault term went: kernels, crack Robin term, and the opening-fault surface mass of self-gravity.
      - The fault line force $\mu_0(\rho_-/\mu_- - \rho_+/\mu_+)$ (section 3.6) stays, but it is zero unless the
        moduli differ across the fault.
      - The test of continuous $\tau\cdot\mathbf n$ became a test of its jump $\rho g[u_g]\mathbf n$.
      - The collocation reference for an opening fault now uses the contact law.
      - The gravity variants of the full-space correspondence tests now equal the gravity-free ones (no density
        surface), which is checked directly.
    - **Still open.** The traction a fault law should read: the stress at the contact, with or without the
      $\rho_0 g s_g$ offset.
16. **No restoring force without gravity.** A viscous region that relaxes under a load that is not
    self-equilibrated has nothing to stop it without gravity: it creeps forever, through zero eigenvalues
    (linear in time, not exponential). A free Maxwell disk under a degree-2 load gives 3.4, 34, 340 at
    $t = 10$, 100, 1000.
    - **Truncated half-space.** For a Maxwell half-space with a localized surface load, the creep rate is the
      sum of $q(k)/(2\eta k)$ over the wavenumbers the mesh holds. It grows like $\ln L$ with the half-width $L$:
      1.20, 1.43, 1.64, 1.88, 2.10 for $L = 10$ to 160, about $\hat q(0)/(2\pi\eta)\ln L$.
    - **Consequence.** The late-time response without gravity measures the mesh extent, not the physics. With
      gravity the same meshes settle to isostasy, independent of $L$. The truncated half-space itself has no
      growing eigenvalue, with or without gravity.
17. ~~**Plate over a truncated viscous half-space, with gravity.**~~ Solved (section 3.5a, causes 2 to 4): the
    gauge length of net-force displacements, plus graded truncation ends. The record: An elastic lid (closed
    region) over a Maxwell half-space whose exposed surface is truncated at $\pm L_2$ has a growing eigenvalue
    with gravity once the plate is long.
    - Measured: none for half-widths $(L_p, L_2) = (10, 20)$ and $(10, 40)$; 0.14 for $(20, 40)$; 0.45 for $(40, 80)$.
      Without gravity the largest eigenvalue is at most 3.5e-3.
    - The mode sits at the far truncation ends of the exposed viscous surface (`TruncatedPlateWarning` region).
    - It is the same before stage 8. A closed tank has only the small corner eigenvalue (G4).

18. **Symmetric Galerkin (not pursued now).** A Galerkin discretization with a symmetric energy form would
    make $\mathbf A$ similar to a negative semi-definite matrix by construction, a structural guarantee against
    growing modes. That would be a rewrite of the assembly. Collocation with the fixes and checks of section
    3.5a is the current choice.

---

## 9. Test plan

Tests go in `tests/test_viscoelastic*.py`, with reference solutions in `tests/reference_solutions.py`.
They follow the elastic suite: tapered slip $\cos^2(\pi d/2D)$ and mesh-refinement convergence.

### 9.1 Antiplane, Maxwell, closed form

- ~~**A1:** homogeneous Maxwell half-space, locked fault. Surface $u(t) = u(0^+)$, and stress
  $\propto e^{-\alpha t}$ everywhere.~~ Done, to round-off.
- ~~**A2:** elastic layer $H$ over a Maxwell half-space ($\mu_1=\mu_2$), fault $D<H$ (Savage and Prescott).~~
  Done, with convergence in $h$ and in the mesh extent $L$.
- ~~**A3:** the same, fault **through** the interface into the Maxwell half-space.~~ Done.
- ~~**A4:** Maxwell circular inclusion in an elastic matrix under remote $\sigma_{yz}$: single eigenvalue
  $-\alpha_i\mu_m/(\mu_i+\mu_m)$.~~ Done (first order in the element size), also under a stress ramp.
- ~~**A5:** a fault next to a vertical contact with a Maxwell block, including a fault on the contact.~~
  Done; the error is that of the elastic problem.

### 9.2 Antiplane, Burgers and Laplace-transform derived

Replace each viscous modulus by $\tilde\mu(s)$ in an elastic closed form, divide by $s$ for a step, and
invert numerically (Talbot, `mpmath.invertlaplace`, at 15 digits).

- ~~**B1, Burgers inclusion:** both eigenvalues against the quadratic of section 2.3.~~ Done.
- **B2:** layered with $\mu_1\ne\mu_2$ and a Burgers half-space, for $D<H$ and $D>H$. ~~$\mu_1=\mu_2$~~ done.
- **B3:** a Maxwell layer over a Burgers half-space with different rates.
- ~~**B4, Maxwell limit** ($\eta_K\to\infty$).~~ Done.

### 9.3 Plane strain

- **C1, fault in a Maxwell full space:** the response is $1-\frac{3\mu}{3K+4\mu}e^{-\lambda t}$ with
  $\lambda = g_\nu\alpha$. **C1-B:** the same for Burgers by numerical inversion.
- **C1-local, the fault-face laws of section 3.6:** $[p]$ follows the jump ODE (one or two exponentials,
  driven by $\partial_\ell v$); $t_t\to0$ and $t_n$ relaxes toward the pressure; $[\partial_n p]=0$ for
  planar tangential slip, nonzero for normal slip or a curved fault.
- **C2, dip-slip fault in a homogeneous Maxwell half-space:** half-space dislocation formulas with
  $\tilde\nu(s)$ at fixed $K$, by numerical inversion.
- ~~**C3, Maxwell and Burgers circular inclusion under remote stress**~~ (needs the inclusion reference with
  $\nu_i\neq\nu_m$).
- **C4, elastic layer over a viscous half-space, dip slip** (stretch goal): a published semi-analytic result.

### 9.4 Internal consistency

- ~~**Elastic limits:** at $t=0^+$ the result equals `bemcs.solve`; with all dashpots off nothing evolves.~~
  Done (antiplane).
- ~~**Relaxed limits:** the $t\to\infty$ limit from the eigenvalues
  ($\int_0^\infty\mathbf y dt = -\sum_{\lambda_k<0} c_k\mathbf T_k/\lambda_k$, `asymptote`) equals the one-step
  elastic solve with a traction-free plate base, for Maxwell and Burgers; against the semi-analytic plate
  the truncated mesh converges like $1/L$.~~ Done (antiplane). With gravity: G3.
- **Side independence** of `'h'` and `'t'` rows, including $\dot t_n$ on faults. ~~Antiplane~~ done.
- ~~**Integrators agree** (eigen path and BDF).~~ Done; `expm` not compared.
- **Superposition:** constant-rate creep by Duhamel equals the time integral of step responses.
- ~~**Convergence** in $h$ and $L$ (antiplane).~~ Done.
- **Plane-strain unit tests:** the pressure layer against direct quadrature for a prescribed harmonic
  $\mathcal{P}$; the DtN map on harmonic polynomials; the $H$ kernels against quadrature of $r_i\ln r$; the
  local law against volume quadrature.

### 9.5 Coupling tests

- ~~**Creep under a held traction and a ramp** (hole in a Maxwell or Burgers medium), exact.~~ Done.
- ~~**State-space operator** reproduces the direct operator.~~ Done.
- ~~**State-space against Duhamel** for a constant slip rate.~~ Done.
- **Interseismic loading:** a locked fault above a creeping extension in an elastic layer over a Maxwell
  half-space, against the analytic surface velocity.
- **Restart:** saving and restoring $\mathbf y$ continues a run identically.
- **Two-way coupling:** a rate-and-state fault on an elastic mesh ($\mathbf A = 0$) reproduces a standard
  quasi-dynamic stiffness-matrix run; the same with viscosity matches the convolution form of section 5.3
  for a prescribed $\mathbf v(t)$.
- **Companion files:** the antiplane suite run from rheology files equals the in-memory input.

### 9.6 Gravity

- ~~**G1, flat elastic surface load**~~ $q\cos kx$ (localized load, Fourier-integral reference):
  $u_y = -q/(\mu k/(1-\nu) + \rho g)$, the reference of the approximated system (section 4.6).
- ~~**G2, Maxwell half-space**~~ (compressible elastic, incompressible viscous; built in a closed tank): one relaxation per wavenumber,
  from the correspondence principle with the bulk modulus held fixed and a Maxwell shear modulus (Laplace
  domain, Talbot inversion); relaxed limit $-q/(\rho g)$. The closed form $-\rho g\alpha/(2\mu k + \rho g)$,
  tending to Haskell's $-\rho g/(2\eta k)$, holds for an incompressible elastic part, so it is only a
  qualitative check here.
- **G3, relaxed end member:** an elastic plate on an inviscid fluid with buoyancy. The eigen-asymptote
  equals the one-step elastic-gravitational solve with the half-space modulus $\to0$ (an identity), and a
  thin plate matches flexure on a fluid foundation.
- **G4, elastic plate over a Maxwell half-space with gravity** (~~surface load~~, in a closed tank; dip slip open), dip slip and surface load: 2-D Fourier
  propagator, correspondence principle, Talbot inversion; convergence in $L$ (expected faster than
  without gravity).
- ~~**G5, uniform elastic disk ($\nu < 1/2$), degree-$n$ surface load:**~~ $u_r = q/(k_n + \rho g(R)(1-1/n))$, with
  $k_n$ from the Michell solution; without self-gravity the factor is 1. Degree 1 is a rigid translation
  (removed by the gauge rows).
- ~~**G6, Maxwell disk:**~~ correspondence and Talbot; relaxed limit $q/(\rho g(1-1/n))$ for $n\ge2$.
- ~~**G7, elastic ring over a Maxwell core:**~~ radial layered solution ($r^{\pm n}$), Talbot; relaxed end
  member, the ring floating on a fluid core, as a one-step solve.
- ~~**G8, faults with gravity**~~ (no fault term, section 4.2; built in a disk): a dip-slip fault in a relaxed viscous region reaches isostatic offsets; the physical
  fault traction is the same on both faces.
- ~~**G9, log single layer:**~~ the potential of a uniformly charged circle fixes the kernel factor and sign;
  the total anomaly mass of a closed mesh is zero.

### 9.7 Domains

- **D1, classification:** `mesh.domain()` on a fault in a full space, a truncated half-space, a clamped
  box, a free disk, an annulus, a cavity, and a fault crossing an interface, gives the expected chains,
  loops, regions, material sides and null-mode counts (1 or 3 per traction-only region or cavity).
- **D2, gauge rows:** a free disk under self-equilibrated traction, in both geometries: the gauged solve
  equals the pseudo-inverse solve up to a rigid motion, with a well-conditioned matrix; stresses do not
  depend on the gauge.
- **D3, compatibility:** a net force (or torque) on a traction-only loop warns with the net values; a
  cavity with completion sources reproduces the exact fields of a uniform wall traction (antiplane
  $u = (ta/\mu)\ln r$) and of a uniform tangential traction (plane strain, $\sigma_{r\theta} = \tau a^2/r^2$),
  which today fail silently.
- **D4, viscoelastic and gravity:** the relaxation of a free Maxwell disk is gauge-independent; with radial
  gravity the null-mode counts follow section 6.2 (rotation only without self-gravity, three with it).
- **D5, relaxed ring with two faults** (elastic ring over a Maxwell core, both geometries): when the two
  slips cancel going round the ring, the arcs move rigidly with no stress; when they do not, the hoop force
  is uniform and independent of the fault spacing. Both against the one-step elastic solve of the ring over
  an inviscid core, as an identity (the eigen-asymptote).
- **D6, shell driven by a torque** (plane strain; antiplane: a force along strike) over a Maxwell annulus
  around a rigid or elastic core: resultant rows give steady motion at the closed-form drag of the annulus
  (circular Couette flow), and no relaxed state. ~~Antiplane~~: the rate equals the drag rate
  $F\ln(R_2/R_1)/(2\pi\eta)$ from the start (the annulus stress is statically determined), within 1 % at
  64 elements, and `asymptote` refuses.
- **D7, distance independence:** the long-time interaction between two locked faults on a ring does not
  depend on their separation; its elastic limit decays like $1/r^2$.
- **D8, truncation:** a plate over a viscous half-space with free and with clamped far ends gives relaxed
  answers that differ at leading order, and a plate whose ends carry no condition warns. ~~Antiplane~~: the
  warning, and the clamped taper independent of $L$ (section 5.7 item 1).

### 9.8 Independent verification (`tests/test_ve_verification.py`)

An independent review re-derived sections 1 to 4 and checked the code against references written
separately from the author's helpers.

- **Antiplane, correspondence at real $s$: an exact identity.** The operator's resolvent
  ($(sI-\mathbf A)^{-1}\mathbf y_0$, and the displacement from the $\mathbf x$ rates) equals `solve` with
  $\tilde\mu(s)$ on every viscous side, to $10^{-16}$ to $10^{-13}$. Cases: Maxwell, Burgers and near-SLS
  inclusions, and a layered model with the fault in the lid and through the interface. The time domain
  matches a Stehfest inversion of elastic solves to $3\times10^{-6}$ (the limit of the inversion). $t = 0$ is
  exact, and the relaxed state equals the elastic solve with the relaxed moduli.
- **Plane strain.** A fully viscous tank, where uniform $\tilde\mu$ and $\tilde\nu(s)$ at fixed $K$ fit the
  uniform-$\nu$ solver: $t = 0$ is exact, the Laplace-domain error is first order (mostly the pressure
  sampling offset), and isostasy is reached.
- **Pressure layer against a direct volume integral** of the Kelvin solution against $\mu_0\nabla P_{dist}$
  (the line force $\mu_0[P]\mathbf n$ included): second order on a disk, a square with corners, and two zones
  sharing an edge. The local pressure law holds at second order.
- **Gravity against a separate Chebyshev collocation** of the Navier equations: the Robin term, an ocean,
  the interface line force with a modulus contrast, the fault term and $\tau$, all to discretisation level.
  The level-interface restriction is confirmed: $[\tau\cdot\mathbf n] = g[\rho](u_g\mathbf n - u_n\hat{\mathbf e})$.
- **LoadDef** (spherical, self-gravitating 3-D): only the flat high-degree limit transfers, and only to
  $O(\rho gL/K)$, since LoadDef keeps the interior buoyancy terms that are dropped here. For regression,
  propagator or collocation references with the same physics are better, plus a polar degree-$n$ propagator
  for stage 8.
- **Stage 7 tests** (faults inside viscous regions), to run when built:
  - a dipping fault in a uniform Maxwell or Burgers half-space (resolvent against `solve`, plus Stehfest);
  - the full-space edge dislocation: $[p] = 2\tilde\mu\tilde g_\nu\partial_\ell s$, pole at $-g_\nu\alpha$,
    $[\partial_np] = 0$, side independence of $t_n$;
  - opening slip and a curved fault;
  - behaviour at fault tips;
  - an elastic lid over Maxwell with the fault through the interface (relaxed limit against the elastic
    plate);
  - isostasy of a faulted plate with gravity.

---

## References

- Savage and Prescott (1978), *JGR* 83, 3369: elastic layer over a Maxwell half-space.
- Nur and Mavko (1974), *Science* 183, 204.
- Rybicki (1971), *BSSA* 61, 79: layered and contact image solutions.
- Segall (2010), *Earthquake and Volcano Deformation*, ch. 3, 5 and 6.
- Haskell (1935), *Physics* 6, 265: relaxation of a viscous half-space under a surface load.
- Rundle (1980), *JGR* 85, 5355; Rundle (1982), *JGR* 87, 7787: elastic- and viscoelastic-gravitational
  deformation of a layered half-space.
- Wu and Peltier (1982), *GJRAS* 70, 435; Dahlen and Tromp (1998), *Theoretical Global Seismology*, ch. 3:
  incremental equations with hydrostatic prestress and self-gravity.
- Pollitz (1997), *JGR* 102, 17921: gravitational viscoelastic postseismic relaxation.
- Turcotte and Schubert, *Geodynamics*: flexure of a plate on a fluid foundation.
- Barbot and Fialko (2010), *GJI* 182, 1124; Lambert and Barbot (2016), *GRL* 43, 10142: eigenstrain
  approaches that need volume meshes, for contrast.
