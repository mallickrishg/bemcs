# Steady creep on a non-planar fault in a Maxwell channel: experiments (branch `example-fault-in-VE`, 2026-12-01/02)

The experiments behind a fault-in-channel example, `examples/planestrain/example_viscoelastic_fault_channel.py`,
which has since been removed from the repository: the topic became a research project and is kept outside the
package. Its last version, with the setup and the method, is in commit be09fb5; "the example" below refers to it.
This note keeps the findings. The raw data were in scratch and are lost (a
machine restart), so the numbers below are the record. The scripts are not kept; the example's `make_mesh` and
`steady_state` (commit be09fb5) are the starting point for any rerun.

**Which rows.** Results marked *(old rows)* were computed before 89039ae, with the global-frame slip-gradient
rows. Those carry a first-order shear-traction error on curved faults (`curved_faults_theory.md` C.1); their
normal tractions, displacements and all scaling with material constants are unaffected. Everything else is on
main's rows (`slip_gradient_frame="auto"`, `fault_states="mean"`).

## 1. Setup

- Fault: uniform tangential slip rate $V_{pl}$ on every element, bend included (kinematic: the slip is prescribed,
  nothing is locked). Plane strain, no gravity, $\mu = 1$, $\nu = 0.25$ everywhere, Maxwell $\eta$ in the channel.
- Channel: a closed stadium of half-thickness $H$ (straight part $|x| \le L_c = 8$, semicircular caps), interface
  `"h"`, fault elements inside it Maxwell on both sides.
- Loading: the fault runs one $H$ past the channel and is closed by three elements through the elastic rock
  carrying the uniform vector $V_{pl}\hat x$. Uniform vector slip around a closed loop is a rigid translation of
  the enclosed block, so loop = (stress-free rigid part) + $V_{pl}(\mathbf t - \hat x)$ on the bend, the same as
  an infinite fault creeping at $V_{pl}$. It is forward slip that closes the loop, not a Savage-style slip deficit.
- Steady state: the direct solve $A y = -G v$ without the `"fault_jump"` states and with the sealed channel's
  trapped-pressure zero mode projected out (SVD). It matches `relax` at $t = 3000\,t_M$ to 5e-7.

Shapes: Mexican hat $y = A(1 - x^2/w^2)e^{-x^2/2w^2}$, $A = 0.2$, $w = 1$ (the example); Gabor
$y = A\cos(2\pi x/\lambda)\,e^{-x^2/2r^2}$, $H = 1$, $r = 0.5$ (the sweep).

## 2. Loading checks

| loading | result |
|---|---|
| closed loop, closure of 3 elements in elastic rock | exact; refining the closure changes nothing (1e-10); a closed rectangle alone gives 1e-10 stress |
| single straight chord along $y = 0$ through the channel | elastic rates right, VE steady state wrong by 26-45 % (viscous fault sampling on one long element overlapping the fault) |
| open fault with clamped tips at $\pm L_f$ | steady shear error of order $\eta V_{pl} L_c/(\pi H L_f)$: the tips' stress grows like $\mu V t/L_f$ and the relaxed channel carries it |

Four-line crossings are refused by the mesh checks, so the closure must not cross the fault.

## 3. Material constants (Gabor $\lambda = 1$, $A = 0.2$; *(old rows)*, but these ratios do not depend on the rows)

| change | steady tractions | elastic rate at $t = 0^+$ | settling time ($t_{99}$ of $\max|\sigma|$, base 10 $t_M$) |
|---|---|---|---|
| $2\eta$ | $\times 2.000$ | unchanged | $\times 2$ (20) |
| $2\mu$ | unchanged | $\times 2$ | $\div 2$ (5.0) |
| $\nu = 0.4$ | $\times 1.0014$ | $\times 1.25 = (1 - 0.25)/(1 - 0.4)$ | 7.1 |

The steady state is a Stokes flow in the channel between rock that has no strain rate: stress
$= \eta V_{pl}/\ell \times F(\text{geometry})$, independent of $\mu$ and (to 0.1 %) of $\nu$. The elastic constants
only set how fast it is reached. Channel thickness and $t_M$ do not trade off in the steady state.

## 4. Mexican hat: channel thickness (main's rows, $h = 0.05$)

| $H$ | gap above the crest $H - A$ | $\max|\tau_{ss}|$ | $\max|\sigma_{ss}|$ | settling |
|---|---|---|---|---|
| $\infty$ (no channel, far tips) | - | 0.0521 | 0.489 | a few $t_M$ |
| 2 | 1.8 | 0.0509 | 0.530 | a few $t_M$ |
| 1 | 0.8 | 0.141 | 0.859 | 10-20 $t_M$ |
| 0.4 | 0.2 | 0.697 | 4.25 | hundreds of $t_M$ |

Units $\eta V_{pl}/w$ ($= \mu V_{pl} t_M/w$).

- In the steady state the rock above and below the channel moves rigidly at relative velocity $V_{pl}$; the bend is
  accommodated by viscous flow in the channel. The flow disturbed by the bend decays over about the bend's size.
  For $H \gtrsim w$ the walls barely see it ($H = 2 \approx \infty$). For $H < w$ the walls cut into it and the
  material crossing the crest is squeezed through the gap $H - A$: viscous stresses grow like $V/g$ and the driving
  pressure faster still. Hence the large jump at $H = 0.4$ and the slow settling (a high-resistance mode).
- Rigid-wall lubrication (Reynolds, thin layer above the fault only) overestimates badly: pressure about 80 at
  $H = 0.4$ against 4.25. The fault slips, so the material below it shares the flow; the gap scaling is the right
  picture, the thin-gap constants are not.
- Whole-space limit: by correspondence, the elastic solution with $\nu = 1/2$ and $\mu V_{pl} t_M$ in place of
  $\mu s$, so 1.50 times the elastic traction at slip $V_{pl} t_M$ ($(1 - 0.25)/(1 - 0.5)$). Measured 1.50.
- Shape: $\sigma$ antisymmetric (restraining flank compressed, releasing flank in tension), the elastic pattern
  scaled. $\tau$ one-signed (the back stress); largest on the steep flanks for $H = 1$ and 2, at the crest for
  $H = 0.4$ (narrowest gap) and $H = \infty$.

## 5. Gabor sweep: scaling with amplitude and wavelength *(old rows)*

$H = 1$, $r = 0.5$, $\lambda = 0.25, 0.5, 1, 2$, $A = 0.05, 0.1, 0.2, 0.4, 0.8$; element length
$\min(0.05, \lambda/20, R/2)$ on the bend ($R$ the radius of curvature). $k = 2\pi/\lambda$.

| $\lambda$ | $A$ | $Ak$ | $\max|\sigma_{ss}|$ | $\sigma/(A k^2)$ | $\tau/(A^2 k^3)$ |
|---|---|---|---|---|---|
| 0.5 | 0.05 | 0.63 | 5.18 | 0.656 | 0.326 |
| 0.5 | 0.1 | 1.26 | 6.68 | 0.423 | 0.188 |
| 0.5 | 0.2 | 2.51 | 12.1 | 0.383 | 0.079 |
| 0.5 | 0.4 | 5.03 | 20.8 | 0.330 | 0.038 |
| 0.5 | 0.8 | 10.1 | 43.5 | 0.345 | 0.020 |
| 1 | 0.05 | 0.31 | 1.82 | 0.923 | 0.354 |
| 1 | 0.1 | 0.63 | 2.88 | 0.730 | 0.301 |
| 1 | 0.2 | 1.26 | 3.85 | 0.487 | 0.187 |
| 1 | 0.4 | 2.51 | 6.64 | 0.420 | 0.080 |
| 1 | 0.8 | 5.03 | 12.3 | 0.389 | 0.036 |
| 2 | 0.05 | 0.16 | 0.626 | 1.269 | 0.349 |
| 2 | 0.1 | 0.31 | 1.19 | 1.200 | 0.335 |
| 2 | 0.2 | 0.63 | 1.95 | 0.987 | 0.288 |
| 2 | 0.4 | 1.26 | 2.77 | 0.702 | 0.189 |
| 2 | 0.8 | 2.51 | 5.69 | 0.721 | 0.105 |

(units $\eta V_{pl}$ with lengths in $H$; the $\tau$ column carries the old rows' error, a few % at small slope and
up to tens of % at large $Ak$ and short $\lambda$.)

- **Small slope ($Ak \lesssim 0.6$): the viscous wavy-surface regime** (as in glacier sliding over a sinusoidal bed,
  Nye 1969, Kamb 1970). Normal traction first order, $\sigma \approx c_\sigma\,\eta V A k^2$: the pressure that
  deflects the flow, changing sign with $A$. Shear second order, $\tau \approx c_\tau\,\eta V A^2 k^3$: the form drag
  (dissipation divided by $V$), even in $A$. $c_\tau \approx 0.33$-0.35 across all $\lambda$.
- **Large slope ($Ak > 1$)**: both bend over; $\sigma/(Ak^2)$ levels near 0.35 and $\tau$ becomes roughly linear in $A$.
- **Envelope**: $c_\sigma$ drifts with $\lambda$ (1.27, 0.92, 0.66 for $\lambda = 2, 1, 0.5$) because with $r = 0.5$
  the $\lambda = 2$ case is a single bump of width about $r$, not a wave train; its effective $k$ is nearer $1/r$.
- **Spikes**: the old sweep's steady shear was spiky at large $A$ and short $\lambda$ ($\lambda = 0.25$, 0.5 with
  $A \ge 0.4$, roughness of the profile 0.3-0.44), where a curvature peak spans few elements. Smooth for
  $A \le 0.2$. The elastic-rate check at $\lambda = 0.5$, $A = 0.4$ showed the normal-traction spikes in both row
  frames and converging under refinement: those follow the geometry (radius of curvature about 0.016 at the
  crests). The rerun of the worst cases on main's rows was not completed.

## 6. Dimensionless groups and what is not in this setup

- Stress scale $\eta V_{pl} k$ (or $\eta V_{pl}/\text{width}$); $\mu$, $\nu$ only in the transient.
- Slope $\varepsilon = Ak$: linear ($\sigma \propto \varepsilon$, $\tau \propto \varepsilon^2$) vs nonlinear regime.
- Confinement $kH$ (or $H$/bend width): a factor $\Phi(kH)$, whole space for $kH \gg 1$, steep growth for $kH \lesssim 1$.
- Gap $(H - A)/H$: nonlinear confinement as the bend approaches the wall.
- Envelope $r/\lambda$ (wave train vs single bump).
- Transient: memory time $T$ = steady / elastic rate, in $t_M$; $V_{pl}T$ is the slip to saturation. Whole space
  $T \approx 1.5$; confinement lengthens it.

Natural plots for a later study: $\tau_{ss}/(\eta V A^2 k^3)$ and $\sigma_{ss}/(\eta V A k^2)$ against $kH$, one curve
per $Ak$, with $r$ tied to $\lambda$; and a fixed-$H$ sweep in $\lambda$ (user, 2026-12-02: later).

**No partitioning of the long-term rate here.** The fault's slip is prescribed, so it takes all of $V_{pl}$; the
channel's flow near the bend has no net offset, and far from the bend the channel rides with its block. The steady
tractions are what the fault must sustain to creep uniformly. A real partition needs the fault slip as an unknown
(zero shear strength, or a viscous / rate-strengthening resistance, with the plate rate imposed far away); the split
would then be set by the fault's resistance against the channel's, roughly (fault drag coefficient)/($\eta/H$).

## 7. Resolution of the example (Mexican hat, main's rows vs the old rows)

Max error on $|x| \le 3$ as a fraction of the largest value there; reference: Richardson limit ($p = 2$) of main's
default at $h = 0.05$ and 0.025 (point states and the old rows' trend agree with it independently).

| | old rows, $h$ = 0.1 / 0.05 / 0.025 | main, mean states | main, point states |
|---|---|---|---|
| steady $\tau$, $H = 0.4$ | 0.55 / 0.21 / 0.14 % | 0.79 / 0.21 / 0.05 % | 0.76 / 0.21 / 0.05 % |
| steady $\tau$, $H = 1$ | 4.5 / 2.1 / 0.98 % | 1.4 / 0.34 / 0.09 % | 1.2 / 0.31 / 0.08 % |
| steady $\tau$, $H = 2$ | 9.7 / 5.0 / 2.6 % | 1.3 / 0.32 / 0.08 % | 1.2 / 0.31 / 0.08 % |
| steady $\tau$, $H = \infty$ | 9.1 / 4.8 / 2.5 % | 1.0 / 0.26 / 0.07 % | 1.0 / 0.26 / 0.06 % |
| elastic shear rate | 14 / 7.4 / 3.8 % | 1.0 / 0.27 / 0.07 % | 1.0 / 0.26 / 0.06 % |
| steady $\sigma$, all $H$ | 0.1-1.3 % at 0.1, 0.1-0.5 % at 0.05 | same | same |

- Old rows: shear first order; main: second order. Normal traction second order and the same in all three.
- The old rows added the same absolute crest shear error in every channel, about 0.0025 at $h = 0.05$: the
  elastic-rate error (0.0372 against 0.0347) times $t_M$. A local, element-scale spurious stress rate that relaxes
  to about $\eta$ times itself, independent of the walls. It is 0.4 % of the confined $H = 0.4$ shear but 2-5 % of
  the small shear for $H \ge 1$.
- Mean vs point fault states differ by less than 0.05 % at $h = 0.05$: for this example the default barely matters.
