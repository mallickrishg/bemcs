# Curved faults: independent verification of branch `curved-fault-shear` (73efc5e → caeb79f), 2026-12-01

Reviewer session, branch `claude/curved-fault-verify-76e006` (starts at 73efc5e; the branch under review was not
touched). Main = 4bf030f, the parent of the reviewed commits. Everything below was computed here with the scripts in
`notes/curved_verify/` (results in `notes/curved_verify/results/*.json`, figures in `notes/curved_verify/figs/`).
No number from `curved_faults_theory.md` or `tasks.md` is used unless it was re-run here.

Scope: the sweeps of §2–§9 were run at 73efc5e. The later commits 25de1bf (junction rows), 31a48af (every kink
> 45° is a corner) and caeb79f (warning only between curved elements) were then merged into this branch and checked:
`compat.py` gives bit-identical solutions to 73efc5e on all seven compatibility meshes, the patch test of §2 was re-run
(changes only at N ≤ 8 and on the 4:1 ellipse, noted there), and §4 involves bends ≤ 30° (below the 45° cut). The new
material is §10a (junctions) and §10b (45° cut, warnings).

## 0. Verdicts

| # | Claim (73efc5e) | Verdict | Evidence |
|---|---|---|---|
| 1 | `slip_gradient_frame="local"` admits every rigid motion of a polygon; the global rows do not | **Confirmed** | rigid-rotation patch test round-off (≤ 6e-11) on regular, jittered, stepped polygons, ellipses, squares and lenses (§2) |
| 2 | `"auto"` makes the **shear** traction at element centres second order on curved prescribed-slip faults (was first order) | **Confirmed** on even and smoothly graded meshes, for every slip tested (§3) | circle, varying slip: 9.5e-2 / 1.8e-2 / 4.1e-3 / 2.0e-3 (global, N = 16 / 64 / 256 / 512) → 3.5e-2 / 2.0e-3 / 1.3e-4 / 3.1e-5 (auto); wavy loop, open-arc analogue the same |
| 3 | "identical elsewhere" | **Partly.** Planar, kinked (≥ 5°), solved-slip, force-interface meshes are bit-identical to main. But on curved prescribed-slip faults the **normal** traction at centres is ~2× worse, and the off-fault stress 1.3–2× worse, for any slip that is not a rigid rotation (§3) | normal at centres stays first order in both frames; it is not limited to varying slip (V′ ≠ 0) as the note says: uniform **opening** has it too |
| 4 | "auto" keeps the global rows at "corners"; that is the right choice there | **Partly.** Right for uniform slip across a real bend (global 1.2–1.8× better). Wrong for rigid motions: a rotating square or lens keeps a **non-converging 7 %** error under auto, round-off under local. The classifier also tags the tips of coarsely meshed smooth ellipses as corners (§4) | §2, §4 |
| 5 | `chord_slip` restores convergence on jittered meshes | **Confirmed**, and it is better than claimed: with chord values the shear on uneven circles is ~4th order, and the **off-fault stress is ~4th order even on smooth even meshes** (§5). The advice "use plain values on smooth meshes" holds for centre shear only | §5 |
| 6 | Plain values on jittered meshes "do not converge" (Gabor) | **Partly.** Reproduced on the branch's own Gabor setup (one seed flat at 9.5 %, others falling slowly); on circles and wavy loops the same meshes converge first order. Either way it is not second order | §5 |
| 7 | `IrregularCurvedFaultWarning` | **Fires correctly** on uneven curved prescribed-slip meshes, but (a) its angle threshold (1e-3 rad) is far below where the effect matters, (b) it is silent on the same first-order defect at real bends ≥ 5° with unequal elements, and on uneven **solved-slip** boundaries (§7) | §4, §6, §7 |
| 8 | `fault_states="mean"` makes the VE normal traction state second order | **Confirmed** (opening circle: 4.8e-3 / 1.4e-3 / 3.7e-4 / 9.4e-5 against point 6.3e-2 / 3.7e-2 / 2.0e-2 / 1.0e-2, N = 16…128) (§8) | |
| 9 | Curved force interfaces second order on even, jittered, graded meshes | **Confirmed** (circular inhomogeneity vs exact, μᵢ = 0.25, 4, 100; elliptical by Richardson) on even, graded, jittered, alternating and stepped meshes (§6) | |
| 10 | Solved slip on curved boundaries second order (and unaffected by uneven meshes) | **Partly.** Off-boundary stress: second order on every mesh. Boundary hoop stress (element mean): second order on smooth meshes, **first order** on jittered, alternating and stepped meshes, before and after (pre-existing) (§6) | Kirsch / Inglis holes |
| 11 | `"global"` reproduces main exactly; files and pickles of the old convention work | **Confirmed**: solution vectors and fields bit-identical (difference 0.0) on 7 meshes (§9) | |
| 12 | VE stability | **Confirmed**: max Re λ = 0 on every mesh and frame tested, no `SpuriousGrowthWarning` (§8) | |
| 13 | Full test suite: 948 passed | **Confirmed**: 947 passed + 1 skipped at 73efc5e; 957 + 1 skipped at caeb79f | §9 |
| 14 | (25de1bf) junction rows: rigid blocks exact; solved-slip junctions keep the old rows | **Confirmed**, also for exactly collinear junctions and jittered branches (local rows). Under auto, rigid blocks are exact unless the network also has two-element corners (square networks: 0.31, from the corners). For **non-rigid** slip the new rows are 3.7× (collinear) and 5× (branch off a circle) less accurate than main's, equal at a straight non-collinear junction; all second order (§10a) | |
| 15 | (31a48af) kinks > 45° are corners | **Sensible**: it acts only where every frame is ≥ 10 % off, and changes errors by ≤ 1.4×. One defect: a regular octagon (kinks exactly 45°) gets 3 of its 8 nodes tagged by round-off (§10b) | |
| 16 | (caeb79f) warning only between curved elements | **Confirmed** on the five cases asked for: arc tangent to a coarse straight run (silent), jittered bend (warns), closure loop (silent), uneven circle (warns), straight-joined 44°/46° kinks (silent) (§10b) | |

Not second order, and why (short list; details in the sections):

- normal traction at element **centres** on any curved prescribed-slip fault whose slip has glide density
  (varying tangential slip, or any opening): first order in both frames, 2× larger with local rows. Element means
  fix it (both frames).
- shear on **uneven** meshes with plain values: first order (circle, wavy loop) or erratic (Gabor). `chord_slip` fixes it.
- any field next to a real bend with **unequal elements** across it: first order, every frame (§4).
- boundary hoop stress of **solved-slip** boundaries on uneven meshes: first order (§6).
- the fault–free-surface junction with slip reaching the clamped deep tip: first order, identical in both frames (§6.3).

## 1. Method

**Reference for prescribed slip (independent of bemcs).** A displacement discontinuity **S**(s) on a closed curve
has the stress of the dislocation density **b** = d**S**_global/ds (Volterra), whatever the curve. I integrate the
plane-strain edge-dislocation stress over the *exact smooth curve*: off the curve with the periodic trapezoid rule
(spectral), on the curve as a principal value with the trapezoid rule on nodes placed symmetrically about the target
(the odd 1/(θ − θ₀) part cancels in pairs; the rest is smooth and periodic). The slip derivative is spectral (FFT).
The one convention (sign of the dislocation vs bemcs slip) is fixed by a single straight element of constant slip,
where bemcs is exact: misfit 5e-15 for shear, opening and mixed slip on an inclined element (`common.calibrate`).
Checks of the reference itself: uniform tangential slip on a circle gives 1e-9 (exact 0); uniform opening gives
σₙ = 4/3 per unit opening, which is Lamé (derived independently: σ = 2K₂μJ/(R(μ+K₂)), K₂ = μ/(1−2ν)).

**bemcs side.** Polygon nodes on the exact curve; bc values = the curve slip at the arc midpoint rotated into the
chord frame ("plain"), or those through `bemcs.chord_slip` ("chord"). Hat basis. Tractions read just off the −n face
at the chord centre ("centre") or as the 8-point Gauss mean over the element ("mean"); the reference is taken at the
arc midpoint with the curve normal. Errors: max over the whole fault divided by the max reference traction (for the
rigid rotation, whose exact traction is 0, divided by μωR). "Off-fault" = max stress error on rings 0.2–0.5 R
from the fault.

**Meshes.** even (arc length), param (even in θ, graded on ellipses), graded (smooth density, ratio 2 around the
loop), jitter (nodes moved ±0.3 h at random), alt (alternating h, r h), step (half the loop r = 2 or 4 times finer),
regular N-gons, squares, lenses (two arcs meeting at corners).

**Other references.** Kirsch and Inglis (holes, written out here), circular inhomogeneity (derived here; matches the
test suite's Muskhelishvili implementation to 1e-15), Lamé + correspondence principle for a uniformly opening circle in
a Maxwell full space (derived here: inside u = A(t) x, A(t) = A(0) e^{−t/τ′}, τ′ = (η/μ)(K + 4μ/3)/K = 1.8 for ν = ¼),
kinked fault with uniform slip = smooth taper densities + one point dislocation V(t₂ − t₁) at the bend.

## 2. Rigid-motion patch test (`study_corners.py`)

Slip = the polygon's own rigid rotation, sampled at chord centres (exact data, exactly representable). Exact stress 0.
Max traction / μωR:

| polygon | global (= main) | auto | local |
|---|---|---|---|
| regular N-gon, N = 4…24 | 0.22 (N=4) … 0.038 (N=24) | ≤ 1.3e-13 | ≤ 1.3e-13 |
| jittered circle, N = 8…128 | 0.13 … 0.010 | ≤ 1.5e-11 | ≤ 1.5e-11 |
| circle with a ×4 refinement step | 0.16 … 0.012 | ≤ 4e-11 | ≤ 4e-11 |
| ellipse 4:1, even in arc length, N = 8 / 16 / 32 / 64 | 0.10 / 0.11 / 0.11 / 0.094 | **0.065 / 0.067 / 0.069** / 1e-12 | ≤ 1e-12 |
| ellipse 4:1, even in θ, N = 8 / 16 / 32 | 0.12 / 0.13 / 0.095 | **0.064 / 0.060** / 1e-12 | ≤ 1e-12 |
| square loop, 4 real corners, N = 8…128 | 0.060 … **0.076** | **0.060 … 0.076** | ≤ 2e-12 |
| lens (two arcs, 2 corners) | 0.17 … 0.073 | **0.061 … 0.068** | ≤ 6e-14 |

![patch](curved_verify/figs/patch_rotation.png)

Re-run at caeb79f: identical for N ≥ 16 except the 4:1 ellipse (even in arc length), whose tips stay corners up to
N = 64 (auto 0.057 there); at N ≤ 8 the 45° rule makes every node of regular and jittered octagons and smaller
polygons a corner (auto 0.08–0.22, as global).

- Claim 1 is confirmed exactly, and it holds **at real corners too**: the local rows admit the rotation at any kink.
- Under auto, every node classified as a corner keeps a rotation error that **does not converge** (square: 7.6 % at
  every N). The same happens on a smooth ellipse meshed coarsely (tips tagged as corners while α at the tip exceeds
  about 2× its neighbours). In a Maxwell full space this becomes spurious relaxation: rotating square 8.8e-5,
  coarse ellipse 1.4e-4 (auto; global 4.9e-5 there, so the **mixed** frame is worse than either pure frame);
  local: round-off (§8).

## 3. Prescribed slip on smooth curves (`study_prescribed.py`, `study_ratio.py`, `study_extra.py`)

### 3.1 Circle (κR = 1), even meshes, N = 16 / 64 / 256 / 512 (α = 22.5° / 5.6° / 1.4° / 0.7°)

| slip | readout | global (main) | auto |
|---|---|---|---|
| uniform tangential (rotation; exact 0) | shear, centre | 5.9e-2 / 1.4e-2 / 3.6e-3 / 1.8e-3 (order 1) | 2e-10 (round-off) |
| uniform opening (Lamé) | normal, centre | 2.5e-2 / 9.6e-3 / 2.6e-3 / 1.3e-3 (order 1) | **6.3e-2 / 2.0e-2 / 5.3e-3 / 2.7e-3** (order 1, 2× global) |
| | normal, mean | 1.4e-2 … 6.9e-5 at α = 1.4° | 1.1e-2 … 1.1e-4 (order ~2, noisy) |
| V = cos 2θ + ½ | shear, centre | 9.5e-2 / 1.8e-2 / 4.1e-3 / 2.0e-3 (order 1) | **3.5e-2 / 2.0e-3 / 1.3e-4 / 3.1e-5** (order 2) |
| | normal, centre | 5.8e-2 / 2.0e-2 / 5.3e-3 / 2.7e-3 (order 1) | **1.4e-1 / 4.1e-2 / 1.1e-2 / 5.4e-3** (order 1, 2× global) |
| | normal, mean (N = 32 → 256) | 1.4e-2 → 3.6e-4 (order 2) | 1.3e-2 → 4.4e-4 (order 2) |
| | stress 0.2 R off fault (N = 32 → 256) | 9.0e-3 → 1.4e-4 | 1.4e-2 → 2.2e-4 (1.5× global) |

![alpha](curved_verify/figs/alpha_circle.png)

The normal-traction term is the kink log of the **glide** density a = b·t (C.3 of the theory note). On a curve
a = V′ − κSₙ: varying tangential slip *or any opening* produces it. The note attributes it to V′ only; uniform
opening on a circle (V′ = 0) shows the same first-order term, 2× larger with local rows. Element means remove it in
both frames.

### 3.2 Varying curvature: wavy loop r = 1 + 0.08 cos 6θ (κ from 0.6 to 3.9), N = 32 / 64 / 128 / 256 / 512

| slip | quantity | global | auto |
|---|---|---|---|
| uniform tangential | shear, centre | 0.23 / 0.13 / 0.064 / 0.032 / 0.016 | 0.078 / 0.022 / 5.6e-3 / 1.4e-3 / 3.6e-4 |
| | off fault | 4.1e-2 / 6.7e-3 / 1.8e-3 / 4.5e-4 / 1.1e-4 | 4.3e-2 / 1.1e-2 / 2.7e-3 / 6.7e-4 / 1.7e-4 |
| uniform opening | normal, centre | 0.11 / 0.068 / 0.038 / 0.020 / 0.010 | 0.24 / 0.14 / 0.078 / 0.040 / 0.021 |
| | normal, mean | 0.11 / 0.035 / 9.7e-3 / 2.7e-3 / 8.1e-4 | 0.10 / 0.031 / 8.6e-3 / 2.6e-3 / 9.1e-4 |
| | off fault | 2.5e-2 / 5.6e-3 / 1.5e-3 / 3.9e-4 / 9.7e-5 | 4.5e-2 / 1.1e-2 / 2.8e-3 / 7.0e-4 / 1.8e-4 |
| V = 1 + ½cos θ, Sₙ = 0.2 sin 2θ | shear, centre | 0.22 / 0.13 / 0.062 / 0.031 / 0.016 | 0.072 / 0.023 / 5.7e-3 / 1.4e-3 / 3.6e-4 |
| | normal, centre | 0.093 / 0.028 / 0.012 / 6.2e-3 / 3.2e-3 | 0.088 / 0.046 / 0.024 / 0.012 / 6.4e-3 |
| | off fault | 4.5e-2 / 6.6e-3 / 1.7e-3 / 4.3e-4 / 1.1e-4 | 4.3e-2 / 1.1e-2 / 2.6e-3 / 6.5e-4 / 1.6e-4 |

A higher-wavenumber loop (r = 1 + 0.04 cos 12θ) gives the same picture once resolved (auto shear 1.3e-3 at N = 512
against global 2.7e-2). An open-arc analogue (a cos⁴ slip bump on a third of a circle, zero elsewhere) too: shear at
centres 1.1e-3 (global) vs 3.3e-5 (auto) at N = 512; normal at centres 2.1e-3 vs 4.3e-3; off-fault 2.5e-5 vs 3.2e-5.

**Ellipses** (even in arc length, so the tips are the least resolved; N = 16 / 64 / 256 / 512, centre values):
2:1, V = cos 2θ + ½ — shear global 0.25 / 0.057 / 0.012 / 5.6e-3, auto 0.18 / 0.020 / 1.3e-3 / 3.3e-4; normal global
0.15 / 0.025 / 7.3e-3 / 3.8e-3, auto 0.21 / 0.055 / 0.015 / 7.5e-3; off fault global 1.9e-5, auto 3.3e-5 at N = 512.
4:1: the same pattern, later (auto shear 6.6e-3 vs 6.8e-2 at N = 512; normal 1.8e-2 vs 8.7e-3). Jittered ellipses:
auto and global alike, first order in shear.

**So:** the new rows fix the shear, which was the reported problem, and only the rigid rotation gets better
everywhere. For general slip the off-fault fields (what most users read: surface displacements, stresses in the
body) are 1.3–2× *less* accurate with auto than with main, and the normal traction at centres is 2× less accurate.
Both stay second order / first order as before. This trade-off is not in the branch's before/after table, which
lists centre shear and element means only.

## 4. Real kinks and the corner threshold (`study_kink.py`, `study_corners.py` part 3)

**Uniform tangential slip across a bend** (two straight segments, cos² tapers at the tips; exact reference). Max
stress error on rings of radius 0.3 and 0.6 about the bend, n = 8…128 elements per segment:

| bend | elements | global | local | auto (frame used) |
|---|---|---|---|---|
| 2° | equal | 3.8e-2 … 8.7e-5 | 3.8e-2 … 1.0e-4 | = local |
| 4.9° | equal | 9.6e-2 … 2.7e-4 | 9.3e-2 … 3.7e-4 | = local |
| 5.1° | equal | 1.0e-1 … 2.9e-4 | 9.7e-2 … 3.9e-4 | = global (corner) |
| 10° | equal | 1.8e-1 … 6.8e-4 | 1.7e-1 … 1.0e-3 | = global |
| 30° | equal | 3.3e-1 … 2.0e-3 | 3.1e-1 … 3.6e-3 | = global |
| 2° … 30° | ratio 2 across the bend | 1.6e-3 … 1.0e-2 at n = 128, **order 1** | same | same |

- With equal elements both frames converge at order ~1.7–1.9 (the bend carries a point dislocation); global is
  1.2–1.8× better, more so at larger angles. Keeping global rows at corners is justified **for this slip**.
- A square loop with a non-rigid slip **S** = (x² − y, xy + ½x): local is 1.3–1.4× better than global
  (inside probes 6.1e-5 vs 4.3e-5 at n = 64). With a rigid rotation local is exact (§2). So at real corners
  neither frame wins in general; the choice depends on the slip.
- **Threshold behaviour.** Just below 5° auto is local (≤ 1.4× worse than global), just above it is global; the
  switch changes the error by at most 1.4× here. Benign for faults with uniform slip.
- **Unequal elements across a bend give first order in every frame** (ratio 2: 10× the error at n = 128). This is
  the same defect as on uneven curved meshes (§5), but the warning fires only below 5° and blames curvature.
- **Classifier on smooth curves.** `slip_gradient_corners` found 0 corners on 20 jittered circles at every N
  (good), and none on circles with ×4 steps or ×3 alternation. It tags the two tips of a 4:1 ellipse while
  N ≤ 48 (even in arc length; ≤ 16 even in θ) and of a 10:1 ellipse at every N up to 256 (tip radius of curvature
  0.01 is never resolved there). Those tips then lose the rotation patch test (§2). The threshold rule ("> 5° and
  > 2× each neighbour") is reasonable for faults with bends; it misfires where a smooth but under-resolved tip looks
  like a bend.

## 5. Uneven meshes and `chord_slip` (`study_prescribed.py`, `study_gabor.py`, `study_ratio.py`)

Circle, max shear at centres, N = 16 / 64 / 256 / 512:

| mesh | global plain | auto plain | auto `chord_slip` |
|---|---|---|---|
| uniform tangential, jittered | 0.11 / 0.027 / 7.1e-3 / 3.5e-3 | 0.13 / 0.032 / 8.0e-3 / 4.0e-3 (order 1) | 1.2e-3 / 1.9e-5 / 3.0e-7 / 3.7e-8 (order 3) |
| uniform tangential, alternating ×2 | 0.092 / 0.023 / 5.7e-3 / 2.9e-3 | 0.082 / 0.020 / 5.0e-3 / 2.5e-3 | 9.2e-4 / 1.4e-5 / 2.3e-7 / 2.8e-8 |
| uniform tangential, step ×2 | 0.090 / 0.022 / 5.6e-3 / 2.8e-3 | 0.045 / 0.011 / 2.6e-3 / 1.3e-3 | 3.2e-4 / 5.0e-6 / 7.7e-8 / 9.6e-9 |
| uniform tangential, smooth graded | 0.083 / 0.020 / 4.8e-3 / 2.4e-3 | 0.010 / 6.4e-4 / 4.0e-5 / 1.0e-5 (order 2) | 1.0e-5 / 2.7e-9 / round-off |
| V = cos 2θ + ½, jittered | 0.095 / 0.028 / 7.4e-3 / 3.8e-3 | 0.055 / 0.015 / 7.6e-3 / 4.3e-3 (order 1) | 0.025 / 1.7e-3 / 1.3e-4 / 3.2e-5 (order 2) |
| V = cos 2θ + ½, alternating ×2 | 0.11 / 0.027 / 6.6e-3 / 3.3e-3 | 0.077 / 0.021 / 5.6e-3 / 2.8e-3 | 0.023 / 1.1e-3 / 8.4e-5 / 2.1e-5 |

Neighbour ratio sweep (alternating h, r h; auto, plain values): the shear error is first order with a constant
growing like ln r: **max shear ≈ 0.27 ln(r) · α · μVκ** (α in radians; fits r = 1.1…3 within 20 %).

![ratio](curved_verify/figs/ratio_circle.png)

`chord_slip` removes that term (N = 128, r up to 3: rigid rotation ≤ 2.6e-6; varying slip 2.3e-4 to 3.5e-4, flat in r). It does **not** help the normal
traction (element-mean normal under varying slip, r = 2, N = 128: 6.9e-3 plain, 6.7e-3 chord, against 3.6e-4 on
the even mesh) — the normal term on uneven meshes is first order in every variant tried.

**Gabor bend (the branch's own mesh builder, finer reference h = 0.00625, three jitter seeds),** max shear over
|x| < 2, h = 0.05 / 0.025 / 0.0125 / 0.00625:

| mesh | values | error |
|---|---|---|
| even | plain | 1.64 / 0.40 / 0.11 % (reference level next) |
| graded | plain | 0.84 / 0.20 / 0.04 / 0.02 % |
| jittered, seed 2 / 5 / 7 | plain | 12 / 17 / 15 / 8.8 %; 18 / 11 / 6.6 / 3.5 %; 7.3 / 9.6 / 9.5 / 9.6 % |
| jittered, seed 2 / 5 / 7 | `chord_slip` | 11 / 4.0 / 1.5 / 0.47 %; 11 / 4.7 / 1.4 / 0.41 %; 12 / 5.0 / 1.6 / 0.43 % |

The branch's numbers reproduce (even, graded, seed-2 jitter). "No convergence" holds for some seeds; others fall at
order ≤ 1. `chord_slip` gives order ~1.7–2 with a large constant.

**`chord_slip` on smooth meshes, off the fault.** On the even wavy loop with uniform slip the stress off the fault
converges at ~4th order with chord values (3.8e-2 / 2.1e-3 / 1.6e-4 / 9.7e-6 / 6.1e-7) against 2nd with plain
values (… / 1.7e-4). The plain values win only for shear at centres (3.6e-4 vs 5.7e-4 at N = 512). For opening
or varying slip chord values give the same order with a 1.3–2× larger normal error. The note's guidance ("plain
values on smooth meshes") is right for the shear at centres, not for off-fault fields.

## 6. Solved slip, force interfaces, junctions (`study_solved_force.py`, `study_extra.py`)

### 6.1 Traction-free holes (solved slip; auto = global here by construction)

Max hoop-stress error on the boundary, element mean, N = 32 / 64 / 128 / 256 / 512 (global; local within 1.3×):

| hole | even | jittered | alternating ×2 | step ×2 |
|---|---|---|---|---|
| circle (Kirsch) | 2.5e-3 / 8.1e-4 / 3.1e-4 / 1.3e-4 / 5.8e-5 | 2.6e-2 / 3.3e-2 / 1.5e-2 / 6.0e-3 / 3.8e-3 | 4.4e-2 / 2.1e-2 / 1.0e-2 / 5.0e-3 / 2.5e-3 | 1.4e-2 / 7.9e-3 / 4.2e-3 / 2.2e-3 / 1.1e-3 |
| ellipse 2:1 (Inglis), even in θ | 8.4e-3 / 2.5e-3 / 8.2e-4 / 3.1e-4 / 1.3e-4 | 5.0e-2 / 6.7e-2 / 3.8e-2 / 1.3e-2 / 1.2e-2 | 7.8e-2 / 5.9e-2 / 3.2e-2 / 1.6e-2 / 7.8e-3 | 2.6e-2 / 1.1e-2 / 3.4e-3 / 1.1e-3 / 3.8e-4 (order ~1.6) |

![holes](curved_verify/figs/holes.png)

At the centre point (not the mean) the hoop stress is first order on every mesh. The stress at r = 1.3 is second
order on all meshes (Kirsch: even 1.3e-3 → 5.5e-6, jittered 1.7e-3 → 7.1e-6, alternating 2.5e-3 → 7.4e-6,
step 2.1e-3 → 8.9e-6), so the uneven-mesh defect is confined to the boundary layer of element size. Pre-existing
(global = main); no warning covers it. Local rows on solved-slip boundaries are not better in general (4:1 ellipse,
N = 32: local 0.26 vs global 0.032 at centres), so auto = global there is the right call.

### 6.2 Force interfaces (force hats, mean rows; unchanged by the branch)

Circular inhomogeneity, max error of the uniform inside stress, N = 32 / 64 / 128 / 256 / 512:

| μᵢ | even | graded | jittered | alternating | step |
|---|---|---|---|---|---|
| 0.25 | 3.2e-3 … 1.3e-5 | 5.3e-3 … 2.1e-5 | 4.3e-3 … 1.5e-5 | 4.3e-3 … 1.7e-5 | 5.0e-3 … 2.0e-5 |
| 4 | 8.1e-3 … 2.9e-5 | 1.2e-2 … 4.2e-5 | 1.2e-2 … 3.5e-5 | 9.8e-3 … 3.7e-5 | 1.5e-2 … 5.2e-5 |
| 100 | 0.37 … 1.3e-3 | 0.62 … 2.2e-3 | 0.51 … 1.5e-3 | 0.39 … 1.5e-3 | 0.75 … 2.5e-3 |

Second order everywhere (ratios 3.9–4.1). The stiff contrast needs N ≥ 256 per circumference for 1 %. Elliptical
inhomogeneity (b/a = 0.4, μᵢ = 4): Richardson error 6.1e-3 → 6.8e-5 (even in θ), 2.4e-2 → 2.4e-4 (step); spread of
the (exactly uniform) inside stress 3.9e-3 → 1.4e-5. Claim 9 confirmed.

### 6.3 Fault meeting a free surface

Quarter-circle thrust (radius 1.5) reaching a free surface, uniform slip, nf = 8…256 fault elements. Self-convergence
of surface displacement 8.8e-2 → 2.6e-3, probe stress 0.18 → 5.4e-3: first order in both frames (the uniform slip
ends in the clamped deep tip element), and global vs auto differ by 6e-6 at nf = 256. The junction is unchanged.

## 7. Warnings (`study_kink.py`, `study_ve.py`)

- `IrregularCurvedFaultWarning` fires on every jittered, alternating and stepped curved prescribed-slip mesh tested,
  also in `ViscoelasticOperator`; it does not fire on even or smoothly graded meshes, or for straight faults with
  uneven elements. Correct as far as it goes.
- **Fires where it does not matter.** The kink threshold is 1e-3 rad. From the fit in §5 the shear error is
  ≈ 0.27 ln(r) α μVκ: at α = 1e-3 and r = 1.25 that is 6e-5 of μVκ. A threshold tied to a tolerance, e.g. warn when
  0.27 ln(r) α > 1e-2 (with α in rad), would fire only where the error reaches 1 %.
- **Silent where it matters.** (a) Unequal elements across a bend ≥ 5° (corner): first order (§4), no warning.
  (b) Solved-slip boundaries on uneven meshes (§6.1): first order at the boundary, no warning. (c) Corners under
  auto losing the rigid-rotation patch test: no warning. (d) Below 5° the warning names the wrong cause for a real
  bend (sagitta / `chord_slip`; `chord_slip` treats the bend angle as curvature).
- It still fires on values that already come from `chord_slip` (documented).

## 8. Viscoelastic (`study_ve.py`, `study_ve_states.py`)

Plane-strain Maxwell full space, η = μ = 1 on both faces.

| case | global | auto | local |
|---|---|---|---|
| rotating circle N = 16 / 32 / 64, \|Δu\| at t = 0.5, 2, 10 (exact 0) | 4e-11 / 1e-11 / 8e-13 | 3e-14 / 3e-13 / 3e-12 | same as auto |
| rotating jittered circle N = 16 / 32 / 64 | 2.1e-4 / 4.0e-5 / 3.8e-6 | ≤ 7e-13 | ≤ 7e-13 |
| rotating 4:1 ellipse N = 16 | 4.9e-5 | **1.4e-4** | 5e-14 |
| rotating square N = 32 | 8.8e-5 | 8.8e-5 | 3e-13 |
| opening circle N = 16 / 32 / 64: Δu(t) vs correspondence solution | 2.4e-2 / 5.4e-3 / 1.0e-3 | 2.6e-2 / 6.4e-3 / 1.6e-3 | = auto |
| max Re λ(A) (all of the above) | 0 | 0 | 0 |

- The exact relaxation (τ′ = 1.8) is reproduced at second order: the VE operator is consistent with the
  3D-deviatoric Maxwell model. Auto is 1.1–1.6× less accurate than global for the opening (§3).
- No growing modes and no `SpuriousGrowthWarning` on any of these meshes, in any frame.
- **Fault states** (elastic state G v, `fault_states`): opening circle N = 16 / 32 / 64 / 128, normal state vs
  Lamé — point: global 2.5e-2 / 1.7e-2 / 9.7e-3 / 5.1e-3, auto 6.3e-2 / 3.7e-2 / 2.0e-2 / 1.0e-2 (order 1);
  mean: global 1.8e-3 / 2.2e-4 / 3.0e-5 / 4.8e-6, auto 4.8e-3 / 1.4e-3 / 3.7e-4 / 9.4e-5 (order 2). Varying slip
  (cos 2θ + ½): mean normal 4.3e-2 → 6.6e-4 (auto), point 0.14 → 2.1e-2. Claim 8 confirmed; the default "point"
  states inherit the 2× worse first-order normal term under auto.
- Not verified: the state at t > 0 from `relax` against the exact σₙ(t). It differed by a constant 7.7 % at every
  N in both options, while the displacement time series matches the exact solution. I could not pin down which
  quantity the relaxed state holds; worth a check by the authors, not counted against the branch.

## 9. Backward compatibility, performance, test suite (`compat.py`, `perf.py`)

Same meshes solved by main (clean `git archive` of 4bf030f) and by the branch; max relative difference of the
solution vector and of displacements and stresses at 60 probes:

| mesh | global | auto | local |
|---|---|---|---|
| planar fault, smooth slip (quadratic basis) | 0 | 4e-15 | 4e-15 |
| 30° kinked fault | 0 | 2e-15 | 3.5e-2 |
| circular fault, uniform slip | 0 | 3.7e-2 (intended) | 3.7e-2 |
| square loop, rigid rotation | 0 | 0 | 7.9e-2 (to exact) |
| free disk, traction BC | 0 | 0 | 1.4e-2 |
| curved thrust + free surface (junction) | 0 | 2.4e-2 (curved fault nodes) | 2.4e-2 |
| circular inclusion (force hats) | 0 | 0 | 0 |

**Performance regression (auto on large solved-slip boundaries).** Build time of the slip hat transform, circle with
"t" on every element: N = 1024 / 2048 / 4096: main 0.51 / 0.97 / 1.98 s, auto 1.16 / 3.43 / **11.4 s**
(≈ O(N²)). `_local_gradient_nodes` rebuilds a Python set of all global points for every hat (N hats × N points).
Building the set once per mesh fixes it. Prescribed-slip meshes are not affected (auto 1.23 s at N = 2048, main
1.03 s).

**Note for users of `get_kernels`.** Without `bc_type` every slip element counts as prescribed, so Green's
functions of a curved mesh (`get_kernels`, inversions) now use local rows: they change by O(α) from main.

Test suite (`pytest tests`, numba): 73efc5e 947 passed, 1 skipped (948 collected: claim confirmed); caeb79f merged here 957 passed, 1 skipped.

## 10a. Triple junctions (25de1bf; `study_junction.py`)

Fault networks cutting the plane into three blocks; slip on each branch = u₋ − u₊ of its two blocks. Rigid blocks
(random rotation + translation each): exact stress 0, max traction at centres. Non-rigid blocks (different linear +
quadratic fields): exact stress from the dislocation integral on the exact branch geometry, max error at 120 probes
≥ 0.15 from every branch / max reference stress. n = 8 / 16 / 32 / 64 elements per unit length.

| network | junction | rigid: global (main) | rigid: local | rigid: auto | non-rigid: global | non-rigid: auto |
|---|---|---|---|---|---|---|
| square + diagonal | straight, non-collinear (+ 2 plain corners) | 2.2 / 2.0 / 2.1 / 2.1 | 1e-12 … 3e-10 | 0.31 (the plain corners) | 4.0e-2 / 1.4e-2 / 2.0e-3 / 3.2e-4 | 4.1e-2 / 1.4e-2 / 2.0e-3 / 3.3e-4 |
| square + midline | **exactly collinear** | 0.31 (corners) | 1e-12 … 3e-10 | 0.31 (corners) | 5.8e-2 / 1.5e-2 / 2.7e-3 / 5.7e-4 | 0.15 / 4.7e-2 / 1.0e-2 / 2.1e-3 |
| circle + diameter | branch off a smooth curve (collinear as h → 0) | 0.33 / 0.23 / 0.19 / 0.17 | ≤ 1.4e-10 | ≤ 1.4e-10 | 3.2e-2 / 5.3e-3 / 9.9e-4 / 2.3e-4 | 9.2e-2 / 2.7e-2 / 5.6e-3 / 1.2e-3 |
| lens + midline | curved, non-collinear (60°) | 1.3 / 1.2 / 1.1 / 1.1 | ≤ 4e-11 | ≤ 4e-11 | 6.1e-2 / 1.5e-2 / 3.6e-3 / 8.8e-4 | 0.10 / 2.3e-2 / 5.3e-3 / 1.3e-3 |

Jittered branches (±0.3 h): rigid blocks the same (local ≤ 8e-10; global up to 5.8); non-rigid within 1.5× of the
even rows.

- The junction rows pass the rigid-block patch test everywhere, **including the exactly collinear junction** (the
  note lists collinear junctions as open; for rigid blocks they are not). Main's Jacobian rows leave an O(1),
  non-converging error. Under auto the square networks still fail the rigid test, because of their *two-element*
  corners (§2, §4), not the junctions.
- For non-rigid block fields (which the rows, derived for equal strain in the three blocks, do not admit) the new rows
  converge at second order but with a larger constant: equal at the straight non-collinear junction, 1.5× on the lens,
  **3.7× at the collinear junction and 5× for a branch off a circle** (part of the last from the circle's own local
  rows, §3). The trade-off is the one of §3: exact for rigid motions, somewhat worse for general slip.
- A fault meeting a free surface (solved slip) keeps the old rows: bit-identical to 73efc5e and to main's junction rows
  (`compat.py`, §6.3).

## 10b. The 45° corner cut and the warning cases (31a48af, caeb79f; `study_threshold.py`)

Coarse smooth curves with kinks around 45°, slip V = cos 2θ + ½ (element-mean shear / normal vs the dislocation
integral) and a rigid rotation (max traction):

| mesh | kinks | corners | rotation: global / local / auto | mean shear: global / local / auto | mean normal: global / local / auto |
|---|---|---|---|---|---|
| regular 5-gon | 72° | 5 | 0.18 / 0 / 0.18 | 0.40 / 0.29 / 0.40 | 0.31 / 0.35 / 0.31 |
| regular 7-gon | 51° | 7 | 0.13 / 0 / 0.13 | 0.18 / 0.14 / 0.18 | 0.19 / 0.21 / 0.19 |
| regular 8-gon | 45.0° | **3 of 8** | 0.11 / 0 / 0.11 | 0.15 / 0.11 / 0.16 | 0.16 / 0.17 / 0.19 |
| regular 9-gon | 40° | 0 | 0.10 / 0 / 0 | 0.11 / 0.085 / 0.085 | 0.13 / 0.14 / 0.14 |
| jittered circle, N = 8 | 37–57° | 3–4 | 0.14–0.16 / 0 / 0.08–0.10 | 0.21–0.23 / 0.15–0.17 / 0.20–0.21 | 0.23–0.30 / 0.24–0.30 / 0.23–0.26 |
| jittered circle, N = 10 | 29–46° | 0–1 | 0.11–0.13 / 0 / 0–0.07 | 0.09–0.14 / 0.08–0.11 / 0.09–0.11 | 0.14–0.28 / 0.14–0.26 / 0.13–0.26 |
| 2:1 ellipse (even in θ), N = 8 / 12 / 16 | up to 79° / 56° / 43° | 2 / 2 / 0 | auto 0.061 / 0.056 / 0 | auto 0.092 / 0.036 / 0.039 | auto 0.38 / 0.15 / 0.095 |

- Above 45° auto equals global: the rotation is no longer exact, the mean shear is up to 1.4× worse than local, the
  mean normal up to 1.15× better. Every frame is ≥ 10 % off there, so the cut does not matter for accuracy; it keeps
  adjacent coarse corners (closure loops) from hiding each other, which is its purpose. Sensible.
- Round-off at exactly 45° (regular octagon, kinks 45.000…°) tags 3 of the 8 identical nodes. Harmless here, but a
  small tolerance (or ≥) would make the classification deterministic.
- Warnings (caeb79f): arc tangent to a coarse straight run — silent (correct); jittered arc between straight runs —
  warns (correct); Mexican-hat bend with a back-slip closure loop — silent (correct; its 4 closure corners are
  corners); uneven circle — warns; a 90° bend from two 44° or 46° kinks joined by a short straight element — silent.
  With caeb79f the warning no longer fires at isolated bends below 5° (their elements are straight), so §7's point (d)
  is resolved; points (a)–(c) remain.

## 10. Meshing rules

Element length h, curvature κ, kink angle between neighbours α ≈ hκ (degrees below). Largest α that keeps the max
error over the fault (relative to the max traction, ≈ μVκ-scaled problems with κR = 1) below 1 % and 5 %, worst of
three slips (uniform opening; V = cos 2θ + ½; mixed shear and opening), even meshes (`make_figures.py`):

| quantity | main / global, 1 % | global, 5 % | auto, 1 % | auto, 5 % |
|---|---|---|---|---|
| shear, element centre | 2.6° | 12° | 12° | 26° |
| normal, element centre | 2.6° | 17° | **≈ 1.3°** (1.1 % at 1.4°) | 7° |
| shear, element mean | 12° | 27° | 14° | 30° |
| normal, element mean | 9° | 22° | 10° | 23° |
| stress 0.2 R off the fault | 9° | 22° | 7.5° | 17° |
| uniform tangential slip only (rotation), shear at centre | 3.9° (0.93/N on a circle) | 19° | exact | exact |

Neighbour length ratio r on a curved prescribed-slip fault (auto, plain values): add ≈ 0.27 ln(r)·α (α in rad) to
the shear error. For 1 % at α = 5° (0.087 rad): r ≤ 1.5; at α = 10°: r ≤ 1.25. With `chord_slip` any r ≤ 3 is fine
for shear; the normal traction under varying slip still grows with r (first order, ≈ 0.2 ln(r)·α in the element mean).
A mesh refined by bisection keeps its neighbour ratios, so its error stays first order: grading must become
smoother as h falls (mapped grading), or use `chord_slip`.

Practical rules:

1. **Read tractions as element means** on curved faults (and the VE `fault_states="mean"`). With means, auto and global
   are equivalent and second order: α ≤ 10° for 1 %, ≤ 22° for 5 %.
2. If centre values are read: auto for shear (α ≤ 12° for 1 %), but the normal needs α ≲ 1.3° for 1 % (first order).
3. For off-fault fields, α ≤ 7–9° for 1 % at 0.2 R from the fault; main's rows are slightly better there.
4. Keep r ≤ 1.25 between neighbours on curved prescribed-slip faults (and across bends of any angle), or give the
   values through `chord_slip`; at r ≤ 1.25 and α ≤ 10° the extra shear error is ≤ 1 %.
5. Resolve tips and bends: a tip whose α exceeds 2× its neighbours' and 5°, or any kink above 45°, is treated as a
   corner (global rows, no rigid-motion exactness). Below α ≈ 20° (about 18 elements per radian of turning) a smooth
   curve is never tagged in these tests except under-resolved ellipse tips.
6a. Triple junctions of prescribed-slip faults: no extra rule for rigid-block slip; for general slip expect up to
   5× main's error near collinear / near-collinear junctions (second order): refine there by ~2× to match main.
6. Solved-slip boundaries: read boundary stresses as element means on smooth meshes; on uneven meshes expect first
   order at the boundary; fields one element away are second order regardless.
7. Force interfaces: second order on any mesh; stiff contrasts (μᵢ/μ = 100) need ~4× more elements than μᵢ/μ = 4.

## 11. Recommendations to the branch

1. **Corners with prescribed slip:** local rows pass the rigid-motion patch test at any kink; global rows do not.
   Uniform slip across a bend favours global by 1.2–1.8×, rigid motions and smooth non-rigid slip favour local.
   Consider local at prescribed-slip corners too, or document the trade-off; at least do not let *smooth*
   under-resolved tips (coarse ellipses) be demoted.
2. **Document the normal-traction trade-off**: auto doubles the first-order normal error at centres and loses
   1.3–2× in off-fault stress for non-rigid slip. Its source is the glide density (V′ − κSₙ), not V′ alone.
3. **`chord_slip`**: its off-fault accuracy on smooth meshes (4th order) is a reason to recommend it more widely;
   re-word "plain values are better on smooth meshes" to "for the shear at element centres".
4. **Warning**: tie the threshold to an error estimate (≈ 0.27 ln r · α), extend it to real bends with unequal
   elements (with the right diagnosis), and consider an analogous note for uneven solved-slip boundaries.
5. **Performance**: build the global-point set once per mesh in `_local_gradient_nodes` (O(N²) today).

## 12. Reproduce

```
cd notes/curved_verify
PYTHONPATH=../.. conda run -n bemcs python study_prescribed.py   # ~1.5 h; the others take minutes
PYTHONPATH=../.. conda run -n bemcs python study_ratio.py
PYTHONPATH=../.. conda run -n bemcs python study_corners.py
PYTHONPATH=../.. conda run -n bemcs python study_kink.py
PYTHONPATH=../.. conda run -n bemcs python study_solved_force.py
PYTHONPATH=../.. conda run -n bemcs python study_extra.py ab ; ONLY=arc_bump ... study_extra.py ab ; ... study_extra.py c d
PYTHONPATH=../.. conda run -n bemcs python study_ve.py ; ... study_ve_states.py ; ... study_gabor.py
PYTHONPATH=../.. conda run -n bemcs python study_junction.py ; ... study_threshold.py   # caeb79f material
PYTHONPATH=<main checkout> ... compat.py main results/compat_main.npz ; PYTHONPATH=../.. ... compat.py auto ...
conda run -n bemcs python make_figures.py
```

`PYTHONPATH` must point at this worktree: the `bemcs` env imports the main checkout otherwise.

## 13. Test tiers (applied on this branch at the user's request; CI unchanged)

**Applied:** `pytest.ini` registers `slow`; `tests/conftest.py` adds `--quick`, which skips the tests marked slow
(the same pattern as `--no-numba`). Plain `pytest` still runs everything. 17 test functions (70 tests, all with a
parametrisation ≥ 2 s) are marked `@pytest.mark.slow`: the point-source and pure-Python reference-kernel checks
(`test_force_quadratic`, `test_qforce_reference`), the VE lid-tank, closed-tank, layered-Maxwell and truncated-lid
acceptance runs, the open-boundary DtN, the viscous-tank resolvent, the expm fallback, the Dundurs and crossing
convergence studies and the two curved-fault VE convergence tests. Two tests over 2 s that check behaviour, not
convergence (`test_thin_layer_resolution_warning`, `test_tapering_to_zero_at_the_crossing_is_much_worse`), stay in
the quick run. Measured: `pytest --quick` 887 passed, 71 skipped in 2:51; `pytest -m slow` 70 passed in 7:25 (887 + 70 = the 957 of the full run); full run 957
passed, 1 skipped in 9:27. Use `--quick` while editing and the full suite before every merge.

The rest of this section is the analysis behind it.

**Measured** at caeb79f (`pytest --durations=0 --junitxml`, numba warm, this Mac, results in
`curved_verify/results/pytest_durations.xml`): 958 tests, 566 s of test time (9:27 wall).

| tests taking | count | time |
|---|---|---|
| < 1 s | 845 | 110 s |
| 1–2 s | 69 | 100 s |
| 2–5 s | 31 | 94 s |
| ≥ 5 s | 13 | **262 s (46 %)** |
| of which `test_force_quadratic::test_kernels_match_point_source_quadrature[*-planestrain]` (3 params) | 3 | **173 s (31 %)** |

Slow groups by file (total / tests ≥ 5 s): `test_force_quadratic` 197 s (point-source quadrature of the force
kernels), `test_qforce_reference` 48 s (pure-Python reference kernels), `test_viscoelastic` 43 s, `test_curved_faults`
38 s (one 23 s convergence study: mean fault states), `test_ve_fault_acceptance` 35 s (VE eigen checks on lid tanks),
`test_viscoelastic_ps` 31 s, `test_circular_gravity` 20 s, `test_fault_crossing` 19 s, `test_dundurs` 14 s,
`test_ve_verification` 14 s. The kernel, rows and mesh tests (`test_get_kernels` 110 tests, `test_kernel_precision`
73, `test_operators` 37, `test_one_ring_hats` 28, `test_qforce_basis` 36, `test_mesh_properties` 50, …) take < 0.5 s
per file. CI runs only the docs build today; there is no test workflow.

**Do all tests need to run on every change?** No, but all of them must run before a merge to main. Most changes
touch one area, and the fast tier catches nearly every assembly or sign mistake (patch tests are exact, so any
error shows at round-off level). The convergence and validation tests mainly guard against slow drifts in accuracy,
which do not need checking on every edit.

**Tiers.**

| tier | what | selection | time (measured) |
|---|---|---|---|
| fast | unit tests: kernels vs reference at points, rows and transforms (A T = 0), hats, mesh/IO/API, warnings, and patch tests that are exact to round-off (uniform tangential slip on a circle, rigid blocks at junctions, rigid rotation of a rectangle loop with local rows) | every test < 1 s that is not marked otherwise | ~110 s + collection/compile |
| standard | single-resolution validations against references, small VE operators, gravity, row options | 1–5 s, unmarked | ~190 s |
| slow | convergence orders (several resolutions), point-source quadrature and pure-Python reference kernels, large VE eigen/expm acceptance, lid tanks | `@pytest.mark.slow` (the 13 tests ≥ 5 s, plus the multi-resolution convergence studies ≥ 2 s: about 45 tests, ~360 s) | ~260–360 s |

**Selection mechanism (proposal).** Register a `slow` marker in `pytest.ini` next to `numba`, and either

- default to the fast and standard tiers with `addopts = -m "not slow"` and run `pytest -m slow` / `pytest -m ""`
  before merging; or
- (preferred, safer) keep plain `pytest` = everything, and add a `--quick` option in `conftest.py` that skips `slow`
  (the same pattern as the existing `--no-numba` hook in `pytest_collection_modifyitems`). A developer opts into the
  quick run; nobody can forget the slow tier by default. A `fast` marker can be added later if the 1–5 s band grows.

The quick run (fast + standard) would take about 4.5 min of test time today, about half the suite; marking the three
planestrain point-source quadrature cases alone saves 31 %. Cheaper still: reduce those three to one angle in the
standard tier and keep all three in `slow`.

**Change-based selection (map from imports and the APIs each test file calls).**

| source module | imported by | test files that exercise it |
|---|---|---|
| `bemcs.py` (element geometry, `label_nodes`) | `bemAssembly` | everything |
| `bemAssembly.py` (kernels, numba, continuity rows, hats, `Mesh`, `assemble`, `solve`, `evaluate_fields`) | all other modules | **every test file** |
| `force_hats.py` | `bemAssembly` (lazy) | files with force bases: `test_solve`, `test_get_kernels`, `test_circular_inclusion`, `test_dundurs`, `test_force_junctions`, `test_fault_crossing`, `test_junction_connectivity`, `test_overlapping_meshes`, `test_heterogeneous`, `test_mesh_properties`, `test_qforce_basis`, all VE files (pressure layer) |
| `force_quadratic.py`, `_pressure_moments*.py` | `bemAssembly`, `pressure_layer` | `test_force_quadratic`, `test_qforce_reference`, `test_qforce_basis`, `test_pressure_layer_quadratic`, `test_force_kernels_reference`, then every force-hat user above |
| `pressure_layer.py` | `force_quadratic`, `viscoelastic_ps` | `test_pressure_layer`, `test_pressure_layer_quadratic`, all VE files |
| `viscoelastic.py`, `viscoelastic_ps.py` | — | `test_viscoelastic`, `test_viscoelastic_ps`, `test_viscoelastic_faults`, `test_ve_*`, `test_driven`, `test_row_options`, `test_circular_gravity`, `test_domain`, `test_mesh_properties`, `test_speedups`, `test_cavity_completion`, `test_curved_faults` (VE part) |
| `domain.py` | `bemAssembly` (rigid modes, lazy) | `test_domain`, `test_ve_verification`, `test_viscoelastic_faults` |
| gravity (in `bemAssembly`, `viscoelastic_ps`) | — | `test_gravity`, `test_circular_gravity`, `test_row_options`, `test_ve_*`, `test_viscoelastic_ps`, `test_viscoelastic_faults` |
| numba kernels (in `bemAssembly`, `pressure_layer`, `force_quadratic`) | — | `-m numba` tests in `test_api`, `test_get_kernels`, `test_force_quadratic`, `test_qforce_reference`, `test_slip_kernels_reference`, `test_pressure_layer_quadratic`, `test_force_kernels_reference` |

Risks: `bemAssembly.py` is a 6000-line module that every other module and every test file depends on; a change there
selects the whole suite, so change-based selection only helps for edits in `viscoelastic*.py`, `pressure_layer.py`,
`force_quadratic.py`, `domain.py`, the notes and the examples. Lazy imports and shared helpers (e.g. `_near_singular_nodes`
used by the VE operator, `_chains` by the force hats) mean a static import map understates the dependencies. Selection
is a convenience for the edit loop; the full suite (and the examples, which the docs workflow executes) must still run
before every merge. Do not use coverage-based selection tools without a full run at merge.

**The curved-fault verification checks in these tiers** (they are scripts in `curved_verify/`, not pytest tests;
if any are promoted to tests):

| check | tier | why |
|---|---|---|
| rigid rotation of regular, jittered and stepped polygons, of a circle with uniform tangential slip, and of a rectangle loop with local rows (§2) | fast | exact to round-off, one small solve each (< 0.2 s) |
| rigid blocks at triple junctions: square + diagonal, square + midline (collinear), circle + diameter, lens + midline, local and auto (§10a) | fast | exact to round-off, n = 8 |
| `global` == main on the compatibility meshes (`compat.py`; needs stored reference vectors) | fast | bit-identical comparison |
| corner classification counts, the five warning cases (§10b) | fast | geometry only / one solve |
| dislocation-integral reference vs Lamé, calibration on one straight element | fast | no solve beyond one element |
| circle / wavy loop / ellipse convergence orders (§3), neighbour-ratio sweep (§5), Gabor reproduction, kink angles (§4) | slow | several resolutions, up to 512 elements |
| non-rigid junction convergence (§10a), holes and inclusions on uneven meshes (§6) | slow | several resolutions |
| VE: rotating loops do not relax, opening circle vs the correspondence solution, eigenvalues (§8) | standard (N = 32 only) / slow (orders) | one VE operator ≈ 0.1–0.4 s; expm per time |
| `perf.py` build-time scaling | not a test | timings are machine dependent; keep as a script |
