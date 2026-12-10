# Curved faults: the frame of the slip-gradient rows (branch `curved-fault-shear`, 2026-12-01)

A Gabor-wavelet fault sweep in a Maxwell channel found that the shear traction on curved faults with prescribed
uniform tangential slip converged only first order in the element length $h$. The relative error was about
$c\,h/\ell$, with $\ell$ the length over which the curvature varies, and it did not depend on the amplitude:
7.4 % for a Mexican hat ($w = 1$) at $h = 0.05$, and 16-51 % across the Gabor grid. Normal traction, displacements
and off-fault fields were fine. This note derives the cause and the fix: an assembly artefact, not a limit of the
method. Code: `bemAssembly.continuity_rows` and the slip hats (`slip_gradient_frame`), and
`viscoelastic_ps` (`fault_states`). Tests: `tests/test_curved_faults.py`.

## C.1 Cause: the gradient rows exclude rigid rotations

Each slip element carries a quadratic slip vector $\mathbf S(s)$. At a node shared by two elements the rows ask
for (i) continuous slip, $\mathbf S_a = \mathbf S_b$, in global $(x, y)$ components, and (ii) a continuous slip
gradient $d\mathbf S/ds$. Before this branch, (ii) also used global components.

A rigid rotation $\mathbf S = \omega\,\hat{\mathbf z}\times(\mathbf x - \mathbf x_0)$ has
$d\mathbf S/ds = \omega\,\hat{\mathbf n}$ along a straight element. On a polygon, $\hat{\mathbf n}$ turns by the
kink angle $\theta$ at every node, so the global rows reject the rotation by $\omega\theta$ per node. Uniform
tangential slip on a circle is exactly such a rotation, and its exact stress is zero. On the polygon the solve
cannot represent it. It picks the nearest admissible field instead: a tangential dip of about $(h\kappa)^2/8$ at
both ends of each element. The gradient of that ripple is a dislocation density of order $V\kappa^2 h$, whose
traction at element centres is $O(\mu V h\kappa^2)$: first order. The basis does not matter ("hat" and
"quadratic" give the same numbers). If the solved coefficients are replaced by the polygon's exact rigid
rotation, the error drops to round-off.

## C.2 The fix: gradient continuity in each element's own frame

At a two-element node, ask for continuity of $(dS_t/ds,\ dS_n/ds)$, each element's own tangential and normal
components (`slip_node_matrices(..., reference="local")`). The slip rows stay global, because the slip vector
itself is continuous.

On any straight element a rigid rotation has $S_t = \omega d_e$ (constant; $d_e$ is the distance from the
rotation centre to the element's line) and $dS_n/ds = \pm\omega$. Both gradients are therefore the same on every
element, whatever the polygon. A translation has zero gradient, and a uniform dilatation $\mathbf S = e\mathbf x$
gives $(e, 0)$ on every element. So the local rows admit every rigid motion and the dilatation at any kink angle.
The global rows admit only the translation. Measured (`test_rigid_motions_pass_the_local_frame_rows_at_kinks`):
residuals below 1e-13 against 0.5-1.0 at 30° and 90° kinks.

The two frames agree on straight runs, and they differ by $O(\theta)$ on a resolved curve, so both converge to the
same limit. Only the local frame passes the patch test.

## C.3 Why: the log terms at a kink

The stress of a slip layer near a node is that of its dislocation density $\mathbf b = d\mathbf S/ds$. A straight
element whose density is $\mathbf b$ at its end contributes $-\mathbf G(\hat{\mathbf t})\mathbf b\,\ln r$ there,
where $\mathbf G(\hat{\mathbf t})\mathbf b$ is the $1/r$ stress of a dislocation $\mathbf b$, read along the
element's direction. Write $\mathbf b = a\,\hat{\mathbf t} + c\,\hat{\mathbf n}$, with glide $a$ and climb $c$
in that element's frame. For an edge dislocation (Burgers vector $\mathbf b$) read at a point along $\hat{\mathbf t}$:

- climb ($\mathbf b \parallel \hat{\mathbf n}$): $\sigma = -D\,c\,\mathbf I / r$, which is **isotropic** and so
  unchanged when the element turns;
- glide ($\mathbf b \parallel \hat{\mathbf t}$): $\sigma = D\,a\,(\hat{\mathbf t}\hat{\mathbf n} +
  \hat{\mathbf n}\hat{\mathbf t})/r$, a pure shear $\mathbf T$ in the element's frame, which turns with it.

The log coefficient at a node between elements 1 and 2 (turned by $\theta$) is therefore
$a_1\mathbf T_1 - c_1\mathbf I - a_2\mathbf T_2 + c_2\mathbf I$. To first order in $\theta$:

| rows | log coefficient | shear part (along the fault) | normal part |
|---|---|---|---|
| local ($a_1 = a_2$, $c_1 = c_2$) | $a(\mathbf T_1 - \mathbf T_2)$ | 0 | $O(a\theta)$ |
| global ($\mathbf b_1 = \mathbf b_2$) | $a(\mathbf T_1 - \mathbf T_2) - c\theta\mathbf T + a\theta\mathbf I$ | $O(c\theta)$ | $O(a\theta)$, about half the local one |

On a smooth curve with tangential slip $V(s)$, the climb is $c = V\kappa$ and the glide is $a = V'$, and
$\theta = \kappa h$. So:

- The **shear** error of the global rows is $O(\mu V\kappa^2 h)$: the observed first-order term, independent of
  amplitude in the relative sense. The local rows remove it for every slip distribution, uniform or not.
- A **normal** term $O(\mu V'\kappa h)$ remains in both frames when the slip varies along a curved fault
  ($V' \neq 0$). With local rows it is about twice the global one. No choice of frame removes both terms: in the
  family $\mathbf b_2 = R(\beta\theta)\mathbf b_1$ the shear term needs $\beta = 1$ and the normal term
  $\beta = -1$. A log-free kink needs $a_1 = a_2 = 0$ and $c_1 = c_2$, three conditions where two rows are
  available. The term belongs to the polygon, like the force-layer kink logs of `quadratic_forces_theory.md` Q.3.
- As in Q.3, these logs sum to an $O(h)$ error at element midpoints, and to zero error as an element mean. Means
  are therefore second order in every component and either frame.

Measured, Mexican hat with $V = 1 + 0.5e^{-x^2}$, flank $x = 0.6$, $h = 0.1, 0.05, 0.025$:

- centre normal: global 0.97 / 0.29 / 0.088 %, local 1.18 / 0.40 / 0.14 %;
- element-mean normal: 1.05 / 0.25 / 0.052 % in both frames;
- centre shear: global 0.19 / 0.10 / 0.053 %, local 0.15 / 0.039 / 0.011 %.

## C.4 Where each applies (the hybrid, `slip_gradient_frame="auto"`, the default)

| node | rows | why |
|---|---|---|
| two-element node on a resolved curve between two prescribed-slip elements (bc "s") | **local** | the rows alone decide how the given slip is represented; local passes the rigid-motion patch test, and shear becomes second order |
| corner between two prescribed-slip elements | **local** (since 2026-12-01, C.6) | admits rigid translation and rotation of the blocks (block models); the former global rows were first order for a rotating block |
| corner of solved-slip elements (`slip_gradient_corners`: kink > 45°, or > 5° and > 2x each neighbouring kink) | global (as before) | the 2 gradient rows are wrong in either frame there. Tank with 90° corners, elastic: local is 3-8x better at $\nu = 0.25$ and 5x worse at $\nu = 0.45$; keep the former rows |
| node of a solved-slip element (free surface "t", crack "t_local", wall "u") | global (as before) | the boundary rows decide the slip, and the element-mean traction rows (`t_rows="mean"`) are already second order there. Elastic disk vs Michell, local: N = 64/128/256 1.42 / 1.16 / 1.07x the error (both second order); arc crack: unchanged |
| triple junction of three prescribed-slip branches | rotation rows (C.8) | the former Jacobian rows exclude rigid block rotations |
| other triple junctions (e.g. a fault meeting a free surface), open node (tip) | unchanged (Jacobian rows, clamped tips) | solved slip, as above |
| straight run | either (identical) | |

A regular polygon has no corners (all angles equal), so a closed circular fault is local everywhere. A 30° bend
in an otherwise straight fault is a corner. `"local"` and `"global"` force one frame everywhere. `"global"` is
exactly the pre-2026-12 behaviour; the option is on `Mesh`, `continuity_rows`, `hat_coefficients` and
`basis_transform`.

## C.5 Reading tractions on a curved fault

- Elastic `solve`: the user reads the traction where they like. With local rows the centre shear is second
  order. Element means (8-point Gauss just off the face) are second order in both components and either frame,
  but converge less cleanly at coarse $h$ for uniform slip: the centre is superconvergent there, as midpoint
  collocation is on straight runs.
- `ViscoelasticOperator` (plane strain): the fault-face traction states are point samples just off the face at
  the centre with `fault_states="point"` (the default until 2026-12-01). The faults carry prescribed slip, so
  `t_rows` never reaches them. `fault_states="mean"` (the default since 2026-12-01) reads the states, the fault-jump states and their background as element
  means near kinks, junctions, tips and crossings (every element of a curved fault, MEAN_REACH); `"all"` reads
  them everywhere. This removes the $O(V'\kappa h)$ normal term. On the Mexican hat with varying slip, the steady
  normal state at $h = 0.1, 0.05, 0.025$ is 1.20 / 0.41 / 0.16 % off with points and 0.72 / 0.18 / 0.04 % with
  means. It is the default since 2026-12-01 (user decision), with `"point"` kept as an option; the choice is to
  be revisited after the fault-in-VE-channel example. Its cost: with uniform slip the centre value converges
  slightly faster. Mexican-hat crest (local rows), elastic rate and steady state at $h = 0.2, 0.1, 0.05$: points
  -0.03433, -0.03459, -0.03465 and -0.05132, -0.05184, -0.05195 (second order); means -0.03493, -0.03478,
  -0.03470 and -0.05221, -0.05211, -0.05202 (pre-asymptotic, within 0.14 % of the point value at $h = 0.05$).
  The means also rescue the global rows on this even mesh (-0.03459, -0.05175 at $h = 0.1$, against 14 % and 9 %
  off with points).

## C.6 Not changed / open

- **Triple junctions with solved slip** (a fault meeting a free surface) keep the Jacobian rows; the rotation
  argument of C.8 assumes one material on all sides, which a free surface (void outside) is not.
- **Collinear junctions**: resolved by the not-a-knot blend (C.8). The 4th row is a higher-order assumption, as
  it must be. A splay needing both the stretch jump and a second-derivative jump along the main fault at the node
  would be first order there; not measured.
- **The scheme's smooth O(h^2) term** that makes plain values beat consistent ones on smooth meshes (C.7).
- **Corners with solved slip** keep the global rows (C.4 tank evidence). Corners with prescribed slip: see below.
- **A back-slip deficit ending at a collinear junction** with a jump in its curvature there: the not-a-knot row
  excludes that jump. T-box block model with such a deficit: 2.0e-2 / 2.8e-2 / 2.0e-3 at m = 8 / 16 / 32,
  irregular. That is better than both former rule sets (4bf030f 9.3e-3 at m = 32) but not second order.

### Corners: the prescribed-slip condition (2026-12-01)

A corner is a two-element node between two blocks A, B with a real bend: the same blocks on both elements. A
regular field has one gradient jump D = F_A - F_B there. Traction continuity across two non-parallel elements
asks the stress jump to be uniaxial along both, so it vanishes: D = Delta-omega W, a rotation. The four gradient
unknowns (g_a, g_b) therefore have a one-dimensional regular family, Delta-omega (n_a, n_b), and three conditions.
The node has only two rows, so the rows admit a two-dimensional family: the rotation and one free choice.

- local rows: rotation and dilatation (the conformal part of D);
- global rows: the gradients with F (t_a - t_b) = 0, which excludes the rotation.

Every rigid-exact pair of rows has the rotation plus one more mode; local takes the symmetric one. With prescribed
slip the rows alone decide the represented slip, so `auto` now uses the local rows at prescribed-slip corners
too. Solved-slip corners keep the global rows.

Exact references: by Somigliana's identity, slip equal to the jump of u* = F_k x + c_k over polygonal blocks
produces minus the stress of line forces sigma*_k n on each block's boundary, plus sigma*_k inside block k.
`tests/test_curved_faults._somigliana_stress` computes this with the line-force kernels, which share no code with
the slip rows. Results:

- **Rectangle rotating in a fixed exterior** (four 90° corners), m = 4 / 16 / 64:
  - global: 1.5e-1 / 3.2e-2 / 3.3e-3 (first order);
  - local: round-off.
- **Rectangle, one uniform block field**, m = 4 / 8 / 16 / 32 (global, then local):

| block field | global rows | local rows |
|---|---|---|
| rotation | 2.0e-2 / 1.5e-2 / 9.2e-4 / 2.1e-4 | round-off |
| dilatation | 2.4e-2 / 9.0e-3 / 9.0e-4 / 2.1e-4 | round-off |
| uniaxial strain | 1.8e-2 / 7.0e-3 / 6.7e-4 / 1.6e-4 | 1.5e-2 / 1.1e-2 / 6.8e-4 / 1.6e-4 |
| generic strain | 2.3e-2 / 1.5e-2 / 1.1e-3 / 2.6e-4 | 2.5e-2 / 1.8e-2 / 1.2e-3 / 2.8e-4 |
| pure shear strain | 3.6e-2 / 1.3e-2 / 1.3e-3 / 3.1e-4 | 7.3e-2 / 2.7e-2 / 2.6e-3 / 6.2e-4 |

  Strain fields are inadmissible at a corner (the traction jumps), the exact stress is log-singular there, and both
  rule sets converge at the same rate; local costs at most 2x for a pure shear strain.
- **Block models** (rigid translation and rotation of every block, plus a back-slip deficit $0.5\sin^2$ on one
  segment that vanishes with its gradient at the segment's ends). Exact: the deficit on that segment alone. At
  m = 8 / 16 / 32, against 4bf030f:
  - rectangle (corners): 1.1e-3 / 4.1e-5 / 4.3e-7, against 2.3e-2 / 1.2e-3 / 2.1e-4;
  - triangle (non-collinear junctions): 9.0e-3 / 1.5e-3 / 8.0e-5, against 1.4e-2 / 3.4e-2 / 5.7e-3;
  - T box (collinear junctions and corners): 2.0e-3 at m = 32, against 9.3e-3, irregular (C.6 above);
  - mixed (an interior kink as well): 3.5e-3, against 1.3e-2.
- **Rigid translation, rotation, or both**, on the rectangle, T box, triangle and mixed networks, even and uneven
  elements, both bases: round-off. With the former rows: rectangle 0.15 / 3.2e-2, T 0.22 / 0.11, triangle
  0.42 / 7.7e-2 (rotation, m = 4 / 16).
- **Generic, different strains in every block** (inadmissible everywhere, singular at every node), away from the
  nodes, m = 4 / 8 / 16 / 32:
  - new rows: rectangle 4.0e-2 / 3.5e-2 / 1.9e-3 / 3.8e-4, T 3.5e-2 / 8.6e-3 / 1.6e-3 / 3.6e-4;
  - original rows: 1.4e-2 / 2.2e-2 / 1.1e-3 / 2.0e-4 and 3.4e-2 / 4.3e-3 / 4.9e-4 / 1.2e-4;
  - same rate, constant 1.4-3x larger. This cannot be had together with rigid exactness: at a non-collinear
    junction, 6 gradient unknowns minus 4 rows leave a 2-dimensional null space, which the two independent rotation
    jumps fill, so every rigid-exact row set is the rotation rows. At a corner the remaining choice is the
    dilatation above.
- **The trade-off: uniform tangential slip around a bend.** Here the slip vector jumps at each corner (a
  dislocation there, singular data, first order in any rule). The exact reference is the "constant" basis, one
  element per side (exact for piecewise-uniform slip). Max error at m = 4 / 8 / 16 / 32:

| polygon | global rows | local rows (the new default) |
|---|---|---|
| square | 4.3e-2 / 1.7e-2 / 8.2e-3 / 4.0e-3 | 7.9e-2 / 3.5e-2 / 1.7e-2 / 8.1e-3 |
| pentagon | 2.3e-1 / 6.8e-2 / 2.1e-2 / 9.0e-3 | 3.5e-1 / 9.6e-2 / 3.5e-2 / 1.6e-2 |
| 30° bends | 9.9e-2 / 8.5e-2 / 3.3e-2 / 9.5e-3 | 1.5e-1 / 1.2e-1 / 4.4e-2 / 1.4e-2 |

  Local is 1.5-2x worse at the same order. The default favours block motions (exact against first order). Models
  dominated by constant slip around sharp bends can keep the former rows with
  `Mesh(slip_gradient_frame="global")`; that also returns the former junction rows. Separating the corner rule
  from the rest is possible if wanted.
- **Force hats** are $C^1$ in global components too, but no line-force direction has an isotropic kink log (a
  point force's $1/r$ stress along $\hat{\mathbf t}$ is not isotropic for any $\mathbf F$). A frame choice cannot
  help there; the element-mean rows of Q.3 are the fix.

## C.7 Uneven and graded meshes

C.1-C.6 used even meshes. On meshes whose neighbouring elements differ in length, two further effects appear.
Both concern **prescribed** slip only.

**Why element means rescue the global rows only on even meshes.** With the global rows the solve represents
uniform tangential slip with a ripple (C.1), a dip at both ends of each element. When the two neighbours of an
element have the same length, the ripple is symmetric about the element's centre. Its traction, odd about the
centre at leading order, then averages to zero over the element, which is why the element mean was second order.
With unequal neighbours the ripple is lopsided and the mean keeps an O(h) part. Uneven circle (random lengths,
neighbour ratio up to 3), uniform tangential slip, global rows, max shear at N = 16 / 64 / 256:

- even mesh, element means: 3.6e-3 / 4.0e-4 / 9.2e-5 (second order);
- uneven mesh, centres: 1.0e-1 / 2.5e-2 / 7.3e-3; element means: 5.6e-2 / 1.4e-2 / 4.1e-3 (first order);
- uneven mesh with rigid-consistent values (below), element means: 1.8e-2 / 3.2e-3 / 1.0e-3 (still first order:
  the ripple, not the data).

The local rows have no ripple, so they need no symmetry.

**Consistent values on chords.** A rigid rotation of the circle has, on a chord that subtends the angle
$\phi_e$, tangential slip $\omega d_e = \omega R\cos(\phi_e/2)$: the chord's centre lies inside the curve by its
sagitta. A uniform dilatation (uniform opening) scales the same way. More generally, moving a slip surface by $\delta$
changes the slip by $\delta[\partial_n\mathbf u]$. Traction continuity across the fault gives
$[\partial_n u_t] = -\,dS_n/ds - \kappa S_t$ and $[\partial_n u_n] = -\frac{\nu}{1-\nu}(dS_t/ds - \kappa S_n)$,
so uniform tangential slip $V$ on a curve corresponds to $V(1 - \kappa^2h_e^2/8) \approx V\cos(\phi_e/2)$ at the
chord centre. On an even mesh the factor varies smoothly along the fault, and the plain value $V$ is the
sampling of a slightly different smooth slip: second order. On an uneven mesh the factor jumps from element to
element by $O(\kappa^2 h^2)$, and the plain values are no longer the sampling of one smooth slip. Uneven circle,
local rows, max shear at N = 16 / 64 / 256:

| values | max shear |
|---|---|
| plain | 9.5e-2 / 2.0e-2 / 6.1e-3 (first order) |
| exact $\cos(\phi_e/2)$ | 8e-14 / 3e-12 / 8e-11 |
| `chord_slip` (angles estimated from the polygon) | 1.1e-3 / 9.7e-6 / 2.8e-7 |

On a curve with varying curvature it is worse. Gabor, local rows, nodes jittered by $\pm a h$: the max shear
error over $|x| < 2$ does not fall with $h$ but scales with $a$. At h = 0.05 / 0.025 / 0.0125:

| jitter | max shear error |
|---|---|
| $a = 0.05$ | 2.9 / 2.6 / 2.0 % |
| $a = 0.1$ | 4.2 / 4.9 / 4.1 % |
| $a = 0.2$ | 8.3 / 10.5 / 8.9 % |
| $a = 0.3$ | 12 / 17 / 15 % |

With `chord_slip` values ($a = 0.3$) it converges: 11 / 4.0 / 1.5 %.

`chord_slip(els, values)` multiplies the values by $\cos(\phi_e/2)$. Here $\phi_e$ is estimated from the polygon:
the kink at each two-element end node is shared in proportion to the two lengths, and corners do not count. The
estimate is exact to $O(\phi^3)$ on any inscribed polygon.

It is a helper, not the default. On even and smoothly graded meshes the plain values have the smaller error.
Gabor, h = 0.05 / 0.025 / 0.0125:

| mesh | plain values | `chord_slip` |
|---|---|---|
| even | 1.6 / 0.40 / 0.11 % | 10 / 4.1 / 1.2 % |
| graded ($x = 3(0.6u + 0.4u^2)$, ratio 2.3 along the bend) | 0.84 / 0.20 / 0.04 % | 5.7 / 1.7 / 0.46 % |

With exact curve geometry instead of estimated angles, consistent data gives the same 11 / 3.4 / 0.9 % on even and
jittered meshes alike: insensitive to the jitter, but with a larger constant. So the plain values on smooth meshes
benefit from a cancellation of two smooth $O(h^2)$ terms, one of them the scheme's own. Identifying that term (it
vanishes for constant curvature) is open.

`solve` warns (`IrregularCurvedFaultWarning`) when two prescribed-slip elements meet at a kink above
1e-3 rad (not a corner) with a length ratio above 1.25. The warning names the cause and both fixes: grade smoothly,
or use `chord_slip`. The mesh and the values are not changed. It also fires when the values already come from
`chord_slip`, because the mesh check cannot tell. A first version also fired on the recommended back-slip
closure: a Gabor bend closed by one element per side, where a 0.05 element meets a 2-long straight one at 90°.
Two adjacent 90° corners hid each other in the neighbour test (neither is twice the other), so they were
treated as curve nodes. Every kink above 45° is now a corner (a curve resolved with 8 or fewer elements per turn
is not resolved). The loop does not warn, and every measurement in this note
is unchanged to 5e-11 (the closure carries a uniform translation, exact in both frames). The warning also counts only
nodes between two curved elements (kinked at every non-corner end): a straight element's chord factor is 1 whatever
its length, so a curve joining a straight run with a length jump is a change of curvature, not irregularity, and
does not warn (test with an arc tangent to a coarse straight run).

**Solved slip and force interfaces are not affected.** There are no prescribed values to be consistent with, and
the element-mean rows sum the kink logs with trapezoid-rule weights, which are second order on any spacing.
N = 64 / 128 / 256:

| case | even | jittered | graded |
|---|---|---|---|
| free disk, degree-2 load, vs Michell (global / local rows) | 1.6e-3 / 4.2e-4 / 1.1e-4 | 1.9e-3 / 4.8e-4 / 1.3e-4 | 2.7e-3 / 7.4e-4 / 1.9e-4 |
| inclusion $\mu_i = 4$, stress inside | 1.7e-3 / 4.0e-4 / 9.9e-5 | 2.0e-3 / 5.4e-4 / 1.2e-4 | 4.9e-3 / 1.2e-3 / 2.9e-4 |
| inclusion $\mu_i = 100$, stress inside | 8.4e-2 / 2.0e-2 / 5.0e-3 | 1.1e-1 / 2.4e-2 / 5.7e-3 | 2.6e-1 / 6.3e-2 / 1.5e-2 |

For the free disk, local rows give about the same with a slightly larger constant. The constants follow the
largest element (graded: $h_{max}$ is 1.75 times the even $h$).

## C.8 Triple junctions

A junction of three slip branches has 4 slip-gradient rows. Before this branch they were the Jacobian form
$\sum_i \pm\,(d\mathbf S_i/ds)\otimes\hat{\mathbf t}_i = 0$ (both frames). Three blocks rotating rigidly at
different rates (outside fixed, exact stress zero) fail it. Triangle split by three radii, quadratic slip, max
stress at probes for m = 2 / 4 / 8 / 16 elements per segment: 0.58 / 0.42 / 0.25 / 0.077, largest at the
junctions (found by the "Non-planar fault in VE inclusion" session). The local-frame overlap rows do not touch it.

**Derivation.** Near a junction in one material, a regular field (bounded gradients) has a gradient $F_k$ in each
block, and branch $i$ between blocks $k, l$ carries $d\mathbf S_i/ds = \pm(F_k - F_l)\hat{\mathbf t}_i$. Traction
continuity across branch $i$ allows only a uniaxial stress jump, $\sigma_k - \sigma_l = s_i\,\hat{\mathbf t}_i
\otimes\hat{\mathbf t}_i$. Going round the junction, $\sum \pm s_i\,\hat{\mathbf t}_i\otimes\hat{\mathbf t}_i = 0$,
and for three non-collinear branches these tensors are independent, so every $s_i = 0$. The blocks share one
stress, hence one strain, and the gradient jumps are pure rotations, $F_k - F_l = \Delta\omega_i W$. On each
branch $d\mathbf S_i/ds = \Delta\omega_i\hat{\mathbf n}_i$. That is exactly four frame-invariant conditions, the
number of rows the junction has:

- $g_i\cdot\hat{\mathbf t}_i = 0$ on each branch (no stretch-rate jump at the junction; 3 rows);
- $\sum_i \pm\, g_i\cdot\hat{\mathbf n}_i = 0$ with the signs of the slip-conservation row (the rotation jumps
  close; 1 row).

Here $g_i = d\mathbf S_i/ds$ in branch $i$'s local frame. This is the junction analogue of the clamped tips: the
regular field, with no stress singularity at the node. The former rows asked for $\sum \pm\, g_i\otimes
\hat{\mathbf t}_i = 0$. A rigid block rotation gives $\Delta\omega\,W\sum \pm\hat{\mathbf t}_i\otimes
\hat{\mathbf t}_i \ne 0$, so it is excluded.

**Where.** `slip_gradient_frame="auto"`: junctions whose three elements all carry prescribed slip; `"local"`: every
junction; `"global"`: none (the former rows exactly). Junctions with solved slip, such as a fault breaking a free
surface, keep the Jacobian rows (C.6). Antiplane rows are unchanged.

**Measured.** Three rigidly rotating blocks ($\omega$ = 0.3, -0.5, 0.8), probes at the junctions and inside, quadratic
and hat bases: round-off (1e-15 to 1e-12) for the straight triangle at every m, and for curved spiral branches
inside a circle with even or uneven (ratio 3) elements. The former rows give 1e-2 to 0.6. All existing validations
are unchanged (no test mesh has a junction of three prescribed-slip branches); the solutions on a fault meeting a free
surface (`test_junction_connectivity`) and on four random crossing-crack sets (`test_crossing_cracks`) are identical
to the base commit within 3e-15.

Viscoelastic: the three blocks in a uniform Maxwell full space (every element viscous on both sides). Rotation rows:
the fault-traction states are 1e-12 and nothing relaxes (displacement change 5e-13). Former rows: traction states
0.23 (straight) / 0.43 (curved), and a spurious relaxation of 1.7e-3 / 1.4e-3.

Conditioning (condition number of the solve matrix, m = 4 / 8 / 16, former | rotation rows):

| case | quadratic basis | hat basis |
|---|---|---|
| straight | 7.5e2 / 1.5e3 / 3.0e3 \| 5.2e2 / 1.0e3 / 2.1e3 | 5.0 \| 2.8 |
| curved | 2.5e2 / 4.8e2 / 9.3e2 \| 3.2e2 / 6.9e2 / 1.4e3 | 2.0 \| 2.3 |

The same order and the same linear growth with m: the rows stay well posed.

### Collinear and nearly collinear junctions (a splay off a straight fault)

The derivation above used three non-collinear branches. The general form of the first-order conditions keeps
the stretch part as a tensor: with $x_i = g_i\cdot\hat{\mathbf t}_i$ (no material constant, since
$x_i = s_i(1-\nu)/2\mu$),

$$\sum_i \pm\, x_i\,\hat{\mathbf t}_i\otimes\hat{\mathbf t}_i = 0 \quad (3\ \text{rows}), \qquad
\sum_i \pm\, g_i\cdot\hat{\mathbf n}_i = 0 \quad (1\ \text{row}).$$

For non-collinear branches the three tensors are independent and the stretch rows say $x_i = 0$. When two branches
are collinear (a main fault through the junction and a splay) the two tensors coincide and the stretch block has
rank 2. Its null direction is an along-fault stress jump $s$ across the main fault, equal on both of its halves.
This is a real freedom of a regular field: the two blocks beside the splay share a stress (the splay carries no
jump), and the block across the main fault may differ from them by $s\,\hat{\mathbf t}\otimes\hat{\mathbf t}$. The
remaining first-order conditions are the splay's $x_3 = 0$, stretch continuity along the main fault, and the
rotation sum: three rows. The fourth row cannot come from first order. Every alternative tried (nodal at the
junction) removes either a rigid block rotation or $s$. It is taken from second order: the not-a-knot condition,
equal second derivative $d^2S_t/ds^2$ of the tangential slip on the two collinear elements (times their mean length).
It holds for rigid blocks and for the $s$-mode (both linear in slip), and on smooth data it errs only at
$O(h^2)$ in slip.

Continuity in the angle: the 3-by-3 stretch matrix is split by SVD. The two strong directions are always kept, and
the weak one is blended with the not-a-knot row by $w = \min(1, \text{deviation}/10°)$, with the deviation taken
for the most nearly collinear pair. A plain sum $w\,a + (1-w)\,b$ of two rows vanishes, at some $w$, on any mode where
they have opposite signs; that was measured, a singular system near 6°. So both rows are scaled to +1 on the
junction's own free mode: the three junction elements, their far ends clamped, every other junction row imposed,
which leaves exactly one mode. At $w = 1$ the row space is the strict rows of the non-collinear case, so generic
junctions are unchanged.

Slip hats: a one-ring hat that touches one element of the pair cannot see the other, but the not-a-knot row reads
whole elements. Such a hat's support is extended by the missing junction elements, with zero slip at the added pair
element's centre to keep the system square. Pinning the splay element instead makes it vanish and its stretch row
trivial, which gives a singular hat. With this, hats again span exactly the null space of the rows, and the reduced
and general solves agree (`tests/test_one_ring_hats.py`).

**Measured.**

- Rigid blocks across a splay in a disk, with the main fault straight or bowed and elements even or uneven:
  - 4bf030f (Jacobian rows): 0.75 / 0.37 / 0.40 at m = 3 / 6 / 12, no convergence;
  - 25de1bf and now: round-off.
- The $s$-mode: main fault with $S_t = \cos^2(\pi x/2)(1 + x/2)$, a non-zero gradient at J; splay with a slip that
  vanishes with its gradient at J. The continuum solution is exactly main-alone plus splay-alone. Max stress error
  near J against that superposition at n = 96, n = 8 / 16 / 32 elements per unit length:

| case | superposition itself | 4bf030f | 25de1bf | now |
|---|---|---|---|---|
| straight | 3.7e-3 / 4.8e-5 / 1.6e-6 | 1.7e-3 / 4.7e-5 / 2.6e-6 | 5.2e-2 / 8.0e-3 / 1.1e-3 | 5.4e-3 / 2.2e-4 / 8.5e-6 |
| bowed main | 3.4e-3 / 4.3e-4 / 9.5e-5 | 2.1e-3 / 4.3e-4 / 9.3e-5 | 4.8e-2 / 7.5e-3 / 1.1e-3 | 1.3e-2 / 1.0e-3 / 9.2e-5 |
| uneven elements | 4.2e-3 / 3.3e-4 / 1.2e-5 | 4.1e-3 / 3.2e-4 / 1.3e-5 | 4.9e-2 / 5.0e-3 / 8.9e-4 | 7.8e-3 / 3.1e-4 / 1.2e-5 |

Hat and quadratic bases are identical. The old Jacobian rows happen to be exact for this data: the splay has zero
gradient at J, and the main fault is C1 there. They fail the rigid blocks, though. 25de1bf passed the rigid blocks
and broke this. Only the new rows do both.

- Angle sweep, main fault kinked at J by $\delta$, n = 32: network error vs superposition
  - $\delta$ = 20 / 12 / 10.5 / 10 / 9.5 / 8 / 5 / 2 / 1 / 0.5 / 0°;
  - network: 4.6e-3 / 1.8e-3 / 1.6e-3 / 1.5e-3 / 1.4e-3 / 1.3e-3 / 1.1e-3 / 5.3e-4 / 2.9e-4 / 1.5e-4 / 8.5e-6;
  - superposition's own error: 3.1e-3 ... 1.6e-6.
  - The probe stress varies smoothly through the threshold (no step at 10°). Before the mode scaling the error
    peaked at 4.0e-1 (n = 8) near 6°, with the condition number up 5x.
- Unchanged: every earlier validation (0.0 relative change), and the fault-meets-free-surface and crossing-crack
  solutions (3e-15 against the base commit).
- VE: rigid blocks across the splay in a Maxwell full space do not relax (1e-12).

## C.10 Force elements, and the non-rigid trade-off (2026-12-01)

**Force hats: frame.** The force hats are C1 quadratic B-splines times a constant global vector, the analogue of
the former global slip rows. Line forces, though, are solved unknowns, like solved slip. Their kink logs are
handled by the element-mean `h` rows (Q.3) in either frame, and no prescribed data has to be represented, so
the frame can only move the constant. Measured with an internal switch, `force_hats.FORCE_HAT_FRAME = "local"`
(carry the hat's local components):

| case | global hats (the basis) | local hats |
|---|---|---|
| inclusion $\mu_i$ = 4, N = 64 / 128 / 256, even / jittered / graded | 1.7e-3 / 4.0e-4 / 9.9e-5; 2.0e-3 / 5.4e-4 / 1.2e-4; 4.9e-3 / 1.2e-3 / 2.9e-4 | 2.4e-3 / 5.9e-4 / 1.5e-4; 3.0e-3 / 7.6e-4 / 1.9e-4; 6.6e-3 / 1.6e-3 / 4.0e-4 |
| inclusion $\mu_i$ = 100, even / jittered / graded, N = 256 | 5.0e-3 / 5.7e-3 / 1.5e-2 | 6.9e-3 / 8.8e-3 / 1.9e-2 |
| G7 ring over a Maxwell core (VE, self-gravity), N = 64 / 128 | 2.3e-3 / 5.3e-4 | 1.2e-3 / 3.7e-4 |

Second order everywhere, 1.2-1.9x either way. The two mechanisms are separate. The kink logs set the order: point
`h` rows are first order in both frames, mean rows second order in both. The frame sets only the constant. The basis
stays global and the switch stays internal.

**Force junctions.** A line force is a traction jump $[\sigma]n$ on its own interface. Where three materials meet,
the three blocks' stresses have 9 components and the three branches' force densities 6 values. Equilibrium of a
vanishing disk around the point is automatic for bounded stresses. Displacement continuity is carried by the
integral equation itself (one displacement field, no slip). So no linear relation ties the branches' force
densities at the point: each branch ends free. That is the existing cut-chain rule (`force_junctions`, free-end
B-splines, Q.2). The same holds where an interface meets a fault (the force jumps there, `trapezoid_restart_points`)
or a free surface (`force_open_ends`). Nothing to add; the force junction and crossing validations
(`test_force_junctions.py`, `test_fault_crossing.py`, the E-matrix junction cases) are second order or limited
elsewhere.

**The non-rigid trade-off (verifier, `claude/curved-fault-verify-76e006`, sections 0, 10a, 11).** With slip
prescribed, every row set that makes rigid motions exact has the same null space at the node: at a smooth
two-element node the local frame, at a non-collinear junction the rotation rows, at a corner rotation plus one
mode. No choice of rows is then also the best for every non-rigid slip. Measured costs, all at the same order:

- normal traction at element centres under glide density ($V' - \kappa S_n$, including uniform opening): 2x,
  first order in both frames;
- off-fault stress for smooth non-rigid slip on curves: 1.3-2x;
- non-rigid block fields at junctions, against main, at 64 elements per unit length (rechecked at 11e0064 with the
  verifier's `study_junction.py`):
  - square + midline (collinear): 1.6x (3.7x at 25de1bf; the not-a-knot row helped);
  - square + diagonal: 1.1x;
  - lens: 1.5x;
  - circle + diameter: 5.2x, mostly the circle's own rows;
- uniform slip around a bend: 1.5-2x (C.6).

What removes or reduces them without giving up rigid exactness:

- **element-mean readouts**: `fault_states="mean"` for the VE fault states, which makes the normal traction second
  order (verifier: 4.8e-3 / 1.4e-3 / 3.7e-4 / 9.4e-5 vs point 6.3e-2 ... 1.0e-2 on an opening circle), or means
  over the element when reading tractions from `evaluate_fields`;
- **`chord_slip` values**: the verifier found the off-fault stress fourth order with them on smooth even meshes.

`chord_slip` is an option. `fault_states="mean"` is the VE default since 2026-12-01 (user decision; `"point"` stays
selectable). Its cost is a slightly larger constant for the crest shear under uniform slip (0.3 % against 0.2 % at
h = 0.1). To be revisited after the fault-in-VE-channel example.

Verifier items addressed in code here:

- `_local_gradient_nodes` was O(N^2) (a set built per node): now built once per mesh. A 2000-element free-surface
  circle's hats take 1.44 s instead of 3.72 s.
- A regular octagon's exactly-45° kinks were tagged by round-off: the test now has a 1e-9 tolerance.
- Corners with prescribed slip use the local rows (C.6), so the rotating square networks are exact.

## C.9 Tests and measurements

`tests/test_curved_faults.py`:

- rigid motions at 30° and 90° kinks;
- circle, uniform tangential slip: round-off at N = 16 and 64 (local) against $0.93/N$ (global);
- the circle in a Maxwell full space does not relax;
- small-slope fault $f = A\cos 2\pi x\,e^{-x^2/2}$, $A = 0.005$: the normal traction matches
  $-\mu D H[f'']/(2(1-\nu))$ to 2.3e-3 relative at $h = 0.025$ (the error halves with $A$), and the shear is
  $O(A^2)$;
- Mexican-hat crest shear, elastic and as the elastic rate and steady fault states in a Maxwell full space;
- `fault_states="mean"` (the VE default): second-order normal traction under varying slip; the crest test pins
  `"point"` to isolate the frame and checks the mean value against it;
- the auto rule (fault vs free surface on the same circle; square corners).
- uneven meshes (C.7): uneven circle (plain first order, `chord_slip` 1e-5 at N = 64, the warning); Gabor
  graded (second order) and jittered (plain does not converge, `chord_slip` does); free disk and circular inclusion
  on jittered and graded meshes (second order);
- backward compatibility: files without new columns, a Mesh pickled before the option, the global rows exactly;
- triple junctions (C.8): three rigid blocks, straight and curved branches, even and uneven elements, both bases.

The before/after tables are in `tasks.md` section 0.

## C.11 Merge check against the examples (2026-12-01)

Before 89039ae went to main, every script in `examples/` was run on old main (4bf030f) and on 89039ae, and every
numeric array the scripts leave behind compared.

- **Bit-identical or rounding only (1e-13):** antiplane101, both Rybicki examples, the layered medium, Green's
  functions, topographic loading, crossing cracks, free-surface fault, non-planar plotting, split box, and the VE
  surface load (no faults, so `fault_states` does not enter).
- **Dundurs validation:** convergence table against the exact solution unchanged; one grid point moved, the one
  exactly on the fault centre, and it moved closer to the exact value.
- **Subduction (curved megathrust, Gaussian slip, dip 10° to 20°):** the non-rigid trade-off of C.10. Refinement
  study at $h_0$ = 4, 2, 1, 0.5 km against the extrapolated limit (both codes converge to it, agreeing to 1e-4):

  | max error at $h_0 = 2$ (the example) | old | new |
  |---|---|---|
  | shear traction on the fault | 0.41 % | 0.41 % |
  | normal traction, bimaterial | 0.69 % | 0.78 % |
  | normal traction, homogeneous fault | 0.68 % | 0.86 % |
  | surface displacement | same | same |

  Observed order about 1.5 in both codes, for shear and normal (cause not established: candidates are the small
  slip jump at the tips, 0.002 of the peak, and the interpolated comparison). The user accepted the trade-off.
- **Backward compatibility:** `slip_gradient_frame="global"` on 89039ae reproduces old main bit-for-bit on the
  subduction refinement study.
- **Fault-in-channel experiments:** shear first order with the old rows, second order now; see
  `fault_channel_experiments.md` section 7.
