# bemcs speed audit (2026-11-30)

**Status: plan only, nothing to implement yet.** The user's decision: the speed-ups go on a new feature branch, started
after the VE+gravity work is finished and its checks pass. Until then, sessions only add findings here, in the
"Additions" section at the end, with file:line, the measurement, and the risk. Nobody edits code for speed.

This is an audit only: no speed-ups are applied except the `_layer_kernels` contraction (item 9). Two sessions split
the work. The elastic core (`bemAssembly.py`, `bemcs.py`) was audited by the numba session; the VE and pressure-layer
side (`viscoelastic*.py`, `pressure_layer.py`) here.

Every hotspot was confirmed with a micro-benchmark run under the same machine load, which was heavy (load average
20–70), so speed-ups are ratios rather than seconds. Test case: the plane-strain lid tank
(`tests/test_viscoelastic_ps._viscous_tank`) with gravity, at 300–1200 elements.

## Where the time goes now

| Part | Share of a VE build |
|---|---|
| `bemAssembly.assemble`, the per-point `M[rows] @ T` loop | **80–87 %** |
| `eig` in `check_stability` | about 6 % |
| `lstsq` in `dtn_two_point` | about 3 % |
| everything else (kernels, transforms, hats, bookkeeping) | under 10 % |

After a build, evaluating a displacement time series costs a full rebuild of the field kernels for every time step
(item 2).

## Ranked fixes

| # | Where | Now | Change | Measured / expected | Accuracy risk | Effort |
|---|---|---|---|---|---|---|
| 1 | `bemAssembly.assemble` ops loop (lines 4649–4679) | A 2-row slice of the dense, block-diagonal node matrix M (0.1 % nonzero) times the dense transform T, once per collocation point: O(n³) overall | Slice both sides to the owner element's block, `M[rows, b] @ T[b]`, or cache `csr(M) @ T` per kind; same for the trapezoid and nodal branches | 598 elements: 79.7 s → 0.003 s (block slices, ×24000) or 0.05 s (sparse, ×1565). Bit-identical. A 1200-element VE build: about 145 s → about 45 s | none | about 10 lines |
| 2 | `displacement_change`, `velocity`, `relaxed_displacement_change` | `_fields` (`evaluate_fields`) rebuilds all kernels at the observation points once per time | Build the field operator once (n_obs×n_x, chunked over points), then `u = K @ xd.T` | 0.14 s per time per 200 points; 16 times: about 10× faster, growing with the number of times | none | small |
| 3 | `_apply_transform` (`bemAssembly.py:2106`) | `tensordot` with a dense T that is 0.3–1 % full, 28 calls per VE build | Keep a cached sparse copy of T | ×4–7, relative difference 1e-16 | rounding | small to medium |
| 4 | Modal integrator (`viscoelastic.py:405–407`) and `check_stability` | `eig(A)` twice (once in the check, once in the integrator); `cond(T)` through a full SVD | Compute `eig` once and cache it for both. Use the 1-norm condition number from the inverse that is already there | n_y = 546: eig 3.1 s (saves one), cond 1.0 s → 0.04 s | low (retune `_MODES_COND`, 1-norm vs 2-norm) | small |
| 5 | Ill-conditioned fallback (`viscoelastic.py:423`) | A dense `expm(B t)` per time | `scipy.sparse.linalg.expm_multiply` over the time grid, or one Schur decomposition reused for every time | about n× per time | low | small |
| 6 | Kernels computed twice per VE build (`assemble` with the BCs and with `_row_type="t"`, plus the Robin points) | `get_kernels` re-run at the same points | Cache (U, S) per (points, μ, ν) or pass them in; compute the Robin kernels only on Robin rows | about half of the kernel share (about 10 % of the build after #1) | none | small to medium |
| 7 | `_node_matrix` / `slip_node_matrices` / `force_node_matrix` | Dense block-diagonal matrix: 116 MB at 598 elements, 465 MB at 1200 | Per-element block store (n, 6, 6) or `scipy.sparse.block_diag` | O(n²) memory becomes O(n); makes #1 natural | none | medium (several callers) |
| 8 | `bemcs.standardize_els_geometry` | 14 `np.append` per element in a loop (110,000 appends per build) | Vectorize | ×1750 at 598 elements; bit-identical. Now 1.3 % of the build | none | small |
| 9 | `viscoelastic_ps._layer_kernels` | `einsum` without BLAS | **Done today**: one BLAS product per contraction | 31 s → about 1 s at 1200 elements; identical | none | done |
| 10 | `hat_coefficients` / `_ring_hat` / `label_nodes`; `_gauged_kernels` rebuilds every transform for the scaled mesh | Python overhead per hat; `label_nodes` is O(n²) | #7 and #8 remove most of the overhead; group nodes with `np.unique`; reuse the transforms in the gauge **if** they are scale-invariant (needs checking) | ×3–5 on a 1.9 % share | check the gauge reuse | medium |
| 11 | `evaluate_fields` | Peak memory n_obs × n_cols × 5: 520 MB for 2500 points at 598 elements; a 100×100 grid at 1200 elements needs several GB | Chunk the observation points (memory). Later, a fused numba driver that contracts with the coefficients inside the loop | memory bounded; speed about ×1.5–2 (estimate) | none | small (chunking) / medium (fused) |
| 12 | `dtn_two_point` `lstsq` | SVD driver | `scipy.linalg.lstsq(..., lapack_driver="gelsy")` | about ×3 on 3 % | check the corner tests | small |

Not worth doing: the row loop in `assemble`, `_collocation_points`, the proximity warnings, the VE bookkeeping loops
and `_thin_layer_issues` (each under 1–2 %); the legacy kernels in `bemcs.py` that the `Mesh`/`assemble` path does
not use.

## Suggested order
1. **#1:** one small change; it removes most of every large build, elastic and VE.
2. **#2 and #4:** time series and long runs.
3. **#3, #6, #7, #8:** what is left of the build, plus memory.
4. **#11:** before anyone evaluates large plot grids.

Item notes (scripts, raw numbers) are in the side-session notes: `speed_audit_core.md`, `speed_audit_ve.md`.

## Additions (append below: date, session, item, file:line, measurement, risk)

- 2026-11-30, quadratic-forces: **element-averaged interface rows** (`assemble(h_rows="mean")`, bemAssembly
  `assemble`, block after `Tl = traction_kernels(...)`). They evaluate all kernels at 8 points per 'h' element:
  a 621-element layered mesh (plane strain) took 1.6x the point-collocated solve. Only the sources next to the
  row's element need the mean (their kink log singularities). For far sources the centre value differs by
  O(h^2), so averaging near sources only (centre value plus near-source corrections) would cost about
  n_h x 8 x (a few elements). Risk: the near/far split must keep every source with a kink at the row's nodes.
- 2026-11-30, quadratic-forces: `force_hats.force_hat_coefficients` returns a dense (3n, 2, n, 2) transform,
  like the slip hats (#7). It is 384 MB at 2000 force elements, though building it takes only 0.2 s. A sparse
  per-chain store would make this O(n).
- 2026-12-01, quadratic-forces: `bemAssembly._element_intersections` (called by `_near_singular_nodes` in every
  `assemble` with mean rows) is an O(n^2) pair test in chunks of 256 rows; cheap at a few thousand elements but it
  should be cached on the Mesh (geometry only) or use a sweep. Risk: none (pure geometry).
