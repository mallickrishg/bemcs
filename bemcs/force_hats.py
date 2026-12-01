"""Quadratic hat basis for line forces: one hat per force element (notes/quadratic_forces_theory.md section Q.2).

Along every chain of force elements (`bemAssembly._chains`, split at junctions of three or more force elements and
at the `breaks`, e.g. fault crossings) the force density is a C1 piecewise-quadratic spline in arc length, with
knots at the element nodes, times a constant global vector per basis function. The basis functions are the quadratic
B-splines of the chain:

- inside a chain the hat of element k is the B-spline on knots (t_{k-1}, t_k, t_{k+1}, t_{k+2}): support on k and
  its two neighbours, value and slope zero at the support's ends, C1 inside. It is the slip one-ring hat
  (`bemAssembly.one_ring_hat_coefficients`, up to its scale): slip and force hats are the same functions.
- a closed loop without breaks uses the periodic B-splines: n hats for n elements.
- free end (the free-end rule). Unlike slip, the force density is not zero where a chain ends: an interface meeting a
  wall, a free surface or another interface, a truncation, a fault crossing (where F jumps; tapering F to zero there
  cost a factor 10-20 in plane strain with trapezoids, tests/test_fault_crossing.py). An open knot vector (t0
  triple) has n + 2 B-splines on n elements: the n hats (the tip element's hat is the double-knot B-spline,
  value 0 at the tip, free slope) plus one tip B-spline per end, (t1 - s)^2 / (t1 - t0)^2 on the tip element (value 1
  at the tip). Element-centre collocation gives n rows, so the tip coefficient is not a free unknown: it is
  extrapolated from the first p + 1 = min(3, n) B-spline coefficients through the polar form (blossom) of a degree-p
  polynomial, b(u, v) = A + B (u + v)/2 + C u v, which reproduces every polynomial of degree p:
  c_tip = b(t0, t0), with c_k = b(t_k, t_{k+1}) of the hat of element k (Greville abscissa at its centre). Each
  basis function near an end is its hat plus its share of the tip B-spline; the span then contains every quadratic
  along the chain (p = 2 when the segment has 3 or more elements; linear for 2, constant for 1), so the force basis
  keeps second-order accuracy up to the end. The trapezoids could not represent a linear F anywhere (first order,
  contrast-amplified at a stiff/soft interface; notes/viscoelastic_theory.md section 3.5b).

Normalization: unit value at the centre of the hat's own element, along that element's local t or n (plane strain),
as for slip hats. The element coefficients are nodal values at (x1, midpoint, x2), the convention of
`force_quadratic.element_kernels_force_quadratic`.
"""

import numpy as np
from scipy.interpolate import BSpline


def _walk(els, chain, closed):
    """Node points along a chain, and per element whether it runs x1 -> x2 along the walk (True) or reversed."""
    p1 = [(float(els.x1[e]), float(els.y1[e])) for e in chain]
    p2 = [(float(els.x2[e]), float(els.y2[e])) for e in chain]
    n = len(chain)
    if n == 1:
        return [p1[0], p2[0]], [True]
    fwd = []
    for k in range(n):
        nxt = chain[(k + 1) % n] if (closed or k + 1 < n) else None
        if nxt is not None:
            q = {p1[(k + 1) % n], p2[(k + 1) % n]}
            fwd.append(p2[k] in q)
        else:  # last element of an open chain: it starts where the previous one ended
            q = {p1[k - 1], p2[k - 1]}
            fwd.append(p1[k] in q)
    nodes = [p1[0] if fwd[0] else p2[0]] + [p2[k] if fwd[k] else p1[k] for k in range(n)]
    return nodes, fwd


def _split(els, chain, closed, is_break):
    """Segments (element lists, closed?) of a chain cut at break nodes."""
    nodes, _ = _walk(els, chain, closed)
    n = len(chain)
    cuts = [k for k in range(0 if closed else 1, n) if is_break(nodes[k])]
    if not cuts:
        return [(chain, closed)]
    if closed:
        chain = chain[cuts[0]:] + chain[:cuts[0]]
        cuts = [c - cuts[0] for c in cuts]
        bounds = cuts + [n]
    else:
        bounds = [0] + cuts + [n]
    return [(chain[a:b], False) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def _blossom_row(knots_pairs, at):
    """Weights a with b(at, at) = sum_k a_k c_k for c_k = b(u_k, v_k) of a polynomial of degree len - 1."""
    m = len(knots_pairs)
    cols = [lambda u, v: 1.0, lambda u, v: (u + v) / 2, lambda u, v: u * v][:m]
    M = np.array([[c(u, v) for c in cols] for u, v in knots_pairs])
    r = np.array([c(at, at) for c in cols])
    return np.linalg.solve(M.T, r)  # a^T M = r^T


def segment_spline_values(lengths, closed, free=(True, True)):
    """Node values of the hats of one segment: V (n, 3, n) = value of hat p at node j (s = start, mid, end of the
    element along the walk) of element k, before normalization. free = (start, end) of an open segment: a free end
    folds its tip B-spline into the hats (any value there); a tapered end drops it (F = 0 at the tip)."""
    lengths = np.asarray(lengths, float)
    n = len(lengths)
    t = np.r_[0.0, np.cumsum(lengths)]
    V = np.zeros((n, 3, n))
    if closed:
        if n < 3:
            raise ValueError("a closed force loop needs at least 3 elements")
        Lt = t[-1]
        ext = np.r_[t[-3:-1] - Lt, t, t[1:3] + Lt]  # t_{-2} .. t_{n+2}
        for p in range(n):
            kn = ext[p + 1: p + 5]  # (t_{p-1}, t_p, t_{p+1}, t_{p+2}); ext[i] = t_{i-2}
            b = BSpline.basis_element(kn, extrapolate=False)
            for k in (p - 1, p, p + 1):  # elements of the support (k = -1 or n wrap around)
                for j, frac in enumerate((0.0, 0.5, 1.0)):
                    v = b(ext[k + 2] + frac * (ext[k + 3] - ext[k + 2]))
                    V[k % n, j, p] = 0.0 if np.isnan(v) else float(v)
        return V
    knots = np.r_[t[0], t[0], t, t[-1], t[-1]]  # open (clamped) knot vector, n + 2 B-splines
    nb = n + 2
    x = (t[:-1, None] + np.array([0.0, 0.5, 1.0])[None] * lengths[:, None]).ravel()
    x[-1] = t[-1]  # exactly the last knot
    vals = BSpline.design_matrix(x, knots, 2, extrapolate=True).toarray().reshape(n, 3, nb)
    # B-spline i (0 .. n + 1) has knots knots[i : i + 4]; coefficient = blossom at (knots[i + 1], knots[i + 2])
    pairs = [(knots[i + 1], knots[i + 2]) for i in range(nb)]
    deg = min(2, n - 1)
    hats = vals[:, :, 1:-1].copy()  # B-splines 1 .. n: the hat of element k is B-spline k + 1
    a0 = _blossom_row(pairs[1: deg + 2], t[0])  # tip at t0 from hats 0 .. deg
    a1 = _blossom_row(pairs[n - deg: n + 1], t[-1])  # tip at t_n from hats n - 1 - deg .. n - 1
    if free[0]:
        for q, a in enumerate(a0):
            hats[:, :, q] += a * vals[:, :, 0]
    if free[1]:
        for q, a in enumerate(a1):
            hats[:, :, n - 1 - deg + q] += a * vals[:, :, -1]
    return hats


# frame of a force hat's vector along its support: "global" (a constant global vector, the basis) or "local" (the
# hat's local components carried to each element, the analogue of the slip local-frame rows). Internal diagnostic
# switch (notes/curved_faults_theory.md C.10): "local" changed the validations by 1.2-1.9x either way, all second
# order, so the basis stays global.
FORCE_HAT_FRAME = "global"


def force_hat_coefficients(els, *, geometry, breaks=None, tapered=None, tol=1e-9):
    """Transform from quadratic-force element DOFs (node values at x1, midpoint, x2 of every element) to force hats,
    one per element, in element order. Chain ends are free (`Mesh` uses free ends everywhere), except chain tips
    listed in `tapered` ((k, 2) points), where F = 0 (an option; tapering at clamped walls and truncations was
    measured and helped neither the clamped-plate growing mode nor the truncated plate). Returns (3 n, n) in antiplane and (3 n, 2, n, 2) [dof, local direction of the
    dof's element, hat, local direction of the hat's element] in plane strain."""
    from .bemAssembly import _chains
    n_els = len(els.x_centers)
    pe = 1 if geometry == "antiplane" else 2
    breaks = np.zeros((0, 2)) if breaks is None else np.asarray(breaks, float).reshape(-1, 2)
    L_max = 2 * float(np.max(np.asarray(els.half_lengths))) if n_els else 1.0

    def is_break(p):
        return len(breaks) > 0 and np.hypot(breaks[:, 0] - p[0], breaks[:, 1] - p[1]).min() < tol * L_max

    tapered = np.zeros((0, 2)) if tapered is None else np.asarray(tapered, float).reshape(-1, 2)

    def is_tapered(p):
        return len(tapered) > 0 and np.hypot(tapered[:, 0] - p[0], tapered[:, 1] - p[1]).min() < tol * L_max

    T = np.zeros((3 * n_els, pe, n_els, pe))
    R = np.asarray(els.rot_mats)
    for chain, closed in _chains(els):
        for seg, seg_closed in _split(els, list(chain), closed, is_break):
            nodes, fwd = _walk(els, seg, seg_closed)
            lengths = [2 * float(els.half_lengths[e]) for e in seg]
            free = (True, True) if seg_closed else (not is_tapered(nodes[0]), not is_tapered(nodes[-1]))
            V = segment_spline_values(lengths, seg_closed, free)  # (element k, walk node j, hat p)
            for p, ep in enumerate(seg):
                scale = 1.0 / V[p, 1, p]  # unit value at the hat's own centre
                for k in np.flatnonzero(np.abs(V[:, :, p]).max(axis=1) > 0):
                    ek = seg[k]
                    col = V[k, :, p] * scale
                    if not fwd[k]:
                        col = col[::-1]  # walk order -> (x1, mid, x2)
                    if pe == 1:
                        rot = 1.0
                    elif FORCE_HAT_FRAME == "local":  # the hat's local components carried along (diagnostic)
                        rot = np.sign(R[ek][:, 0] @ R[ep][:, 0]) * np.eye(2)
                    else:
                        rot = R[ek].T @ R[ep]  # hat direction (local to ep) in ek's frame
                    for j in range(3):
                        T[3 * ek + j, :, ep, :] = col[j] * rot
    return T[:, 0, :, 0] if geometry == "antiplane" else T


def force_node_matrix_quadratic(els, *, geometry, reference="global"):
    """Force at (x1, midpoint, x2) of every element (row 3 e + k) from quadratic-force element DOFs: the identity per
    element, rotated to the global frame for reference="global" (plane strain, interleaved columns)."""
    n = len(els.x_centers)
    if geometry == "antiplane":
        return np.eye(3 * n)
    M = np.zeros((6 * n, 6 * n))
    for e in range(n):
        Uv = np.asarray(els.rot_mats[e]) if reference == "global" else np.eye(2)
        M[6 * e: 6 * e + 6, 6 * e: 6 * e + 6] = np.kron(np.eye(3), Uv)
    return M


def chain_tips(els):
    """End points used by one element only ((k, 2)): the tips of the force chains."""
    count = {}
    for e in range(len(els.x_centers)):
        for p in ((float(els.x1[e]), float(els.y1[e])), (float(els.x2[e]), float(els.y2[e]))):
            count[p] = count.get(p, 0) + 1
    return np.array([p for p, c in count.items() if c == 1], float).reshape(-1, 2)
