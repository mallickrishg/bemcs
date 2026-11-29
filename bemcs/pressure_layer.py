"""Pressure-layer kernels (viscoelastic_theory.md sections 3.3 and 3.7), plane strain.

In a viscous region the incompressible viscous flow acts on the reference medium as the body force
mu0 grad P, with P the harmonic pressure-relaxation field. Green's identity turns its displacement into
layers on the surfaces where P jumps:

    u_i(x) = mu0 * sum over surfaces of integral ( [P] dH_i/dn' - H_i [dP/dn'] ) dS',
    H_i = c r_i ln r,  c = (1 - 2 nu) / (8 pi mu0 (1 - nu)),  r = x - x',

with [.] the jump from the -n to the +n side. The two densities, [P] (double layer) and [dP/dn] (single
layer), sit on the element ramps (w + s)/2w and (w - s)/2w, so they can be carried by trapezoids like the
force (section 3.7: singularity-free bases). The element integrals are closed form (`_local_forms`,
generated with sympy from elementary primitives and checked against quadrature).
"""

import numpy as np

def _local_forms(x, y, w):
    """Generated (sympy): the element integrals of the pressure-layer kernels in the local
    frame for the densities 1 (a) and s (b) on [-w, w]: a dict name -> (value_a, value_b)."""
    log, atan = np.log, np.arctan
    q0 = 2*w
    q1 = q0*x
    q2 = w**2
    q3 = x**2
    q4 = y**2
    q5 = q2 + q3 + q4
    q6 = -q1 + q5
    q7 = log(q6)
    q8 = (1/2)*q7
    q9 = q8*y
    q10 = q1 + q5
    q11 = log(q10)
    q12 = (1/2)*q11
    q13 = q12*y
    q14 = q0*y
    q15 = 1/y
    q16 = q15*w
    q17 = q15*x
    q18 = atan(q16 + q17)
    q19 = q18*q4
    q20 = atan(q16 - q17)
    q21 = q20*q4
    q22 = q9*x
    q23 = q13*x
    q24 = -q14 + q19 + q21 - q22 + q23
    q25 = w*x
    q26 = 4*q25
    q27 = 2*q2
    q28 = 2*q3
    q29 = q27 + q28 + 2*q4
    q30 = 1/(-q26 + q29)
    q31 = 1/(q26 + q29)
    q32 = x*y
    q33 = q1*y
    q34 = 1/q4
    q35 = q1*q34
    q36 = q2*q34
    q37 = q3*q34
    q38 = q36 + q37 + 1
    q39 = 1/(q35 + q38)
    q40 = 1/(-q35 + q38)
    q41 = q40*y
    q42 = q28*q31
    q43 = q13 - q9
    q44 = -q28*q30*y + q39*y - q41 + q42*y + q43
    q45 = 1/q10
    q46 = q4*q45
    q47 = 1/q6
    q48 = q12 - q4*q47 + q46 - 1/2*q7
    q49 = 2*q16*x
    q50 = q15*q2 + q15*q3 + y
    q51 = 1/(-q49 + q50)
    q52 = q51*w
    q53 = q52*y
    q54 = 1/(q49 + q50)
    q55 = q54*w
    q56 = q55*y
    q57 = q54*x
    q58 = q57*y
    q59 = q51*x
    q60 = q59*y
    q61 = q8*x
    q62 = 2*q18
    q63 = q62*y
    q64 = 2*q20
    q65 = q64*y
    q66 = q12*x
    q67 = q4*q47
    q68 = q67*x
    q69 = q46*x
    q70 = q61 - q63 - q65 - q66 + q68 - q69
    q71 = q12*w - q61 + q66 + q8*w
    q72 = -q0 + q63 + q65 + q71
    q73 = (3/4)*q4
    q74 = q11*q73
    q75 = q7*q73
    q76 = q63*x
    q77 = q65*x
    q78 = (1/4)*q3
    q79 = q7*q78
    q80 = -q79
    q81 = q11*q78
    q82 = -q25 + q80 + q81
    q83 = (1/4)*q2
    q84 = q11*q83
    q85 = q7*q83
    q86 = -q84 + q85
    q87 = q27*q31
    q88 = q26*q30
    q89 = q26*q31
    q90 = x**3
    q91 = q30*q90
    q92 = q31*q90
    q93 = q2*x
    q94 = q3*w
    q95 = 3*q4
    q96 = q30*q95
    q97 = q31*q95
    q98 = w**3
    q99 = q30*q98
    q100 = q31*q98
    q101 = q100 + q99
    q102 = w*y
    q103 = y**3
    q104 = q2*y
    q105 = q3*y
    q106 = q103 + q104 + q105
    q107 = 1/(q106 - q33)
    q108 = q4*w
    q109 = 1/(q106 + q33)
    q110 = q4*x
    q111 = q103*q30
    q112 = q103*q31
    q113 = (3/2)*y
    q114 = q25*q51
    q115 = q25*q54
    q116 = q105*q30
    q117 = q3*q4
    q118 = q105*q31
    q119 = q25*q4
    q120 = q104*q31
    q121 = q104*q30
    q122 = q120 - q121
    q123 = q84 - q85
    q124 = (1/4)*q4
    q125 = q11*q124 - q124*q7
    q126 = (1/6)*q98
    q127 = 3*q2
    q128 = q127*x
    q129 = 3*q3
    q130 = q129*w
    q131 = x**4
    q132 = 6*q25
    q133 = q132*q34
    q134 = 3*q36 + 3*q37 + 3
    q135 = 1/(q133 + q134)
    q136 = 1/(-q133 + q134)
    q137 = w**4
    q138 = 12*q25
    q139 = 6*q2 + 6*q3 + 6*q4
    q140 = 1/(q138 + q139)
    q141 = 2*q140
    q142 = 1/(-q138 + q139)
    q143 = 2*q142
    q144 = q117*q30
    q145 = 12*q2*q3
    q146 = 8*q142
    q147 = q90*w
    q148 = 8*q140
    q149 = q98*x
    q150 = q127*q3
    q151 = 3*w
    q152 = q25*y
    q153 = q111*x
    q154 = q127 + q129 + q95
    q155 = 1/(-q132 + q154)
    q156 = 1/(q132 + q154)
    q157 = q156*y
    q158 = q112*x
    q159 = q121*x
    q160 = q120*x
    q161 = q105*q151
    q162 = -q19 - q21 + q22 - q23 - q31*q90*y + q91*y
    q163 = (1/4)*q103
    q164 = (1/4)*q104
    q165 = (1/4)*q105
    q166 = y**4
    return {
        'dHx': (-q13 + q9, -q24),
        'dHx_x': (-q14*q30 - q14*q31 + 2*q30*x*y - 2*q31*q32, -q30*q33 - q31*q33 - q44),
        'dHx_y': (-q48, q0 + q53 + q56 + q58 - q60 + q70),
        'dHy': (-q72, q74 - q75 - q76 - q77 - q82 - q86),
        'dHy_x': (2*q2*q30 + 2*q3*q30 - q39 + q40 - q42 - q48 - q87 - q88 - q89, q101 - q30*q93 - q30*q94 + q31*q93 - q31*q94 - q39*x + q40*x + q70 + q91 - q92 + q96*w - q96*x + q97*w + q97*x + w),
        'dHy_y': (-q102*q45 - q102*q47 + q107*q108 - q107*q110 + q108*q109 + q109*q110 - q32*q45 + q32*q47 + q52 + q55 + q57 - q59 - q62 - q64, -q107*q117 + q107*q119 + q109*q117 + q109*q119 + q11*q113 - 3*q111 + 3*q112 - q113*q7 + q114 + q115 + q116 - q118 + q122 - q3*q51 + q3*q54 - q62*x - q64*x),
        'Hx': (q12*q25 + q123 + q125 + q25*q8 + q82, (1/3)*q103*q18 + (1/3)*q103*q20 - 2/3*q108 - q11*q126 + (1/4)*q11*q4*x + (1/12)*q11*q90 - 1/4*q110*q7 - q126*q7 + (1/4)*q2*q7*x - 1/12*q7*q90 - q84*x - 1/3*q94 + (2/9)*q98),
        'Hx_x': (q101 + q108*q30 + q108*q31 - q110*q30 + q110*q31 - q128*q30 + q128*q31 + q130*q30 + q130*q31 + q71 - q91 + q92 - w, q100*x + q117*q31 + q119*q30 + q119*q31 + q125 - q131*q141 + q131*q143 - q131*q30 + q131*q31 + q135*q4 - q136*q4 - q137*q141 + q137*q143 - q140*q145 + q142*q145 - q144 - q146*q147 - q146*q149 - q147*q148 - q148*q149 - q150*q30 + q150*q31 + q151*q91 + q151*q92 - 2/3*q25 + q80 + q81 + q86 + q99*x),
        'Hx_y': (-q111 + q112 - q116 + q118 + q122 + q152*q45 + q152*q47 + q43, -q102*q135 - q102*q136 - 4/3*q102 - 3*q104*q156*x - q135*q32 + q136*x*y - q153 - q155*q161 + 3*q155*q2*x*y + q155*q90*y - q155*q98*y - q156*q161 - q157*q90 - q157*q98 + q158 - q159 + q160 - q162 + q3*q45*w*y + q3*q47*w*y),
        'Hy': (q102*q12 + q102*q8 + q24, -q11*q163 - q11*q164 + q11*q165 - q152 + q163*q7 + q164*q7 - q165*q7 + q19*x + q21*x),
        'Hy_x': (-q27*q30*y + q44 + q87*y + q88*y + q89*y, -q100*y - q102 - q111*w - q112*w + q153 - q158 + q159 - q160 - q162 + q3*q30*w*y + q3*q31*w*y + q39*x*y - q41*x - q99*y),
        'Hy_y': (q46*w - q53 - q56 - q58 + q60 + q67*w - q68 + q69 + q72, -q105*q54 - q114*y - q115*y - q123 - q144 + q166*q30 - q166*q31 + q2*q30*q4 - q2*q31*q4 - q25 + q3*q31*q4 + q3*q51*y - q74 + q75 + q76 + q77 - q79 + q81),
    }


def element_kernels_pressure(x_obs, y_obs, els, *, mu, nu):
    """Displacement and stress of unit pressure-layer densities on every element, global frame.

    Returns U (n_obs, 2 n_els, 2, 2) = [ux, uy] x [double ([P]), single ([dP/dn])] and S (n_obs, 2 n_els, 3, 2)
    = [sxx, syy, sxy] x [double, single], with source column 2 e + j for ramp j of element e (ramp 0 is 1 at
    the end x2, ramp 1 at x1, as for linear force elements). The stresses are those of the reference medium
    (mu, nu) for the displacement field: lambda tr(grad u) I + mu (grad u + grad u^T).
    """
    xo, yo = np.asarray(x_obs, float).ravel(), np.asarray(y_obs, float).ravel()
    n = len(els.x_centers)
    c = (1 - 2 * nu) / (8 * np.pi * mu * (1 - nu))
    lam = 2 * mu * nu / (1 - 2 * nu)
    U = np.zeros((xo.size, 2 * n, 2, 2))
    S = np.zeros((xo.size, 2 * n, 3, 2))
    for e in range(n):
        cs, sn = np.cos(els.angles[e]), np.sin(els.angles[e])
        w = els.half_lengths[e]
        dx, dy = xo - els.x_centers[e], yo - els.y_centers[e]
        xl, yl = cs * dx + sn * dy, -sn * dx + cs * dy
        tiny = 1e-14 * w
        yl = np.where(np.abs(yl) < tiny, np.where(yl < 0, -tiny, tiny), yl)
        F = _local_forms(xl, yl, w)
        for j, (ca, cb) in enumerate(((0.5, 0.5 / w), (0.5, -0.5 / w))):  # ramp 0 = (w+s)/2w, ramp 1 = (w-s)/2w
            for k, (pre, sgn) in enumerate((("dH", 1.0), ("H", -1.0))):
                f = {q: ca * F[pre + q][0] + cb * F[pre + q][1] for q in ("x", "x_x", "x_y", "y", "y_x", "y_y")}
                ul = sgn * mu * c * np.stack([f["x"], f["y"]])
                Gl = sgn * mu * c * np.array([[f["x_x"], f["x_y"]], [f["y_x"], f["y_y"]]])  # d u_i / d x_j (local)
                R = np.array([[cs, -sn], [sn, cs]])
                u = R @ ul
                G = np.einsum("ia,abn,jb->ijn", R, Gl, R)
                th = G[0, 0] + G[1, 1]
                U[:, 2 * e + j, :, k] = u.T
                S[:, 2 * e + j, 0, k] = lam * th + 2 * mu * G[0, 0]
                S[:, 2 * e + j, 1, k] = lam * th + 2 * mu * G[1, 1]
                S[:, 2 * e + j, 2, k] = mu * (G[0, 1] + G[1, 0])
    return U, S


# ----------------------------------------------------------------------------
# scalar Laplace layers and the Dirichlet-to-Neumann map of a viscous zone
# ----------------------------------------------------------------------------


def laplace_element_integrals(x_obs, y_obs, els):
    """Scalar single and double layer of the linear ramps on every element: SL[o, 2e + j] = integral of
    ramp_j G, DL[o, 2e + j] = integral of ramp_j dG/dn' (element normal n'), G = -ln r / (2 pi)."""
    xo, yo = np.asarray(x_obs, float).ravel(), np.asarray(y_obs, float).ravel()
    n = len(els.x_centers)
    SL, DL = np.zeros((xo.size, 2 * n)), np.zeros((xo.size, 2 * n))
    for e in range(n):
        cs, sn = np.cos(els.angles[e]), np.sin(els.angles[e])
        w = els.half_lengths[e]
        dx, dy = xo - els.x_centers[e], yo - els.y_centers[e]
        x, y = cs * dx + sn * dy, -sn * dx + cs * dy
        tiny = 1e-14 * w
        y = np.where(np.abs(y) < tiny, np.where(y < 0, -tiny, tiny), y)

        def prim(t):  # integrals in t = x - s of ln r, t ln r, 1/r^2 * y, t/r^2
            r2 = t * t + y * y
            lnr = 0.5 * np.log(r2)
            at = np.arctan(t / y)
            return t * lnr - t + y * at, r2 / 2 * lnr - t * t / 4, at, lnr  # A, B, y*D, E
        hi, lo = prim(x + w), prim(x - w)
        A, B, yD, E = (h - l for h, l in zip(hi, lo))
        for j, (ca, cb) in enumerate(((0.5, 0.5 / w), (0.5, -0.5 / w))):  # density ca + cb s = (ca + cb x) - cb t
            al, be = ca + cb * x, cb
            SL[:, 2 * e + j] = -(al * A - be * B) / (2 * np.pi)
            DL[:, 2 * e + j] = (al * yD - be * y * E) / (2 * np.pi)  # dG/dn' = r_y / (2 pi r^2)
    return SL, DL


def dtn(els, sides, Qp, Qq, x_in, y_in, closed=False):
    """Dirichlet-to-Neumann map of a harmonic field P in a zone bounded by elements `els` (the zone on side
    `sides[e]` of element e: -1 or +1). Qp (2 n_els, n_pts) gives the ramp values of P on the elements from
    its values at n_pts points; Qq (2 n_els, n_pts) the ramp values of q = dP/dn_out from n_pts unknowns,
    and it must be injective (piecewise constant per element, or trapezoids: an averaging of point values
    to nodes cannot see a checkerboard, which makes the first-kind equation singular). (x_in, y_in) are the
    points moved just inside the zone. Green's identity at the inner points, P = int G q - int P dG/dn_out
    (n_out out of the zone), gives the unknowns: returns D (n_pts, n_pts), q = D P.

    A bounded (`closed`) zone adds the compatibility row: the integral of q over its boundary is zero. It also
    removes the degenerate single layer of a boundary of logarithmic capacity 1 (a unit circle), where a
    constant density has no potential inside. An unbounded zone is truncated at the ends of its boundary."""
    SL, DL = laplace_element_integrals(x_in, y_in, els)
    s = np.repeat(-np.asarray(sides, float), 2)  # n_out = -side * n
    A = SL @ Qq
    Bm = np.eye(Qp.shape[1]) + (DL * s[None, :]) @ Qp
    if closed:
        wq = np.repeat(np.asarray(els.lengths, float) / 2, 2) @ Qq  # integral of q
        scale = np.abs(A).max() / max(np.abs(wq).max(), 1e-300)
        A = np.vstack([A, scale * wq])
        Bm = np.vstack([Bm, np.zeros((1, Bm.shape[1]))])
        return np.linalg.lstsq(A, Bm, rcond=None)[0]
    return np.linalg.solve(A, Bm)
