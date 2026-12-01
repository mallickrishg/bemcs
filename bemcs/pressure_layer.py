"""Pressure-layer kernels (notes/viscoelastic_theory.md sections 3.3, 3.5b and 3.7), plane strain.

In a viscous region the incompressible viscous flow acts on the reference medium as the body force
mu0 grad P, with P the harmonic pressure-relaxation field. Green's identity turns its displacement into
layers on the surfaces where P jumps:

    u_i(x) = mu0 * sum over surfaces of integral ( [P] dH_i/dn' - H_i [dP/dn'] ) dS',
    H_i = c r_i ln r,  c = (1 - 2 nu) / (8 pi mu0 (1 - nu)),  r = x - x',

with [.] the jump from the -n to the +n side.

The operator uses quadratic elements (`element_kernels_pressure_q`, `laplace_q`, `element_kernels_line_force_q`):
continuous piecewise-quadratic densities, every kernel a combination of closed-form element moments
(`_pressure_moments`, Gauss-Legendre in the far field). The boundary traces of P and dP/dn come from the pressure
samples through `run_trace` and the two-point Dirichlet-to-Neumann map `dtn_two_point` (note 3.5b).
`element_kernels_pressure` and `laplace_element_integrals` are the linear-ramp forms (`_local_forms`): the first is
kept as an independent check, the second serves self-gravity.

The quadratic-element functions take `use_numba` (None, the default: numba when installed unless BEMCS_NUMBA=0; False:
plain numpy, the reference). Both paths evaluate the same generated expressions (`_prim`/`_kern` on arrays,
`_prim_s`/`_kern_s` on scalars) and agree to rounding.
"""

import math

import numpy as np

from .bemAssembly import _check_numba, njit, prange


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


# ----------------------------------------------------------------------------
# quadratic elements (section 3.7): closed-form element moments, continuous piecewise-quadratic densities
# ----------------------------------------------------------------------------
#
# Every kernel below is a combination of the element moments G_k[phi] = int s^k phi(x - s, y) ds (k = 0, 1, 2;
# phi = ln r, t ln r, y ln r and their derivatives to second order), closed form near the element
# (`_pressure_moments`, endpoint-factored: no cancellation as a point approaches a node) and 16-point
# Gauss-Legendre of the same analytic integrands beyond NEAR half-lengths, where the closed forms lose digits by
# cancelling two large primitives (1e-6 at R/w ~ 600) and the integrand is smooth (rule error ~ (w/R)^32).
# Densities are quadratic on each element with nodal values at (x1, midpoint, x2); shared node values make them
# continuous, so the double layer (a line-force-like 1/r stress kernel) has no node singularity, and the single
# layer (stress kernel bounded for any density) has none either.

from . import _pressure_moments as _pm

_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)
NEAR = 4.0


def moments(x, y, w, use_numba=None):
    """Element moments in the local frame (element on [-w, w] of the x axis): dict 'F k op' -> array, F in
    {L, X, Y}, k in {0, 1, 2}, op in {'', _x, _y, _xx, _xy, _yy}."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    if _check_numba(use_numba):
        Mv = _moments_numba(np.ascontiguousarray(x.ravel()), np.ascontiguousarray(y.ravel()), float(w), _GL_X, _GL_W)
        return {k: Mv[:, i].reshape(x.shape) for i, k in enumerate(_pm.PRIM_KEYS)}
    out = {}
    near = np.hypot(x, y) < NEAR * w
    if near.any():
        xn, yn = x[near], y[near]
        a, b = _pm._prim(xn + w, yn, xn), _pm._prim(xn - w, yn, xn)
        for k in a:
            out.setdefault(k, np.zeros(x.shape))[near] = a[k] - b[k]
    far = ~near
    if far.any():
        xf, yf = x[far][:, None], y[far][:, None]
        s = w * _GL_X[None, :]
        wt = (w * _GL_W)[None, :]
        K = _pm._kern(xf - s, yf)
        for fam_op, v in K.items():
            v = np.broadcast_to(v, (len(xf), 16))
            for k in range(3):
                out.setdefault(f"{fam_op[0]}{k}{fam_op[1:]}", np.zeros(x.shape))[far] = (v * s ** k * wt).sum(1)
    return out


def _shape(w):
    """Quadratic shape functions on [-w, w] with nodes x1 (s = -w), midpoint, x2 (s = w): rows = [1, s, s^2]
    coefficients."""
    return np.array([[0.0, -0.5 / w, 0.5 / w ** 2], [1.0, 0.0, -1.0 / w ** 2], [0.0, 0.5 / w, 0.5 / w ** 2]])


def _frames(xo, yo, els, e):
    cs, sn = np.cos(els.angles[e]), np.sin(els.angles[e])
    w = els.half_lengths[e]
    dx, dy = xo - els.x_centers[e], yo - els.y_centers[e]
    xl, yl = cs * dx + sn * dy, -sn * dx + cs * dy
    tiny = 1e-14 * w
    yl = np.where(np.abs(yl) < tiny, np.where(yl < 0, -tiny, tiny), yl)
    M = moments(xl, yl, w, use_numba=False)
    A = _shape(w)
    R = np.array([[cs, -sn], [sn, cs]])
    return M, A, R


def _node_moment(M, A, j):
    return lambda key: sum(A[j, k] * M[key[0] + str(k) + key[1:]] for k in range(3))  # noqa: E731


def _strain_to_stress(G, mu, lam):
    th = G[0, 0] + G[1, 1]
    return lam * th + 2 * mu * G[0, 0], lam * th + 2 * mu * G[1, 1], mu * (G[0, 1] + G[1, 0])


def element_kernels_pressure_q(x_obs, y_obs, els, *, mu, nu, use_numba=None):
    """Pressure layer on quadratic elements: U (n_obs, 3 n_els, 2, 2) = [ux, uy] x [double ([P]), single ([dP/dn])],
    S (n_obs, 3 n_els, 3, 2) = [sxx, syy, sxy] x [double, single]; column 3 e + j for node j of element e (0: x1,
    1: midpoint, 2: x2). Same layers and conventions as `element_kernels_pressure`."""
    xo, yo = np.asarray(x_obs, float).ravel(), np.asarray(y_obs, float).ravel()
    n = len(els.x_centers)
    c = (1 - 2 * nu) / (8 * np.pi * mu * (1 - nu))
    lam = 2 * mu * nu / (1 - 2 * nu)
    if _check_numba(use_numba):
        return _pressure_q_numba(xo, yo, *_geom(els), _GL_X, _GL_W, float(mu), float(c), float(lam))
    U = np.zeros((xo.size, 3 * n, 2, 2))
    S = np.zeros((xo.size, 3 * n, 3, 2))
    for e in range(n):
        M, A, R = _frames(xo, yo, els, e)
        for j in range(3):
            g = _node_moment(M, A, j)
            # double: u_i = mu c int rho d/dn' (r_i ln r) = -mu c d/dy G[phi_i]; single: u_i = -mu c G[phi_i]
            for kk, (u_keys, g_keys) in enumerate(((("X_y", "Y_y"), ("X_xy", "X_yy", "Y_xy", "Y_yy")),
                                                    (("X", "Y"), ("X_x", "X_y", "Y_x", "Y_y")))):
                ul = -mu * c * np.stack([g(u_keys[0]), g(u_keys[1])])
                gl = [g(q) for q in g_keys]
                Gl = -mu * c * np.array([[gl[0], gl[1]], [gl[2], gl[3]]])
                U[:, 3 * e + j, :, kk] = (R @ ul).T
                Gg = np.einsum("ia,abn,jb->ijn", R, Gl, R)
                S[:, 3 * e + j, 0, kk], S[:, 3 * e + j, 1, kk], S[:, 3 * e + j, 2, kk] = _strain_to_stress(Gg, mu, lam)
    return U, S


def element_kernels_line_force_q(x_obs, y_obs, els, *, mu, nu, use_numba=None):
    """Kelvin line force (plane strain, force per unit length) with quadratic density on each element:
    U (n_obs, 3 n_els, 2, 2) = [ux, uy] x [local tangential, local normal force], S (n_obs, 3 n_els, 3, 2).
    u_i = f_j [-(3 - 4 nu) ln r delta_ij + r_i r_j / r^2] / (8 pi mu (1 - nu)), from the same moments
    (r_t^2 / r^2 = d/dx(t ln r) - ln r, r_t r_n / r^2 = d/dy(t ln r), r_n^2 / r^2 = d/dy(y ln r) - ln r)."""
    xo, yo = np.asarray(x_obs, float).ravel(), np.asarray(y_obs, float).ravel()
    n = len(els.x_centers)
    cf = 1.0 / (8 * np.pi * mu * (1 - nu))
    k34 = 3 - 4 * nu
    lam = 2 * mu * nu / (1 - 2 * nu)
    if _check_numba(use_numba):
        return _line_force_q_numba(xo, yo, *_geom(els), _GL_X, _GL_W, float(mu), float(cf), float(k34), float(lam))
    U = np.zeros((xo.size, 3 * n, 2, 2))
    S = np.zeros((xo.size, 3 * n, 3, 2))
    for e in range(n):
        M, A, R = _frames(xo, yo, els, e)
        for j in range(3):
            g = _node_moment(M, A, j)
            for d, op in enumerate(("", "_x", "_y")):  # value, d/dx, d/dy of the Green tensor integrals
                Lz = g("L" + op)
                txx = g("X_x" + op) if op == "" else g("X" + ("_xx" if op == "_x" else "_xy"))
                txy = g("X_y" + op) if op == "" else g("X" + ("_xy" if op == "_x" else "_yy"))
                tyy = g("Y_y" + op) if op == "" else g("Y" + ("_xy" if op == "_x" else "_yy"))
                Gt = cf * np.array([[-k34 * Lz + txx - Lz, txy], [txy, -k34 * Lz + tyy - Lz]])  # G_ij (local)
                if d == 0:
                    G0 = Gt
                elif d == 1:
                    Gx = Gt
                else:
                    Gy = Gt
            for f in range(2):  # local force direction
                ul = G0[:, f]
                gradl = np.array([[Gx[0, f], Gy[0, f]], [Gx[1, f], Gy[1, f]]])  # d u_i / d x_j (local)
                U[:, 3 * e + j, :, f] = (R @ ul).T
                Gg = np.einsum("ia,abn,jb->ijn", R, gradl, R)
                S[:, 3 * e + j, 0, f], S[:, 3 * e + j, 1, f], S[:, 3 * e + j, 2, f] = _strain_to_stress(Gg, mu, lam)
    return U, S


def laplace_q(x_obs, y_obs, els, use_numba=None):
    """Scalar single and double layers of the quadratic shape functions: SL[o, 3 e + j] = int N_j G,
    DL[o, 3 e + j] = int N_j dG/dn' (element normal n'), G = -ln r / (2 pi)."""
    xo, yo = np.asarray(x_obs, float).ravel(), np.asarray(y_obs, float).ravel()
    if _check_numba(use_numba):
        return _laplace_q_numba(xo, yo, *_geom(els), _GL_X, _GL_W)
    n = len(els.x_centers)
    SL, DL = np.zeros((xo.size, 3 * n)), np.zeros((xo.size, 3 * n))
    for e in range(n):
        M, A, _ = _frames(xo, yo, els, e)
        for j in range(3):
            g = _node_moment(M, A, j)
            SL[:, 3 * e + j] = -g("L") / (2 * np.pi)
            DL[:, 3 * e + j] = g("L_y") / (2 * np.pi)  # dG/dn' = -d/dy' (-ln r / 2 pi) = d/dy (ln r) / (2 pi)
    return SL, DL


# ----------------------------------------------------------------------------
# numba drivers of the quadratic-element kernels: the same expressions as above, per observation point and element
# (`_prim_s`, `_kern_s`: the generated scalar forms). Index of moment 'F k op' in PRIM_KEYS: 18 F + 6 k + op, of
# integrand 'F op' in KERN_KEYS: 6 F + op (F: L, X, Y = 0, 1, 2; op: '', _x, _y, _xx, _xy, _yy = 0 ... 5).
# ----------------------------------------------------------------------------

_OPS = ("", "_x", "_y", "_xx", "_xy", "_yy")
assert _pm.PRIM_KEYS == tuple(f + str(k) + o for f in "LXY" for k in range(3) for o in _OPS)
assert _pm.KERN_KEYS == tuple(f + o for f in "LXY" for o in _OPS)
_L, _X, _Y = 0, 6, 12  # family offsets in a node-moment row g[j] (18 = 3 families x 6 ops)
_V, _DX, _DY, _DXX, _DXY, _DYY = 0, 1, 2, 3, 4, 5

_prim_s = njit(cache=True, error_model="numpy")(_pm._prim_s)
_kern_s = njit(cache=True, error_model="numpy")(_pm._kern_s)


def _geom(els):
    """Contiguous float arrays (x_centers, y_centers, cos, sin, half_lengths) for the numba drivers."""
    a = np.asarray(els.angles, float)
    return tuple(np.ascontiguousarray(v, dtype=float) for v in
                 (els.x_centers, els.y_centers, np.cos(a), np.sin(a), els.half_lengths))


@njit(cache=True, error_model="numpy")
def _moments_s(x, y, w, glx, glw, M, K):
    """M (54) = `moments` at the local point (x, y); K (18) is workspace."""
    if math.hypot(x, y) < NEAR * w:
        M[:] = 0.0
        _prim_s(x + w, y, x, 1.0, M)
        _prim_s(x - w, y, x, -1.0, M)
        return
    ng = glx.size
    acc = np.zeros((54, ng))
    for q in range(ng):
        s = w * glx[q]
        wt = w * glw[q]
        sk = (1.0, s, s * s)
        _kern_s(x - s, y, K)
        for f in range(3):
            for op in range(6):
                v = K[6 * f + op]
                for k in range(3):
                    acc[18 * f + 6 * k + op, q] = v * sk[k] * wt
    for i in range(54):  # pairwise order of numpy's sum for 8 <= n <= 128 (8 partial sums)
        if ng >= 8:
            r = np.zeros(8)
            for m in range(8):
                r[m] = acc[i, m]
            q = 8
            while q + 8 <= ng:
                for m in range(8):
                    r[m] += acc[i, q + m]
                q += 8
            tot = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
            while q < ng:
                tot += acc[i, q]
                q += 1
        else:
            tot = 0.0
            for q in range(ng):
                tot += acc[i, q]
        M[i] = tot


@njit(parallel=True, cache=True, error_model="numpy")
def _moments_numba(x, y, w, glx, glw):
    out = np.empty((x.size, 54))
    for o in prange(x.size):
        K = np.empty(18)
        M = np.empty(54)
        _moments_s(x[o], y[o], w, glx, glw, M, K)
        out[o, :] = M
    return out


@njit(cache=True, error_model="numpy")
def _node_moments(xo, yo, xc, yc, cs, sn, w, glx, glw, M, K, g):
    """g (3, 18): node-j moments g[j, 6 F + op] = sum_k A[j, k] M['F k op'] (A = `_shape`) of the element (centre
    (xc, yc), direction (cs, sn), half-length w) at the global point (xo, yo); M, K workspace."""
    dx, dy = xo - xc, yo - yc
    xl, yl = cs * dx + sn * dy, -sn * dx + cs * dy
    tiny = 1e-14 * w
    if abs(yl) < tiny:
        yl = -tiny if yl < 0 else tiny
    _moments_s(xl, yl, w, glx, glw, M, K)
    A = ((0.0, -0.5 / w, 0.5 / w ** 2), (1.0, 0.0, -1.0 / w ** 2), (0.0, 0.5 / w, 0.5 / w ** 2))
    for j in range(3):
        Aj = A[j]
        for f in range(3):
            for op in range(6):
                acc = 0.0
                for k in range(3):
                    acc += Aj[k] * M[18 * f + 6 * k + op]
                g[j, 6 * f + op] = acc


@njit(cache=True, error_model="numpy")
def _rotate_store(U, S, o, col, kk, cs, sn, u0, u1, g00, g01, g10, g11, mu, lam):
    """Local displacement (u0, u1) and gradient g_ab -> global U[o, col, :, kk], S[o, col, :, kk] (R = [[cs, -sn],
    [sn, cs]], G = R g R^T, stress lambda tr G I + mu (G + G^T))."""
    U[o, col, 0, kk] = cs * u0 - sn * u1
    U[o, col, 1, kk] = sn * u0 + cs * u1
    h00, h01 = cs * g00 - sn * g10, cs * g01 - sn * g11  # R g
    h10, h11 = sn * g00 + cs * g10, sn * g01 + cs * g11
    G00, G01 = h00 * cs - h01 * sn, h00 * sn + h01 * cs  # (R g) R^T
    G10, G11 = h10 * cs - h11 * sn, h10 * sn + h11 * cs
    th = G00 + G11
    S[o, col, 0, kk] = lam * th + 2 * mu * G00
    S[o, col, 1, kk] = lam * th + 2 * mu * G11
    S[o, col, 2, kk] = mu * (G01 + G10)


@njit(parallel=True, cache=True, error_model="numpy")
def _pressure_q_numba(xo, yo, xc, yc, cs, sn, hw, glx, glw, mu, c, lam):
    n_obs, n = xo.size, xc.size
    U = np.zeros((n_obs, 3 * n, 2, 2))
    S = np.zeros((n_obs, 3 * n, 3, 2))
    f = -mu * c
    for o in prange(n_obs):
        M, K, g = np.empty(54), np.empty(18), np.empty((3, 18))
        for e in range(n):
            _node_moments(xo[o], yo[o], xc[e], yc[e], cs[e], sn[e], hw[e], glx, glw, M, K, g)
            for j in range(3):
                gj = g[j]
                col = 3 * e + j
                # double ([P]): u = -mu c d/dy G[phi]; single ([dP/dn]): u = -mu c G[phi]
                _rotate_store(U, S, o, col, 0, cs[e], sn[e], f * gj[_X + _DY], f * gj[_Y + _DY],
                              f * gj[_X + _DXY], f * gj[_X + _DYY], f * gj[_Y + _DXY], f * gj[_Y + _DYY], mu, lam)
                _rotate_store(U, S, o, col, 1, cs[e], sn[e], f * gj[_X + _V], f * gj[_Y + _V],
                              f * gj[_X + _DX], f * gj[_X + _DY], f * gj[_Y + _DX], f * gj[_Y + _DY], mu, lam)
    return U, S


@njit(parallel=True, cache=True, error_model="numpy")
def _line_force_q_numba(xo, yo, xc, yc, cs, sn, hw, glx, glw, mu, cf, k34, lam):
    n_obs, n = xo.size, xc.size
    U = np.zeros((n_obs, 3 * n, 2, 2))
    S = np.zeros((n_obs, 3 * n, 3, 2))
    for o in prange(n_obs):
        M, K, g = np.empty(54), np.empty(18), np.empty((3, 18))
        Gd = np.empty((3, 2, 2))  # value, d/dx, d/dy of the local Green tensor integrals
        for e in range(n):
            _node_moments(xo[o], yo[o], xc[e], yc[e], cs[e], sn[e], hw[e], glx, glw, M, K, g)
            for j in range(3):
                gj = g[j]
                for d in range(3):
                    if d == 0:
                        Lz, txx, txy, tyy = gj[_L + _V], gj[_X + _DX], gj[_X + _DY], gj[_Y + _DY]
                    elif d == 1:
                        Lz, txx, txy, tyy = gj[_L + _DX], gj[_X + _DXX], gj[_X + _DXY], gj[_Y + _DXY]
                    else:
                        Lz, txx, txy, tyy = gj[_L + _DY], gj[_X + _DXY], gj[_X + _DYY], gj[_Y + _DYY]
                    Gd[d, 0, 0] = cf * (-k34 * Lz + txx - Lz)
                    Gd[d, 0, 1] = cf * txy
                    Gd[d, 1, 0] = cf * txy
                    Gd[d, 1, 1] = cf * (-k34 * Lz + tyy - Lz)
                for fd in range(2):
                    _rotate_store(U, S, o, 3 * e + j, fd, cs[e], sn[e], Gd[0, 0, fd], Gd[0, 1, fd],
                                  Gd[1, 0, fd], Gd[2, 0, fd], Gd[1, 1, fd], Gd[2, 1, fd], mu, lam)
    return U, S


@njit(parallel=True, cache=True, error_model="numpy")
def _laplace_q_numba(xo, yo, xc, yc, cs, sn, hw, glx, glw):
    n_obs, n = xo.size, xc.size
    SL = np.zeros((n_obs, 3 * n))
    DL = np.zeros((n_obs, 3 * n))
    for o in prange(n_obs):
        M, K, g = np.empty(54), np.empty(18), np.empty((3, 18))
        for e in range(n):
            _node_moments(xo[o], yo[o], xc[e], yc[e], cs[e], sn[e], hw[e], glx, glw, M, K, g)
            for j in range(3):
                SL[o, 3 * e + j] = -g[j, _L + _V] / (2 * np.pi)
                DL[o, 3 * e + j] = g[j, _L + _DY] / (2 * np.pi)
    return SL, DL


# ----------------------------------------------------------------------------
# boundary traces of P and dP/dn from the pressure samples, and the two-point Dirichlet-to-Neumann map
# ----------------------------------------------------------------------------


def run_trace(lengths, closed, s_samp):
    """Continuous piecewise-quadratic trace along a run of elements (walk order, element lengths `lengths`) from
    values at M samples at arclengths `s_samp` (from the run's start node). Returns W (m, 3, M): the values at
    (walk-start node, midpoint, walk-end node) of each element. Each element uses the parabola through the three
    samples nearest its midpoint (fewer when the run has fewer: a line or a constant); a node shared by two
    elements takes the mean of their two parabolas there (an open run's end node, its end element's parabola).
    O(h^3) for a smooth trace; interpolatory at samples on element midpoints."""
    L = np.asarray(lengths, float)
    m, M = len(L), len(s_samp)
    sn = np.concatenate([[0.0], np.cumsum(L)])
    total = sn[-1]
    s_samp = np.asarray(s_samp, float)

    def parab(sig, at):
        d = s_samp - sig
        if closed:
            d = (d + total / 2) % total - total / 2
        idx = np.argsort(np.abs(d), kind="stable")[:min(3, M)]
        ss = sig + d[idx]
        out = np.zeros(M)
        for a, i in enumerate(idx):
            wv = 1.0
            for b in range(len(idx)):
                if b != a:
                    wv *= (at - ss[b]) / (ss[a] - ss[b])
            out[i] += wv
        return out

    W = np.zeros((m, 3, M))
    ends = [[], []]
    for k in range(m):
        mid = 0.5 * (sn[k] + sn[k + 1])
        W[k, 1] = parab(mid, mid)
        W[k, 0] = parab(mid, sn[k])
        W[k, 2] = parab(mid, sn[k + 1])
    node = np.zeros((m + 1, M))
    for k in range(m + 1):
        c = []
        if k > 0:
            c.append(W[k - 1, 2])
        if k < m:
            c.append(W[k, 0])
        if closed and k in (0, m):
            c = [W[m - 1, 2], W[0, 0]]
        node[k] = sum(c) / len(c)
    for k in range(m):
        W[k, 0], W[k, 2] = node[k], node[k + 1]
    return W


def dtn_two_point(els, sides, Rp, Rq, xs, ys, xb, yb, offsets=None, closed=True, beta=1e-2):
    """Boundary trace P_b and outward flux q = dP/dn_out of a zone from samples P_s of its harmonic P at the
    points (xs, ys) inside it. Unknowns: one P_b and one q per sample, at (xb, yb), the sample's foot on the
    boundary (moved just inside the zone). Rp, Rq (3 n_els, n_s): the quadratic nodal values of the P and q
    traces from those unknowns (`run_trace`). Green's identity P(x) = int G q - int P dG/dn_out holds exactly at
    both point sets (no Taylor shift between them)::

        samples:  SL_s Rq q - DL_s Rp P_b = P_s,      feet:  SL_b Rq q - DL_b Rp P_b - P_b = 0.

    Where two samples coincide (the samples of the two elements at a right-angle corner, each `offsets` along its
    own normal, land on the same point) or nearly so, the sample rows lose rank and q there is undetermined: the
    Taylor relation P_b - off q = P_s (off = `offsets`, the sample's distance from its foot) is added to the least
    squares with weight `beta`. It is O(h^2) wrong, so it only decides the directions the exact rows leave free:
    on an unjittered 4 x 3 box q at the corners went from O(1) (1.7, 0.92, 0.57 for h = 0.2, 0.1, 0.05) to first
    order (4.4e-2, 2.2e-2, 1.1e-2) and stays fourth order elsewhere; a circle is unchanged.
    A bounded (`closed`) zone adds the compatibility row int q = 0 (which also removes the degenerate single
    layer of a boundary of logarithmic capacity 1). Coincident faces (a fault in the zone) see only the sum of the two face fluxes:
    the split between them is not determined, and the minimum-norm solution is returned; the layer needs only
    the sum, [dP/dn]. Returns Dp, Dq (n_s, n_s): P_b = Dp P_s, q = Dq P_s."""
    sgn = np.repeat(-np.asarray(sides, float), 3)  # dG/dn_out = -side dG/dn'
    SLs, DLs = laplace_q(xs, ys, els)
    SLb, DLb = laplace_q(xb, yb, els)
    n = Rp.shape[1]
    A = np.block([[SLs @ Rq, -(DLs * sgn) @ Rp], [SLb @ Rq, -(DLb * sgn) @ Rp - np.eye(n)]])
    B = np.vstack([np.eye(n), np.zeros((n, n))])
    if offsets is not None and beta:
        A = np.vstack([A, beta * np.hstack([-np.diag(np.asarray(offsets, float)), np.eye(n)])])
        B = np.vstack([B, beta * np.eye(n)])
    if closed:
        wq = np.repeat(np.asarray(els.lengths, float), 3) * np.tile([1 / 6, 2 / 3, 1 / 6], len(els.lengths))
        row = np.concatenate([wq @ Rq, np.zeros(n)])
        A = np.vstack([A, np.abs(A).max() / max(np.abs(row).max(), 1e-300) * row])
        B = np.vstack([B, np.zeros((1, n))])
    X = np.linalg.lstsq(A, B, rcond=None)[0]
    return X[n:], X[:n]


def dtn_one_point(els, sides, Rp, Rq, xb, yb, closed=True):
    """`dtn_two_point` when the samples are on the boundary (P_b = P_s): q = Dq P_s from the identity at the feet."""
    sgn = np.repeat(-np.asarray(sides, float), 3)
    SLb, DLb = laplace_q(xb, yb, els)
    n = Rq.shape[1]
    A = SLb @ Rq
    B = np.eye(n) + (DLb * sgn) @ Rp
    if closed:
        wq = np.repeat(np.asarray(els.lengths, float), 3) * np.tile([1 / 6, 2 / 3, 1 / 6], len(els.lengths))
        row = wq @ Rq
        A = np.vstack([A, np.abs(A).max() / max(np.abs(row).max(), 1e-300) * row])
        B = np.vstack([B, np.zeros((1, n))])
    return np.linalg.lstsq(A, B, rcond=None)[0]
