"""Shared harness for the independent verification of the curved-fault rows (notes/curved_faults_verification.md).

Everything here is independent of the branch's own tests: references come from

- an edge-dislocation integral on the EXACT smooth curve: a displacement discontinuity S(s) on a closed curve (or one
  that vanishes at its ends) has the stress of a dislocation density b = dS_global/ds (Volterra). Off the curve the
  integrand is smooth; on the curve the principal value is taken with the periodic trapezoid rule on nodes
  symmetric about the target point (the odd 1/(theta - theta0) part cancels pairwise, the rest is smooth and
  periodic, so the rule is spectral). The sign convention against bemcs is calibrated once on a single straight
  element with constant slip (`calibrate`), where bemcs is exact;
- closed forms (Lame for a uniformly opening circle, Kirsch / Inglis for holes, the Eshelby-type circular
  inhomogeneity), derived here, not imported from the test suite.
"""

import os
import sys
import warnings

import numpy as np

import bemcs
import bemcs.bemAssembly as GF

NU = 0.25
MU = 1.0
D_DISL = MU / (2 * np.pi * (1 - NU))


# ----------------------------------------------------------------------------------------------------------------
# meshes
# ----------------------------------------------------------------------------------------------------------------

def els_from_points(pts):
    els = bemcs.initialize_els()
    els.x1, els.y1, els.x2, els.y2 = pts[:-1, 0], pts[:-1, 1], pts[1:, 0], pts[1:, 1]
    bemcs.standardize_els_geometry(els, reorder=False)
    return els


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


class Curve:
    """Closed smooth curve x(theta), theta in [0, 2 pi), traversed clockwise so that bemcs normals point out
    (as the branch's circle). Arc length and curvature by FFT on a fine grid."""

    def __init__(self, fx, fy, n_fine=2 ** 14):
        self.fx, self.fy = fx, fy
        th = 2 * np.pi * np.arange(n_fine) / n_fine
        x, y = fx(th), fy(th)
        k = np.fft.fftfreq(n_fine, 1.0 / n_fine)
        dx = np.real(np.fft.ifft(1j * k * np.fft.fft(x)))
        dy = np.real(np.fft.ifft(1j * k * np.fft.fft(y)))
        sp = np.hypot(dx, dy)
        ddx = np.real(np.fft.ifft(-(k ** 2) * np.fft.fft(x)))
        ddy = np.real(np.fft.ifft(-(k ** 2) * np.fft.fft(y)))
        self.th_f, self.speed_f = th, sp
        self.kappa_f = (dx * ddy - dy * ddx) / sp ** 3  # signed (negative for clockwise)
        # cumulative arc length (spectral integral of the speed)
        c = np.fft.fft(sp)
        L = np.real(c[0]) / n_fine * 2 * np.pi
        kk = k.copy()
        kk[0] = 1
        integ = np.fft.ifft(np.where(k == 0, 0, c / (1j * kk)))
        s = np.real(integ) + np.real(c[0]) / n_fine * th
        self.s_f = s - s[0]
        self.L = L

    def theta_of_s(self, s):
        s = np.mod(s, self.L)
        return np.interp(s, np.r_[self.s_f, self.L], np.r_[self.th_f, 2 * np.pi])

    def kappa_max(self):
        return np.abs(self.kappa_f).max()

    def kappa_at(self, th):
        return np.interp(np.mod(th, 2 * np.pi), np.r_[self.th_f, 2 * np.pi], np.r_[self.kappa_f, self.kappa_f[0]])

    def points(self, th):
        return np.c_[self.fx(th), self.fy(th)]

    def tangent(self, th, eps=1e-5):
        d = self.points(th + eps) - self.points(th - eps)
        return d / np.hypot(d[:, 0], d[:, 1])[:, None]


def circle(R=1.0):
    return Curve(lambda t: R * np.cos(np.pi / 2 - t), lambda t: R * np.sin(np.pi / 2 - t))


def ellipse(a, b):
    return Curve(lambda t: a * np.cos(np.pi / 2 - t), lambda t: b * np.sin(np.pi / 2 - t))


def node_params(curve, N, kind="even", seed=0, amp=0.3, ratio=2.0, frac=0.5):
    """Node parameters theta_j (N + 1, closed) for N elements.

    even: even in arc length; param: even in theta; jitter: even in arc length, nodes moved by +-amp h;
    graded: smooth density 1 + g cos (length ratio `ratio` max / min around the loop); step: an abrupt
    refinement, elements on a fraction `frac` of the loop `ratio` times shorter; alt: alternating lengths h, ratio h.
    """
    L = curve.L
    if kind == "param":
        return 2 * np.pi * np.arange(N + 1) / N
    if kind == "even":
        w = np.ones(N)
    elif kind == "jitter":
        u = np.arange(N + 1, dtype=float)
        u[1:-1] += np.random.default_rng(seed).uniform(-amp, amp, N - 1)
        w = np.diff(u)
    elif kind == "graded":
        g = (ratio - 1) / (ratio + 1)
        w = 1 + g * np.cos(2 * np.pi * (np.arange(N) + 0.5) / N)
    elif kind == "step":
        nf = int(round(N * frac))  # fine elements
        # lengths: fine h_f on nf elements, coarse ratio h_f on the rest
        w = np.r_[np.ones(nf), ratio * np.ones(N - nf)]
    elif kind == "alt":
        w = np.where(np.arange(N) % 2 == 0, 1.0, ratio)
    else:
        raise ValueError(kind)
    s = L * np.r_[0, np.cumsum(w)] / w.sum()
    return curve.theta_of_s(s) if kind != "param" else None


def polygon(curve, th):
    pts = curve.points(th)
    pts[-1] = pts[0]
    return pts


# ----------------------------------------------------------------------------------------------------------------
# prescribed slip on a curve: S(theta) given in the curve's own (t, n) frame
# ----------------------------------------------------------------------------------------------------------------

def slip_global(curve, slip_tn, th):
    """Global slip vector of the curve slip (St, Sn)(theta) at parameters th (tangent along increasing theta,
    normal = the bemcs normal (-t_y, t_x), outward on a clockwise loop)."""
    t = curve.tangent(th)
    n = np.c_[-t[:, 1], t[:, 0]]
    St, Sn = slip_tn(th)
    return St[:, None] * t + Sn[:, None] * n


def mid_params(curve, th):
    """Arc-length midpoint parameter of each element's arc."""
    s = np.interp(np.mod(th, 2 * np.pi), np.r_[curve.th_f, 2 * np.pi], np.r_[curve.s_f, curve.L])
    s[-1] = curve.L if s[-1] < s[-2] else s[-1]
    s = np.unwrap(s * 2 * np.pi / curve.L) * curve.L / (2 * np.pi)
    return curve.theta_of_s(0.5 * (s[:-1] + s[1:]))


def plain_values(curve, slip_tn, els, th):
    """bc values: the curve slip at the arc midpoint, rotated into each chord's (t, n) frame."""
    tm = mid_params(curve, th)
    S = slip_global(curve, slip_tn, tm)
    return np.c_[S[:, 0] * els.x_shears + S[:, 1] * els.y_shears, S[:, 0] * els.x_normals + S[:, 1] * els.y_normals]


def fault_mesh(els, values, frame, basis="hat", **kw):
    n = len(els.x1)
    return bemcs.Mesh(els, bc_type=np.full((n, 2), "s"), bc_value=values, mu_minus=MU, mu_plus=MU,
                      basis={"slip": basis}, slip_gradient_frame=frame, **kw)


# ----------------------------------------------------------------------------------------------------------------
# bemcs readouts
# ----------------------------------------------------------------------------------------------------------------

def stress_at(mesh, x, X, Y, **kw):
    f = bemcs.evaluate_fields(mesh, x, X, Y, geometry="planestrain", mu=MU, nu=NU, **kw)
    return f


GAUSS8 = np.polynomial.legendre.leggauss(8)


def tractions(mesh, x, sel=None, mode="point", off=1e-7, side=-1):
    """Local (shear, normal) traction on elements sel, just off the side face: at the chord centre ("point") or the
    8-point Gauss mean over the element ("mean")."""
    e = mesh.els
    sel = np.arange(len(e.x1)) if sel is None else sel
    nx, ny, sx, sy = e.x_normals[sel], e.y_normals[sel], e.x_shears[sel], e.y_shears[sel]
    q, w = (np.zeros(1), np.full(1, 2.0)) if mode == "point" else GAUSS8
    w = w / 2
    hl = e.half_lengths[sel]
    X = e.x_centers[sel][:, None] + hl[:, None] * q[None] * sx[:, None] + side * off * nx[:, None]
    Y = e.y_centers[sel][:, None] + hl[:, None] * q[None] * sy[:, None] + side * off * ny[:, None]
    f = stress_at(mesh, x, X.ravel(), Y.ravel())
    sxx, syy, sxy = (f[k].reshape(X.shape) for k in ("sxx", "syy", "sxy"))
    tx = sxx * nx[:, None] + sxy * ny[:, None]
    ty = sxy * nx[:, None] + syy * ny[:, None]
    tau = (tx * sx[:, None] + ty * sy[:, None]) @ w
    sig = (tx * nx[:, None] + ty * ny[:, None]) @ w
    return tau, sig


def solve(mesh, **kw):
    return quiet(bemcs.solve, mesh, geometry="planestrain", mu=MU, nu=NU, **kw)


# ----------------------------------------------------------------------------------------------------------------
# independent reference: edge-dislocation integral
# ----------------------------------------------------------------------------------------------------------------

def disl_stress(dx, dy, bx, by):
    """Stress at offset (dx, dy) from an edge dislocation with Burgers vector (bx, by), plane strain, unit mu."""
    r2 = dx * dx + dy * dy
    r4 = r2 * r2
    sxx = D_DISL * (-bx * dy * (3 * dx * dx + dy * dy) + by * dx * (dx * dx - dy * dy)) / r4
    syy = D_DISL * (bx * dy * (dx * dx - dy * dy) + by * dx * (dx * dx + 3 * dy * dy)) / r4
    sxy = D_DISL * (bx * dx * (dx * dx - dy * dy) + by * dy * (dx * dx - dy * dy)) / r4
    return sxx, syy, sxy


SIGN = None  # set by calibrate(): sigma = SIGN * integral(disl_stress(x - xi, dS/ds))


def calibrate(verbose=False):
    """Fix the sign convention with ONE straight element of constant slip (exact in bemcs): it is the pair of
    dislocations +S at x1 and -S at x2 (times SIGN). Checks shear and opening on an inclined element."""
    global SIGN
    els = els_from_points(np.array([[-0.3, 0.1], [0.5, 0.7]]))
    mesh = bemcs.Mesh(els, bc_type=[["s", "s"]], bc_value=[[0.0, 0.0]], mu_minus=MU, mu_plus=MU,
                      basis={"slip": "quadratic"})
    M, _ = GF.slip_node_matrices(els, geometry="planestrain", reference="global")
    rng = np.random.default_rng(0)
    X, Y = rng.uniform(-2, 2, 40), rng.uniform(-2, 2, 40)
    errs = []
    for S in ((1.0, 0.0), (0.0, 1.0), (0.3, -0.7)):
        coef = np.linalg.solve(M, np.tile(S, 3))
        f = stress_at(mesh, coef, X, Y, completion=False)
        a = disl_stress(X - els.x1[0], Y - els.y1[0], *S)
        b = disl_stress(X - els.x2[0], Y - els.y2[0], *S)
        ref = [a[i] - b[i] for i in range(3)]
        num = np.r_[f["sxx"], f["syy"], f["sxy"]]
        rr = np.r_[ref[0], ref[1], ref[2]]
        s = (num @ rr) / (rr @ rr)
        errs.append((s, np.abs(num - s * rr).max() / np.abs(num).max()))
    SIGN = float(np.sign(errs[0][0]))
    if verbose:
        print("calibration (scale, rel misfit):", errs)
    assert all(abs(abs(s) - 1) < 1e-8 and m < 1e-8 and np.sign(s) == SIGN for s, m in errs), errs
    return errs


class Reference:
    """Stress of slip (St, Sn)(theta) on the exact closed curve, by the dislocation integral."""

    def __init__(self, curve, slip_tn, n=2 ** 13):
        if SIGN is None:
            calibrate()
        self.curve, self.slip_tn, self.n = curve, slip_tn, n

    def _density(self, th):
        # dS_global/dtheta by FFT of S_global on the periodic grid th0 + j dth (th must be such a grid)
        S = slip_global(self.curve, self.slip_tn, th)
        k = np.fft.fftfreq(len(th), 1.0 / len(th))
        return np.c_[np.real(np.fft.ifft(1j * k * np.fft.fft(S[:, 0]))),
                     np.real(np.fft.ifft(1j * k * np.fft.fft(S[:, 1])))]

    def stress_off(self, X, Y, n=None):
        """Stress at points off the curve (sxx, syy, sxy)."""
        n = n or self.n
        th = 2 * np.pi * np.arange(n) / n
        xi = self.curve.points(th)
        b = self._density(th) * (2 * np.pi / n)
        X, Y = np.atleast_1d(X).astype(float), np.atleast_1d(Y).astype(float)
        out = np.zeros((3, len(X)))
        for i in range(0, len(X), 64):
            dx = X[i:i + 64, None] - xi[None, :, 0]
            dy = Y[i:i + 64, None] - xi[None, :, 1]
            s = disl_stress(dx, dy, b[None, :, 0], b[None, :, 1])
            out[:, i:i + 64] = [SIGN * c.sum(axis=1) for c in s]
        return out

    def traction_on(self, th0, n=None):
        """Local (shear, normal) traction on the curve at parameters th0 (principal value; normal = bemcs normal)."""
        n = n or self.n
        th0 = np.atleast_1d(th0)
        tau, sig = np.zeros(len(th0)), np.zeros(len(th0))
        t0 = self.curve.tangent(th0)
        n0 = np.c_[-t0[:, 1], t0[:, 0]]
        x0 = self.curve.points(th0)
        for i, a in enumerate(th0):
            th = a + 2 * np.pi * (np.arange(n) + 0.5) / n
            xi = self.curve.points(th)
            b = self._density(th) * (2 * np.pi / n)
            s = disl_stress(x0[i, 0] - xi[:, 0], x0[i, 1] - xi[:, 1], b[:, 0], b[:, 1])
            sxx, syy, sxy = (SIGN * c.sum() for c in s)
            tx = sxx * n0[i, 0] + sxy * n0[i, 1]
            ty = sxy * n0[i, 0] + syy * n0[i, 1]
            tau[i] = tx * t0[i, 0] + ty * t0[i, 1]
            sig[i] = tx * n0[i, 0] + ty * n0[i, 1]
        return tau, sig


def rel(a, b, scale=None):
    scale = np.abs(b).max() if scale is None else scale
    return np.abs(a - b).max() / scale


def order(errs, hs):
    errs, hs = np.asarray(errs, float), np.asarray(hs, float)
    return np.log(errs[:-1] / errs[1:]) / np.log(hs[:-1] / hs[1:])


HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)
