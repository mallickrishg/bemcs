"""Independent reference for line-force kernels with an arbitrary (e.g. quadratic) density.

Used only by the tests (written by the verifier session for the quadratic-force work,
2026-11-30). Nothing here calls the package's kernels: the point-force solutions are
coded from the textbook formulas and integrated adaptively along the element, with
breakpoints at the foot of the observation point so that points within 1e-6 element
lengths of a node, or just off the element, are resolved.

Conventions (physical, stated explicitly so sign differences with the package show up):
- Plane strain Kelvin: body force f = F delta(x - x0) in the momentum balance
  div(sigma) + f = 0, u_i = [-(3-4nu) delta_ij ln r + x_i x_j / r^2] F_j / (8 pi mu (1-nu)).
- Antiplane: mu lap(u) + f = 0, u = -F ln r / (2 pi mu). The package's
  `laplacian_pointforce_disp` is +F ln r / (2 pi mu); `ANTIPLANE_SIGN` records the
  relation once it is measured (tests compare sign * reference).
- An element is (x_c, y_c, w, theta): centre, half-length, angle of the unit tangent
  t = (cos theta, sin theta); normal n = (-sin theta, cos theta). The local coordinate
  along the element is s in [-w, w]. Plane-strain densities are given in the local
  (t, n) frame.

Outputs: plane strain (5, n_obs) = ux, uy, sxx, syy, sxy (global frame);
antiplane (3, n_obs) = uz, sxz, syz.
"""

import numpy as np
from scipy import integrate

# ---------------------------------------------------------------------------
# point forces (physical convention)
# ---------------------------------------------------------------------------


def kelvin_point(dx, dy, fx, fy, mu, nu):
    """ux, uy, sxx, syy, sxy at offset (dx, dy) from a plane-strain point force (fx, fy)."""
    r2 = dx * dx + dy * dy
    C = 1.0 / (8 * np.pi * mu * (1 - nu))
    a = 3 - 4 * nu
    lnr = 0.5 * np.log(r2)
    X = (dx, dy)
    F = (fx, fy)
    u = [0.0, 0.0]
    for i in range(2):
        for j in range(2):
            u[i] = u[i] + C * ((-a * lnr if i == j else 0.0) + X[i] * X[j] / r2) * F[j]
    # grad u: d_k u_i
    g = [[0.0, 0.0], [0.0, 0.0]]
    for i in range(2):
        for k in range(2):
            acc = 0.0
            for j in range(2):
                term = 0.0
                if i == j:
                    term = term - a * X[k] / r2
                if i == k:
                    term = term + X[j] / r2
                if j == k:
                    term = term + X[i] / r2
                term = term - 2 * X[i] * X[j] * X[k] / (r2 * r2)
                acc = acc + term * F[j]
            g[i][k] = C * acc
    lam = 2 * mu * nu / (1 - 2 * nu)
    tr = g[0][0] + g[1][1]
    sxx = 2 * mu * g[0][0] + lam * tr
    syy = 2 * mu * g[1][1] + lam * tr
    sxy = mu * (g[0][1] + g[1][0])
    return np.array([u[0], u[1], sxx, syy, sxy])


def laplace_point(dx, dy, mu):
    """uz, sxz, syz at offset (dx, dy) from a unit antiplane point force."""
    r2 = dx * dx + dy * dy
    return np.array([-np.log(r2) / (4 * np.pi * mu), -dx / (2 * np.pi * r2), -dy / (2 * np.pi * r2)])


# ---------------------------------------------------------------------------
# densities on s in [-w, w]
# ---------------------------------------------------------------------------


def lagrange3(nodes):
    """Three quadratic Lagrange shape functions with nodes at z = s/w in `nodes`."""
    nodes = np.asarray(nodes, float)

    def make(k):
        o = [m for m in range(3) if m != k]
        den = (nodes[k] - nodes[o[0]]) * (nodes[k] - nodes[o[1]])
        return lambda s, w: (s / w - nodes[o[0]]) * (s / w - nodes[o[1]]) / den

    return [make(k) for k in range(3)]


QUAD_ENDS = lagrange3([-1.0, 0.0, 1.0])  # nodes at -w, 0, +w
QUAD_SLIP = lagrange3([-2 / 3, 0.0, 2 / 3])  # slip-element node layout
RAMPS = [lambda s, w: (w + s) / (2 * w), lambda s, w: (w - s) / (2 * w)]  # package "linear"
CONSTANT = lambda s, w: 1.0 + 0.0 * s  # noqa: E731

# ---------------------------------------------------------------------------
# adaptive line integration
# ---------------------------------------------------------------------------


def _line_integral(fun, w, s0, d, epsrel=1e-12, epsabs=1e-15):
    """int_{-w}^{w} fun(s) ds, with breakpoints clustered at the foot s0 (distance d)."""
    pts = [-w, w]
    if -w < s0 < w:
        pts.append(s0)
    scale = max(abs(d), 1e-300)
    for k in (1, 10, 100, 1e3, 1e4):
        for sgn in (-1, 1):
            p = s0 + sgn * k * scale
            if -w < p < w:
                pts.append(p)
    # also cluster near the element ends (the observation point may be near a node)
    for e in (-w, w):
        dist = np.hypot(s0 - e, d)
        for k in (1, 10, 100):
            for sgn in (-1, 1):
                p = e + sgn * k * dist
                if -w < p < w:
                    pts.append(p)
    pts = np.unique(np.array(pts))
    total = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a <= 0:
            continue
        v, _ = integrate.quad(fun, a, b, epsrel=epsrel, epsabs=epsabs, limit=400)
        total += v
    return total


def _frame(theta):
    t = np.array([np.cos(theta), np.sin(theta)])
    n = np.array([-np.sin(theta), np.cos(theta)])
    return t, n


def planestrain_line_force(el, xo, yo, density_t, density_n, mu, nu):
    """Fields of a line force with local densities density_t(s), density_n(s) on element el.

    el = (xc, yc, w, theta); density_* are callables of s (or None for zero).
    """
    xc, yc, w, theta = el
    t, n = _frame(theta)
    xo, yo = np.atleast_1d(xo).astype(float), np.atleast_1d(yo).astype(float)
    out = np.zeros((5, xo.size))
    for m in range(xo.size):
        rx, ry = xo[m] - xc, yo[m] - yc
        s0 = rx * t[0] + ry * t[1]
        d = rx * n[0] + ry * n[1]
        for c in range(5):

            def f(s, c=c):
                ft = density_t(s) if density_t is not None else 0.0
                fn = density_n(s) if density_n is not None else 0.0
                fx, fy = ft * t[0] + fn * n[0], ft * t[1] + fn * n[1]
                return kelvin_point(rx - s * t[0], ry - s * t[1], fx, fy, mu, nu)[c]

            out[c, m] = _line_integral(f, w, s0, d)
    return out


def antiplane_line_force(el, xo, yo, density, mu):
    """uz, sxz, syz of an antiplane line force with density(s) on element el."""
    xc, yc, w, theta = el
    t, n = _frame(theta)
    xo, yo = np.atleast_1d(xo).astype(float), np.atleast_1d(yo).astype(float)
    out = np.zeros((3, xo.size))
    for m in range(xo.size):
        rx, ry = xo[m] - xc, yo[m] - yc
        s0 = rx * t[0] + ry * t[1]
        d = rx * n[0] + ry * n[1]
        for c in range(3):

            def f(s, c=c):
                return density(s) * laplace_point(rx - s * t[0], ry - s * t[1], mu)[c]

            out[c, m] = _line_integral(f, w, s0, d)
    return out


# ---------------------------------------------------------------------------
# generic checks on any kernel callable
# ---------------------------------------------------------------------------


def traction_jump_planestrain(field_fn, el, s, h=1e-7):
    """[t(+) - t(-)] in the global frame at local coordinate s, from field_fn(x, y) -> (5, n).

    For a line force F (global), equilibrium of a thin pillbox gives t(+) - t(-) = -F,
    i.e. each side carries -/+ F/2 of the traction relative to the principal value.
    """
    xc, yc, w, theta = el
    t, n = _frame(theta)
    x0, y0 = xc + s * t[0], yc + s * t[1]
    out = []
    for sgn in (1, -1):
        f = field_fn(np.array([x0 + sgn * h * n[0]]), np.array([y0 + sgn * h * n[1]]))[:, 0]
        sxx, syy, sxy = f[2], f[3], f[4]
        out.append(np.array([sxx * n[0] + sxy * n[1], sxy * n[0] + syy * n[1]]))
    return out[0] - out[1]


def divergence_planestrain(field_fn, x, y, h=1e-4):
    """div(sigma) by 4th-order central differences, (2, n)."""
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)

    def d(comp, dirn):
        c = np.array([1, -8, 8, -1]) / 12.0
        offs = np.array([-2, -1, 1, 2]) * h
        acc = 0.0
        for ci, o in zip(c, offs):
            xx = x + (o if dirn == 0 else 0.0)
            yy = y + (o if dirn == 1 else 0.0)
            acc = acc + ci * field_fn(xx, yy)[comp]
        return acc / h

    return np.array([d(2, 0) + d(4, 1), d(4, 0) + d(3, 1)])


def divergence_antiplane(field_fn, x, y, h=1e-4):
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    c = np.array([1, -8, 8, -1]) / 12.0
    offs = np.array([-2, -1, 1, 2]) * h
    acc = 0.0
    for ci, o in zip(c, offs):
        acc = acc + ci * (field_fn(x + o, y)[1] + field_fn(x, y + o)[2])
    return acc / h


def strain_compatibility_planestrain(field_fn, x, y, mu, nu, h=1e-3):
    """sigma from field_fn vs sigma from FD of its own displacement (Hooke), (3, n) difference."""
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    c = np.array([1, -8, 8, -1]) / 12.0
    offs = np.array([-2, -1, 1, 2]) * h
    g = np.zeros((2, 2, x.size))
    for ci, o in zip(c, offs):
        fx = field_fn(x + o, y)
        fy = field_fn(x, y + o)
        g[0, 0] += ci * fx[0]
        g[1, 0] += ci * fx[1]
        g[0, 1] += ci * fy[0]
        g[1, 1] += ci * fy[1]
    g /= h
    lam = 2 * mu * nu / (1 - 2 * nu)
    tr = g[0, 0] + g[1, 1]
    s = np.array([2 * mu * g[0, 0] + lam * tr, 2 * mu * g[1, 1] + lam * tr, mu * (g[0, 1] + g[1, 0])])
    return field_fn(x, y)[2:5] - s
