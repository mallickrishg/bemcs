"""Reference solutions for `example_viscoelastic_surface_load.py`: an elastic layer over Maxwell material under a
surface load applied as a step in time, in plane strain, with or without gravity.

Both use the correspondence principle: the Laplace transform of the viscoelastic response is the elastic response
with the Maxwell shear modulus mu s / (s + mu / eta) and an unchanged bulk modulus. The transform is inverted
numerically (fixed Talbot rule).

- `halfspace_load`: a flat layer over a half-space. Each Fourier mode cos(kx) is propagated through the layer.
- `cylinder_load`: a shell over a core. Each harmonic cos(n theta) is a Michell (n >= 2) or Lame (n = 0) solution.

Gravity enters as in bemcs: the stress obeys the ordinary elastic equations, and its normal component jumps by
-[rho] (g u_g + phi_1) across every density surface (see the gravity theory page).
"""

import numpy as np
import scipy.linalg as sla


def maxwell_modulus(s, mu, eta):
    """Shear modulus in the Laplace domain (eta = inf: elastic)."""
    return mu + 0 * s if not np.isfinite(eta) else mu * s / (s + mu / eta)


def talbot(F, t, M=20):
    """f(t) from its Laplace transform F(s), t > 0 (fixed Talbot rule, Abate and Valko 2004)."""
    r = 2 * M / (5 * t)
    th = np.arange(1, M) * np.pi / M
    s = r * th * (1 / np.tan(th) + 1j)
    w = 1 + 1j * (th + (th / np.tan(th) - 1) / np.tan(th))
    return (r / M) * (0.5 * np.exp(r * t) * F(r + 0j) + sum(np.exp(t * sk) * F(sk) * wk for sk, wk in zip(s, w))).real


def _step_response(response, times):
    """Time history of a step response from response(s), its transform without the 1 / s."""
    return np.array([response(1e9).real if t == 0 else talbot(lambda s: response(s) / s, t) for t in times])


# ----------------------------------------------------------------------------
# flat: layer over a half-space
# ----------------------------------------------------------------------------


def _layer_matrix(k, mu, K):
    """d/dy of (U, V, S_xy, S_yy) for u_x = U sin kx, u_y = V cos kx (plane strain)."""
    lam = K - 2 * mu / 3
    c = lam + 2 * mu
    return np.array([[0, k, 1 / mu, 0], [-lam * k / c, 0, 0, 1 / c],
                     [k * k * (c - lam * lam / c), 0, 0, k * lam / c], [0, 0, -k, 0]], dtype=complex)


def _flat_mode(s, k, H, mu, eta, nu, rho_layer, rho_below, g):
    """Surface u_y amplitude for the surface traction -cos(kx) (pushing down)."""
    K = mu * 2 * (1 + nu) / (3 * (1 - 2 * nu))
    # half-space: the two solutions that decay with depth
    _, Z, _ = sla.schur(_layer_matrix(k, maxwell_modulus(s, mu, eta), K), output="complex", sort=lambda e: e.real > 0)
    Y = Z[:, :2]
    Y[3] += (rho_below - rho_layer) * g * Y[1]  # the jump of S_yy across the density interface
    Y = sla.expm(_layer_matrix(k, mu + 0j, K) * H) @ Y
    c = np.linalg.solve(np.array([Y[2], Y[3] + rho_layer * g * Y[1]]), np.array([0, -1], dtype=complex))
    return Y[1] @ c


def halfspace_load(x, times, *, H, width, mu=1.0, eta=1.0, nu=0.25, rho_layer=0.0, rho_below=0.0, g=0.0, x_ref=None):
    """u_y(x, t) at the surface, shape (len(times), len(x)), for the traction -exp(-(x / width)^2) on an elastic
    layer of thickness H over a Maxwell half-space. With x_ref, the displacement relative to that point (without
    gravity a net load on a half-space has no absolute level)."""
    edges = np.r_[0.0, np.geomspace(1e-5, 12.0 / width, 49)]
    gx, gw = np.polynomial.legendre.leggauss(6)
    ks = np.concatenate([0.5 * (b - a) * gx + 0.5 * (a + b) for a, b in zip(edges[:-1], edges[1:])])
    wk = np.concatenate([0.5 * (b - a) * gw for a, b in zip(edges[:-1], edges[1:])])
    Q = (width / np.sqrt(np.pi)) * np.exp(-(ks * width) ** 2 / 4)  # exp(-(x / w)^2) = int Q(k) cos(kx) dk
    V = np.array([_step_response(lambda s: _flat_mode(s, k, H, mu, eta, nu, rho_layer, rho_below, g), times) for k in ks])
    shape = np.cos(np.outer(ks, x)) - (0 if x_ref is None else np.cos(ks * x_ref)[:, None])
    return np.einsum("k,kt,kx->tx", wk * Q, V, shape)


# ----------------------------------------------------------------------------
# cylinder: shell over a core
# ----------------------------------------------------------------------------


def _michell(n, r, mu, K):
    """Columns: the Airy functions r^n, r^(n+2), r^-n, r^(2-n) times cos(n theta); rows: u_r, u_theta, s_rr, s_rtheta."""
    nu = (3 * K - 2 * mu) / (2 * (3 * K + mu))
    ka = 3 - 4 * nu
    out = np.zeros((4, 4), dtype=complex)
    for c, (m, ur, ut) in enumerate(((n, -n * r ** (n - 1), n * r ** (n - 1)),
                                     (n + 2, (ka - n - 1) * r ** (n + 1), (ka + n + 1) * r ** (n + 1)),
                                     (-n, n * r ** (-n - 1), n * r ** (-n - 1)),
                                     (2 - n, (ka + n - 1) * r ** (1 - n), -(ka - n + 1) * r ** (1 - n)))):
        f, fp = r ** m, m * r ** (m - 1)
        out[:, c] = [ur / (2 * mu), ut / (2 * mu), fp / r - n * n * f / r ** 2, n * (fp / r - f / r ** 2)]
    return out


def _cylinder_mode(s, n, a, R, mu, eta, nu, rho_core, rho_shell, G):
    """u_r(R) amplitude for the radial surface traction cos(n theta) (pulling out). G = 0: no gravity."""
    K = mu * 2 * (1 + nu) / (3 * (1 - 2 * nu))
    mc = maxwell_modulus(s, mu, eta)
    g_a, g_R = 2 * np.pi * G * rho_core * a, 2 * np.pi * G * (rho_core * a * a + rho_shell * (R * R - a * a)) / R
    d_a, d_R = rho_shell - rho_core, -rho_shell  # density outside minus inside, at r = a and r = R
    if n == 0:  # Lame: u = A r in the core, A r + B / r in the shell; unknowns (A_core, A_shell, B_shell)
        lc, ls = K - 2 * mc / 3, K - 2 * mu / 3
        ua, uR = np.array([a, 0, 0], complex), np.array([0, R, 1 / R], complex)
        srr_core, srr_a, srr_R = (np.array(v, complex) for v in ([2 * (lc + mc), 0, 0], [0, 2 * (ls + mu), -2 * mu / a ** 2],
                                                               [0, 2 * (ls + mu), -2 * mu / R ** 2]))
        # potential at r = a of the surface mass at R, with minus the total mass at the centre
        chi_a = g_a * ua + 4 * np.pi * G * R * (-d_R) * np.log(R / a) * uR
        M = np.array([ua - np.array([0, a, 1 / a]), srr_a - srr_core + d_a * chi_a, srr_R - d_R * g_R * uR])
        return uR @ np.linalg.solve(M, np.array([0, 0, 1], complex))
    Mc, Ms, Mo = _michell(n, a, mc, K)[:, :2], _michell(n, a, mu + 0j, K), _michell(n, R, mu + 0j, K)
    ua, uR = np.r_[Mc[0], np.zeros(4)], np.r_[np.zeros(2), Mo[0]]  # u_r at a and R over the 6 unknowns
    # chi / [rho] = g u_r + phi_1; the surface mass -[rho] u_r at radius b gives phi_1 = -(2 pi G b / n) (r< / r>)^n
    q = (a / R) ** n
    chi_a = g_a * ua + (2 * np.pi * G / n) * (a * d_a * ua + R * q * d_R * uR)
    chi_R = g_R * uR + (2 * np.pi * G / n) * (a * q * d_a * ua + R * d_R * uR)
    M = np.zeros((6, 6), dtype=complex)
    for row, comp in enumerate((0, 1, 3)):  # u_r, u_theta and s_rtheta are continuous at r = a
        M[row] = np.r_[Mc[comp], -Ms[comp]]
    M[3] = np.r_[-Mc[2], Ms[2]] + d_a * chi_a  # s_rr jumps by -[rho] chi
    M[4] = np.r_[np.zeros(2), Mo[2]] - d_R * chi_R  # the loaded free surface
    M[5] = np.r_[np.zeros(2), Mo[3]]
    return uR @ np.linalg.solve(M, np.array([0, 0, 0, 0, 1, 0], complex))


def cylinder_load(theta, times, *, H, width, R=1.0, mu=1.0, eta=1.0, nu=0.25, rho_core=0.0, rho_shell=0.0, G=0.0,
                  n_max=70):
    """u_r(theta, t) at the surface, shape (len(times), len(theta)), for two inward Gaussian loads
    exp(-(R dtheta / width)^2) centred at theta = 0 and pi, on an elastic shell of thickness H over a Maxwell core.
    G: the gravitational constant (radial gravity of the densities, with self-gravity); 0 for no gravity."""
    q = np.linspace(-np.pi, np.pi, 20001)
    load = np.exp(-(R * q / width) ** 2)
    out = np.zeros((len(times), len(theta)))
    for n in range(0, n_max + 1, 2):  # the pair of loads has even harmonics only
        coef = 2 * np.trapezoid(load * np.cos(n * q), q) / (np.pi if n else 2 * np.pi)
        amp = _step_response(lambda s: _cylinder_mode(s, n, R - H, R, mu, eta, nu, rho_core, rho_shell, G), times)
        out -= coef * np.outer(amp, np.cos(n * np.asarray(theta)))
    return out
