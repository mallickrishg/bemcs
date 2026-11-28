"""Linear Maxwell and Burgers viscoelasticity as a boundary-only state-space model.

Rate form (see viscoelastic_theory.md). The states are the current true tractions at the
interface and fault collocation points and, for a Kelvin element, the Kelvin-filtered
tractions on each viscous side. They obey

    dy/dt = A y + G v + g_r,

where v are the rates of the prescribed boundary data (slip rates, ...) and g_r the rate
of a background stress. The matrix of the elastic solve is unchanged: every linear solve
gives rates of the unknowns of `solve`. Stage 1: antiplane strain.
"""

import copy
import warnings

import numpy as np
import scipy.linalg as sla

from . import bemAssembly as _ba

_PRESCRIBED = ("s", "u", "u_local", "t", "t_local")


def _factor(M):
    """A function b -> M^-1 b: LU, or the minimum-norm solution for a singular M."""
    lu, piv = sla.lu_factor(M, check_finite=False)
    rcond, _ = sla.lapack.dgecon(lu, np.abs(M).sum(axis=0).max(), norm="1")
    if rcond > 1e-12:
        return lambda b: sla.lu_solve((lu, piv), b, check_finite=False)
    pinv = np.linalg.pinv(M)
    return lambda b: pinv @ b


def _rates(mu, eta, mu_K, eta_K):
    """Maxwell rate alpha_M = mu/eta, Kelvin rate alpha_K = mu/eta_K, Kelvin time tau_K, Kelvin on?"""
    with np.errstate(divide="ignore", invalid="ignore"):
        a_m = np.where(np.isfinite(eta), mu / eta, 0.0)
        on = np.isfinite(eta_K) & np.isfinite(mu_K)
        a_k = np.where(on, mu / eta_K, 0.0)
        tau = np.where(on, eta_K / mu_K, np.inf)
    return a_m, a_k, tau, on


class ViscoelasticOperator:
    """Rate-form viscoelastic state-space model of a mesh (antiplane strain).

    Parameters
    ----------
    mesh : Mesh
        With `bc_type`, `mu_minus`/`mu_plus` and `rheology` (`Mesh(rheology=...)` or the
        eta_* columns of the mesh file). Supported rows: "s", "u", "h", and "t" with zero
        traction (a free surface). Slip hats or the general quadratic form, trapezoid force.
    geometry : "antiplane"
    mu : reference shear modulus of the kernels (leave it out; the result does not depend on it).
    nu : Poisson's ratio (plane strain, not implemented yet).
    side : -1 or +1, the side the interface and fault tractions are sampled on (as in `solve`).
        The result does not depend on it.

    Attributes
    ----------
    A : (n_y, n_y) system matrix; G : (n_y, n_in) response to the rates of the prescribed data.
    y : the state layout, see `state_info`. States 0..n_p-1 are the tractions at the state
        points (every "h" and every "s" collocation row), the rest are Kelvin tractions.
    fault : indices of the fault ("s") states.
    inputs : dict (row, element, component, type) of the prescribed rows, the columns of G.
    """

    def __init__(self, mesh, *, geometry="antiplane", mu=None, nu=None, side=-1, dr=1e-9, use_numba=None):
        if geometry != "antiplane":
            raise NotImplementedError("ViscoelasticOperator: plane strain is not implemented yet "
                                      "(stages 2 and 3 of viscoelastic_theory.md)")
        if side not in (-1, 1):
            raise ValueError("side must be -1 or +1")
        if mesh.rheology is None:
            raise ValueError("the mesh has no rheology: Mesh(..., rheology={'eta_minus': ...}) or the eta_* "
                             "columns of the mesh file")
        self.mesh, self.geometry, self.side = mesh, geometry, side
        self.mu0 = _ba._reference_mu(mu, None)
        kw = dict(geometry=geometry, mu=self.mu0, nu=nu, side=side, dr=dr, use_numba=use_numba)
        M, _, rows = _ba.assemble(mesh, _stacklevel=3, **kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            CT, _, rows_t = _ba.assemble(mesh, _row_type="t", **kw)
        self._kw = kw
        typ, el = rows["type"], rows["element"]
        n = M.shape[0]
        self._M_solve = _factor(M)
        self.rows = rows

        # prescribed rows: the inputs. Traction rows must be traction free (no relaxation tracked).
        inp = np.flatnonzero(np.isin(typ, _PRESCRIBED))
        for i in inp[np.isin(typ[inp], ("t", "t_local"))]:
            if mesh.bc_value is not None and mesh.bc_value[el[i], rows["component"][i]] != 0.0:
                raise NotImplementedError("a non-zero prescribed traction on a viscoelastic boundary is not "
                                          "supported yet (traction rows must be zero, e.g. a free surface)")
        self.inputs = {"row": inp, "element": el[inp], "component": rows["component"][inp], "type": typ[inp]}
        Bv = np.zeros((n, len(inp)))
        Bv[inp, np.arange(len(inp))] = 1.0

        # state points: every interface ("h") and fault ("s") collocation row
        pts = np.flatnonzero(np.isin(typ, ("s", "h")))
        n_p = len(pts)
        self._pts = pts
        C = CT[pts]
        rh = mesh.rheology
        sd = "minus" if side < 0 else "plus"

        def params(e, s):  # alpha_M, alpha_K, tau_K, Kelvin on, for element e on side s (-1/+1)
            k = "minus" if s < 0 else "plus"
            return _rates(getattr(mesh, "mu_" + k)[e], rh["eta_" + k][e], rh["mu_K_" + k][e], rh["eta_K_" + k][e])

        # relaxation entries r = (point, side) on viscous sides; Kelvin states on sides with a Kelvin element
        r_pt, r_side, r_par = [], [], []
        for p, i in enumerate(pts):
            sides = (-1, 1) if typ[i] == "h" else (side,)
            for s in sides:
                a_m, a_k, tau, on = params(el[i], s)
                if a_m + a_k > 0:
                    r_pt.append(p)
                    r_side.append(s)
                    r_par.append((float(a_m), float(a_k), float(tau), bool(on)))
        n_r = len(r_pt)
        k_of_r = -np.ones(n_r, int)  # Kelvin state of each entry
        n_K = 0
        for k, (_, _, _, on) in enumerate(r_par):
            if on:
                k_of_r[k] = n_K
                n_K += 1
        n_y = n_p + n_K
        Lam = np.zeros((n_r, n_y))
        K = np.zeros((n_K, n_y))
        for k, (p, s, (a_m, a_k, tau, on)) in enumerate(zip(r_pt, r_side, r_par)):
            Lam[k, p] = a_m + a_k
            if on:
                Lam[k, n_p + k_of_r[k]] = -a_k
                K[k_of_r[k], p] = 1.0 / tau
                K[k_of_r[k], n_p + k_of_r[k]] = -1.0 / tau
        # S: the relaxation of the sampled side at each state point; R: relaxation -> right-hand sides of "h" rows
        S = np.zeros((n_p, n_r))
        R = np.zeros((n, n_r))
        entry = {}
        for k, (p, s) in enumerate(zip(r_pt, r_side)):
            entry[(p, s)] = k
        for p, i in enumerate(pts):
            if (p, side) in entry:
                S[p, entry[(p, side)]] = 1.0
            if typ[i] == "h":
                e = el[i]
                mu_opp = mesh.mu_plus[e] if side < 0 else mesh.mu_minus[e]
                for s, sgn in ((-1, 1.0), (1, -1.0)):
                    if (p, s) in entry:  # antiplane force kernel sign: mu0 lap(u) = f delta
                        R[i, entry[(p, s)]] = -sgn * self.mu0 / mu_opp
        X = self._M_solve(np.column_stack([R, Bv]))
        self._MinvR, self._MinvB = X[:, :n_r], X[:, n_r:]
        A = np.zeros((n_y, n_y))
        A[:n_p] = (C @ self._MinvR - S) @ Lam
        A[n_p:] = K
        G = np.zeros((n_y, len(inp)))
        G[:n_p] = C @ self._MinvB
        self.A, self.G, self._C, self._Lam = A, G, C, Lam
        self.n_p, self.n_K, self.n_y = n_p, n_K, n_y
        self.fault = np.flatnonzero(typ[pts] == "s")
        self.interface = np.flatnonzero(typ[pts] == "h")
        self.state_info = {
            "kind": np.where(typ[pts] == "s", "fault", "interface"),
            "element": el[pts],
            "x": rows["x"][pts],
            "y": rows["y"][pts],
            "kelvin_point": np.array([r_pt[k] for k in range(n_r) if k_of_r[k] >= 0], int),
            "kelvin_side": np.array([r_side[k] for k in range(n_r) if k_of_r[k] >= 0], int),
        }
        self._modes = None

    # ------------------------------------------------------------------ inputs and initial state
    def input_vector(self, values):
        """Inputs (the columns of G) from an array shaped like `mesh.bc_value` (n_els, 2), or (n_els,)."""
        v = np.asarray(values, float)
        if v.ndim == 1:
            v = np.stack((v, np.zeros_like(v)), axis=1)
        return v[self.inputs["element"], self.inputs["component"]]

    def _b(self, values, background=None):
        b = np.zeros(len(self.rows["type"]))
        b[self.inputs["row"]] = self.input_vector(self.mesh.bc_value if values is None else values)
        if background is not None:
            b += self._background_b(background)[0]
        return b

    def _background_b(self, background):
        """Right-hand side of the rows from a background field (zero given values), and the
        background's traction rhs at the state points."""
        m = copy.copy(self.mesh)
        m.bc_value = np.zeros_like(self.mesh.bc_value) if self.mesh.bc_value is not None else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, b, _ = _ba.assemble(m, background=background, **self._kw)
            _, bt, _ = _ba.assemble(m, background=background, _row_type="t", **self._kw)
        return b, bt[self._pts]

    def initial_state(self, values=None, background=None):
        """The elastic state: tractions at the state points for the prescribed data `values` (default
        `mesh.bc_value`, e.g. a coseismic slip) and an optional background field, with zero viscous
        strain (Kelvin states zero)."""
        b = self._b(values)
        t_bg = np.zeros(self.n_p)
        if background is not None:
            b_bg, bt = self._background_b(background)
            b = b + b_bg
            t_bg = -bt
        x = self._M_solve(b)
        y = np.zeros(self.n_y)
        y[: self.n_p] = self._C @ x + t_bg
        return y

    def background_rate(self, background):
        """g_r: the rate of change of the states from a background stress *rate* (the field passed as
        a `background` with the stress rate, e.g. `uniform_background(rate, ...)`)."""
        b, bt = self._background_b(background)
        g = np.zeros(self.n_y)
        g[: self.n_p] = self._C @ self._M_solve(b) - bt  # the BEM response plus the background traction itself
        return g

    # ------------------------------------------------------------------ dynamics
    def rhs(self, y, v=None, g_r=None):
        """dy/dt for the state y, the rates of the prescribed data v (inputs) and a background rate g_r."""
        out = self.A @ y
        if v is not None:
            out = out + self.G @ v
        if g_r is not None:
            out = out + g_r
        return out

    def xdot(self, y, v=None):
        """Rates of the unknowns of `solve` (slip then force coefficients) for state y and rates v."""
        xd = self._MinvR @ (self._Lam @ y)
        if v is not None:
            xd = xd + self._MinvB @ v
        return xd

    def modes(self):
        """Eigenvalues w, eigenvectors T and T^-1 of A (cached)."""
        if self._modes is None:
            w, T = np.linalg.eig(self.A)
            self._modes = (w, T, np.linalg.inv(T))
        return self._modes

    def relax(self, y0, t, v=None, g_r=None):
        """State at times t after y0 (closed form): T exp(Lambda t) T^-1 y0. With constant rates v (and
        background rate g_r) the forced response T phi(Lambda t) T^-1 (G v + g_r) is added, so
        constant creep or a constant loading rate need no time stepping."""
        w, T, Ti = self.modes()
        t = np.atleast_1d(np.asarray(t, float))
        c = Ti @ np.asarray(y0, complex)
        y = np.real((np.exp(np.outer(t, w)) * c[None]) @ T.T)
        if v is not None or g_r is not None:
            y = y + self.integral(self.rhs(np.zeros(self.n_y), v, g_r), t)
        return y

    def integral(self, y0, t):
        """Time integral of the relaxing state from 0 to t, (e^{wt} - 1)/w per mode (t for w = 0)."""
        w, T, Ti = self.modes()
        t = np.atleast_1d(np.asarray(t, float))
        c = Ti @ np.asarray(y0, complex)
        wt = np.outer(t, w)
        phi = np.where(np.abs(w)[None] < 1e-14 * max(1.0, np.abs(w).max()), t[:, None],
                       np.expm1(wt) / np.where(w == 0, 1.0, w)[None])
        return np.real((phi * c[None]) @ T.T)

    def asymptote(self, y0):
        """The t -> infinity limit from the eigenvalues (no time value): returns (y_inf, Iy) with y_inf the
        final state (the zero modes of y0) and Iy = integral_0^inf (y - y_inf) dt = sum over decaying modes
        of -c_k / lambda_k T_k. Raises if a zero mode carries relaxation (the integral would grow without
        bound, e.g. a viscous region with no free boundary to relax against)."""
        w, T, Ti = self.modes()
        c = Ti @ np.asarray(y0, complex)
        scale = max(np.abs(w).max(), 1e-300)
        dec = w.real < -1e-12 * scale
        if (w.real > 1e-10 * scale).any():
            raise FloatingPointError("A has a growing mode: the model is unstable")
        if (~dec).any() and np.abs(self._Lam @ T[:, ~dec]).max() > 1e-10 * max(np.abs(self._Lam).max(), 1e-300):
            raise FloatingPointError("a zero mode of A carries viscous relaxation: no finite relaxed state")
        y_inf = np.real(T[:, ~dec] @ c[~dec])
        Iy = np.real(T[:, dec] @ (-c[dec] / w[dec]))
        return y_inf, Iy

    def relaxed_displacement_change(self, y0, x_obs, y_obs, use_numba=None):
        """uz(infinity) - uz(0) at the observation points (the fully relaxed end member), from `asymptote`."""
        _, Iy = self.asymptote(y0)
        return self._fields(self._MinvR @ (self._Lam @ Iy), x_obs, y_obs, use_numba)["uz"]

    def evolve(self, y0, t_eval, v=None, g_r=None, method="BDF", **kw):
        """Integrate dy/dt = A y + G v(t) + g_r with `scipy.integrate.solve_ivp`. v is None, a vector, or a
        function of time; returns the array of states (len(t_eval), n_y)."""
        from scipy.integrate import solve_ivp

        t_eval = np.asarray(t_eval, float)
        vf = v if callable(v) else (lambda t: v)
        sol = solve_ivp(lambda t, y: self.rhs(y, vf(t), g_r), (0.0, t_eval[-1]), np.asarray(y0, float),
                        t_eval=t_eval, method=method, rtol=kw.pop("rtol", 1e-9), atol=kw.pop("atol", 1e-12), **kw)
        return sol.y.T

    # ------------------------------------------------------------------ outputs
    def _fields(self, xd, x_obs, y_obs, use_numba=None):
        return _ba.evaluate_fields(self.mesh, xd, x_obs, y_obs, geometry=self.geometry, mu=self.mu0,
                                   use_numba=use_numba)

    def velocity(self, x_obs, y_obs, y, v=None, use_numba=None):
        """Displacement rate uz at observation points for state y and rates v."""
        return self._fields(self.xdot(y, v), x_obs, y_obs, use_numba)["uz"]

    def displacement_change(self, y0, t, x_obs, y_obs, use_numba=None):
        """uz(t) - uz(0) at the observation points, for no further rates (array (len(t), n_obs)):
        the time integral of the velocity, closed form."""
        Y = self.integral(y0, t)
        out = [self._fields(self._MinvR @ (self._Lam @ y), x_obs, y_obs, use_numba)["uz"] for y in Y]
        return np.array(out)

    def elastic_displacement(self, x_obs, y_obs, values=None, background=None, use_numba=None):
        """uz of the elastic solution for the prescribed data (the state at t = 0+)."""
        b = self._b(values, background)
        x = self._M_solve(b)
        f = _ba.evaluate_fields(self.mesh, x, x_obs, y_obs, geometry=self.geometry, mu=self.mu0,
                                use_numba=use_numba, background=background)
        return f["uz"]
