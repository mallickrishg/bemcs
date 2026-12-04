"""Linear Maxwell and Burgers viscoelasticity as a boundary-only state-space model.

Rate form (see notes/viscoelastic_theory.md). The states are the current true tractions at the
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


class StateSpace:
    """dy/dt = A y + B u and outputs C y + D u (see `ViscoelasticOperator.state_space`)."""

    def __init__(self, *, A, B, C, D, input_labels, state_info, fault, interface, traction, fault_on_interface=None):
        self.A, self.B, self.C, self.D = A, B, C, D
        self.input_labels, self.state_info = input_labels, state_info
        self.fault, self.interface, self.traction = fault, interface, traction
        # plane strain: the traction states under faults that lie on an interface (a subset of `interface`)
        self.fault_on_interface = np.zeros(0, int) if fault_on_interface is None else fault_on_interface

    def rhs(self, y, u):
        return self.A @ y + self.B @ u

    def output(self, y, u):
        return self.C @ y + self.D @ u

    def __repr__(self):
        no = "none" if self.C is None else self.C.shape[0]
        return f"StateSpace(states {self.A.shape[0]}, inputs {self.B.shape[1]}, outputs {no})"


_MODES_COND = 1e8  # eigenvector condition number above which relax / integral use matrix exponentials


def _norm2_lower(M, iters=200):
    """A lower bound of the 2-norm of M, within about 2 % of it: power iteration on M^H M from a fixed random
    start (the bound's relative error is at most about ln(n) / iters whatever the spectrum)."""
    v = np.random.default_rng(0).standard_normal(M.shape[1])
    Mh, est = M.conj().T, 0.0
    for _ in range(iters):
        nv = np.linalg.norm(v)
        if not (np.isfinite(nv) and nv > 0):
            return np.nan
        u = M @ (v / nv)
        new = float(np.linalg.norm(u))
        v = Mh @ u
        if new <= est * (1 + 1e-12):
            break
        est = new
    return max(est, new)


def _cond_below(T, Ti, limit):
    """cond_2(T) < limit, as `np.linalg.cond(T) < limit` but without the singular value decomposition when
    cheap bounds settle it: the 1-norms of T and its inverse (cond_1 / n <= cond_2 <= n cond_1), then lower
    bounds of their 2-norms by power iteration (accurate to about 2 %). Only a condition number within 10 %
    below the limit is computed exactly."""
    n = max(len(T), 1)
    k1 = np.linalg.norm(T, 1) * np.linalg.norm(Ti, 1)
    if np.isfinite(k1):
        if k1 * n < limit:
            return True
        if k1 / n >= limit:
            return False
        k2 = _norm2_lower(T) * _norm2_lower(Ti)  # <= cond_2
        if np.isfinite(k2):
            if k2 >= limit:
                return False
            if k2 < 0.9 * limit:
                return True
    return bool(np.linalg.cond(T) < limit)


def _factor(M, E=None, R=None, n_keep=0):
    """A solver b -> M^-1 b. With border blocks E, R (`_border_system`: reaction sources, gauge loads and
    driven rigid motions as columns; gauge and resultant rows): LU of the bordered system, returning x with
    the first `n_keep` extra unknowns (the reaction amplitudes) appended; `solve(b, tail, full=True)` also
    takes the right-hand side of the extra rows and returns the other multipliers. Without: LU, or the
    minimum-norm solution for a singular M."""
    n = M.shape[0]
    if E is not None and E.shape[1]:
        Mb, cf, rf = _ba._bordered_full(M, E, R)
        lu, piv = sla.lu_factor(Mb, check_finite=False)
        k, kr = E.shape[1], R.shape[0]

        def solve(b, tail=None, full=False):
            b = np.asarray(b, float)
            extra = (1,) * (b.ndim - 1)
            t = np.zeros((kr,) + b.shape[1:]) if tail is None else \
                np.asarray(tail, float).reshape((kr,) + b.shape[1:]) * rf.reshape((kr,) + extra)
            z = sla.lu_solve((lu, piv), np.concatenate([b, t]), check_finite=False)
            m = z[n:] * cf.reshape((k,) + extra)
            x = np.concatenate([z[:n], m[:n_keep]])
            return (x, m[n_keep:]) if full else x
        return solve
    lu, piv = sla.lu_factor(M, check_finite=False)
    rcond, _ = sla.lapack.dgecon(lu, np.abs(M).sum(axis=0).max(), norm="1")
    if rcond > 1e-12:
        op = lambda b: sla.lu_solve((lu, piv), b, check_finite=False)  # noqa: E731
    else:
        pinv = np.linalg.pinv(M, rcond=1e-12)  # truncate the null modes (e.g. a rigid translation), as `solve`
        op = lambda b: pinv @ b  # noqa: E731

    def solve(b, tail=None, full=False):
        x = op(np.asarray(b, float))
        return (x, np.zeros((0,) + x.shape[1:])) if full else x
    return solve


def _rates(mu, eta, mu_K, eta_K):
    """Maxwell rate alpha_M = mu/eta, Kelvin rate alpha_K = mu/eta_K, Kelvin time tau_K, Kelvin on?"""
    with np.errstate(divide="ignore", invalid="ignore"):
        a_m = np.where(np.isfinite(eta), mu / eta, 0.0)
        on = np.isfinite(eta_K) & np.isfinite(mu_K)
        a_k = np.where(on, mu / eta_K, 0.0)
        tau = np.where(on, eta_K / mu_K, np.inf)
    return a_m, a_k, tau, on


class TruncatedPlateWarning(UserWarning):
    """A viscous interface ends at a truncation of the mesh with no end condition. Once the viscous region
    relaxes, a plate above it (or a shell) transmits its in-plane force without decay, so the far ends act
    as boundary conditions at leading order, not as a 1/L error (notes/viscoelastic_theory.md 5.7). Close the
    plate ends with elements that carry a condition ('u', 't', or a driven body), or close the domain."""


class ClampedTipWarning(UserWarning):
    """An interface (force chain) ends exactly on the open tip of a clamped ('u' / 'u_local') boundary chain inside a
    viscoelastic mesh. Such a tip is crack-like, which the clamped slip hats cannot represent, and the interface's
    free force end puts a log-singular traction on the same node: the operator can have a spurious growing mode
    (antiplane plate over a Maxwell half-space with clamped ends: rate 0.19 with force hats, at every refinement;
    notes/tasks.md section 0). End the interface one element short of the clamped boundary, or carry the boundary on
    through the material."""


def _clamped_force_tips(mesh):
    """Points where a force chain tip coincides with an open tip of a slip chain whose element has a 'u' / 'u_local'
    condition."""
    if "force" not in mesh.kinds or "slip" not in mesh.kinds or mesh.bc_type is None:
        return []
    els = mesh.els

    def tips(idx):
        count = {}
        for e in idx:
            for q in ((float(els.x1[e]), float(els.y1[e])), (float(els.x2[e]), float(els.y2[e]))):
                count.setdefault(q, []).append(int(e))
        return {q: es for q, es in count.items() if len(es) == 1}
    f_tips = tips(mesh.elements("force"))
    s_tips = tips(mesh.elements("slip"))
    # fully clamped tips only (every component a displacement condition): the growth was measured there; a roller
    # (one traction component) is not known to grow
    return [q for q in f_tips if q in s_tips and np.isin(mesh.bc_type[s_tips[q][0]], ("u", "u_local")).all()]


def _warn_clamped_force_tips(mesh, stacklevel):
    pts = _clamped_force_tips(mesh)
    if pts:
        shown = ", ".join(f"({x:.4g}, {y:.4g})" for x, y in pts[:4])
        warnings.warn(
            f"interface(s) end exactly on the open tip of a clamped ('u') boundary at {shown}"
            f"{' ...' if len(pts) > 4 else ''}: the operator can have a spurious growing mode there (the clamped tip is "
            "crack-like and the interface's free force end is log-singular on the same node). End the interface one "
            "element short of the clamped boundary, or carry the boundary on through the material.",
            ClampedTipWarning, stacklevel=stacklevel)


class ViscoelasticOperator:
    """Rate-form viscoelastic state-space model of a mesh. `geometry="planestrain"` builds a
    `PlaneStrainViscoelasticOperator` (pressure states, pressure layer, gravity); this class is antiplane.

    Parameters
    ----------
    mesh : Mesh
        With `bc_type`, `mu_minus`/`mu_plus` and `rheology` (`Mesh(rheology=...)` or the
        companion rheology file of `Mesh.from_csv`). Rows "s", "u", "t"/"t_local" and "h"; slip hats or the
        general quadratic form; force hats (default) or trapezoids. Every prescribed row is an input (its rate); a zero
        rate is the homogeneous condition there (fixed slip, fixed displacement, fixed traction).
    geometry : "antiplane"
    mu : reference shear modulus of the kernels (leave it out; the result does not depend on it).
    nu : Poisson's ratio (plane strain only, required there, nu < 1/2).
    side : -1 or +1, the side the interface and fault tractions are sampled on (as in `solve`).
        The result does not depend on it.
    driven : list of dicts, optional
        Bodies driven by a prescribed force (or torque), as in `solve` (`driven_border`): the rigid motion
        of their displacement-condition elements is an unknown, their resultant a prescribed input. Each
        driven mode adds an input (the rate of its resultant, after the prescribed rows); `rigid_rate`
        gives the rigid-motion rates. Under a constant load a body over a relaxing region keeps moving:
        there is no relaxed state (note 5.7). The driven elements must sample an elastic side.

    Attributes
    ----------
    A : (n_y, n_y) system matrix; G : (n_y, n_in) response to the rates of the prescribed data.
    y : the state layout, see `state_info`. States 0..n_p-1 are the true tractions at the state
        points (every "h" and "s" collocation row, and every "t" row on a viscous side), the rest are
        Kelvin-filtered tractions.
    fault, interface, traction : indices of those states.
    inputs : dict (row, element, component, type) of the prescribed rows, the columns of G.
    border : the gauge rows of the free bodies (`gauge_border`; `mesh.domain` lists the bodies), or None.
        Their rigid motion is held at zero, so displacements of a free body are defined up to it.
    h_rows, t_rows : the row rules of `solve` (interface rows; traction rows on slip elements), used by both the
        elastic matrix and the traction states. Defaults as in `solve`.
    """

    def __new__(cls, mesh=None, *, geometry="antiplane", **kw):
        if cls is ViscoelasticOperator and geometry == "planestrain":
            from .viscoelastic_ps import PlaneStrainViscoelasticOperator
            return super().__new__(PlaneStrainViscoelasticOperator)
        return super().__new__(cls)

    def __init__(self, mesh, *, geometry="antiplane", mu=None, nu=None, side=-1, dr=1e-9, use_numba=None,
                 driven=None, h_rows=None, t_rows="mean"):
        if geometry != "antiplane":
            raise ValueError(f"geometry must be 'antiplane' or 'planestrain', got {geometry!r}")
        if side not in (-1, 1):
            raise ValueError("side must be -1 or +1")
        if mesh.rheology is None:
            raise ValueError("the mesh has no rheology: Mesh(..., rheology=table) or Mesh.from_csv(..., "
                             "rheology='rheology.csv'), columns element, side, model, eta_M, mu_K, eta_K")
        self.mesh, self.geometry, self.side = mesh, geometry, side
        from .domain import viscous_tips
        tips = viscous_tips(mesh, mesh.domain(geometry=geometry, side=side))
        if tips:
            shown = ", ".join(f"element {e} at ({p[0]:.4g}, {p[1]:.4g})" for e, p in tips[:4])
            warnings.warn(
                f"viscous interface(s) end at a truncation with no end condition: {shown}"
                f"{' ...' if len(tips) > 4 else ''}. After relaxation the plate above transmits its in-plane force "
                "without decay (note 5.7), so these ends act as boundary conditions at leading order, not as a "
                "1/L error. Close the plate ends with elements carrying a condition ('u', 't', or a driven body), "
                "or close the domain.", TruncatedPlateWarning, stacklevel=2)
        _warn_clamped_force_tips(mesh, stacklevel=3)
        self.mu0 = _ba._reference_mu(mu, None)
        kw = dict(geometry=geometry, mu=self.mu0, nu=nu, side=side, dr=dr, use_numba=use_numba, h_rows=h_rows,
                  t_rows=t_rows)
        kc = {}  # the two assemblies sample the same points: their kernels are built once
        M, _, rows = _ba.assemble(mesh, _stacklevel=3, _kernels=kc, **kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            CT, _, rows_t = _ba.assemble(mesh, _row_type="t", _kernels=kc, **kw)
        del kc
        self._kw = kw
        typ, el = rows["type"], rows["element"]
        n = M.shape[0]
        self.border = _ba.gauge_border(mesh, geometry=geometry, rows=rows, side=side, nu=nu)
        self.driven = _ba.driven_border(mesh, driven, geometry=geometry, rows=rows, side=side) if driven else None
        if self.driven is not None:
            _ba._check_driven_sides(mesh, self.driven, driven, side)
        self._k_gauge = 0 if self.border is None else len(self.border[2])
        n_m = n_u = 0
        if self.border is not None or self.driven is not None:
            E, Rb, (n_m, n_u, _, _) = _ba._border_system(mesh, M, rows, self.border, self.driven, CT, geometry, nu)
            self._M_solve = _factor(M, E, Rb, n_m)
        else:
            self._M_solve = _factor(M)
        self._n_u = n_u
        # the reaction sources (appended to x): their true tractions at the collocation points
        self._reactions = _ba.reaction_sources(mesh, geometry=geometry) if n_m else []
        CT_r = np.column_stack([_ba.row_field_values(mesh, rows, _ba._source_field(
            geometry, s["x"], s["y"], s["amplitude"], self.mu0, nu), geometry=geometry, row_type="t")
            for s in self._reactions]) if n_m else np.zeros((CT.shape[0], 0))
        CT = np.hstack([CT, CT_r])
        self.rows = rows

        # prescribed rows: the inputs (their rates). Zero rates: the homogeneous problem at those boundaries.
        # Driven bodies add one input per driven mode: the rate of its resultant (user units: force, torque).
        inp = np.flatnonzero(np.isin(typ, _PRESCRIBED))
        self._n_bc = len(inp)
        n_d = 0 if self.driven is None else len(self.driven.info)
        self.inputs = {"row": np.r_[inp, -np.ones(n_d, int)], "element": np.r_[el[inp], -np.ones(n_d, int)],
                       "component": np.r_[rows["component"][inp], np.arange(n_d)],
                       "type": np.r_[typ[inp], [name for _, name in self.driven.info] if n_d else []].astype(str)}
        Bv = np.zeros((n, len(inp) + n_d))
        Bv[inp, np.arange(len(inp))] = 1.0
        tail_in = np.zeros((self._k_gauge + n_d, len(inp) + n_d))
        for j, (g, name) in enumerate(self.driven.info if n_d else []):
            tail_in[self._k_gauge + j, len(inp) + j] = 1.0 / self.driven.scale[g] if name == "torque" else 1.0

        rh = mesh.rheology

        def params(e, s):  # alpha_M, alpha_K, tau_K, Kelvin on, for element e on side s (-1/+1)
            k = "minus" if s < 0 else "plus"
            return _rates(getattr(mesh, "mu_" + k)[e], rh["eta_" + k][e], rh["mu_K_" + k][e], rh["eta_K_" + k][e])

        # state points: every interface ("h") and fault ("s") collocation row, and every traction row whose
        # sampled side is viscous (its prescribed traction relaxes the material behind it)
        is_t = np.isin(typ, ("t", "t_local"))
        viscous_t = np.array([is_t[i] and sum(params(el[i], side)[:2]) > 0 for i in range(len(typ))], bool)
        pts = np.flatnonzero(np.isin(typ, ("s", "h")) | viscous_t)
        n_p = len(pts)
        self._pts = pts
        C = CT[pts]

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
            if is_t[i] and (p, side) in entry:  # true traction row: (mu/mu0) S.n = dt_given/dt + rho
                R[i, entry[(p, side)]] = 1.0
            if typ[i] == "h":
                e = el[i]
                mu_opp = mesh.mu_plus[e] if side < 0 else mesh.mu_minus[e]
                for s, sgn in ((-1, 1.0), (1, -1.0)):
                    if (p, s) in entry:  # antiplane force kernel sign: mu0 lap(u) = f delta
                        R[i, entry[(p, s)]] = -sgn * self.mu0 / mu_opp
        tail = np.hstack([np.zeros((tail_in.shape[0], n_r)), tail_in])
        X, mult = self._M_solve(np.column_stack([R, Bv]), tail, full=True)
        self._MinvR, self._MinvB = X[:, :n_r], X[:, n_r:]
        rig = mult[self._n_u:]  # rigid-motion rates of the driven bodies
        self._rig_R, self._rig_B = rig[:, :n_r], rig[:, n_r:]
        A = np.zeros((n_y, n_y))
        A[:n_p] = (C @ self._MinvR - S) @ Lam
        A[n_p:] = K
        G = np.zeros((n_y, Bv.shape[1]))
        G[:n_p] = C @ self._MinvB
        self.A, self.G, self._C, self._Lam = A, G, C, Lam
        self.n_p, self.n_K, self.n_y = n_p, n_K, n_y
        self.fault = np.flatnonzero(typ[pts] == "s")
        self.interface = np.flatnonzero(typ[pts] == "h")
        self.traction = np.flatnonzero(is_t[pts])
        self.state_info = {
            "kind": np.where(typ[pts] == "s", "fault", np.where(typ[pts] == "h", "interface", "traction")),
            "element": el[pts],
            "x": rows["x"][pts],
            "y": rows["y"][pts],
            "kelvin_point": np.array([r_pt[k] for k in range(n_r) if k_of_r[k] >= 0], int),
            "kelvin_side": np.array([r_side[k] for k in range(n_r) if k_of_r[k] >= 0], int),
        }
        self._modes = self._eig_cache = None

    # ------------------------------------------------------------------ inputs and initial state
    def input_vector(self, values, resultants=None):
        """Inputs (the columns of G) from an array shaped like `mesh.bc_value` (n_els, 2), or (n_els,), followed
        by the resultants of the driven bodies (default: the given force / torque values)."""
        v = np.zeros((self.mesh.n_els, 2)) if values is None else np.asarray(values, float)
        if v.ndim == 1:
            v = np.stack((v, np.zeros_like(v)), axis=1)
        nb = self._n_bc
        out = v[self.inputs["element"][:nb], self.inputs["component"][:nb]]
        if self.driven is None:
            return out
        if resultants is None:
            resultants = [val * (self.driven.scale[g] if name == "torque" else 1.0)
                          for (g, name), val in zip(self.driven.info, self.driven.values)]
        return np.r_[out, np.asarray(resultants, float)]

    def _tail(self, with_values=True, bg=None):
        """Right-hand side of the border rows: zero gauge rows, then the driven resultants (the given values
        and the background traction correction)."""
        if self.driven is None:
            return None
        t = np.zeros(self._k_gauge + len(self.driven.info))
        if with_values:
            t[self._k_gauge:] += self.driven.values
        if bg is not None:
            t[self._k_gauge:] += bg
        return t

    def rigid_rate(self, y, v=None):
        """Rigid-motion rates of the driven bodies for state y and input rates v: a list of dicts with
        "translation" (antiplane: d uz / dt) and "rotation" (plane strain), as `solve(return_driven=True)`."""
        if self.driven is None:
            raise ValueError("no driven bodies (ViscoelasticOperator(..., driven=[...]))")
        a = self._rig_R @ (self._Lam @ np.asarray(y, float))
        if v is not None:
            a = a + self._rig_B @ np.asarray(v, float)
        return _ba._rigid_report(self.driven, a, self.geometry)

    def _check_net_load(self, values):
        """Warn when a closed traction-only loop carries a net load: the operator adds no completion
        sources (unlike `solve`), so such data have no solution in its representation."""
        for s in _ba.completion_sources(self.mesh, geometry=self.geometry, mu=self.mu0, values=values):
            if s["relative"] > _ba._NET_LOAD_WARN:
                warnings.warn(
                    f"the closed loop of traction elements {s['elements'].min()}..{s['elements'].max()} carries a "
                    f"net load ({np.round(s['net'], 6).tolist()}); ViscoelasticOperator needs self-equilibrated "
                    f"loads on closed traction loops (it adds no point source), so this state is not reliable.",
                    _ba.NetLoadWarning, stacklevel=3)

    def _b(self, values, background=None):
        self._check_net_load(values)
        b = np.zeros(len(self.rows["type"]))
        b[self.inputs["row"][: self._n_bc]] = self.input_vector(self.mesh.bc_value if values is None
                                                                  else values)[: self._n_bc]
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
            kc = {}
            _, b, _ = _ba.assemble(m, background=background, _kernels=kc, **self._kw)
            _, bt, _ = _ba.assemble(m, background=background, _row_type="t", _kernels=kc, **self._kw)
        self._bg_tail = None if self.driven is None else self.driven.W @ bt
        return b, bt[self._pts]

    def initial_state(self, values=None, background=None):
        """The elastic state: tractions at the state points for the prescribed data `values` (default
        `mesh.bc_value`, e.g. a coseismic slip) and an optional background field, with zero viscous
        strain (Kelvin states zero)."""
        b = self._b(values)
        t_bg = np.zeros(self.n_p)
        tail_bg = None
        if background is not None:
            b_bg, bt = self._background_b(background)
            b = b + b_bg
            t_bg = -bt
            tail_bg = self._bg_tail
        x = self._M_solve(b, self._tail(True, tail_bg))
        y = np.zeros(self.n_y)
        y[: self.n_p] = self._C @ x + t_bg
        return y

    def background_rate(self, background):
        """g_r: the rate of change of the states from a background stress *rate* (the field passed as
        a `background` with the stress rate, e.g. `uniform_background(rate, ...)`)."""
        b, bt = self._background_b(background)
        g = np.zeros(self.n_y)
        xb = self._M_solve(b, self._tail(False, self._bg_tail))
        g[: self.n_p] = self._C @ xb - bt  # the BEM response plus the background traction itself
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

    def _eig(self):
        """Eigenvalues and eigenvectors of A, computed once (shared by `modes` and the stability check)."""
        if getattr(self, "_eig_cache", None) is None:
            self._eig_cache = np.linalg.eig(self.A)
        return self._eig_cache

    def modes(self):
        """Eigenvalues w, eigenvectors T and T^-1 of A (cached). A has many repeated eigenvalues (zero for
        elastic points and held tractions, one Kelvin rate per Burgers side), so T can be ill-conditioned;
        `relax` and `integral` then use matrix exponentials instead (`modes_reliable`)."""
        if self._modes is None:
            w, T = self._eig()
            Ti = np.linalg.inv(T)
            self._modes = (w, T, Ti)
            self._modes_ok = _cond_below(T, Ti, _MODES_COND)
        return self._modes

    @property
    def modes_reliable(self):
        """True when the eigenvectors of A are well conditioned (condition number below 1e8)."""
        self.modes()
        return self._modes_ok

    def _expm_integral(self, y0, t, forcing):
        """State and its time integral at times t for dy/dt = A y + f, y(0) = y0, from one matrix exponential of
        size n + 2 per time: with B = [[A, f, y0], [0, 0, 1], [0, 0, 0]], exp(B t) = [[E, c1, c2], ...] has
        E = exp(A t), c1 = int_0^t exp(A s) f ds and c2 = int_0^t y(s) ds, so y(t) = E y0 + c1."""
        n = self.n_y
        y0 = np.asarray(y0, float)
        B = np.zeros((n + 2, n + 2))
        B[:n, :n], B[:n, n + 1], B[n, n + 1] = self.A, y0, 1.0
        if forcing is not None:
            B[:n, n] = np.asarray(forcing, float)
        Y, I = np.empty((len(t), n)), np.empty((len(t), n))
        for k, ti in enumerate(t):
            E = sla.expm(B * ti)
            Y[k], I[k] = E[:n, :n] @ y0 + E[:n, n], E[:n, n + 1]
        return Y, I

    def relax(self, y0, t, v=None, g_r=None):
        """State at times t after y0 (closed form): T exp(Lambda t) T^-1 y0. With constant rates v (and
        background rate g_r) the forced response T phi(Lambda t) T^-1 (G v + g_r) is added, so
        constant creep or a constant loading rate need no time stepping."""
        w, T, Ti = self.modes()
        t = np.atleast_1d(np.asarray(t, float))
        if not self._modes_ok:
            y = self._expm_integral(y0, t, None)[0]
            if v is not None or g_r is not None:
                y = y + self.integral(self.rhs(np.zeros(self.n_y), v, g_r), t)
            return y
        c = Ti @ np.asarray(y0, complex)
        y = np.real((np.exp(np.outer(t, w)) * c[None]) @ T.T)
        if v is not None or g_r is not None:
            y = y + self.integral(self.rhs(np.zeros(self.n_y), v, g_r), t)
        return y

    def integral(self, y0, t, forcing=None):
        """Time integral from 0 to t of the state started at y0, (e^{wt} - 1)/w per mode (t for w = 0); with a
        constant `forcing` f (= G v + g_r) its response is added, (e^{wt} - 1 - wt)/w^2 per mode (t^2/2)."""
        w, T, Ti = self.modes()
        t = np.atleast_1d(np.asarray(t, float))
        if not self._modes_ok:
            return self._expm_integral(y0, t, forcing)[1]
        zero = np.abs(w)[None] < 1e-14 * max(1.0, np.abs(w).max())
        ws = np.where(w == 0, 1.0, w)[None]
        wt = np.outer(t, w)
        phi = np.where(zero, t[:, None], np.expm1(wt) / ws)
        out = (phi * (Ti @ np.asarray(y0, complex))[None]) @ T.T
        if forcing is not None:
            psi = np.where(zero, 0.5 * t[:, None] ** 2, (np.expm1(wt) - wt) / ws**2)
            out = out + (psi * (Ti @ np.asarray(forcing, complex))[None]) @ T.T
        return np.real(out)

    def asymptote(self, y0):
        """The t -> infinity limit from the eigenvalues (no time value): returns (y_inf, Iy) with y_inf the
        final state (the zero modes of y0) and Iy = integral_0^inf (y - y_inf) dt = sum over decaying modes
        of -c_k / lambda_k T_k. Raises if a zero mode carries relaxation (the integral would grow without
        bound, e.g. a viscous region with no free boundary to relax against)."""
        w, T, Ti = self.modes()
        if not self._modes_ok:
            warnings.warn("the eigenvectors of A are ill-conditioned (repeated eigenvalues), so the eigen-asymptote "
                          "may be inaccurate: check it against relax / displacement_change at a late time.",
                          RuntimeWarning, stacklevel=2)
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

    # ------------------------------------------------------------------ the state-space model
    def state_space(self, x_obs=None, y_obs=None, *, remote_mu=None, use_numba=None):
        """The linear time-invariant model for any integrator or coupling the user chooses:

            dy/dt = A y + B u,        velocity at the observation points = C y + D u.

        Inputs u (in this order): the rates of every prescribed row (`inputs`: slip rates, displacement
        rates, traction rates; zero = the homogeneous condition there), then, if `remote_mu` is given, the
        remote (far-field) stress rate components (sxz, syz) in a medium of shear modulus `remote_mu`.
        Outputs: the displacement rate uz at (x_obs, y_obs), if given (kernels evaluated once).
        States y: the true tractions at the state points (`fault`, `interface`, `traction` indices,
        positions in `state_info`), then the Kelvin-filtered tractions. Fault tractions are states, so a
        fault law reads them from y.
        """
        n_in = len(self.inputs["row"])
        B = [self.G]
        xdot_in = [self._MinvB]
        labels = [(str(t), int(e), int(c)) for t, e, c in
                  zip(self.inputs["type"], self.inputs["element"], self.inputs["component"])]
        bgs = []
        if remote_mu is not None:
            for name, comp in (("sxz", (1.0, 0.0)), ("syz", (0.0, 1.0))):
                bg = _ba.uniform_background(comp, geometry=self.geometry, mu=self.mu0, mu_medium=remote_mu)
                b, bt = self._background_b(bg)
                xb = self._M_solve(b, self._tail(False, self._bg_tail))
                g = np.zeros(self.n_y)
                g[: self.n_p] = self._C @ xb - bt
                B.append(g[:, None])
                xdot_in.append(xb[:, None])
                labels.append(("remote", name, -1))
                bgs.append(bg)
        B = np.hstack(B)
        Cm = Dm = None
        if x_obs is not None:
            xo, yo = _ba._obs(x_obs, y_obs)
            U, _, _ = _ba.get_kernels(xo, yo, self.mesh, geometry=self.geometry, mu=self.mu0,
                                      nu=self._kw["nu"], use_numba=use_numba)
            Uk = _ba.kernel_matrix(U[:, :, 0:1])
            if self._reactions:  # displacement of the reaction sources appended to x
                Uk = np.hstack([Uk] + [np.asarray(_ba._point_source_fields(
                    self.geometry, s["x"], s["y"], s["amplitude"], xo, yo, self.mu0, self._kw["nu"])["uz"],
                    float).reshape(-1, 1) for s in self._reactions])
            Cm = Uk @ (self._MinvR @ self._Lam)
            Dm = Uk @ np.hstack(xdot_in)
            for k, bg in enumerate(bgs):
                Dm[:, n_in + k] += np.asarray(bg(xo, yo)["uz"], float)
        return StateSpace(A=self.A, B=B, C=Cm, D=Dm, input_labels=labels, state_info=self.state_info,
                          fault=self.fault, interface=self.interface, traction=self.traction)

    # ------------------------------------------------------------------ outputs
    def _fields(self, xd, x_obs, y_obs, use_numba=None):
        """Fields of the unknowns xd; a 2-D xd (one solution per row, e.g. per time) gives a leading axis and
        builds the kernels once."""
        return _ba.evaluate_fields(self.mesh, xd, x_obs, y_obs, geometry=self.geometry, mu=self.mu0,
                                   use_numba=use_numba, completion=False, _stack=np.ndim(xd) == 2)

    def velocity(self, x_obs, y_obs, y, v=None, use_numba=None):
        """Displacement rate uz at observation points for state y and rates v."""
        return self._fields(self.xdot(y, v), x_obs, y_obs, use_numba)["uz"]

    def displacement_change(self, y0, t, x_obs, y_obs, v=None, use_numba=None):
        """uz(t) - uz(0) at the observation points (array (len(t), n_obs)), closed form, for constant input
        rates v (default none): the time integral of the velocity."""
        t = np.atleast_1d(np.asarray(t, float))
        f = None if v is None else self.G @ v
        Y = self.integral(y0, t, forcing=f)
        xd = (self._MinvR @ (self._Lam @ Y.T)).T
        if v is not None:
            xd = xd + np.outer(t, self._MinvB @ v)
        return self._fields(xd, x_obs, y_obs, use_numba)["uz"]

    def elastic_displacement(self, x_obs, y_obs, values=None, background=None, use_numba=None):
        """uz of the elastic solution for the prescribed data (the state at t = 0+)."""
        b = self._b(values, background)
        x = self._M_solve(b, self._tail(True, self._bg_tail if background is not None else None))
        f = _ba.evaluate_fields(self.mesh, x, x_obs, y_obs, geometry=self.geometry, mu=self.mu0,
                                use_numba=use_numba, background=background, completion=False)
        return f["uz"]
