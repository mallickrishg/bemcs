"""Plane-strain viscoelastic operator (viscoelastic_theory.md sections 3.1 to 3.5, stage 5).

The elastic response keeps its bulk modulus (nu < 1/2); the Maxwell and Kelvin elements carry deviatoric
strain only, so the viscous flow is incompressible. Its equivalent body force in a uniform region is the
pressure gradient mu0 grad P, P = pi / mu, carried by the pressure layer on the surfaces where P jumps
(`pressure_layer`). States at every point that touches viscous material: the traction vector, then per
viscous side the pressure, and for Burgers sides the Kelvin-filtered traction and pressure. All are those of
the modified stress sigma' (= the stress without gravity), whose deviatoric part is the constitutive one.

Rates (note 3.4, 3.5), with rho = (aM + aK) t - aK tK and pi = (aM + aK) p - aK pK on a side:

    'h' rows:  dF' - kappa dT = (mu0 / mu_opp) (rho_- - rho_+) + mu0 kappa P_side n
    't' rows:  (mu / mu0) dT = dt_given + rho - pi n        (on the material side)
    dt = (mu / mu0) dT - rho + pi n,   dp = (mu / mu0) p_hat - g_nu pi,   dtK = (t - tK) / tau,  dpK = ...

with dT including the pressure layer, and p_hat the reference pressure rate of the slip and line forces only.
Faults inside viscous regions are stage 7 and are refused.
"""

import warnings

import numpy as np

from . import bemAssembly as _ba
from . import pressure_layer as _pl
from .viscoelastic import TruncatedPlateWarning, ViscoelasticOperator, _factor, _rates


def _rows_from_kernels(mesh, rows, U, S, Ur=None, row_type=None, robin=True):
    """Row quantities of `assemble` (plane strain) for given source kernels at the sampled points:
    U (n_pts, n_src, 2) displacement, S (n_pts, n_src, 3) reference stress (sxx, syy, sxy), Ur the
    displacement at the Robin points. Returns (n_rows, n_src); slip and continuity rows are zero."""
    smp = rows["_sample"]
    nx, ny, sx, sy = smp["nx"], smp["ny"], smp["sx"], smp["sy"]
    ratio = smp["mu_side"] / smp["mu"]
    tx = S[:, :, 0] * nx[:, None] + S[:, :, 2] * ny[:, None]
    ty = S[:, :, 2] * nx[:, None] + S[:, :, 1] * ny[:, None]
    grav = smp.get("gravity")
    if grav is not None:
        _, robin_c, _, drho = _ba._gravity_roles(mesh)
    out = np.zeros((len(rows["type"]), U.shape[1]))
    for r, (t0, e, c, i) in enumerate(zip(rows["type"], rows["element"], rows["component"], rows["_point"])):
        if i < 0:
            continue
        t = t0 if row_type is None else row_type
        if t == "u":
            v = U[i, :, c]
        elif t == "u_local":
            dx, dy = (sx[i], sy[i]) if c == 0 else (nx[i], ny[i])
            v = dx * U[i, :, 0] + dy * U[i, :, 1]
        elif t == "t":
            v = ratio[i] * (tx[i] if c == 0 else ty[i])
        elif t == "t_local":
            dx, dy = (sx[i], sy[i]) if c == 0 else (nx[i], ny[i])
            v = ratio[i] * (dx * tx[i] + dy * ty[i])
        elif t == "h":
            kappa = _ba.interface_kappa(mesh.mu_minus[e], mesh.mu_plus[e], smp["side"])
            if smp["nodal"][i] >= 0:
                v = -kappa * (tx[i] if c == 0 else ty[i])
                gn = nx[i] if c == 0 else ny[i]
            else:
                R = mesh.els.rot_mats[e]
                v = -kappa * (R[0, c] * tx[i] + R[1, c] * ty[i])
                gn = R[0, c] * nx[i] + R[1, c] * ny[i]
            if grav is not None and drho[e] != 0:
                mu_opp = mesh.mu_plus[e] if smp["side"] < 0 else mesh.mu_minus[e]
                v = v - smp["mu"] / mu_opp * grav["g"] * drho[e] * gn * U[i, :, 1]
        else:  # "s": the slip rows do not see a field
            continue
        if grav is not None and robin and t in ("t", "t_local") and robin_c[e] != 0 and Ur is not None:
            dirn = (nx[i] if c == 0 else ny[i]) if t == "t" else float(c == 1)
            v = v + robin_c[e] * grav["g"] * dirn * Ur[i, :, 1]
        out[r] = v
    return out


def _material_side(mesh, e, side):
    """The material side of a traction element: the denser side when densities are given and differ,
    otherwise the side the operator samples (a traction boundary carries its material's properties on both)."""
    if mesh.density is not None:
        rm, rp = mesh.density["rho_minus"][e], mesh.density["rho_plus"][e]
        if rm != rp:
            return -1 if rm > rp else 1
    return side


class PlaneStrainViscoelasticOperator(ViscoelasticOperator):
    """`ViscoelasticOperator` in plane strain (built by `ViscoelasticOperator(mesh, geometry="planestrain",
    nu=...)`). Same interface: A, G, initial_state, relax, integral, displacement_change, velocity, asymptote,
    state_space. States (`state_info["kind"]`): "traction" vectors (x, y components), "pressure" per viscous
    side, "kelvin_traction", "kelvin_pressure". `gravity` (flat, {"g": g}) uses the densities of the mesh:
    the elastic-gravitational matrix of `solve(gravity=...)`. `pressure_offset`: the pressure states are
    sampled that many element lengths into each side (on the element the tangential stress next to a
    line-force layer is under-resolved for every h)."""

    def __init__(self, mesh, *, geometry="planestrain", mu=None, nu=None, side=-1, dr=1e-9, use_numba=None,
                 driven=None, gravity=None, pressure_offset=0.5):
        if nu is None:
            raise ValueError("plane strain needs nu (the elastic part keeps its bulk modulus: nu < 1/2)")
        if side not in (-1, 1):
            raise ValueError("side must be -1 or +1")
        if mesh.rheology is None:
            raise ValueError("the mesh has no rheology: Mesh(..., rheology=table)")
        self.mesh, self.geometry, self.side = mesh, geometry, side
        self.mu0 = _ba._reference_mu(mu, None)
        self.nu = nu
        self.gravity = _ba._check_gravity(gravity, geometry, mesh)
        rh = mesh.rheology
        visc = {s: np.isfinite(rh["eta_" + k]) for s, k in ((-1, "minus"), (1, "plus"))}
        labels = np.asarray(mesh.labels)
        bc = mesh.bc_type
        # boundary slip elements (traction and displacement conditions, no prescribed slip): a free surface, a
        # wall; their material side carries the states. Prescribed-slip elements on viscous material are faults.
        is_t = (labels == "s") & np.isin(bc, ("t", "t_local", "u", "u_local")).all(axis=1)
        faults = np.flatnonzero((labels == "s") & ~is_t & (visc[-1] | visc[1]))
        if len(faults):
            raise NotImplementedError(f"slip element(s) {faults[:10].tolist()} have a viscous side: faults inside "
                                      "viscous regions are stage 7 of viscoelastic_theory.md")
        from .domain import viscous_tips
        tips = viscous_tips(mesh, mesh.domain(geometry=geometry, side=side))
        if tips:
            warnings.warn("viscous interface(s) end at a truncation with no end condition (elements "
                          f"{[e for e, _ in tips[:4]]}); see TruncatedPlateWarning.", TruncatedPlateWarning, stacklevel=2)
        kw = dict(geometry=geometry, mu=self.mu0, nu=nu, side=side, dr=dr, use_numba=use_numba)
        self._kw = dict(kw, gravity=self.gravity)
        M, _, rows = _ba.assemble(mesh, _stacklevel=3, gravity=self.gravity, **kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            CT, _, _ = _ba.assemble(mesh, _row_type="t", gravity=self.gravity, _robin=False, **kw)
        self.rows = rows
        typ, rel, rcomp, rpt = rows["type"], rows["element"], rows["component"], rows["_point"]
        n_rows = len(typ)
        smp = rows["_sample"]

        # borders: free bodies (gauge), driven bodies (resultants)
        self.border = _ba.gauge_border(mesh, geometry=geometry, rows=rows, side=side, nu=nu, gravity=self.gravity)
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
        self._reactions = _ba.reaction_sources(mesh, geometry=geometry) if n_m else []
        if n_m:
            CT = np.hstack([CT, np.column_stack([_ba.row_field_values(mesh, rows, _ba._source_field(
                geometry, s["x"], s["y"], s["amplitude"], self.mu0, nu), geometry=geometry, row_type="t")
                for s in self._reactions])])
        n_x = CT.shape[1]

        # state points and relaxation entries (point, side)
        pts, entries = [], []  # entries: (point position, side, element)
        point_rows = {}
        for r in range(n_rows):
            if rpt[r] >= 0:
                point_rows.setdefault(int(rpt[r]), []).append(r)
        for i, rr in sorted(point_rows.items()):
            e = int(rel[rr[0]])
            t = typ[rr[0]]
            if t == "h":
                sides = [s for s in (-1, 1) if visc[s][e]]
            elif is_t[e]:
                m = _material_side(mesh, e, side)
                sides = [m] if visc[m][e] else []
                t = "b"  # a boundary point: tractions and/or displacements prescribed per component
            else:
                sides = []
            if sides:
                p = len(pts)
                pts.append((i, e, t, rr))
                for s in sides:
                    entries.append((p, s, e))
        n_pts, n_r = len(pts), len(entries)
        if not n_r:
            raise ValueError("no viscous material touches an interface or a traction boundary")
        par = []
        for (p, s, e) in entries:
            k = "minus" if s < 0 else "plus"
            mu_s = (mesh.mu_minus if s < 0 else mesh.mu_plus)[e]
            a_m, a_k, tau, on = _rates(mu_s, rh["eta_" + k][e], rh["mu_K_" + k][e], rh["eta_K_" + k][e])
            par.append((float(a_m), float(a_k), float(tau), bool(on), float(mu_s)))
        kel = [k for k in range(n_r) if par[k][3]]
        n_K = len(kel)
        kel_of = {k: j for j, k in enumerate(kel)}
        n_y = 2 * n_pts + n_r + 3 * n_K
        it = lambda p: (2 * p, 2 * p + 1)  # noqa: E731
        ip = lambda k: 2 * n_pts + k  # noqa: E731
        itK = lambda j: (2 * n_pts + n_r + 2 * j, 2 * n_pts + n_r + 2 * j + 1)  # noqa: E731
        ipK = lambda j: 2 * n_pts + n_r + 2 * n_K + j  # noqa: E731

        # relaxation rates as functions of the state: rho_k (2), pi_k (1); P_k = pi_k / mu_k
        Lrho = np.zeros((2 * n_r, n_y))
        Lpi = np.zeros((n_r, n_y))
        for k, ((p, s, e), (a_m, a_k, tau, on, mu_s)) in enumerate(zip(entries, par)):
            for c in range(2):
                Lrho[2 * k + c, it(p)[c]] = a_m + a_k
                if on:
                    Lrho[2 * k + c, itK(kel_of[k])[c]] = -a_k
            Lpi[k, ip(k)] = a_m + a_k
            if on:
                Lpi[k, ipK(kel_of[k])] = -a_k
        mu_k = np.array([q[4] for q in par])
        self._Lam = np.vstack([Lrho, Lpi])  # relaxation rates r = Lam y

        # pressure layer: zones of viscous material, their DtN maps, and the layer densities per unit P_k
        Ddbl, Dsgl, src_els = self._pressure_layer_densities(mesh, rows, pts, entries, visc, is_t, side, dr)
        sub_src = _ba._subset_els(mesh.els, np.asarray(src_els, int))
        # the layer's line force mu0 [P] n makes the reference traction jump across a viscous free surface: its
        # rows (sampled on the element, where slip alone leaves the traction continuous) read the layer on the
        # material side
        px, py = np.array(smp["x"], float), np.array(smp["y"], float)
        zone_slip = {int(e) for e in src_els if labels[e] == "s"}
        for i, e in enumerate(smp["owner"]):
            if int(e) in zone_slip:
                off = _material_side(mesh, int(e), side) * dr * smp["L"][i]
                px[i] += off * smp["nx"][i]
                py[i] += off * smp["ny"][i]
        Upl, Spl = _pl.element_kernels_pressure(px, py, sub_src, mu=self.mu0, nu=nu)
        Ue = np.einsum("osc,sk->ock", Upl[..., 0], Ddbl) + np.einsum("osc,sk->ock", Upl[..., 1], Dsgl)
        Se = np.einsum("osc,sk->ock", Spl[..., 0], Ddbl) + np.einsum("osc,sk->ock", Spl[..., 1], Dsgl)
        Ur = None
        if self.gravity is not None:
            Ur_raw, _ = _pl.element_kernels_pressure(smp["robin_x"], smp["robin_y"], sub_src, mu=self.mu0, nu=nu)
            Ur = np.einsum("osc,sk->ock", Ur_raw[..., 0], Ddbl) + np.einsum("osc,sk->ock", Ur_raw[..., 1], Dsgl)
        Ue_, Se_ = Ue.transpose(0, 2, 1), Se.transpose(0, 2, 1)
        A_pl = _rows_from_kernels(mesh, rows, Ue_, Se_, None if Ur is None else Ur.transpose(0, 2, 1))  # per P_k
        CT_pl = _rows_from_kernels(mesh, rows, Ue_, Se_, row_type="t", robin=False)
        self._pl = (Ddbl, Dsgl, sub_src)

        # right-hand sides of the rows: R_r maps r = [rho; pi] to the rows
        Rr = np.zeros((n_rows, 3 * n_r))
        by_point_side = {(p, s): k for k, (p, s, e) in enumerate(entries)}
        for p, (i, e, t, rr) in enumerate(pts):
            for r in rr:
                c = int(rcomp[r])
                n_vec = np.array([smp["nx"][i], smp["ny"][i]])
                if t == "h":
                    mu_opp = mesh.mu_plus[e] if side < 0 else mesh.mu_minus[e]
                    kappa = _ba.interface_kappa(mesh.mu_minus[e], mesh.mu_plus[e], side)
                    if smp["nodal"][i] >= 0:
                        proj = np.eye(2)[c]
                    else:
                        R = mesh.els.rot_mats[e]
                        proj = R[:, c]
                    for s, sgn in ((-1, 1.0), (1, -1.0)):
                        k = by_point_side.get((p, s))
                        if k is not None:
                            Rr[r, 2 * k:2 * k + 2] += sgn * self.mu0 / mu_opp * proj
                    k = by_point_side.get((p, side))
                    if k is not None:  # + mu0 kappa P_side n,  P = pi / mu
                        Rr[r, 2 * n_r + k] += self.mu0 * kappa / mu_k[k] * (proj @ n_vec)
                else:  # a traction component on the material side m: rho - pi n (displacement rows: nothing)
                    if typ[r] not in ("t", "t_local"):
                        continue
                    k = [kk for (pp, s), kk in by_point_side.items() if pp == p][0]
                    if typ[r] == "t":
                        proj = np.eye(2)[c]
                    else:
                        proj = np.array([smp["sx"][i], smp["sy"][i]]) if c == 0 else n_vec
                    Rr[r, 2 * k:2 * k + 2] += proj
                    Rr[r, 2 * n_r + k] -= proj @ n_vec
        Rr = np.hstack([Rr[:, :2 * n_r], Rr[:, 2 * n_r:] - A_pl / mu_k[None, :]])  # minus the pressure layer

        # prescribed rows (inputs) and the driven resultants
        inp = np.flatnonzero(np.isin(typ, ("s", "u", "u_local", "t", "t_local")))
        self._n_bc = len(inp)
        n_d = 0 if self.driven is None else len(self.driven.info)
        self.inputs = {"row": np.r_[inp, -np.ones(n_d, int)], "element": np.r_[rel[inp], -np.ones(n_d, int)],
                       "component": np.r_[rcomp[inp], np.arange(n_d)],
                       "type": np.r_[typ[inp], [nm for _, nm in self.driven.info] if n_d else []].astype(str)}
        Bv = np.zeros((n_rows, len(inp) + n_d))
        Bv[inp, np.arange(len(inp))] = 1.0
        tail_in = np.zeros((self._k_gauge + n_d, len(inp) + n_d))
        for j, (g, nm) in enumerate(self.driven.info if n_d else []):
            tail_in[self._k_gauge + j, len(inp) + j] = 1.0 / self.driven.scale[g] if nm == "torque" else 1.0
        tail = np.hstack([np.zeros((tail_in.shape[0], Rr.shape[1])), tail_in])
        X, mult = self._M_solve(np.column_stack([Rr, Bv]), tail, full=True)
        self._MinvR, self._MinvB = X[:, :Rr.shape[1]], X[:, Rr.shape[1]:]
        rig = mult[self._n_u:]
        self._rig_R, self._rig_B = rig[:, :Rr.shape[1]], rig[:, Rr.shape[1]:]

        # state sampling: tractions (true, of sigma'), pressures (local law)
        Ct = np.zeros((2 * n_pts, n_x))
        Ctpl = np.zeros((2 * n_pts, n_r))
        St = np.zeros((2 * n_pts, n_y))
        for p, (i, e, t, rr) in enumerate(pts):
            n_vec = np.array([smp["nx"][i], smp["ny"][i]])
            for r in rr:  # the two components of the point, global traction (CT uses _row_type "t")
                c = int(rcomp[r])
                Ct[2 * p + c] = CT[r]
                Ctpl[2 * p + c] = CT_pl[r] / mu_k  # per pi_k
            s_state = side if t == "h" else _material_side(mesh, e, side)
            k = by_point_side.get((p, s_state))
            if k is not None:
                St[2 * p:2 * p + 2] = -Lrho[2 * k:2 * k + 2] + np.outer(n_vec, Lpi[k])
        Cp = np.zeros((n_r, n_x))
        g_nu = (1 + nu) / (3 * (1 - nu))
        xs_, ys_ = [], []
        for (p, s, e) in entries:  # each side's pressure, sampled pressure_offset element lengths into that side
            i, r0 = pts[p][0], pts[p][3][0]
            off = s * pressure_offset * smp["L"][i]  # (the tangential stress next to a line-force layer is not
            # resolved on the element: 3.5 % low there for any h, accurate half an element length in)
            xs_.append(rows["x"][r0] + off * smp["nx"][i])
            ys_.append(rows["y"][r0] + off * smp["ny"][i])
        Pk = self._pressure_kernels(np.array(xs_), np.array(ys_))  # (n_r, n_x): reference mean stress
        Cp[:] = (mu_k / self.mu0)[:, None] * Pk
        self._Ct, self._Ctpl, self._St, self._Cp = Ct, Ctpl, St, Cp
        MR = self._MinvR @ self._Lam  # x rates per state
        A = np.zeros((n_y, n_y))
        A[:2 * n_pts] = Ct @ MR + Ctpl @ Lpi + St
        A[2 * n_pts:2 * n_pts + n_r] = Cp @ MR - g_nu * Lpi
        for k in kel:
            j = kel_of[k]
            tau = par[k][2]
            p = entries[k][0]
            for c in range(2):
                A[itK(j)[c], it(p)[c]] = 1 / tau
                A[itK(j)[c], itK(j)[c]] = -1 / tau
            A[ipK(j), ip(k)] = 1 / tau
            A[ipK(j), ipK(j)] = -1 / tau
        G = np.zeros((n_y, Bv.shape[1]))
        G[:2 * n_pts] = Ct @ self._MinvB
        G[2 * n_pts:2 * n_pts + n_r] = Cp @ self._MinvB
        self.A, self.G = A, G
        self.n_pts, self.n_r, self.n_K, self.n_y = n_pts, n_r, n_K, n_y
        self.n_p = 2 * n_pts + n_r  # tractions and pressures (the non-Kelvin states)
        self._Lpi, self._mu_k = Lpi, mu_k
        kind = ["traction"] * (2 * n_pts) + ["pressure"] * n_r + ["kelvin_traction"] * (2 * n_K) + ["kelvin_pressure"] * n_K
        self.state_info = {
            "kind": np.array(kind),
            "point": np.r_[np.repeat(np.arange(n_pts), 2), [q[0] for q in entries], np.repeat([entries[k][0] for k in kel], 2),
                           [entries[k][0] for k in kel]].astype(int),
            "side": np.r_[np.zeros(2 * n_pts), [q[1] for q in entries], np.repeat([entries[k][1] for k in kel], 2),
                          [entries[k][1] for k in kel]].astype(int),
            "component": np.r_[np.tile([0, 1], n_pts), -np.ones(n_r), np.tile([0, 1], n_K), -np.ones(n_K)].astype(int),
            "element": np.array([pts[p][1] for p in range(n_pts)]),
            "x": np.array([rows["x"][q[3][0]] for q in pts]), "y": np.array([rows["y"][q[3][0]] for q in pts]),
        }
        self.traction = np.arange(2 * n_pts)
        self.pressure = np.arange(2 * n_pts, 2 * n_pts + n_r)
        self.interface = np.flatnonzero(np.repeat([q[2] == "h" for q in pts], 2))
        self.fault = np.zeros(0, int)
        self._pts, self._entries = pts, entries
        self._modes = None

    # ------------------------------------------------------------------ construction helpers
    def _pressure_kernels(self, x, y):
        """Reference mean stress (1 + nu) (sxx + syy) / 3 of every unknown of x at (x, y)."""
        mesh = self.mesh
        U, S, _ = _ba.get_kernels(x, y, mesh, geometry="planestrain", mu=self.mu0, nu=self.nu,
                                  use_numba=self._kw["use_numba"])
        if self.gravity is not None:
            add = _ba._fault_term_kernels(mesh, x, y, geometry="planestrain", mu=self.mu0, nu=self.nu,
                                         g=self.gravity["g"], use_numba=self._kw["use_numba"], side=self.side)
            if add is not None:
                S = S + add[1]
        sxx = _ba.kernel_matrix(S[:, :, 0:1])
        syy = _ba.kernel_matrix(S[:, :, 1:2])
        P = (1 + self.nu) / 3 * (sxx + syy)
        if self._reactions:
            cols = []
            for s in self._reactions:
                f = _ba._point_source_fields("planestrain", s["x"], s["y"], s["amplitude"], x, y, self.mu0, self.nu)
                cols.append((1 + self.nu) / 3 * (np.asarray(f["sxx"]) + np.asarray(f["syy"])))
            P = np.hstack([P, np.column_stack(cols)])
        return P

    def _pressure_layer_densities(self, mesh, rows, pts, entries, visc, is_t, side, dr):
        """Densities of the pressure layer per unit P_k: ([P] ramps, [dP/dn] ramps, source elements)."""
        els = mesh.els
        labels = np.asarray(mesh.labels)
        # element sides facing viscous material on surfaces where P jumps
        zone_sides = []
        for e in range(mesh.n_els):
            if labels[e] == "f":
                zone_sides += [(e, s) for s in (-1, 1) if visc[s][e]]
            elif is_t[e]:
                m = _material_side(mesh, e, side)
                if visc[m][e]:
                    zone_sides.append((e, m))
        # zones: connected through shared nodes on the same region side
        dom = mesh.domain(geometry="planestrain", side=side)
        key = {}
        for e, s in zone_sides:
            key[(e, s)] = dom.region_of.get((e, s), -1)
        node = lambda e, k: (float(els.x1[e]), float(els.y1[e])) if k == 0 else (float(els.x2[e]), float(els.y2[e]))  # noqa: E731
        parent = {zs: zs for zs in zone_sides}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        at = {}
        for zs in zone_sides:
            for k in (0, 1):
                at.setdefault((node(zs[0], k), key[zs]), []).append(zs)
        for v in at.values():
            for zs in v[1:]:
                parent[find(zs)] = find(v[0])
        zones = {}
        for zs in zone_sides:
            zones.setdefault(find(zs), []).append(zs)
        # point values: entry k <-> (point, side); trapezoid amplitudes for force elements
        by_es = {}
        for k, (p, s, e) in enumerate(entries):
            by_es[(e, s)] = k
        f_idx = mesh.elements("force") if "force" in mesh.kinds else np.zeros(0, int)
        Tf = mesh.transform("force", geometry="antiplane") if len(f_idx) else None  # (2 n_f, n_trap)
        f_local = {int(e): j for j, e in enumerate(f_idx)}
        f_points = [p for p, q in enumerate(pts) if q[2] == "h"]
        conn = mesh.patch_connectivity("force") if len(f_idx) and mesh.basis["force"] == "trapezoid" else None
        trap_of_point = {}
        if conn is not None:
            centre_to_trap = {int(c): j for j, c in enumerate(conn[:, 1])}
            for p in f_points:
                trap_of_point[p] = centre_to_trap.get(pts[p][1])
        n_r = len(entries)
        Ddbl_cols, Dsgl_cols, src = [], [], []
        for z, zs_list in zones.items():
            zel = [e for e, _ in zs_list]
            zsd = np.array([s for _, s in zs_list])
            zk = sorted(by_es[(e, s)] for e, s in zs_list if (e, s) in by_es)  # the zone's points
            if not zk:
                continue
            col = {k: j for j, k in enumerate(zk)}
            m = len(zel)
            Qp = np.zeros((2 * m, len(zk)))
            Qq = np.zeros((2 * m, len(zk)))
            slip_centre = {}
            for a, (e, s) in enumerate(zs_list):
                if (e, s) in by_es and labels[e] == "s":
                    slip_centre[e] = col[by_es[(e, s)]]
            # node values of P on slip elements: the mean of the centres sharing the node. (At a corner of the zone
            # this carries an O(h) error that the DtN map turns into an O(1) error in dP/dn on the corner elements,
            # and a small positive eigenvalue appears with gravity. Extrapolating along each side removes both but
            # stops the solution converging - the true pressure is not smooth at a corner. Open, note 3.5a.)
            node_vals = {}
            for a, (e, s) in enumerate(zs_list):
                if labels[e] == "s" and e in slip_centre:
                    for kk in (0, 1):
                        node_vals.setdefault(node(e, kk), []).append(slip_centre[e])
            for a, (e, s) in enumerate(zs_list):
                if labels[e] == "f":
                    j = f_local[e]
                    for kk in range(len(zk)):
                        p = entries[zk[kk]][0]
                        tr = trap_of_point.get(p)
                        if tr is not None and entries[zk[kk]][1] == s:
                            Qp[2 * a:2 * a + 2, kk] += Tf[2 * j:2 * j + 2, tr]
                    Qq[2 * a:2 * a + 2] = Qp[2 * a:2 * a + 2]
                else:
                    for r_, kk in ((0, 1), (1, 0)):  # ramp 0 = node x2 (node index 1), ramp 1 = node x1
                        vals = node_vals.get(node(e, kk), [])
                        for cidx in vals:
                            Qp[2 * a + r_, cidx] += 1.0 / len(vals)
                    if e in slip_centre:
                        Qq[2 * a:2 * a + 2, slip_centre[e]] = 1.0
                    else:  # a tip element (no point): the value of a neighbour
                        vals = node_vals.get(node(e, 0), []) + node_vals.get(node(e, 1), [])
                        if vals:
                            Qq[2 * a:2 * a + 2, vals[0]] = 1.0
            # points moved into the zone
            xin, yin = [], []
            for k in zk:
                p, s, e = entries[k]
                i, _, _, rr = pts[p]
                off = s * dr * rows["_sample"]["L"][i]
                xin.append(rows["x"][rr[0]] + off * els.x_normals[e])
                yin.append(rows["y"][rr[0]] + off * els.y_normals[e])
            zels = _ba._subset_els(els, np.array(zel, int))
            D = _pl.dtn(zels, zsd, Qp, Qq, np.array(xin), np.array(yin), closed=True)
            # densities: [P] = side * P, [dP/dn] = -q (smooth ramps)
            sel = np.zeros((len(zk), n_r))
            sel[np.arange(len(zk)), zk] = 1.0
            Ddbl_cols.append((np.repeat(zsd, 2)[:, None] * Qp) @ sel)
            Dsgl_cols.append(-(Qp @ D) @ sel)
            src += zel
        Ddbl = np.vstack(Ddbl_cols)
        Dsgl = np.vstack(Dsgl_cols)
        return Ddbl, Dsgl, src

    # ------------------------------------------------------------------ states and outputs
    def _background_b(self, background):
        import copy
        m = copy.copy(self.mesh)
        m.bc_value = np.zeros_like(self.mesh.bc_value) if self.mesh.bc_value is not None else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, b, _ = _ba.assemble(m, background=background, **self._kw)
            _, bt, _ = _ba.assemble(m, background=background, _row_type="t", _robin=False, **self._kw)
        self._bg_tail = None if self.driven is None else self.driven.W @ bt
        rows_t = np.array([r for (_, _, _, rr) in self._pts for r in sorted(rr, key=lambda q: self.rows["component"][q])])
        return b, bt[rows_t]

    def initial_state(self, values=None, background=None):
        """Elastic state: tractions and pressures (of sigma') at the state points for the prescribed data and an
        optional background field; Kelvin states zero."""
        b = self._b(values)
        t_bg, p_bg, tail_bg = np.zeros(2 * self.n_pts), np.zeros(self.n_r), None
        if background is not None:
            b_bg, bt = self._background_b(background)
            b, t_bg, tail_bg = b + b_bg, -bt, self._bg_tail
            xs = np.array([self.rows["x"][self._pts[p][3][0]] for p, s, e in self._entries])
            ys = np.array([self.rows["y"][self._pts[p][3][0]] for p, s, e in self._entries])
            f = background(xs, ys)
            p_bg = self._mu_k / self.mu0 * (1 + self.nu) / 3 * (np.asarray(f["sxx"]) + np.asarray(f["syy"]))
        x = self._M_solve(b, self._tail(True, tail_bg))
        y = np.zeros(self.n_y)
        y[:2 * self.n_pts] = self._Ct @ x + t_bg
        y[2 * self.n_pts:2 * self.n_pts + self.n_r] = self._Cp @ x + p_bg
        return y

    def background_rate(self, background):
        raise NotImplementedError("background rates in plane strain: not implemented yet")

    def _layer_displacement(self, x_obs, y_obs, pi):
        """Displacement of the pressure layer for the relaxation pressures pi (n_r,) or (n_t, n_r)."""
        Ddbl, Dsgl, sub = self._pl
        U, _ = _pl.element_kernels_pressure(x_obs, y_obs, sub, mu=self.mu0, nu=self.nu)
        P = np.atleast_2d(pi) / self._mu_k[None, :]
        u = np.einsum("osc,sk,tk->toc", U[..., 0], Ddbl, P) + np.einsum("osc,sk,tk->toc", U[..., 1], Dsgl, P)
        return u

    def _fields(self, xd, x_obs, y_obs, use_numba=None):
        return _ba.evaluate_fields(self.mesh, xd, x_obs, y_obs, geometry=self.geometry, mu=self.mu0, nu=self.nu,
                                   use_numba=use_numba, completion=False, gravity=self.gravity, mu_field="reference")

    def velocity(self, x_obs, y_obs, y, v=None, use_numba=None):
        """Displacement rate (ux, uy) at the observation points, (n_obs, 2)."""
        f = self._fields(self.xdot(y, v), x_obs, y_obs, use_numba)
        u = np.column_stack([np.ravel(f["ux"]), np.ravel(f["uy"])])
        return u + self._layer_displacement(x_obs, y_obs, self._Lpi @ np.asarray(y, float))[0]

    def displacement_change(self, y0, t, x_obs, y_obs, v=None, use_numba=None):
        """u(t) - u(0) at the observation points, (len(t), n_obs, 2), closed form for constant input rates v."""
        t = np.atleast_1d(np.asarray(t, float))
        f = None if v is None else self.G @ v
        Y = self.integral(y0, t, forcing=f)
        xd = (self._MinvR @ (self._Lam @ Y.T)).T
        if v is not None:
            xd = xd + np.outer(t, self._MinvB @ v)
        out = []
        for x in xd:
            g = self._fields(x, x_obs, y_obs, use_numba)
            out.append(np.column_stack([np.ravel(g["ux"]), np.ravel(g["uy"])]))
        return np.array(out) + self._layer_displacement(x_obs, y_obs, (self._Lpi @ Y.T).T)

    def elastic_displacement(self, x_obs, y_obs, values=None, background=None, use_numba=None):
        """(ux, uy) of the elastic solution for the prescribed data (the state at t = 0+), (n_obs, 2)."""
        b = self._b(values, background)
        x = self._M_solve(b, self._tail(True, self._bg_tail if background is not None else None))
        f = _ba.evaluate_fields(self.mesh, x, x_obs, y_obs, geometry=self.geometry, mu=self.mu0, nu=self.nu,
                                use_numba=use_numba, background=background, completion=False, gravity=self.gravity,
                                mu_field="reference")
        return np.column_stack([np.ravel(f["ux"]), np.ravel(f["uy"])])

    def relaxed_displacement_change(self, y0, x_obs, y_obs, use_numba=None):
        _, Iy = self.asymptote(y0)
        g = self._fields(self._MinvR @ (self._Lam @ Iy), x_obs, y_obs, use_numba)
        u = np.column_stack([np.ravel(g["ux"]), np.ravel(g["uy"])])
        return u + self._layer_displacement(x_obs, y_obs, self._Lpi @ Iy)[0]

    def state_space(self, *a, **k):
        raise NotImplementedError("state_space in plane strain: not implemented yet")
