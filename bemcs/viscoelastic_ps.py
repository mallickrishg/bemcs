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


class ThinLayerResolutionWarning(UserWarning):
    """Elements longer than the gap to a facing surface (for example a lid thinner than its elements, with the free
    surface above its base): the fields of the facing surface vary over the gap, which point collocation on longer
    elements cannot follow. In a viscoelastic operator without gravity this leaves small spurious growing modes
    (session ve-instability: element length 4 x gap gave +1.4e-2, 2 x gap with graded tips +1e-4; at most the gap,
    and a fifth of it at open chain ends, none). Refine to element length <= gap; grade open ends to gap / 5."""


def _thin_layer_issues(mesh, factor=1.0, tip_factor=4.0):
    """(element, gap / length) for elements whose centre lies closer to an element of another chain (not
    sharing a node) than factor times its length, or tip_factor times at an open chain end."""
    els = mesh.els
    x1, y1, x2, y2 = (np.asarray(v, float) for v in (els.x1, els.y1, els.x2, els.y2))
    xc, yc, L = np.asarray(els.x_centers, float), np.asarray(els.y_centers, float), np.asarray(els.lengths, float)
    chain_of = np.full(mesh.n_els, -1)
    for c, (chain, _) in enumerate(_ba._chains(els)):
        chain_of[chain] = c
    use = {}
    for e in range(mesh.n_els):
        for q in ((x1[e], y1[e]), (x2[e], y2[e])):
            use[q] = use.get(q, 0) + 1
    tip = np.array([use[(x1[e], y1[e])] == 1 or use[(x2[e], y2[e])] == 1 for e in range(mesh.n_els)])
    dx, dy = x2 - x1, y2 - y1
    L2 = dx * dx + dy * dy
    out = []
    for e in range(mesh.n_els):
        t = np.clip(((xc[e] - x1) * dx + (yc[e] - y1) * dy) / L2, 0.0, 1.0)
        d = np.hypot(xc[e] - (x1 + t * dx), yc[e] - (y1 + t * dy))
        shares = ((np.isclose(x1, x1[e]) & np.isclose(y1, y1[e])) | (np.isclose(x1, x2[e]) & np.isclose(y1, y2[e]))
                  | (np.isclose(x2, x1[e]) & np.isclose(y2, y1[e])) | (np.isclose(x2, x2[e]) & np.isclose(y2, y2[e])))
        other = (chain_of != chain_of[e]) & ~shares
        if not other.any():
            continue
        gap = d[other].min()
        lim = (tip_factor if tip[e] else factor) * L[e]
        if gap < lim * (1 - 1e-6):
            out.append((e, gap / L[e]))
    return out


class SpuriousGrowthWarning(UserWarning):
    """The plane-strain viscoelastic operator has an eigenvalue with positive real part. A passive viscoelastic
    medium (with stable density layering) does not grow, so the mode is a discretization defect: an unresolved
    truncated end, a corner, or (with gravity) a gauge length that is too short. See `check_stability`."""


def _rows_from_kernels(mesh, rows, U, S, Ur=None, row_type=None, robin=True, Uc=None):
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
        sg = smp["selfgrav"]
        if sg is not None and Uc is None and row_type is None:
            raise ValueError("self-gravity rows need the displacement of the sources on the density surfaces (Uc)")
        sigma = _ba._surface_mass(sg, *Uc) if sg is not None and Uc is not None else None
        chi_h = _ba._chi_rows(smp["field_h"], U, smp["phi_h"], sigma)  # g u_e + phi_1 (interface rows)
        chi_r = _ba._chi_rows(smp["field_r"], Ur, smp["phi_r"], sigma) if Ur is not None else None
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
                v = v - smp["mu"] / mu_opp * drho[e] * gn * chi_h[i]
        else:  # "s": the slip rows do not see a field
            continue
        if grav is not None and robin and t in ("t", "t_local") and robin_c[e] != 0 and Ur is not None:
            dirn = (nx[i] if c == 0 else ny[i]) if t == "t" else float(c == 1)
            v = v + robin_c[e] * dirn * chi_r[i]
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
                 driven=None, gravity=None, pressure_offset=0.5, check_stability=True):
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
        self._inverted = self.gravity is not None and _ba._warn_inverted_density(mesh, self.gravity, stacklevel=3)
        thin = _thin_layer_issues(mesh)
        if thin:
            worst = min(thin, key=lambda q: q[1])
            warnings.warn(
                f"{len(thin)} element(s) are longer than the gap to a facing surface (worst: element {worst[0]}, gap "
                f"= {worst[1]:.2g} x its length): point collocation cannot follow the fields of the facing surface, "
                "which leaves spurious growing modes in the viscoelastic operator (without gravity especially). "
                "Refine to element length <= gap, and grade open chain ends to about gap / 5.",
                ThinLayerResolutionWarning, stacklevel=3)
        rh = mesh.rheology
        visc = {s: np.isfinite(rh["eta_" + k]) for s, k in ((-1, "minus"), (1, "plus"))}
        labels = np.asarray(mesh.labels)
        bc = mesh.bc_type
        # boundary slip elements (traction and displacement conditions, no prescribed slip): a free surface, a
        # wall; their material side carries the states. Prescribed-slip elements on viscous material are faults.
        is_t = (labels == "s") & np.isin(bc, ("t", "t_local", "u", "u_local")).all(axis=1)
        # faults on viscous material: prescribed-slip elements with a viscous side (note 3.6); their slip rows are
        # unchanged, their faces carry states and the pressure layer
        self._is_fault = (labels == "s") & ~is_t & (visc[-1] | visc[1])
        # a traction element with viscous material on both sides is a free boundary (its properties on both sides
        # by convention) unless the densities say both sides are material: then it is a crack, not supported
        if mesh.density is not None:
            rm_, rp_ = mesh.density["rho_minus"], mesh.density["rho_plus"]
            cracks = np.flatnonzero(is_t & visc[-1] & visc[1] & (rm_ > 0) & (rp_ > 0))
            if len(cracks):
                raise NotImplementedError(f"traction element(s) {cracks[:10].tolist()} have viscous material and density "
                                          "on both sides (cracks inside viscous material): not implemented; faults with "
                                          "prescribed slip are")
        from .domain import viscous_tips
        tips = viscous_tips(mesh, mesh.domain(geometry=geometry, side=side), include_boundaries=True)
        if tips:
            warnings.warn(
                f"the boundary of a viscous region ends at a truncation (elements {[e for e, _ in tips[:4]]}): the "
                "region is open. A relaxed plate above it transmits its force without decay (TruncatedPlateWarning), "
                "and the pressure layer of an open region drops its far boundary, which is harmless only when the "
                "viscous pressure decays faster than 1/r: sources with a net volume (opening slip) or a net load give "
                "a truncation error that does not vanish (note 3.5a). Close the viscous region where possible; "
                "otherwise extend the mesh far from the sources, and grade the elements down toward the truncation "
                "(to about a fifth of the plate thickness at its ends: coarse end elements under a plate that ends "
                "there carry a spurious growing mode).",
                TruncatedPlateWarning, stacklevel=2)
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
            elif self._is_fault[e]:
                sides = [s for s in (-1, 1) if visc[s][e]]
                t = "f"  # a fault face pair: the pressure jumps across it (note 3.6)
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
        # traction slots: one traction vector per point, sampled on `side` (for a fault, just off its `side` face:
        # the layers make the reference traction jump there). A fault point also carries the jump J = t_+ - t_- of
        # the true traction (non-zero where the moduli differ across the fault), with dJ/dt from the elastic
        # response only (slip, line forces): the other face's traction is t -/+ J. (Independent tractions on
        # the two faces drift by the interpolation error of the pressure layer's jump, which the fault line force
        # then amplifies.)
        slots, slot_of = [], {}
        for p, (i, e, t, rr) in enumerate(pts):
            s = side if t == "f" else None
            slot_of[(p, None)] = len(slots)
            slots.append((p, s))
        slot_for = lambda p, s: slot_of[(p, None)]  # noqa: E731
        n_sl = len(slots)
        f_pts = [p for p in range(n_pts) if pts[p][2] == "f"]
        jump_of = {p: j for j, p in enumerate(f_pts)}
        n_J = 2 * len(f_pts)
        n_y = 2 * n_sl + n_r + 3 * n_K + n_J
        it = lambda q: (2 * q, 2 * q + 1)  # noqa: E731  (q: a slot)
        ip = lambda k: 2 * n_sl + k  # noqa: E731
        itK = lambda j: (2 * n_sl + n_r + 2 * j, 2 * n_sl + n_r + 2 * j + 1)  # noqa: E731
        ipK = lambda j: 2 * n_sl + n_r + 2 * n_K + j  # noqa: E731
        iJ = lambda p: (2 * n_sl + n_r + 3 * n_K + 2 * jump_of[p], 2 * n_sl + n_r + 3 * n_K + 2 * jump_of[p] + 1)  # noqa: E731

        # relaxation rates as functions of the state: rho_k (2), pi_k (1); P_k = pi_k / mu_k
        Lrho = np.zeros((2 * n_r, n_y))
        Lpi = np.zeros((n_r, n_y))
        for k, ((p, s, e), (a_m, a_k, tau, on, mu_s)) in enumerate(zip(entries, par)):
            for c in range(2):
                Lrho[2 * k + c, it(slot_for(p, s))[c]] = a_m + a_k
                if p in jump_of and s != side:  # the other face: t + J (side -1) or t - J (side +1)
                    Lrho[2 * k + c, iJ(p)[c]] = (a_m + a_k) * (1.0 if s > 0 else -1.0)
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
        # the jump part of the layer, the line force mu0 [P] n, lies on the mesh boundary where the zone meets a
        # boundary (free surface, wall, base): there the rows prescribe the material-side traction or displacement,
        # so a line force on the boundary itself does not change the solution, and it is dropped (note 3.5a). Kept,
        # it carries a field that is log-singular at polygon corners (the Hessian of a polygon's potential), which
        # the slip cannot cancel: an O(1) residual at corner elements and a growing eigenvalue for a confined zone.
        # The layer that remains is the volume part, zero for uniform P. On interfaces the jump is dropped too: the
        # 'h' rows carry the whole line force F'' (elastic contrast plus the jump of the deviatoric viscous traction
        # rho - pi n), so the isotropic part does not enter twice through two bases (trapezoids for F', element
        # ramps for the layer), which left the hydrostatic state of a closed viscous core with a growing O(h) rate
        # (G7 ring 5.7e-4). Faults keep the jump (their faces carry the pressure jump and the fault line force).
        bnd = [j for j, e in enumerate(src_els) if labels[e] in ("s", "f") and not self._is_fault[e]]
        corr = None
        if bnd:
            ramps = np.ravel([[2 * j, 2 * j + 1] for j in bnd])
            Fd = np.zeros((len(ramps), 2, n_r))
            Fd[:, 1, :] = Ddbl[ramps]  # local normal direction; c_f = 1 (the H double layer of uniform P)
            corr = (_ba.Mesh(_ba._subset_els(mesh.els, np.asarray(src_els, int)[bnd]), labels="force",
                             basis={"force": "linear"}), Fd)
        self._pl = (Ddbl, Dsgl, sub_src, corr)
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
        Ue, Se = self._layer_kernels(px, py)
        Ur = None
        if self.gravity is not None:
            Ur = self._layer_kernels(smp["robin_x"], smp["robin_y"])[0]
        Ue_, Se_ = Ue.transpose(0, 2, 1), Se.transpose(0, 2, 1)
        sg = smp.get("selfgrav")
        Uc_pl = None
        if sg is not None:  # the layer's displacement on the density surfaces (self-gravity)
            Uc_pl = []
            for qx, qy in ((sg["xm"], sg["ym"]), (sg["xp"], sg["yp"])):
                Uc_pl.append(self._layer_kernels(qx, qy)[0].transpose(0, 2, 1))
        A_pl = _rows_from_kernels(mesh, rows, Ue_, Se_, None if Ur is None else Ur.transpose(0, 2, 1),
                                  Uc=Uc_pl)  # per P_k
        CT_pl = _rows_from_kernels(mesh, rows, Ue_, Se_, row_type="t", robin=False)

        # the viscous line force on faults, mu0 (rho_-/mu_- - rho_+/mu_+): zero when the traction is continuous,
        # non-zero when it jumps, on linear ramps along the fault (per rho component)
        self._fl = self._fault_layer(mesh, pts, entries, mu_k, n_r)
        A_fl = np.zeros((n_rows, 2 * n_r))
        if self._fl is not None:
            Uf, Sf = self._fault_layer_kernels(px, py)
            Urf = self._fault_layer_kernels(smp["robin_x"], smp["robin_y"])[0] if self.gravity is not None else None
            Uc_fl = None
            if sg is not None:
                Uc_fl = [self._fault_layer_kernels(qx, qy)[0].transpose(0, 2, 1)
                         for qx, qy in ((sg["xm"], sg["ym"]), (sg["xp"], sg["yp"]))]
            A_fl = _rows_from_kernels(mesh, rows, Uf.transpose(0, 2, 1), Sf.transpose(0, 2, 1),
                                      None if Urf is None else Urf.transpose(0, 2, 1), Uc=Uc_fl)
            CT_fl = _rows_from_kernels(mesh, rows, Uf.transpose(0, 2, 1), Sf.transpose(0, 2, 1), row_type="t",
                                       robin=False)

        # right-hand sides of the rows: R_r maps r = [rho; pi] to the rows
        Rr = np.zeros((n_rows, 3 * n_r))
        by_point_side = {(p, s): k for k, (p, s, e) in enumerate(entries)}
        for p, (i, e, t, rr) in enumerate(pts):
            for r in rr:
                c = int(rcomp[r])
                n_vec = np.array([smp["nx"][i], smp["ny"][i]])
                if t == "h":
                    mu_opp = mesh.mu_plus[e] if side < 0 else mesh.mu_minus[e]
                    if smp["nodal"][i] >= 0:
                        proj = np.eye(2)[c]
                    else:
                        R = mesh.els.rot_mats[e]
                        proj = R[:, c]
                    for s, sgn in ((-1, 1.0), (1, -1.0)):
                        k = by_point_side.get((p, s))
                        if k is not None:  # the jump of the deviatoric viscous traction rho - pi n, per side
                            Rr[r, 2 * k:2 * k + 2] += sgn * self.mu0 / mu_opp * proj
                            Rr[r, 2 * n_r + k] -= sgn * self.mu0 / mu_opp * (proj @ n_vec)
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
        Rr = np.hstack([Rr[:, :2 * n_r] - A_fl, Rr[:, 2 * n_r:] - A_pl / mu_k[None, :]])  # minus both layers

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
        Ct = np.zeros((2 * n_sl, n_x))
        Ctpl = np.zeros((2 * n_sl, n_r))
        Ctfl = np.zeros((2 * n_sl, 2 * n_r))
        St = np.zeros((2 * n_sl, n_y))
        face_slots = [q for q, (p, s) in enumerate(slots) if s is not None]
        if face_slots:  # fault faces: the traction sampled just off the element on that face
            fx, fy, fmu = [], [], []
            for q in face_slots:
                p, s = slots[q]
                i, e = pts[p][0], pts[p][1]
                off = s * dr * smp["L"][i]
                fx.append(rows["x"][pts[p][3][0]] + off * smp["nx"][i])
                fy.append(rows["y"][pts[p][3][0]] + off * smp["ny"][i])
                fmu.append((mesh.mu_minus if s < 0 else mesh.mu_plus)[e])
            Tx, Tpl, Tfl = self._face_tractions(np.array(fx), np.array(fy), np.array(fmu), [pts[slots[q][0]][0] for q in face_slots],
                                                smp, Ddbl, Dsgl, sub_src)
        for q, (p, s) in enumerate(slots):
            i, e, t, rr = pts[p]
            n_vec = np.array([smp["nx"][i], smp["ny"][i]])
            if s is None:
                for r in rr:  # the two components of the point, global traction (CT uses _row_type "t")
                    c = int(rcomp[r])
                    Ct[2 * q + c] = CT[r]
                    Ctpl[2 * q + c] = CT_pl[r] / mu_k  # per pi_k
                    if self._fl is not None:
                        Ctfl[2 * q + c] = CT_fl[r]
                s_state = side if t == "h" else _material_side(mesh, e, side)
            else:
                j = face_slots.index(q)
                Ct[2 * q:2 * q + 2], Ctpl[2 * q:2 * q + 2] = Tx[2 * j:2 * j + 2], Tpl[2 * j:2 * j + 2] / mu_k
                if Tfl is not None:
                    Ctfl[2 * q:2 * q + 2] = Tfl[2 * j:2 * j + 2]
                s_state = s
            k = by_point_side.get((p, s_state))
            if k is not None:
                St[2 * q:2 * q + 2] = -Lrho[2 * k:2 * k + 2] + np.outer(n_vec, Lpi[k])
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
        # the local law accounts for the whole layer; the dropped boundary line force is not in the sources, so
        # its pressure is removed from p_hat (it is a line force, not a gradient: it needs its kernel)
        Cpcorr = np.zeros((n_r, n_r))
        if self._pl[3] is not None:
            _, Sj = self._layer_kernels(np.array(xs_), np.array(ys_), jump_only=True)
            Cpcorr = -(mu_k / self.mu0)[:, None] * (1 + nu) / 3 * (Sj[:, 0] + Sj[:, 1]) / mu_k[None, :]
        Cpfl = np.zeros((n_r, 2 * n_r))
        if self._fl is not None:  # the fault line force is not a gradient: its pressure enters p_hat
            _, Sp = self._fault_layer_kernels(np.array(xs_), np.array(ys_))
            Cpfl = (mu_k / self.mu0)[:, None] * (1 + nu) / 3 * (Sp[:, 0] + Sp[:, 1])
        self._Ct, self._Ctpl, self._St, self._Cp = Ct, Ctpl, St, Cp
        self._Lrho = Lrho
        MR = self._MinvR @ self._Lam  # x rates per state
        A = np.zeros((n_y, n_y))
        A[:2 * n_sl] = Ct @ MR + Ctpl @ Lpi + Ctfl @ Lrho + St
        A[2 * n_sl:2 * n_sl + n_r] = Cp @ MR + Cpfl @ Lrho + Cpcorr @ Lpi - g_nu * Lpi
        for k in kel:
            j = kel_of[k]
            tau = par[k][2]
            p = entries[k][0]
            for c in range(2):
                A[itK(j)[c], it(slot_for(p, entries[k][1]))[c]] = 1 / tau
                if p in jump_of and entries[k][1] != side:
                    A[itK(j)[c], iJ(p)[c]] = (1.0 if entries[k][1] > 0 else -1.0) / tau
                A[itK(j)[c], itK(j)[c]] = -1 / tau
            A[ipK(j), ip(k)] = 1 / tau
            A[ipK(j), ipK(j)] = -1 / tau
        G = np.zeros((n_y, Bv.shape[1]))
        G[:2 * n_sl] = Ct @ self._MinvB
        G[2 * n_sl:2 * n_sl + n_r] = Cp @ self._MinvB
        CJ = None
        if f_pts:  # dJ/dt: the elastic jump of the true traction across each fault point
            fx, fy, fmu, fi = [], [], [], []
            for p in f_pts:
                i, e = pts[p][0], pts[p][1]
                for s in (-1, 1):
                    off = s * dr * smp["L"][i]
                    fx.append(rows["x"][pts[p][3][0]] + off * smp["nx"][i])
                    fy.append(rows["y"][pts[p][3][0]] + off * smp["ny"][i])
                    fmu.append((mesh.mu_minus if s < 0 else mesh.mu_plus)[e])
                    fi.append(i)
            Tx2 = self._face_tractions(np.array(fx), np.array(fy), np.array(fmu), fi, smp, Ddbl, Dsgl, sub_src)[0]
            CJ = np.zeros((n_J, n_x))
            for j in range(len(f_pts)):  # rows 4j..4j+1: face -, 4j+2..4j+3: face +
                CJ[2 * j:2 * j + 2] = Tx2[4 * j + 2:4 * j + 4] - Tx2[4 * j:4 * j + 2]
            A[n_y - n_J:] = CJ @ MR
            G[n_y - n_J:] = CJ @ self._MinvB
        self._CJ = CJ
        self.A, self.G = A, G
        self.n_pts, self.n_slots, self.n_r, self.n_K, self.n_y = n_pts, n_sl, n_r, n_K, n_y
        self.n_p = 2 * n_sl + n_r  # tractions and pressures (the non-Kelvin states)
        self._Lpi, self._mu_k = Lpi, mu_k
        kind = (["traction"] * (2 * n_sl) + ["pressure"] * n_r + ["kelvin_traction"] * (2 * n_K) + ["kelvin_pressure"] * n_K
                + ["fault_jump"] * n_J)
        sl_p = np.array([p for p, s in slots])
        self.state_info = {
            "kind": np.array(kind),
            "point": np.r_[np.repeat(sl_p, 2), [q[0] for q in entries], np.repeat([entries[k][0] for k in kel], 2),
                           [entries[k][0] for k in kel], np.repeat(f_pts, 2)].astype(int),
            "side": np.r_[np.repeat([s or 0 for p, s in slots], 2), [q[1] for q in entries],
                          np.repeat([entries[k][1] for k in kel], 2), [entries[k][1] for k in kel],
                          np.zeros(n_J)].astype(int),
            "component": np.r_[np.tile([0, 1], n_sl), -np.ones(n_r), np.tile([0, 1], n_K), -np.ones(n_K),
                               np.tile([0, 1], len(f_pts))].astype(int),
            "element": np.array([pts[p][1] for p in sl_p]),
            "x": np.array([rows["x"][pts[p][3][0]] for p in sl_p]), "y": np.array([rows["y"][pts[p][3][0]] for p in sl_p]),
        }
        self.traction = np.arange(2 * n_sl)
        self.pressure = np.arange(2 * n_sl, 2 * n_sl + n_r)
        self.interface = np.flatnonzero(np.repeat([pts[p][2] == "h" for p in sl_p], 2))
        self.fault = np.flatnonzero(np.repeat([pts[p][2] == "f" for p in sl_p], 2))
        self._pts, self._entries, self._slots = pts, entries, slots
        self._modes = None
        if check_stability is True and n_y <= 3000 or check_stability == "always":
            self.check_stability(stacklevel=3)

    def check_stability(self, tol=1e-8, stacklevel=2):
        """Warn (`SpuriousGrowthWarning`) when A has an eigenvalue with real part above tol times its largest
        rate. A passive viscoelastic medium does not grow: such a mode is a discretization defect (note 3.5a),
        except over an inverted density step (`GravityInstabilityWarning`, a physical Rayleigh-Taylor growth).
        Collocation has no discrete energy identity, so this is checked, not guaranteed. The warning names where
        the growing mode lives and the likely cause. Returns the largest real part."""
        w, V = np.linalg.eig(self.A)
        scale = max(np.abs(w).max(), 1e-300)
        k = int(np.argmax(w.real))
        if w[k].real <= tol * scale or self._inverted:  # inverted density: physical growth, already warned
            return float(w[k].real)
        v = np.abs(V[:, k])
        v = v / v.max()
        info = self.state_info
        q = int(np.argmax(v))
        p = int(info["point"][q])
        i, e = self._pts[p][0], self._pts[p][1]
        x, y = self.rows["x"][self._pts[p][3][0]], self.rows["y"][self._pts[p][3][0]]
        broad = np.mean(v > 0.3) > 0.2
        mesh = self.mesh
        from .domain import viscous_tips
        tips = {int(t) for t, _ in viscous_tips(mesh, mesh.domain(geometry="planestrain", side=self.side),
                                                include_boundaries=True)}
        els = mesh.els
        near = np.hypot(np.r_[els.x1, els.x2] - x, np.r_[els.y1, els.y2] - y) < 3 * els.lengths[e]
        ends = np.r_[np.arange(mesh.n_els), np.arange(mesh.n_els)][near]
        short_gauge = self.gravity is not None and self.gravity["gauge_length"] < 0.25 * _ba._mesh_extent(mesh)[2]
        if short_gauge:
            cause = (f"the gravity 'gauge_length' ({self.gravity['gauge_length']:.3g}) is below a quarter of the mesh "
                     "extent: net-force displacements then lift the surface far away and buoyancy feeds that back; "
                     "use the default (10 x the mesh diameter)")
        elif broad and self.gravity is not None:
            cause = ("it loads broadly with gravity on: check that the gravity 'gauge_length' is at least a quarter "
                     "of the mesh extent (default 10 x the diameter), and look for an inverted density step")
        elif tips & set(ends.tolist()) or e in tips:
            cause = ("it sits at the truncated end of a viscous region: extend the mesh farther from the sources and "
                     "grade the elements down toward the truncation (about a fifth of the plate thickness)")
        else:
            cause = ("it sits near a corner or a sharp change of dip, or on a coarse part of the mesh: grade the mesh "
                     "toward it")
        warnings.warn(
            f"the viscoelastic operator has a growing mode: rate {w[k].real:.3g} against a fastest relaxation rate "
            f"{scale:.3g}. Its largest component is a {info['kind'][q]} state at element {e} ({x:.4g}, {y:.4g}); "
            f"{cause}. A passive medium does not grow, so this is a discretization defect (note 3.5a); long runs "
            "will diverge like exp(rate t).", SpuriousGrowthWarning, stacklevel=stacklevel)
        return float(w[k].real)

    # ------------------------------------------------------------------ construction helpers
    def _pressure_kernels(self, x, y):
        """Reference mean stress (1 + nu) (sxx + syy) / 3 of every unknown of x at (x, y)."""
        mesh = self.mesh
        U, S, _ = _ba.get_kernels(x, y, mesh, geometry="planestrain", mu=self.mu0, nu=self.nu,
                                  use_numba=self._kw["use_numba"])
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

    def _fault_layer(self, mesh, pts, entries, mu_k, n_r):
        """The viscous line force on faults: density mu0 (rho_-/mu_- - rho_+/mu_+) at the fault points (the jump of
        the viscous strain across the fault, without its pressure part, which the pressure layer carries), on
        linear ramps whose node values average the neighbouring points along the fault. Returns a dict (elements,
        Fd (2 n_fe ramps, 2 local directions, 2 n_r rho components), sub-mesh) or None without faults."""
        fe = np.flatnonzero(self._is_fault)
        if not len(fe):
            return None
        els = mesh.els
        by_ps = {(p, s): k for k, (p, s, e) in enumerate(entries)}
        pt_of_el = {pts[p][1]: p for p in range(len(pts)) if pts[p][2] == "f"}

        def dens(p):
            D = np.zeros((2, 2 * n_r))
            for s, sgn in ((-1, 1.0), (1, -1.0)):
                k = by_ps.get((p, s))
                if k is not None:
                    D[:, 2 * k:2 * k + 2] += sgn * self.mu0 / mu_k[k] * np.eye(2)
            return D
        node = lambda e, k: (float(els.x1[e]), float(els.y1[e])) if k == 0 else (float(els.x2[e]), float(els.y2[e]))  # noqa: E731
        nv = {}
        for e in fe:
            if e in pt_of_el:
                for kk in (0, 1):
                    nv.setdefault(node(e, kk), []).append(pt_of_el[e])
        Fd = np.zeros((2 * len(fe), 2, 2 * n_r))
        for j, e in enumerate(fe):
            R = els.rot_mats[e]
            for r_, kk in ((0, 1), (1, 0)):  # ramp 0 = node x2, ramp 1 = node x1
                ps_ = nv.get(node(e, kk), [])
                if ps_:
                    Fd[2 * j + r_] = R.T @ (sum(dens(p) for p in ps_) / len(ps_))  # local (t, n) components
        sub = _ba.Mesh(_ba._subset_els(els, fe), labels="force", basis={"force": "linear"})
        return {"elements": fe, "Fd": Fd, "mesh": sub}

    def _fault_layer_kernels(self, x, y):
        """Displacement (n, 2, 2 n_r) and stress (n, 3, 2 n_r) of the fault line force per rho component."""
        fl = self._fl
        U, S, _ = _ba.get_kernels(x, y, fl["mesh"], geometry="planestrain", mu=self.mu0, nu=self.nu,
                                  use_numba=self._kw["use_numba"])
        U, S = np.einsum("ofcd,fdr->ocr", U, fl["Fd"]), np.einsum("ofcd,fdr->ocr", S, fl["Fd"])
        if self.gravity is not None:
            U = U - self._gauge("_fl_gauge", self._fault_u_scaled)[None]
        return U, S

    def _layer_kernels(self, x, y, jump_only=False):
        """Displacement (n, 2, n_r) and reference stress (n, 3, n_r) of the pressure layer per unit P_k: the H
        layers of [P] and [dP/dn] minus the jump line force mu0 [P] n on mesh-boundary elements (dropped, see
        the constructor). jump_only: that dropped line force alone."""
        Ddbl, Dsgl, sub, corr = self._pl
        x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
        if jump_only:
            U, S = np.zeros((len(x), 2, Ddbl.shape[1])), np.zeros((len(x), 3, Ddbl.shape[1]))
        else:
            Upl, Spl = _pl.element_kernels_pressure(x, y, sub, mu=self.mu0, nu=self.nu)
            U = np.einsum("osc,sk->ock", Upl[..., 0], Ddbl) + np.einsum("osc,sk->ock", Upl[..., 1], Dsgl)
            S = np.einsum("osc,sk->ock", Spl[..., 0], Ddbl) + np.einsum("osc,sk->ock", Spl[..., 1], Dsgl)
        if corr is not None:
            Uf, Sf, _ = _ba.get_kernels(x, y, corr[0], geometry="planestrain", mu=self.mu0, nu=self.nu,
                                        use_numba=self._kw["use_numba"])
            sgn = 1.0 if jump_only else -1.0
            U = U + sgn * np.einsum("ofcd,fdk->ock", Uf, corr[1])
            S = S + sgn * np.einsum("ofcd,fdk->ock", Sf, corr[1])
        if self.gravity is not None and not jump_only:
            U = U - self._gauge("_pl_gauge", self._layer_u_scaled)[None]
        return U, S

    def _layer_u_scaled(self, x, y, s):
        """Displacement of the layer (as `_layer_kernels`, ungauged) for the geometry scaled by s."""
        Ddbl, Dsgl, sub, corr = self._pl
        Upl, _ = _pl.element_kernels_pressure(x, y, _ba._scaled_els(sub, s), mu=self.mu0, nu=self.nu)
        U = np.einsum("osc,sk->ock", Upl[..., 0], Ddbl) + np.einsum("osc,sk->ock", Upl[..., 1], Dsgl / s)
        if corr is not None:
            m = corr[0] if s == 1.0 else _ba.Mesh(_ba._scaled_els(corr[0].els, s), labels="force",
                                                  basis={"force": "linear"})
            Uf, _, _ = _ba.get_kernels(x, y, m, geometry="planestrain", mu=self.mu0, nu=self.nu,
                                       use_numba=self._kw["use_numba"])
            U = U - np.einsum("ofcd,fdk->ock", Uf, corr[1])
        return U

    def _fault_u_scaled(self, x, y, s):
        fl = self._fl
        m = fl["mesh"] if s == 1.0 else _ba.Mesh(_ba._scaled_els(fl["mesh"].els, s), labels="force",
                                                 basis={"force": "linear"})
        U, _, _ = _ba.get_kernels(x, y, m, geometry="planestrain", mu=self.mu0, nu=self.nu,
                                  use_numba=self._kw["use_numba"])
        return np.einsum("ofcd,fdr->ocr", U, fl["Fd"])

    def _gauge(self, name, kernel_u):
        """The log gauge of a source set's displacements under gravity (`bemAssembly._log_gauge`, p = 1: force
        densities and the pressure layer), cached."""
        if getattr(self, name, None) is None:
            setattr(self, name, _ba._log_gauge(kernel_u, self.mesh, self.gravity["gauge_length"], 1.0))
        return getattr(self, name)

    def _face_tractions(self, x, y, mu_face, point_idx, smp, Ddbl, Dsgl, sub_src):
        """True tractions (global components) at points just off a fault face, per unknown of x, per pi_k (to be
        divided by mu_k) and per rho component (fault line force)."""
        mesh = self.mesh
        nx = np.array([smp["nx"][i] for i in point_idx])
        ny = np.array([smp["ny"][i] for i in point_idx])
        U, S, _ = _ba.get_kernels(x, y, mesh, geometry="planestrain", mu=self.mu0, nu=self.nu,
                                  use_numba=self._kw["use_numba"])
        sxx, syy, sxy = (_ba.kernel_matrix(S[:, :, k:k + 1]) for k in range(3))
        if self._reactions:
            ext = [_ba._point_source_fields("planestrain", s_["x"], s_["y"], s_["amplitude"], x, y, self.mu0, self.nu)
                   for s_ in self._reactions]
            sxx = np.hstack([sxx, np.column_stack([np.asarray(f["sxx"]) for f in ext])])
            syy = np.hstack([syy, np.column_stack([np.asarray(f["syy"]) for f in ext])])
            sxy = np.hstack([sxy, np.column_stack([np.asarray(f["sxy"]) for f in ext])])
        ratio = (mu_face / self.mu0)[:, None]

        def trac(a, b, c):  # rows 2j, 2j + 1: the x and y components
            T = np.empty((2 * len(x), a.shape[1]))
            T[0::2] = ratio * (a * nx[:, None] + c * ny[:, None])
            T[1::2] = ratio * (c * nx[:, None] + b * ny[:, None])
            return T
        Tx = trac(sxx, syy, sxy)
        _, Se = self._layer_kernels(x, y)
        Tpl = trac(Se[:, 0], Se[:, 1], Se[:, 2])
        Tfl = None
        if self._fl is not None:
            _, Sf = self._fault_layer_kernels(x, y)
            Tfl = trac(Sf[:, 0], Sf[:, 1], Sf[:, 2])
        return Tx, Tpl, Tfl

    def _slot_points(self):
        """(x, y, true-traction modulus ratio, normal x, normal y) where each traction slot is sampled."""
        smp, out = self.rows["_sample"], []
        for p, s in self._slots:
            i, e, t, rr = self._pts[p]
            x0, y0 = self.rows["x"][rr[0]], self.rows["y"][rr[0]]
            if s is None:
                out.append((x0, y0, smp["mu_side"][i] / self.mu0, smp["nx"][i], smp["ny"][i]))
            else:
                off = s * self._kw["dr"] * smp["L"][i]
                mu_s = (self.mesh.mu_minus if s < 0 else self.mesh.mu_plus)[e]
                out.append((x0 + off * smp["nx"][i], y0 + off * smp["ny"][i], mu_s / self.mu0, smp["nx"][i], smp["ny"][i]))
        return np.array(out)

    def _pressure_layer_densities(self, mesh, rows, pts, entries, visc, is_t, side, dr):
        """Densities of the pressure layer per unit P_k: ([P] ramps, [dP/dn] ramps, source elements)."""
        els = mesh.els
        labels = np.asarray(mesh.labels)
        # element sides facing viscous material on surfaces where P jumps
        zone_sides = []
        for e in range(mesh.n_els):
            if labels[e] == "f" or self._is_fault[e]:  # interfaces and both faces of faults
                zone_sides += [(e, s) for s in (-1, 1) if visc[s][e]]
            elif is_t[e]:
                m = _material_side(mesh, e, side)
                if visc[m][e]:
                    zone_sides.append((e, m))
        # zones: the element sides facing viscous material in one region of the mesh (P is harmonic in it, with
        # Dirichlet data on all of its boundary: interfaces, free surfaces, walls and both faces of every fault -
        # a buried fault shares no node with the rest of the boundary)
        dom = mesh.domain(geometry="planestrain", side=side)
        node = lambda e, k: (float(els.x1[e]), float(els.y1[e])) if k == 0 else (float(els.x2[e]), float(els.y2[e]))  # noqa: E731
        zones = {}
        for e, s in zone_sides:
            zones.setdefault(dom.region_of.get((e, s), -1), []).append((e, s))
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
            slip_centre = {}  # (element, side) -> column of its point value
            for a, (e, s) in enumerate(zs_list):
                if (e, s) in by_es and labels[e] == "s":
                    slip_centre[(e, s)] = col[by_es[(e, s)]]

            def group(e, s):  # node values are averaged within a boundary, or within one face of a fault
                return ("f", s) if self._is_fault[e] else ("b",)
            # node values of P on slip elements: the mean of the centres sharing the node (a uniform P stays
            # uniform; at a corner of the zone the error of a smooth P is O(h), note 3.5a)
            node_vals = {}
            for a, (e, s) in enumerate(zs_list):
                if labels[e] == "s" and (e, s) in slip_centre:
                    for kk in (0, 1):
                        node_vals.setdefault((node(e, kk), group(e, s)), []).append(slip_centre[(e, s)])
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
                        vals = node_vals.get((node(e, kk), group(e, s)), [])
                        for cidx in vals:
                            Qp[2 * a + r_, cidx] += 1.0 / len(vals)
                    if (e, s) in slip_centre:
                        Qq[2 * a:2 * a + 2, slip_centre[(e, s)]] = 1.0
                    else:  # a tip element (no point): the value of a neighbour on the same face
                        vals = (node_vals.get((node(e, 0), group(e, s)), [])
                                + node_vals.get((node(e, 1), group(e, s)), []))
                        if vals:
                            Qq[2 * a:2 * a + 2, vals[0]] = 1.0
            # a node of an interface that the force trapezoids leave uncovered (an even number of elements between
            # break points, PinnedForceWarning) would pin P to zero there; for the layer, take the mean of the two
            # neighbouring node values instead (linear interpolation), so that P keeps a partition of unity: a
            # uniform P must give no volume force (a pinned node gave a growing eigenvalue, note 3.5a)
            f_at = {}
            for a, (e, s) in enumerate(zs_list):
                if labels[e] == "f":
                    for r_, kk in ((0, 1), (1, 0)):
                        f_at.setdefault((node(e, kk), s), []).append((a, r_))
            for (pt_, s_), lst in f_at.items():
                if all(abs(Qp[2 * a + r_].sum()) < 1e-12 for a, r_ in lst):
                    far = [Qp[2 * a + (1 - r_)] for a, r_ in lst]
                    fill = sum(far) / len(far)
                    for a, r_ in lst:
                        Qp[2 * a + r_] = fill
                        Qq[2 * a + r_] = fill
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
        sp = self._slot_points()
        f = background(sp[:, 0], sp[:, 1])
        sxx, syy, sxy = (np.asarray(f[k], float) * np.ones(len(sp)) for k in ("sxx", "syy", "sxy"))
        t_bg = np.empty(2 * len(sp))
        t_bg[0::2] = sp[:, 2] * (sxx * sp[:, 3] + sxy * sp[:, 4])
        t_bg[1::2] = sp[:, 2] * (sxy * sp[:, 3] + syy * sp[:, 4])
        return b, -t_bg

    def initial_state(self, values=None, background=None):
        """Elastic state: tractions and pressures (of sigma') at the state points for the prescribed data and an
        optional background field; Kelvin states zero."""
        b = self._b(values)
        t_bg, p_bg, tail_bg = np.zeros(2 * self.n_slots), np.zeros(self.n_r), None
        if background is not None:
            b_bg, bt = self._background_b(background)
            b, t_bg, tail_bg = b + b_bg, -bt, self._bg_tail
            xs = np.array([self.rows["x"][self._pts[p][3][0]] for p, s, e in self._entries])
            ys = np.array([self.rows["y"][self._pts[p][3][0]] for p, s, e in self._entries])
            f = background(xs, ys)
            p_bg = self._mu_k / self.mu0 * (1 + self.nu) / 3 * (np.asarray(f["sxx"]) + np.asarray(f["syy"]))
        x = self._M_solve(b, self._tail(True, tail_bg))
        y = np.zeros(self.n_y)
        y[:2 * self.n_slots] = self._Ct @ x + t_bg
        y[2 * self.n_slots:2 * self.n_slots + self.n_r] = self._Cp @ x + p_bg
        if self._CJ is not None:  # the traction jump across faults (a uniform background has none)
            y[self.n_y - self._CJ.shape[0]:] = self._CJ @ x
        return y

    def background_rate(self, background):
        raise NotImplementedError("background rates in plane strain: not implemented yet")

    def _layer_displacement(self, x_obs, y_obs, pi, rho=None):
        """Displacement of the pressure layer for the relaxation pressures pi (n_r,) or (n_t, n_r), and of the fault
        line force for the relaxation tractions rho (2 n_r,) or (n_t, 2 n_r)."""
        U, _ = self._layer_kernels(x_obs, y_obs)
        P = np.atleast_2d(pi) / self._mu_k[None, :]
        u = np.einsum("ock,tk->toc", U, P)
        if rho is not None and self._fl is not None:
            Uf, _ = self._fault_layer_kernels(x_obs, y_obs)
            u = u + np.einsum("ocr,tr->toc", Uf, np.atleast_2d(rho))
        return u

    def _fields(self, xd, x_obs, y_obs, use_numba=None):
        return _ba.evaluate_fields(self.mesh, xd, x_obs, y_obs, geometry=self.geometry, mu=self.mu0, nu=self.nu,
                                   use_numba=use_numba, completion=False, gravity=self.gravity, mu_field="reference")

    def velocity(self, x_obs, y_obs, y, v=None, use_numba=None):
        """Displacement rate (ux, uy) at the observation points, (n_obs, 2)."""
        f = self._fields(self.xdot(y, v), x_obs, y_obs, use_numba)
        u = np.column_stack([np.ravel(f["ux"]), np.ravel(f["uy"])])
        y = np.asarray(y, float)
        return u + self._layer_displacement(x_obs, y_obs, self._Lpi @ y, self._Lrho @ y)[0]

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
        return np.array(out) + self._layer_displacement(x_obs, y_obs, (self._Lpi @ Y.T).T, (self._Lrho @ Y.T).T)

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
        return u + self._layer_displacement(x_obs, y_obs, self._Lpi @ Iy, self._Lrho @ Iy)[0]

    def state_space(self, *a, **k):
        raise NotImplementedError("state_space in plane strain: not implemented yet")
