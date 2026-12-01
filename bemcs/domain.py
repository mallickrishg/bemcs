"""Domain analysis of a mesh: connected pieces, regions, bodies and their rigid-body null modes
(notes/viscoelastic_theory.md section 6.2).

The kernels are full-space kernels for every geometry, so a "domain type" is not an input: it is
read from the mesh. The element segments form a planar graph (split where an element passes
through another element's node or crosses it). Its faces, merged where one connected piece of the
mesh lies inside a face of another, are the **regions**: the connected parts of the plane left
after removing the mesh, bounded or not. A **body** is a set of regions glued by elements that
transmit displacement: force elements ("h") and prescribed-slip elements ("s"). A traction element
("t", "t_local") does not glue the regions on its two sides. A bounded body with no displacement
condition ("u", "u_local") on the side `solve` samples is free to move rigidly: one null mode in
antiplane (a translation along z), three in plane strain (two translations, one rotation), fewer
when displacement components pin some of them. In the slip representation each null mode is a
rigid jump across the body's traction boundary, so it exists whether the body is material (a free
disk) or void (a cavity: a rigid motion of the fictitious inside).
"""

from dataclasses import dataclass, field

import numpy as np

_GLUE = ("s", "h")
_PIN = ("u", "u_local")
_TRACTION = ("t", "t_local")


# ----------------------------------------------------------------------------
# planar graph of the element segments
# ----------------------------------------------------------------------------


def _split_segments(x1, y1, x2, y2, tol=1e-9):
    """Topological vertices and edges of the segments: each element is split at nodes of other
    elements lying on it and at proper crossings with other elements.

    Returns (xy, edges): xy (k, 2) vertex coordinates; edges a list of (a, b, element), the pieces
    of each element in its own direction (a -> b along x1 -> x2)."""
    n = len(x1)
    P1, P2 = np.column_stack([x1, y1]), np.column_stack([x2, y2])
    key = {}
    xy = []

    def vid(p):
        t = (float(p[0]), float(p[1]))
        if t not in key:
            key[t] = len(xy)
            xy.append(t)
        return key[t]

    stops = [[(0.0, vid(P1[i])), (1.0, vid(P2[i]))] for i in range(n)]
    node_xy = np.array(xy, float)
    d = P2 - P1
    L = np.hypot(d[:, 0], d[:, 1])
    # nodes lying on the interior of a segment
    for i0 in range(0, n, 256):
        sl = slice(i0, min(n, i0 + 256))
        q = node_xy[None, :, :] - P1[sl, None, :]  # (seg, node, 2)
        t = (q[..., 0] * d[sl, None, 0] + q[..., 1] * d[sl, None, 1]) / L[sl, None] ** 2
        dist = np.abs(q[..., 0] * d[sl, None, 1] - q[..., 1] * d[sl, None, 0]) / L[sl, None]
        on = (dist < tol * L[sl, None]) & (t > tol) & (t < 1 - tol)
        for a, b in zip(*np.nonzero(on)):
            stops[i0 + a].append((float(t[a, b]), int(b)))
    # proper crossings (interiors intersect at one point)
    lo, hi = np.minimum(P1, P2), np.maximum(P1, P2)
    for i in range(n - 1):
        j = np.arange(i + 1, n)
        j = j[(lo[j, 0] <= hi[i, 0]) & (hi[j, 0] >= lo[i, 0]) & (lo[j, 1] <= hi[i, 1]) & (hi[j, 1] >= lo[i, 1])]
        if not len(j):
            continue
        den = d[i, 0] * d[j, 1] - d[i, 1] * d[j, 0]
        ok = np.abs(den) > 1e-14 * L[i] * L[j]
        j, den = j[ok], den[ok]
        r = P1[j] - P1[i]
        s = (r[:, 0] * d[j, 1] - r[:, 1] * d[j, 0]) / den  # along i
        u = (r[:, 0] * d[i, 1] - r[:, 1] * d[i, 0]) / den  # along j
        cross = (s > tol) & (s < 1 - tol) & (u > tol) & (u < 1 - tol)
        for jj, ss, uu in zip(j[cross], s[cross], u[cross]):
            v = vid(P1[i] + ss * d[i])
            stops[i].append((float(ss), v))
            stops[jj].append((float(uu), v))
    edges = []
    for i in range(n):
        st = sorted(set(stops[i]))
        vs = [v for _, v in st]
        for a, b in zip(vs[:-1], vs[1:]):
            if a != b:
                edges.append((a, b, i))
    return np.array(xy, float), edges


def _faces(xy, edges):
    """Faces of the planar graph. Returns (faces, comp_of_vertex): each face a list of half-edges
    (a, b), traversed with the face on the left (bounded faces counter-clockwise)."""
    und = sorted({(min(a, b), max(a, b)) for a, b, _ in edges})
    out = {}
    for a, b in und:
        out.setdefault(a, []).append(b)
        out.setdefault(b, []).append(a)
    for a in out:
        out[a].sort(key=lambda b: np.arctan2(xy[b, 1] - xy[a, 1], xy[b, 0] - xy[a, 0]))
    pos = {(a, b): k for a in out for k, b in enumerate(out[a])}
    seen, faces = set(), []
    for a0, b0 in und:
        for h0 in ((a0, b0), (b0, a0)):
            if h0 in seen:
                continue
            face, h = [], h0
            while h not in seen:
                seen.add(h)
                face.append(h)
                a, b = h
                k = pos[(b, a)]
                h = (b, out[b][(k - 1) % len(out[b])])  # next edge clockwise from the reverse
            faces.append(face)
    # connected components of the vertices
    parent = list(range(len(xy)))

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for a, b in und:
        parent[find(a)] = find(b)
    comp = np.array([find(v) for v in range(len(xy))])
    return faces, comp


def _area(xy, face):
    p = xy[[a for a, _ in face]]
    q = np.roll(p, -1, axis=0)
    return 0.5 * float(np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]))


def _inside(px, py, poly):
    """Ray casting (a polygon walk with spikes is fine: a spike is crossed an even number of times)."""
    x, y = poly[:, 0], poly[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    c = (y > py) != (yn > py)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = x + (py - y) * (xn - x) / (yn - y)
    return bool(np.sum(c & (px < xi)) % 2)


# ----------------------------------------------------------------------------
# results
# ----------------------------------------------------------------------------


@dataclass
class Region:
    """A connected part of the plane left after removing the mesh."""

    index: int
    bounded: bool
    area: float  # 0 for the unbounded region
    elements: np.ndarray = field(repr=False)  # elements bounding it (or inside it, for open cuts)
    sides: np.ndarray = field(repr=False)  # side of each of those elements facing it: -1 or +1
    material: str = "unknown"  # "material", "void" or "unknown"
    point: tuple = None  # a point inside (bounded regions)


@dataclass
class Body:
    """Regions glued by "h" and "s" elements: they move together."""

    index: int
    regions: list
    bounded: bool
    n_modes: int  # rigid-body null modes of the representation
    modes: np.ndarray = field(repr=False)  # (n_modes, 1 or 3): combinations of (tz) or (tx, ty, rotation)
    boundary: np.ndarray = field(repr=False)  # elements separating it from other bodies (none of them glues)
    boundary_sides: np.ndarray = field(repr=False)  # side of each facing the body
    centre: tuple = None  # rotation centre of the plane-strain modes
    scale: float = 1.0  # length scale of the rotation mode (rotation mode = scale * angle)
    cut: bool = False  # bounded by elements that extend beyond it: nearly free, no exact null mode


@dataclass
class Domain:
    """Result of `analyze` / `Mesh.domain`."""

    geometry: str
    side: int
    n_pieces: int
    pieces: list = field(repr=False)  # per connected piece: dict elements, tips, junctions, loops
    regions: list = field(repr=False)
    bodies: list = field(repr=False)
    region_of: dict = field(repr=False)  # (element, side) -> region index (the region at the element centre)
    graph: tuple = field(default=None, repr=False)  # (vertices (k, 2), pieces [(a, b, element)])

    @property
    def n_modes(self):
        return sum(b.n_modes for b in self.bodies)

    def body_of_region(self, r):
        for b in self.bodies:
            if r in b.regions:
                return b.index
        raise KeyError(r)

    def __str__(self):
        lines = [f"Domain ({self.geometry}): {self.n_pieces} connected piece(s), {len(self.regions)} region(s), "
                 f"{len(self.bodies)} body(ies), {self.n_modes} rigid-body null mode(s)"]
        for k, p in enumerate(self.pieces):
            e = p["elements"]
            lines.append(f"  piece {k}: {len(e)} elements ({e.min()}..{e.max()}), {p['tips']} tip(s), "
                         f"{p['junctions']} junction(s), {p['loops']} closed loop(s)")
        for r in self.regions:
            where = f"bounded, area {r.area:.4g}" if r.bounded else "unbounded"
            lines.append(f"  region {r.index}: {where}, {r.material}, {len(r.elements)} boundary element side(s)")
        for b in self.bodies:
            if not b.bounded:
                what = "unbounded (held at infinity)"
            elif b.cut:
                what = ("cut out by elements that extend beyond it: nearly free, no exact null mode (expect "
                        "large but consistent slip; put nodes where the elements cross to make it exactly free)")
            elif b.n_modes:
                what = f"free: {b.n_modes} null mode(s), gauged on its {len(b.boundary)} boundary element(s)"
            else:
                what = "held by displacement conditions"
            lines.append(f"  body {b.index}: region(s) {b.regions}, {what}")
        return "\n".join(lines)


# ----------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------


def _rigid_modes(geometry, x, y, cx, cy, scale):
    """(n_points, n_rigid, n_dim) rigid displacements at points: antiplane [[1]]; plane strain
    x, y translations and a rotation about (cx, cy) (scaled by `scale`)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if geometry == "antiplane":
        return np.ones((len(x), 1, 1))
    m = np.zeros((len(x), 3, 2))
    m[:, 0, 0] = 1.0
    m[:, 1, 1] = 1.0
    m[:, 2, 0] = -(y - cy) / scale
    m[:, 2, 1] = (x - cx) / scale
    return m


def _component_directions(els, e, bc_row, geometry):
    """Unit vectors of the two boundary-condition components of element e (global or local)."""
    if geometry == "antiplane":
        return [np.array([1.0])]
    out = []
    for j, t in enumerate(bc_row):
        if t.endswith("_local") or t == "s":
            v = (np.array([els.x_shears[e], els.y_shears[e]]) if j == 0
                 else np.array([els.x_normals[e], els.y_normals[e]]))
        else:
            v = np.eye(2)[j]
        out.append(v)
    return out


def analyze(mesh, *, geometry, side=-1, tol=1e-9):
    """Regions, bodies and rigid-body null modes of a mesh (see the module docstring)."""
    if geometry not in ("antiplane", "planestrain"):
        raise ValueError(f"geometry must be 'antiplane' or 'planestrain', got {geometry!r}")
    if side not in (-1, 1):
        raise ValueError("side must be -1 or +1")
    els = mesh.els
    n = mesh.n_els
    x1, y1, x2, y2 = (np.asarray(v, float) for v in (els.x1, els.y1, els.x2, els.y2))
    xy, edges = _split_segments(x1, y1, x2, y2, tol)
    faces, comp = _faces(xy, edges)
    areas = np.array([_area(xy, f) for f in faces])
    face_comp = np.array([comp[f[0][0]] for f in faces])
    comps = np.unique(comp[[a for a, _, _ in edges]])

    # outer face of each connected piece: the one with the smallest signed area
    outer = {c: int(np.flatnonzero(face_comp == c)[np.argmin(areas[face_comp == c])]) for c in comps}
    bounded_faces = [f for f in range(len(faces)) if f not in outer.values()]
    polys = {f: xy[[a for a, _ in faces[f]]] for f in bounded_faces}
    # the face of another piece that each piece lies in (the smallest bounded face containing a vertex)
    parent_face = {}
    for c in comps:
        v = int(np.flatnonzero(comp == c)[0])
        best = None
        for f in bounded_faces:
            if face_comp[f] != c and _inside(xy[v, 0], xy[v, 1], polys[f]):
                if best is None or areas[f] < areas[best]:
                    best = f
        parent_face[c] = best
    # regions: one per bounded face, one unbounded; outer faces join the face they lie in
    region_of_face = {f: k for k, f in enumerate(bounded_faces)}
    unb = len(bounded_faces)
    for c, f in outer.items():
        region_of_face[f] = unb if parent_face[c] is None else region_of_face[parent_face[c]]

    # element sides facing each region (pieces of an element in its own direction)
    piece_dir = {}
    for a, b, e in edges:
        piece_dir.setdefault((min(a, b), max(a, b)), []).append((e, (a, b)))
    side_regions = {}  # (element, side) -> {region: length}
    for f, face in enumerate(faces):
        r = region_of_face[f]
        for a, b in face:
            for e, (pa, pb) in piece_dir[(min(a, b), max(a, b))]:
                s = 1 if (pa, pb) == (a, b) else -1  # face on the left of the element's direction: +n side
                ln = float(np.hypot(*(xy[b] - xy[a])))
                d = side_regions.setdefault((e, s), {})
                d[r] = d.get(r, 0.0) + ln
    region_of = {k: max(v, key=v.get) for k, v in side_regions.items()}
    # elements whose side faces more than one region (another element crosses or ends inside them)
    partial = {e for (e, s), v in side_regions.items() if len(v) > 1}

    regions = []
    for r in range(unb + 1):
        ks = sorted(k for k, v in region_of.items() if v == r)
        el = np.array([k[0] for k in ks], int)
        sd = np.array([k[1] for k in ks], int)
        bounded = r < unb
        point = None
        if bounded:
            point = _point_in_face(polys[bounded_faces[r]], [polys[f] for f in bounded_faces
                                                             if parent_face.get(face_comp[f]) == bounded_faces[r]])
        regions.append(Region(r, bounded, float(areas[bounded_faces[r]]) if bounded else 0.0, el, sd,
                              _material(mesh, el, sd, side), point))

    # bodies: regions glued by "h" / "s" elements
    parent = list(range(len(regions)))

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    bc = mesh.bc_type
    for e in range(n):
        if bc is None or not np.isin(bc[e], _GLUE).any():
            continue
        if (e, -1) in region_of and (e, 1) in region_of:
            parent[find(region_of[(e, -1)])] = find(region_of[(e, 1)])
    groups = {}
    for r in range(len(regions)):
        groups.setdefault(find(r), []).append(r)
    bodies = []
    for k, rs in enumerate(sorted(groups.values(), key=min)):
        rs = sorted(rs)
        rset = set(rs)
        bounded = all(regions[r].bounded for r in rs)
        # elements separating the body from the rest: none of them glues (traction, or a displacement
        # condition), so a rigid jump across them is the body's rigid motion
        bnd = sorted((e, s) for (e, s), r in region_of.items() if r in rset and region_of.get((e, -s)) not in rset)
        b_el = np.array([e for e, _ in bnd], int)
        b_sd = np.array([s for _, s in bnd], int)
        modes, centre, scale = np.zeros((0, 1 if geometry == "antiplane" else 3)), None, 1.0
        # a rigid jump is a null mode of the discrete system only if every boundary element bounds the body
        # along its whole length; an element that extends beyond it (crossing cracks cutting out a block)
        # carries one slip on both parts, so the block is only nearly free
        cut = bounded and bool(set(b_el.tolist()) & partial)
        if bounded and bc is not None and not cut:
            if len(b_el):
                cx, cy = float(np.mean(els.x_centers[b_el])), float(np.mean(els.y_centers[b_el]))
            else:
                p = regions[rs[0]].point
                cx, cy = p
            pts = [e for (e, s), r in region_of.items() if r in rset]
            dist = np.hypot(np.asarray(els.x_centers)[pts] - cx, np.asarray(els.y_centers)[pts] - cy)
            scale = float(np.sqrt(np.mean(dist**2))) if len(pts) and np.any(dist > 0) else 1.0
            centre = (cx, cy)
            # constraints from displacement components on the sampled side
            rows = []
            for e in range(n):
                if region_of.get((e, side)) not in rset or not np.isin(bc[e], _PIN).any():
                    continue
                dirs = _component_directions(els, e, bc[e], geometry)
                rm = _rigid_modes(geometry, [els.x_centers[e]], [els.y_centers[e]], cx, cy, scale)[0]
                for j, t in enumerate(bc[e][: len(dirs)]):
                    if t in _PIN:
                        rows.append(rm @ dirs[j])
            nr = 1 if geometry == "antiplane" else 3
            if rows:
                _, sv, vt = np.linalg.svd(np.array(rows), full_matrices=True)
                rank = int(np.sum(sv > 1e-9 * max(sv.max(), 1.0)))
                modes = vt[rank:]
            else:
                modes = np.eye(nr)
        bodies.append(Body(k, rs, bounded, len(modes), modes, b_el, b_sd, centre, scale, cut))

    pieces = []
    deg = {}
    for a, b, _ in edges:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    und = {(min(a, b), max(a, b)) for a, b, _ in edges}
    for c in comps:
        e_set = sorted({e for a, b, e in edges if comp[a] == c})
        verts = [v for v in deg if comp[v] == c]
        n_und = sum(1 for a, b in und if comp[a] == c)
        pieces.append({"elements": np.array(e_set, int), "tips": sum(1 for v in verts if deg[v] == 1),
                       "junctions": sum(1 for v in verts if deg[v] > 2),
                       "loops": n_und - len(verts) + 1})
    return Domain(geometry, side, len(comps), pieces, regions, bodies, region_of, (xy, edges))


def _point_in_face(poly, holes):
    """A point inside the face polygon and outside its holes: the best of a grid."""
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 41)[1:-1], np.linspace(lo[1], hi[1], 41)[1:-1])
    best, best_d = None, -1.0
    for px, py in zip(gx.ravel(), gy.ravel()):
        if not _inside(px, py, poly) or any(_inside(px, py, h) for h in holes):
            continue
        d = min(_dist_to_polygon(px, py, q) for q in [poly, *holes])
        if d > best_d:
            best, best_d = (float(px), float(py)), d
    if best is None:
        c = poly.mean(axis=0)
        best = (float(c[0]), float(c[1]))
    return best


def _dist_to_polygon(px, py, poly):
    """Distance from a point to the edges of a closed polygon."""
    a, b = poly, np.roll(poly, -1, axis=0)
    d = b - a
    t = np.clip(((px - a[:, 0]) * d[:, 0] + (py - a[:, 1]) * d[:, 1]) / np.maximum((d**2).sum(axis=1), 1e-300), 0, 1)
    return float(np.min(np.hypot(a[:, 0] + t * d[:, 0] - px, a[:, 1] + t * d[:, 1] - py)))


def _material(mesh, el, sd, side):
    """Material, void or unknown, from the element sides facing a region: densities (sides not
    listed are void; decisive when given), viscosity on a non-traction element, interfaces ("h" has
    material on both sides) and displacement conditions (sampled on a material side)."""
    if not len(el):
        return "unknown"
    if mesh.density is not None:
        rho = np.where(sd < 0, mesh.density["rho_minus"][el], mesh.density["rho_plus"][el])
        return "material" if (rho > 0).any() else "void"
    # traction boundaries carry their properties on both sides by convention: no evidence there
    not_t = np.ones(len(el), bool) if mesh.bc_type is None else ~np.isin(mesh.bc_type[el], _TRACTION).all(axis=1)
    if mesh.rheology is not None:
        eta = np.where(sd < 0, mesh.rheology["eta_minus"][el], mesh.rheology["eta_plus"][el])
        if (np.isfinite(eta) & not_t).any():
            return "material"
    if mesh.bc_type is not None:
        bc = mesh.bc_type[el]
        if (bc == "h").any() or (np.isin(bc, _PIN).any(axis=1) & (sd == side)).any():
            return "material"
    return "unknown"


# ----------------------------------------------------------------------------
# property checks (notes/viscoelastic_theory.md section 6.1): messages, never rewrites
# ----------------------------------------------------------------------------

_RHEOLOGY_PROPS = ("eta", "mu_K", "eta_K")


def _side_value(mesh, prop, e, s):
    k = "minus" if s < 0 else "plus"
    if prop == "mu":
        return float((mesh.mu_minus if s < 0 else mesh.mu_plus)[e])
    if prop == "rho":
        return float(mesh.density["rho_" + k][e])
    return float(mesh.rheology[f"{prop}_{k}"][e])


def _same(a, b):
    if np.isinf(a) or np.isinf(b):
        return a == b
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def _trusted(mesh, prop, e):
    """Whether element e's sides carry `prop` for the material they face: the modulus of "h", "t" and
    "t_local" elements (the moduli of "s" and "u" elements are not used), the rheology of every element
    but displacement-only ones, and every density."""
    bc = mesh.bc_type[e] if mesh.bc_type is not None else np.array(["t", "t"])
    if prop == "mu":
        return bool(np.isin(bc, ("h", "t", "t_local")).any())
    if prop == "rho":
        return True
    return bool(np.isin(bc, ("h", "s", "t", "t_local")).any())


def property_issues(mesh, domain):
    """Problems with the material properties of a mesh, as messages (`Mesh.domain` warns with them):

    - around a node shared by elements, the two element sides that bound one angular sector face the same
      material but carry different properties (a sector between two boundary sides - traction, displacement or
      roller - is skipped: it is outside the mesh, and boundary sides carry their material's properties by the
      both-sides convention, so two layers meeting at a wall differ there; crossings inside an element are left
      to the last check);
    - a fault ("s") with different rheology or density on its two sides and no coincident force element: a
      fault on a material boundary is also an interface;
    - a traction boundary ("t", "t_local") with different rheology on its two sides (it must carry its
      material's properties on both, since the viscoelastic operator samples one side);
    - a fault element crossed near its centre (within a quarter of its length) by an interface across which
      the viscosity changes: its collocation point samples an ambiguous viscosity.
    """
    els = mesh.els
    xy, edges = domain.graph
    props = ["mu"] if mesh.mu_minus is not None else []
    if mesh.rheology is not None:
        props += list(_RHEOLOGY_PROPS)
    if mesh.density is not None:
        props.append("rho")
    out = []
    bc = mesh.bc_type
    is_t = (np.zeros(mesh.n_els, bool) if bc is None else np.isin(bc, ("t", "t_local")).all(axis=1))
    # mesh boundaries (traction, displacement, roller): their outer sides face the outside, not a material
    is_bnd = (np.zeros(mesh.n_els, bool) if bc is None else
              (np.asarray(mesh.labels) == "s") & np.isin(bc, ("t", "t_local", "u", "u_local")).all(axis=1))

    # sectors around each vertex
    rays = {}
    for a, b, e in edges:
        for v, w, away in ((a, b, True), (b, a, False)):
            ang = np.arctan2(xy[w, 1] - xy[v, 1], xy[w, 0] - xy[v, 0])
            left = 1 if away else -1  # side of the element to the left of the ray from v
            rays.setdefault(v, []).append((ang, e, left))
    bad = {p: [] for p in props}
    vid = {(float(x), float(y)): k for k, (x, y) in enumerate(xy)}
    ends = {e: {vid.get((float(els.x1[e]), float(els.y1[e]))), vid.get((float(els.x2[e]), float(els.y2[e])))}
            for e in range(mesh.n_els)}
    for v, r in rays.items():
        # coincident elements (a crack on an interface) leave the vertex along one ray: group them
        groups = {}
        for ang, e, left in r:
            groups.setdefault(round(float(ang), 12), set()).add((e, left))
        g = [sorted(groups[a]) for a in sorted(groups)]
        if len(g) < 2:
            continue  # a tip (e.g. a truncation end): nothing to compare
        for k in range(len(g)):
            g1, g2 = g[k], g[(k + 1) % len(g)]
            if all(is_bnd[e] for e, _ in g1 + g2):  # the sector outside two boundary elements
                continue
            for e1, left1 in g1:  # the sector is left of ray k and right of ray k + 1
                for e2, left2 in g2:
                    if e1 == e2 or v not in ends[e1] or v not in ends[e2]:
                        continue  # a crossing inside an element: see the check of crossings near centres
                    s1, s2 = left1, -left2
                    for p in props:
                        if not (_trusted(mesh, p, e1) and _trusted(mesh, p, e2)):
                            continue
                        a1, a2 = _side_value(mesh, p, e1, s1), _side_value(mesh, p, e2, s2)
                        if not _same(a1, a2):
                            bad[p].append((tuple(float(c) for c in np.round(xy[v], 6)), int(e1), int(e2), a1, a2))
    for p, items in bad.items():
        if items:
            shown = "; ".join(f"at {pt}: element {e1} gives {a1:.4g}, element {e2} gives {a2:.4g}"
                              for pt, e1, e2, a1, a2 in items[:4])
            more = f"; ... ({len(items)} places)" if len(items) > 4 else ""
            out.append(f"the element sides bounding one material at a node give it different {_NAMES[p]}: "
                       f"{shown}{more}. Give every element side that faces a material that material's value.")

    # faults with a property jump and no interface on them
    s_idx = np.flatnonzero((np.asarray(mesh.labels) == "s")
                           & (np.zeros(mesh.n_els, bool) if bc is None else np.isin(bc, ("s",)).any(axis=1)))
    f_idx = np.flatnonzero(np.asarray(mesh.labels) == "f")
    jumps = []
    for e in s_idx:
        diff = [p for p in props if p != "mu" and not _same(_side_value(mesh, p, e, -1), _side_value(mesh, p, e, 1))]
        if diff and not _covered_by_force(els, e, f_idx):
            jumps.append((int(e), diff))
    if jumps:
        out.append("fault element(s) " + ", ".join(f"{e} ({'/'.join(_NAMES[p] for p in d)})" for e, d in jumps[:8])
                   + (" ..." if len(jumps) > 8 else "") + " have different properties on their two sides: a fault on "
                   "a material boundary is also an interface. Add coincident force ('h') elements, or give both sides "
                   "the same value.")

    # traction boundaries with different rheology on their two sides
    if mesh.rheology is not None:
        t_bad = [int(e) for e in np.flatnonzero(is_t)
                 if any(not _same(_side_value(mesh, p, e, -1), _side_value(mesh, p, e, 1)) for p in _RHEOLOGY_PROPS)]
        if t_bad:
            out.append(f"traction element(s) {t_bad[:10]}{' ...' if len(t_bad) > 10 else ''} have different viscous "
                       "parameters on their two sides. A traction boundary carries its material's properties on both "
                       "sides (like mu_minus / mu_plus): ViscoelasticOperator reads the side it samples (side=-1 by "
                       "default), so give both sides the material's rheology.")

    # fault elements crossed near their centre by a viscosity contrast
    if mesh.rheology is not None and len(s_idx):
        at_vertex = {}
        for a, b, e in edges:
            at_vertex.setdefault(a, set()).add(e)
            at_vertex.setdefault(b, set()).add(e)
        eta_jump = {int(e) for e in f_idx if not _same(mesh.rheology["eta_minus"][e], mesh.rheology["eta_plus"][e])}
        near = []
        for a, b, e in edges:
            if e not in s_idx:
                continue
            for v in (a, b):
                if not (at_vertex[v] & eta_jump) or e in at_vertex[v] & eta_jump:
                    continue
                d = np.hypot(xy[v, 0] - els.x_centers[e], xy[v, 1] - els.y_centers[e])
                if d < 0.25 * els.lengths[e] and d < 0.5 * els.lengths[e] - 1e-9 * els.lengths[e]:
                    near.append((int(e), tuple(np.round(xy[v], 6))))
        near = sorted(set(near))
        if near:
            out.append("fault element(s) crossed near their centre (within a quarter of their length) by an interface "
                       "across which the viscosity changes: " + ", ".join(f"{e} at {p}" for e, p in near[:6])
                       + ". The collocation point (the hat centre) then samples an ambiguous viscosity. Put a node at "
                       "the crossing.")
    return out


_NAMES = {"mu": "shear modulus", "eta": "viscosity eta", "mu_K": "Kelvin modulus mu_K",
          "eta_K": "Kelvin viscosity eta_K", "rho": "density"}


def _covered_by_force(els, e, f_idx, tol=1e-9):
    """Whether a force element lies on slip element e (its centre on the segment)."""
    if not len(f_idx):
        return False
    p1 = np.array([els.x1[e], els.y1[e]])
    d = np.array([els.x2[e], els.y2[e]]) - p1
    L = np.hypot(*d)
    q = np.column_stack([np.asarray(els.x_centers)[f_idx], np.asarray(els.y_centers)[f_idx]]) - p1
    t = (q @ d) / L**2
    dist = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / L
    return bool(np.any((dist < tol * L) & (t > 0) & (t < 1)))


def viscous_tips(mesh, domain, include_boundaries=False):
    """Ends of viscous interfaces at a truncation: force elements with a viscous side whose end node is
    shared by no other element. A plate over the viscous region transmits its in-plane force without decay
    once relaxed (notes/viscoelastic_theory.md 5.7), so such an end acts as a boundary condition. Returns a list
    of (element, (x, y))."""
    if mesh.rheology is None:
        return []
    xy, edges = domain.graph
    deg = {}
    for a, b, _ in {(min(a, b), max(a, b), 0) for a, b, _ in edges}:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    vid = {(float(x), float(y)): k for k, (x, y) in enumerate(xy)}
    out = []
    viscous = np.isfinite(mesh.rheology["eta_minus"]) | np.isfinite(mesh.rheology["eta_plus"])
    bound = np.asarray(mesh.labels) == "f"
    if include_boundaries and mesh.bc_type is not None:  # also traction / displacement boundaries on viscous material
        bound |= (np.asarray(mesh.labels) == "s") & np.isin(mesh.bc_type, ("t", "t_local", "u", "u_local")).all(axis=1)
    for e in np.flatnonzero(bound & viscous):
        for p in ((float(mesh.els.x1[e]), float(mesh.els.y1[e])), (float(mesh.els.x2[e]), float(mesh.els.y2[e]))):
            if deg.get(vid.get(p), 0) == 1:
                out.append((int(e), p))
    return out
