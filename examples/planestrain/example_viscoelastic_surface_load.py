# %% [markdown]
# # Relaxation under a surface load: cylinder and half-space, with and without gravity
# A load is placed on an elastic layer that rests on viscoelastic (Maxwell) material, and held. The layer sinks at
# once by its elastic response, and keeps sinking as the material below flows. This example follows that
# relaxation in two geometries:
#
# - a **cylinder** of radius $R$: an elastic shell of thickness $H = 0.05\,R$ over a Maxwell interior, loaded at
#   two opposite points so that the loads balance;
# - the **flat equivalent**: an elastic layer of the same thickness over a Maxwell half-space.
#
# Both are run **with gravity** and **without**. Only the boundaries are meshed: the free surface and the base of
# the elastic layer. Each `bemcs` result is drawn on top of a reference solution (Fourier or Michell series,
# `layered_reference.py`, next to this script).
#
# | | symbol | value |
# | --- | --- | --- |
# | shear modulus, Poisson's ratio (everywhere) | $\mu$, $\nu$ | 1, 0.25 |
# | viscosity below the elastic layer | $\eta$ | 1 |
# | Maxwell time | $\tau_M = \eta/\mu$ | 1 |
# | layer thickness | $H$ | 0.05 |
# | density of the layer, and below it | $\rho_s$, $\rho_m$ | 1.0, 1.2 |
# | gravity at the surface | $g$ | 1 |
# | load | $p(x) = e^{-(x/w)^2}$, $w = 0.15$ | pushing inward |
#
# Lengths are in units of $R$, time in units of $\tau_M$, and displacements are per unit peak load.

# %%
import warnings

import numpy as np
import matplotlib.pyplot as plt

import bemcs
from layered_reference import cylinder_load, halfspace_load

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

# %% Parameters
R, H, width = 1.0, 0.05, 0.15
mu, nu, eta = 1.0, 0.25, 1.0
rho_s, rho_m, g = 1.0, 1.2, 1.0
h = H / 4  # element length near the load: four elements per layer thickness
geometry = "planestrain"


def make_mesh(x1, y1, x2, y2, kind, load):
    """A `bemcs.Mesh` from element end points and a label per element:

    - "surface": traction boundary of the elastic layer, carrying the normal load `load(element)`;
    - "base": the interface between the elastic layer (+n side) and the Maxwell material (-n side);
    - "wall_s", "wall_m": roller walls of the layer and of the Maxwell material; "bottom": clamped base.

    Every element has its -n side towards the material that is listed first for it below."""
    els = bemcs.initialize_els()
    els.x1, els.y1, els.x2, els.y2 = x1, y1, x2, y2
    bemcs.standardize_els_geometry(els, reorder=False)
    n = len(x1)
    bc_type = np.full((n, 2), "t", dtype=object)
    bc_value = np.zeros((n, 2))
    surface = kind == "surface"
    p = load(els)  # inward normal traction
    bc_value[surface] = -(p[:, None] * np.c_[els.x_normals, els.y_normals])[surface]
    bc_type[kind == "base"] = "h"
    bc_type[np.isin(kind, ("wall_s", "wall_m"))] = ["t_local", "u_local"]  # roller: no shear, no normal motion
    bc_type[kind == "bottom"] = "u"
    e = np.arange(n)
    maxwell_minus = np.isin(kind, ("base", "wall_m", "bottom"))
    boundary_m = np.isin(kind, ("wall_m", "bottom"))  # a boundary lists its material's rheology on both sides
    rheology = {"element": np.r_[e[maxwell_minus], e[boundary_m]],
                "side": ["minus"] * maxwell_minus.sum() + ["plus"] * boundary_m.sum(),
                "model": "maxwell", "eta_M": eta}
    # densities: the material on the -n side of every element, and the layer on the +n side of its base;
    # sides that are not listed are void
    base = kind == "base"
    density = {"element": np.r_[e, e[base]], "side": ["minus"] * n + ["plus"] * base.sum(),
               "rho": np.r_[np.where(maxwell_minus, rho_m, rho_s), np.full(base.sum(), rho_s)]}
    return bemcs.Mesh(els, labels=np.where(base, "f", "s"), bc_type=bc_type.astype(str), bc_value=bc_value,
                      mu_minus=mu, mu_plus=mu, basis={"slip": "hat", "force": "hat"}, rheology=rheology,
                      density=density), kind


# %% [markdown]
# ## The two models
# **Cylinder.** Two circles, drawn clockwise so that the inside of each is its $-n$ side. A single load would push
# the whole body sideways, so an equal load sits at the antipode.
#
# **Half-space.** The surface and the base of the layer on $|x| \le L$. A mesh has to stop somewhere, and how it
# stops depends on gravity:
#
# - *with gravity*, the base of the layer is a density interface, and a density interface cannot simply end at the
#   edge of the mesh. The model is closed as a box, with roller walls and a clamped bottom far from the load;
# - *without gravity* there is no such constraint: the two lines are left open, with elements graded down towards
#   their ends.


# %%
def circle(radius, n):
    th = np.pi / 2 - 2 * np.pi * (np.arange(n) - 0.5) / n  # clockwise; the top is the centre of element 0
    x, y = radius * np.cos(th), radius * np.sin(th)
    return x, y, np.roll(x, -1), np.roll(y, -1)  # the last node is the first: closed exactly


def cylinder_mesh(n=512):
    n_base = 2 * round(n * (R - H) / R / 2)
    parts = [circle(R, n), circle(R - H, n_base)]
    kind = np.array(["surface"] * n + ["base"] * n_base)

    def load(els):  # Gaussian in arc length about the top, and the same at the bottom
        s = R * np.arctan2(els.x_centers, els.y_centers)
        s2 = R * np.arctan2(els.x_centers, -els.y_centers)
        return np.exp(-(s / width) ** 2) + np.exp(-(s2 / width) ** 2)

    return make_mesh(*(np.concatenate(v) for v in zip(*parts)), kind, load)


def graded(start, stop, h0, h_max, ratio=1.1):
    """Points from start to stop: spacing h0 at start, growing by `ratio` per element up to h_max."""
    d, step = [0.0], h0
    while d[-1] < abs(stop - start):
        d.append(d[-1] + step)
        step = min(step * ratio, h_max)
    p = start + np.array(d) * (stop - start) / d[-1]
    p[-1] = stop  # exactly, so that chains meet at shared nodes
    return p


def segments(p):
    return p[:-1, 0], p[:-1, 1], p[1:, 0], p[1:, 1]


def halfspace_mesh(L=6.0, closed=True):
    # surface nodes: spacing h under the load, growing to 0.8 H; an open mesh is graded back down to H / 5 at its ends
    h_far = 0.8 * H  # never longer than the layer is thick
    half = graded(0.0, L, h, h_far) if closed else np.r_[graded(0.0, L - 1.0, h, h_far)[:-1], graded(L, L - 1.0, H / 5, h_far)[::-1]]
    xs = np.r_[-half[:0:-1], half]
    top = np.c_[xs, np.zeros_like(xs)]
    base = np.c_[xs, np.full_like(xs, -H)]
    parts, kind = [segments(top), segments(base)], ["surface"] * (len(xs) - 1) + ["base"] * (len(xs) - 1)
    if closed:  # clockwise: right wall down, bottom right to left, left wall up
        ys = np.linspace(0.0, -H, 5)
        ym = graded(-H, -L, h, 0.5, ratio=1.25)
        for name, pts in (("wall_s", np.c_[np.full(5, L), ys]), ("wall_m", np.c_[np.full(len(ym), L), ym]),
                          ("bottom", np.c_[np.linspace(L, -L, 25), np.full(25, -L)]),
                          ("wall_m", np.c_[np.full(len(ym), -L), ym[::-1]]), ("wall_s", np.c_[np.full(5, -L), ys[::-1]])):
            parts.append(segments(pts))
            kind += [name] * (len(pts) - 1)
    return make_mesh(*(np.concatenate(v) for v in zip(*parts)), np.array(kind),
                     lambda els: np.exp(-(els.x_centers / width) ** 2))


mesh_cyl, kind_cyl = cylinder_mesh()
L_box = 12.0
mesh_box, kind_box = halfspace_mesh(L=L_box, closed=True)
mesh_open, kind_open = halfspace_mesh(closed=False)
print(f"elements: cylinder {mesh_cyl.n_els}, half-space box {mesh_box.n_els}, open half-space {mesh_open.n_els}")

# %% Geometry
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"


def draw(ax, mesh, kind):
    e = mesh.els
    for name, color, lw in (("surface", BLUE, 1.8), ("base", ORANGE, 1.4), ("wall_s", "k", 1.4), ("wall_m", "k", 1.4),
                            ("bottom", "k", 1.4)):
        m = kind == name
        ax.plot(np.c_[e.x1[m], e.x2[m]].T, np.c_[e.y1[m], e.y2[m]].T, color=color, lw=lw)
    ax.set_aspect("equal")
    ax.axis("off")


fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1, 1.25, 1.5]})
draw(ax[0], mesh_cyl, kind_cyl)
for sign in (1, -1):
    for s in np.linspace(-0.3, 0.3, 11):
        p = np.exp(-(s / width) ** 2)
        if p > 0.03:
            x, y = np.sin(s / R), sign * np.cos(s / R)
            ax[0].annotate("", xy=(x, y), xytext=((1 + 0.3 * p) * x, (1 + 0.3 * p) * y),
                           arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.2))
ax[0].text(0, 0, "Maxwell\n" + r"$\mu,\ \eta,\ \rho_m$", ha="center", va="center", color=GREY)
ax[0].set(xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), title="Cylinder: shell over a Maxwell interior")
draw(ax[1], mesh_box, kind_box)
ax[1].annotate("", xy=(0, 0), xytext=(0, 0.2 * L_box), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.6))
ax[1].text(0, -0.5 * L_box, "Maxwell\n" + r"$\mu,\ \eta,\ \rho_m$", ha="center", va="center", color=GREY)
ax[1].text(0, -1.1 * L_box, "roller walls, clamped bottom", ha="center", color=GREY)
ax[1].set(xlim=(-1.1 * L_box, 1.1 * L_box), ylim=(-1.17 * L_box, 0.27 * L_box),
          title=rf"Half-space with gravity: a box, $|x| \leq {L_box:g}$")
draw(ax[2], mesh_box, kind_box)  # zoom on the load
e = mesh_box.els
top = kind_box == "surface"
ax[2].plot(e.x1[top], e.y1[top], "|", color=BLUE, ms=6)
ax[2].plot(e.x1[kind_box == "base"], e.y1[kind_box == "base"], "|", color=ORANGE, ms=6)
xx = np.linspace(-0.45, 0.45, 200)
ax[2].plot(xx, 0.25 * np.exp(-(xx / width) ** 2), color=GREEN)
for s in np.linspace(-0.3, 0.3, 11):
    p = np.exp(-(s / width) ** 2)
    if p > 0.03:
        ax[2].annotate("", xy=(s, 0), xytext=(s, 0.25 * p), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.2))
ax[2].annotate(r"elastic layer, $\mu,\ \rho_s$", xy=(-0.4, -H / 2), xytext=(-0.58, 0.12), color=GREY,
               arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
ax[2].text(-0.58, -0.17, r"Maxwell, $\mu,\ \eta,\ \rho_m$", color=GREY)
ax[2].text(0.17, 0.2, r"load $p(x) = e^{-(x/w)^2}$", color=GREY)
ax[2].set(xlim=(-0.6, 0.6), ylim=(-0.24, 0.3), title="Zoom on the load: ticks are element ends")
fig.legend(handles=[plt.Line2D([], [], color=BLUE, lw=2, label="free surface (slip elements, traction prescribed)"),
                    plt.Line2D([], [], color=ORANGE, lw=2, label="base of the elastic layer (force elements)"),
                    plt.Line2D([], [], color=GREEN, lw=2, label="load")], loc="lower center", ncol=3, frameon=False)
plt.show()

# %% [markdown]
# ## Solving
# `ViscoelasticOperator` builds the model once. `elastic_displacement` gives the response at $t = 0^+$, and
# `displacement_change` the change since then at any list of times, in closed form.
#
# Gravity is an argument of the operator, not of the mesh, so one mesh serves with and without it:
#
# - flat: `{"g": g}`, pointing along $-y$;
# - cylinder: radial gravity computed from the mesh densities (`"g": "self"`), with self-gravity. The constant $G$
#   is chosen here so that $g = 1$ at the surface.

# %%
mass = np.pi * (rho_m * (R - H) ** 2 + rho_s * (R**2 - (R - H) ** 2))  # per unit length of the cylinder
G = g * R / (2 * mass)
gravity_cyl = {"center": (0.0, 0.0), "g": "self", "self_gravity": True, "G": G}
gravity_flat = {"g": g}

t_profile = np.array([0.0, 2.0, 20.0, 200.0])
t_history = np.r_[0.0, np.geomspace(0.05, 3e4, 24)]
times = np.r_[t_profile, t_history]


def relax(mesh, gravity, x_obs, y_obs):
    """Displacement (ux, uy) at the observation points for every time in `times`."""
    ve = bemcs.ViscoelasticOperator(mesh, geometry=geometry, nu=nu, gravity=gravity)
    u0 = ve.elastic_displacement(x_obs, y_obs)
    du = ve.displacement_change(ve.initial_state(), times, x_obs, y_obs)
    return u0[None] + du


# Observation points just inside the surface; the last one is under the load centre.
# Cylinder: at the centres of surface elements (the mesh is a polygon, so a point at radius R between two nodes
# would lie outside it). `arc` is the arc length from the load centre.
e = mesh_cyl.els
arc_all = R * np.arctan2(e.x_centers, e.y_centers)
near = np.flatnonzero((kind_cyl == "surface") & (np.abs(arc_all) <= 1.2))
near = np.r_[near[np.argsort(arc_all[near])][::2], near[np.argmin(np.abs(arc_all[near]))]]
arc = arc_all[near]
x_cyl, y_cyl = e.x_centers[near] * (1 - 1e-9), e.y_centers[near] * (1 - 1e-9)
# Half-space: at depth 1e-7 below the surface
x_flat = np.r_[np.linspace(-1.2, 1.2, 97), 0.0]
x_ref = 1.2  # without gravity the half-space displacement is measured relative to this point

results = {}
for name, grav_cyl, grav_flat, mesh_flat in (("gravity", gravity_cyl, gravity_flat, mesh_box), ("no gravity", None, None, mesh_open)):
    u = relax(mesh_cyl, grav_cyl, x_cyl, y_cyl)
    u_r = u[..., 0] * np.sin(arc / R) + u[..., 1] * np.cos(arc / R)  # radial component
    with warnings.catch_warnings():
        # the open half-space is truncated on purpose (see the notes at the end)
        warnings.simplefilter("ignore", bemcs.TruncatedPlateWarning)
        u_y = relax(mesh_flat, grav_flat, np.r_[x_flat, x_ref], np.full(len(x_flat) + 1, -1e-7))[..., 1]
    if grav_flat is None:
        u_y = u_y - u_y[:, -1:]
    results[name] = (u_r, u_y[:, :-1])

# %% Reference solutions
kw = dict(H=H, width=width, mu=mu, eta=eta, nu=nu)
reference = {
    "gravity": (cylinder_load(arc / R, times, R=R, rho_core=rho_m, rho_shell=rho_s, G=G, **kw),
                halfspace_load(x_flat, times, rho_layer=rho_s, rho_below=rho_m, g=g, **kw)),
    "no gravity": (cylinder_load(arc / R, times, R=R, **kw), halfspace_load(x_flat, times, x_ref=x_ref, **kw)),
}

# %% [markdown]
# ## Results
# Lines are the reference solutions and markers are `bemcs`.

# %%
SHADES = ["#86b6ef", "#5598e7", "#256abf", "#0d366b"]
n_p = len(t_profile)


def figure(name, symbol_r, symbol_y):
    """Top row: displacement profiles at the times `t_profile`. Bottom row: the same profiles divided by the size
    of the displacement under the load at that time, to compare shapes. Right: the history under the load centre."""
    (u_r, u_y), (ref_r, ref_y) = results[name], reference[name]
    fig = plt.figure(figsize=(16, 9), constrained_layout=True)
    grid = fig.add_gridspec(2, 3)
    for col, (s, u, ref, title, symbol) in enumerate(((arc, u_r, ref_r, "Cylinder", symbol_r),
                                                      (x_flat, u_y, ref_y, "Half-space", symbol_y))):
        for row in range(2):
            a = fig.add_subplot(grid[row, col])
            for i, color in enumerate(SHADES):
                scale = abs(ref[i, -1]) if row else 1.0
                a.plot(s[:-1], ref[i, :-1] / scale, color=color, lw=2)
                a.plot(s[:-1:2], u[i, :-1:2] / scale, "o", ms=5, mfc=color, mec="w", mew=0.7,
                       label=rf"$t/\tau_M = {t_profile[i]:g}$")
            a.set_ylabel(rf"${symbol}$ / size under the load" if row else rf"${symbol}$")
            a.set_title(f"{title}, {name}: " + ("shape" if row else "displacement"))
            a.grid(alpha=0.3)
            a.legend(frameon=False, loc="lower right")
        a.set_xlabel(r"arc length from the load centre, $R\,\theta$" if col == 0 else r"$x$")
    a = fig.add_subplot(grid[:, 2])
    t_plot = np.where(t_history == 0, 0.02, t_history)  # t = 0 drawn at the left edge of the log axis
    for u, ref, color, label in ((u_r, ref_r, BLUE, rf"cylinder, $-{symbol_r}$"), (u_y, ref_y, ORANGE, rf"half-space, $-{symbol_y}$")):
        a.plot(t_plot, -ref[n_p:, -1], color=color, lw=2)
        a.plot(t_plot, -u[n_p:, -1], "o", ms=6, mfc=color, mec="w", mew=0.7, label=label)
    a.set(xscale="log", xlabel=r"$t/\tau_M$  (the first point is $t = 0^+$)", ylabel="subsidence under the load centre",
          title=f"Under the load, {name}")
    a.grid(alpha=0.3)
    a.legend(frameon=False)
    return a


figure("gravity", "u_r", "u_y")
plt.show()

# %% [markdown]
# **With gravity** the load ends up carried by buoyancy. Both models settle after about $100\,\tau_M$, to a
# depression several times deeper than the elastic one, with a low bulge on either side. The bottom row divides
# each profile by its size under the load: the relaxed depression is narrower than the elastic one.
#
# The cylinder sinks further than the half-space, and its surface between the two loads rises, where the
# half-space returns to zero. The material pushed aside under the loads has to go somewhere on a closed body, and
# self-gravity weakens the restoring force at long wavelengths.

# %%
figure("no gravity", "u_r", r"\Delta u_y").set_yscale("log")
plt.show()

# %% [markdown]
# **Without gravity** nothing but the stiffness of the elastic layer holds the load once the material below has
# relaxed, so the displacements keep growing long after $100\,\tau_M$.
#
# The top row shows the growth: by $t = 200\,\tau_M$ the depression is a hundred times deeper than the elastic
# one. The bottom row divides each profile by its size under the load, which shows the shape: the depression
# widens with time as the layer bends over an ever softer foundation.
#
# - On the half-space the layer is a plate on a fluid with no restoring force: it sinks without limit. A net load
#   on a half-space also has no absolute displacement level without gravity, so the panels show
#   $\Delta u_y(x, t) = u_y(x, t) - u_y(x_{\mathrm{ref}}, t)$ with $x_{\mathrm{ref}} = 1.2$.
# - The cylinder is a closed shell, which carries the pair of loads by bending once the interior has relaxed. Its
#   displacement levels off near 640 times the peak load.
#
# ## Notes
# - **Resolution.** Four elements per layer thickness near the load; elements are never longer than the layer is
#   thick, as `ThinLayerResolutionWarning` asks.
# - **Truncation.** The cylinder needs none. The half-space box of half-width $L = 12$ (240 layer thicknesses)
#   differs from the true half-space by about 1 % of the elastic response at $t = 0$, and less later; a wider box
#   reduces it. The open mesh without gravity raises a `TruncatedPlateWarning`, silenced above because the
#   comparison is made close to the load and relative to a nearby point.
# - **Two dimensions.** The cylinder is the plane-strain analogue of a planet, not a sphere: its numbers are not
#   Love numbers.
# - **Compressibility.** With $\nu = 0.25$ and loads this wide compared with $R$, the terms that `bemcs` drops
#   from the gravity equations are not small in a real planet (see the limitations page); the reference solutions
#   here solve the same equations as `bemcs`.
