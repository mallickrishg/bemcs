# %% [markdown]
# # Steady creep on a non-planar fault inside a viscoelastic channel
# A fault slips at a constant rate $V_{pl}$ everywhere along its length. It is planar except for one
# Mexican-hat-shaped bend. In an elastic medium the tractions on the bend grow without bound as slip
# accumulates: the two sides cannot slide past each other rigidly along a curved surface. Here the bend sits
# inside a channel of Maxwell material of thickness $2H$, parallel to the fault and centred on it, embedded in
# elastic rock. Once the channel relaxes, the material on either side of the bend flows around it, and the
# shear and normal tractions on the bend should level off at a steady state.
#
# The planar parts of the fault, which extend to infinity on either side, load the bend, like a pair of
# semi-infinite edge dislocations. Gravity plays no role. The example follows the tractions on the bend from
# $t = 0$, when slip starts, to the steady state, for three channel thicknesses and for the limit of a channel
# that fills the whole space.
#
# | | symbol | value |
# | --- | --- | --- |
# | shear modulus, Poisson's ratio (everywhere) | $\mu$, $\nu$ | 1, 0.25 |
# | viscosity of the channel | $\eta$ | 1 |
# | Maxwell time | $t_M = \eta/\mu$ | 1 |
# | fault shape | $y = A\,(1 - x^2/w^2)\,e^{-x^2/2w^2}$ | $A = 0.2$, $w = 1$ |
# | slip rate (tangential, uniform) | $V_{pl}$ | 1 |
# | channel half-thickness | $H$ | 0.4, 1, 2, and $\infty$ |
#
# Lengths are in units of $w$, time in units of $t_M$, and tractions in units of $\mu V_{pl} t_M / w$.

# %%
import warnings

import numpy as np
import matplotlib.pyplot as plt

import bemcs

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

# %% Parameters
mu, nu, eta = 1.0, 0.25, 1.0
A, w = 0.2, 1.0
V_pl = 1.0
t_M = eta / mu
H_list = [0.4, 1.0, 2.0]
L_c = 8.0  # half-length of the straight part of the channel
L_f = 1e4  # H = infinity only: the fault tips, far out in the Maxwell material
h = 0.05  # element length on the bend
geometry = "planestrain"


def hat(x):
    """The fault trace: a Mexican hat of amplitude A and width w, flat (y = 0) beyond |x| = 6 w."""
    u = x / w
    return np.where(np.abs(u) > 6, 0.0, A * (1 - u**2) * np.exp(-(u**2) / 2))


def graded(start, stop, h0, h_max, ratio=1.15):
    """Points from start to stop: spacing h0 at start, growing by `ratio` per element up to h_max."""
    d, step = [0.0], h0
    while d[-1] < abs(stop - start):
        d.append(d[-1] + step)
        step = min(step * ratio, h_max)
    p = start + np.array(d) * (stop - start) / d[-1]
    p[-1] = stop  # exactly, so that chains meet at shared nodes
    return p


# %% [markdown]
# ## The mesh
# A fault that slips uniformly along a straight line to infinity on both sides offsets the two half-planes
# rigidly, with no stress. Only the bend matters, and the infinite fault can be replaced by a closed loop.
#
# - **The fault** follows the hat from $x = -a$ to $a$, with $a = L_c + 2H$, one $H$ beyond the channel. Elements
#   are $h = 0.05$ long on the bend. Its slip is prescribed (`"s"`): a unit tangential slip rate.
# - **The back-slip closure** returns from $(a, 0)$ to $(-a, 0)$ through the elastic rock: down to $y = -2H$,
#   across below the channel, and back up. It carries the uniform slip vector $V_{pl}\,\hat{\mathbf x}$, so it is
#   normal (opening) slip on the two vertical sides. Together with the fault's flat ends, it is the straight
#   back-slip that turns the infinite fault into a closed dislocation loop. A cut with a uniform slip vector
#   moves the material it encloses rigidly, so its path does not matter, and taking it through elastic rock keeps
#   it away from the channel. The loop has no tips, so nothing far away needs to be meshed.
# - **One element per side of the closure is enough.** A uniform slip on a straight element has an exact
#   elastic field, and in elastic rock nothing else is sampled there. Through the viscous channel it would not
#   be: there the operator samples fault states and pressure layers on every fault element, and a straight chord
#   along $y = 0$ would also lie on top of the fault's flat parts.
# - **The channel** is closed: a stadium of half-thickness $H$ whose straight part spans $|x| \le L_c$, with
#   semicircular caps. Its boundary is an interface (`"h"`) with the Maxwell material on its $-n$ side (the inside,
#   for a clockwise loop). The fault crosses each cap at a node shared by both chains.
#
# Fault elements inside the channel carry the Maxwell rheology on both sides; the rest of the loop is elastic.
#
# Why not an open channel, infinite along $x$? An interface that stops at the edge of the mesh is a truncation of
# the viscous region (`TruncatedPlateWarning`), and the relaxed channel would carry its load to those cut ends.
#
# The case $H = \infty$ has no channel. There a closure would cut through viscous material, so the fault simply
# runs on to clamped tips at $|x| = L_f = 10^4$ instead. The stress of those far tips relaxes in the Maxwell
# material, leaving a viscous stress of order $\eta V_{pl} / (\pi L_f)$ on the bend.


# %%
def make_mesh(H=None):
    """The fault loop plus (for finite H) the closed channel. Returns the mesh and the number of elements on
    the hat (the first ones), and on the whole fault loop."""
    h_ch = min(H / 2, 0.25) if H else 0.25  # at most half the channel thickness
    x_cap = L_c + H if H else 6.0 * w  # where the fault crosses the channel cap
    a = L_c + 2 * H if H else L_f
    xr = np.r_[np.linspace(0.0, 5 * w, int(round(5 * w / h)) + 1),  # the bend
               graded(5 * w, x_cap, h, h_ch)[1:],  # to the cap
               graded(x_cap, a, h_ch, h_ch if H else L_f / 20)[1:]]  # one H past the cap, or to the far tip
    xf = np.r_[-xr[:0:-1], xr]
    pts = np.c_[xf, hat(xf)]
    n_hat = len(pts) - 1
    if H:  # back-slip closure, clockwise: right side down, bottom right to left, left side up
        D = 2 * H
        pts = np.r_[pts, [[a, -D], [-a, -D], [-a, 0.0]]]  # one element per side
        pts[-1] = pts[0]
    fault = (pts[:-1, 0], pts[:-1, 1], pts[1:, 0], pts[1:, 1])
    if H:
        xs = np.linspace(-L_c, L_c, int(round(2 * L_c / h_ch)) + 1)
        n_cap = max(8, int(np.ceil(np.pi * H / h_ch)))
        n_cap += n_cap % 2  # even, so that a cap node sits on the fault (theta = 0)
        th = np.linspace(np.pi / 2, -np.pi / 2, n_cap + 1)
        cp = np.r_[np.c_[xs, np.full_like(xs, H)],  # top, left to right
                   np.c_[L_c + H * np.cos(th[1:]), H * np.sin(th[1:])],  # right cap, down
                   np.c_[xs[::-1][1:], np.full(len(xs) - 1, -H)],  # bottom, right to left
                   np.c_[-L_c - H * np.cos(th[1:]), -H * np.sin(th[1:])]]  # left cap, up
        cp[np.abs(cp) < 1e-12] = 0.0
        cp[-1] = cp[0]
        channel = (cp[:-1, 0], cp[:-1, 1], cp[1:, 0], cp[1:, 1])
    else:
        channel = tuple(np.zeros(0) for _ in range(4))
    els = bemcs.initialize_els()
    els.x1, els.y1, els.x2, els.y2 = (np.r_[p, q] for p, q in zip(fault, channel))
    bemcs.standardize_els_geometry(els, reorder=False)
    n_f, n_c = len(fault[0]), len(channel[0])
    n = n_f + n_c
    bc_type = np.array([["s", "s"]] * n_f + [["h", "h"]] * n_c)
    bc_value = np.zeros((n, 2))
    bc_value[:n_hat, 0] = V_pl  # tangential slip rate on the hat
    c = slice(n_hat, n_f)  # the closure: the uniform vector V_pl x, in each element's (shear, normal) frame
    bc_value[c, 0], bc_value[c, 1] = V_pl * els.x_shears[c], V_pl * els.x_normals[c]
    e = np.arange(n)
    in_channel = e[:n_hat][np.abs(els.x_centers[:n_hat]) < x_cap] if H else e[:n_f]
    rheology = {"element": np.r_[in_channel, in_channel, e[n_f:]],
                "side": ["minus"] * len(in_channel) + ["plus"] * len(in_channel) + ["minus"] * n_c,
                "model": "maxwell", "eta_M": eta}
    basis = {"slip": "hat", "force": "hat"} if n_c else {"slip": "hat"}
    mesh = bemcs.Mesh(els, bc_type=bc_type, bc_value=bc_value, mu_minus=mu, mu_plus=mu, basis=basis,
                      rheology=rheology)
    return mesh, n_hat, n_f


cases = {H: make_mesh(H) for H in H_list}
cases[np.inf] = make_mesh(None)
for H, (mesh, n_hat, n_f) in cases.items():
    print(f"H = {H:g}: {mesh.n_els} elements ({n_hat} on the fault, {n_f - n_hat} on the closure)")

# %% Geometry
BLUE, ORANGE, TEAL, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
fig, ax = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [1.2, 1]})
mesh, n_hat, n_f = cases[1.0]
e = mesh.els
for k, (xlim, ylim) in enumerate((((-11.5, 11.5), (-2.6, 1.8)), ((-3.2, 3.2), (-1.15, 1.15)))):
    a = ax[k]
    a.fill(np.r_[e.x1[n_f:], e.x1[n_f]], np.r_[e.y1[n_f:], e.y1[n_f]], color=TEAL, alpha=0.15, lw=0)
    a.plot(np.c_[e.x1[n_f:], e.x2[n_f:]].T, np.c_[e.y1[n_f:], e.y2[n_f:]].T, color=TEAL, lw=1.4)
    a.plot(np.c_[e.x1[:n_hat], e.x2[:n_hat]].T, np.c_[e.y1[:n_hat], e.y2[:n_hat]].T, color=ORANGE, lw=2)
    a.plot(np.c_[e.x1[n_hat:n_f], e.x2[n_hat:n_f]].T, np.c_[e.y1[n_hat:n_f], e.y2[n_hat:n_f]].T, color=GREY,
           lw=1.4, ls="--")
    a.set(xlim=xlim, ylim=ylim, aspect="equal")
    a.axis("off")
for x0 in (-9, 7.5):  # slip sense
    ax[0].annotate("", xy=(x0 + 1.5, 0.3), xytext=(x0, 0.3), arrowprops=dict(arrowstyle="-|>", color=GREY))
    ax[0].annotate("", xy=(x0, -0.3), xytext=(x0 + 1.5, -0.3), arrowprops=dict(arrowstyle="-|>", color=GREY))
ax[0].text(0, 1.3, r"Maxwell channel ($\mu,\ \eta$), half-thickness $H = 1$, in elastic rock ($\mu,\ \nu$)",
           ha="center", color=TEAL)
ax[0].text(0, -2.45, r"back-slip closure through the elastic rock: uniform slip $V_{pl}\,\hat{x}$", ha="center",
           color=GREY)
ax[0].set_title(r"The model for $H = 1$: fault (orange), closure (dashed) and channel boundary (teal)")
tick = np.abs(e.x1[:n_hat]) < 3.2
ax[1].plot(e.x1[:n_hat][tick], e.y1[:n_hat][tick], "|", color=ORANGE, ms=6)
ax[1].annotate("", xy=(0, A), xytext=(0, 0), arrowprops=dict(arrowstyle="<->", color=GREY, lw=0.8))
ax[1].text(0.08, 0.06, r"$A$", color=GREY)
ax[1].set_title("Zoom on the bend: ticks are element ends")
plt.show()

# %% [markdown]
# ## Solving
# `ViscoelasticOperator` builds the model $\dot{\mathbf y} = \mathbf A\mathbf y + \mathbf G\mathbf v$. The states
# $\mathbf y$ include the traction vector at every fault point inside viscous material, and the input $\mathbf v$
# is the vector of prescribed rates, here the slip rates of the loop (`input_vector(mesh.bc_value)`).
#
# - **The elastic response.** At $t = 0^+$ the rate of the fault tractions is the elastic one, $\mathbf G\mathbf v$;
#   in a purely elastic medium the tractions would be $t\,\mathbf G\mathbf v$, growing without bound.
# - **The history.** Slip starts at $t = 0$ from an unstressed state, so $\mathbf y(0) = 0$, and `relax(y0, t, v)`
#   gives the states at any list of times in closed form.
# - **The steady state** solves $\mathbf A\mathbf y = -\mathbf G\mathbf v$ directly. Two kinds of state are set
#   aside. The `"fault_jump"` states (the traction jump across the fault, kept to stop the two faces drifting
#   apart) have no dynamics of their own and are zero in the steady state. And a sealed Maxwell channel keeps
#   whatever mean pressure it holds, because the viscous flow is incompressible: that is one zero eigenvalue of
#   $\mathbf A$, a mode the shear slip does not excite. The steady state is the least-squares solution with that
#   mode removed.
#
# The fault tractions are rotated to the local frame of each fault element: shear $\tau$ along the element and
# normal $\sigma$ along its normal (tension positive).

# %%
times = np.r_[0.0, np.geomspace(0.01, 1000.0, 21)]


def fault_tractions(ve, mesh, Y):
    """x of the fault points inside viscous material, and shear and normal traction there for each row of Y."""
    f = ve.fault
    el = ve.state_info["element"][f[::2] // 2]
    e = mesh.els
    tx, ty = Y[..., f[::2]], Y[..., f[1::2]]
    tau = tx * e.x_shears[el] + ty * e.y_shears[el]
    sig = tx * e.x_normals[el] + ty * e.y_normals[el]
    x = ve.state_info["x"][f[::2] // 2]
    o = np.argsort(x)
    return x[o], tau[..., o], sig[..., o]


def steady_state(ve, v):
    """The state with A y = -G v, without the fault-jump states and without the zero modes of A (the trapped
    pressure of a sealed channel). Returns the state and the number of zero modes removed."""
    keep_state = ve.state_info["kind"] != "fault_jump"
    A_r = ve.A[np.ix_(keep_state, keep_state)]
    f = (ve.G @ v)[keep_state]
    U, s, Vt = np.linalg.svd(A_r)
    keep = s > 1e-10 * s[0]
    y = np.zeros(ve.n_y)
    y[keep_state] = -Vt[keep].T @ ((U[:, keep].T @ f) / s[keep])
    return y, int((~keep).sum())


results = {}
for H, (mesh, n_hat, n_f) in cases.items():
    ve = bemcs.ViscoelasticOperator(mesh, geometry=geometry, nu=nu)
    v = ve.input_vector(mesh.bc_value)
    x, tau, sig = fault_tractions(ve, mesh, ve.relax(np.zeros(ve.n_y), times, v))
    y_ss, n_zero = steady_state(ve, v)
    _, tau_ss, sig_ss = fault_tractions(ve, mesh, y_ss)
    _, tau_rate, sig_rate = fault_tractions(ve, mesh, ve.G @ v)  # elastic traction rates at t = 0+
    results[H] = dict(x=x, tau=tau, sig=sig, tau_ss=tau_ss, sig_ss=sig_ss, tau_rate=tau_rate, sig_rate=sig_rate)
    print(f"H = {H:g}: {n_zero} zero mode(s) of A removed from the steady state")

# %% [markdown]
# ## From elastic growth to a steady state
# The panels follow the largest shear and normal traction on the bend ($|x| \le 3$) through time. The dashed line
# is the purely elastic response, $t\,\mathbf G\mathbf v$, which grows without bound and leaves the panels at the
# top. It is the same for every channel, because at $t = 0^+$ the channel is elastic with the same moduli as the
# rock. Triangles at the right edge mark the steady state from the direct solve.

# %%
COLORS = {0.4: "#0d366b", 1.0: "#256abf", 2.0: "#86b6ef", np.inf: ORANGE}


def label(H):
    return r"whole space Maxwell ($H = \infty$)" if np.isinf(H) else rf"$H = {H:g}$"


fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
t_plot = times[1:]
for a, k, name in ((ax[0], "tau", r"$\max |\tau|$ on the bend"), (ax[1], "sig", r"$\max |\sigma|$ on the bend")):
    for H, r in results.items():
        bend = np.abs(r["x"]) <= 3
        a.plot(t_plot, np.abs(r[k][1:, bend]).max(axis=1), color=COLORS[H], lw=2, label=label(H))
        a.plot(1.6 * t_plot[-1], np.abs(r[k + "_ss"][bend]).max(), "<", color=COLORS[H], ms=8, clip_on=False)
    r = results[1.0]
    bend = np.abs(r["x"]) <= 3
    a.plot(t_plot, t_plot * np.abs(r[k + "_rate"][bend]).max(), "--", color=GREY,
           label=r"purely elastic, $t\,\mathbf{G v}$ (unbounded)")
    a.set(xscale="log", yscale="log", xlabel=r"$t / t_M$  (slip $= V_{pl} t$)", ylabel=name,
          xlim=(t_plot[0], 1.6 * t_plot[-1]), ylim=(1e-3, 3) if k == "tau" else (1e-2, 10))
    a.grid(alpha=0.3, which="both")
ax[0].legend(frameon=False, loc="upper left")
ax[0].set_title("Shear traction")
ax[1].set_title("Normal traction")
plt.show()

# %% [markdown]
# Every channel follows the elastic line for about one Maxwell time and then levels off: the tractions on the bend
# stay bounded however much the fault slips. Where they level off depends on the channel.
#
# - The **whole-space** limit settles fastest, after a few $t_M$. $H = 2$ ends up close to it, with slightly
#   less shear and slightly more normal traction.
# - A **thinner channel** settles later and higher. Between the crest of the bend and the channel wall there is a
#   gap of only $H - A = 0.2$ for $H = 0.4$, and the material has to be squeezed through it as the two sides
#   slide past each other. This case needs hundreds of Maxwell times to settle.
#
# ## The steady tractions along the bend
# Solid lines: the steady state. Dotted grey, for scale only: the elastic tractions at one particular slip,
# $V_{pl} t_M$ (one Maxwell time of creep). The elastic tractions keep growing past it.

# %%
fig, ax = plt.subplots(2, 1, figsize=(12, 8.5), sharex=True, constrained_layout=True)
for a, k, name in ((ax[0], "tau", r"shear traction $\tau$"), (ax[1], "sig", r"normal traction $\sigma$ (tension $> 0$)")):
    for H, r in results.items():
        a.plot(r["x"], r[k + "_ss"], color=COLORS[H], lw=2, label=label(H))
    r = results[1.0]
    a.plot(r["x"], r[k + "_rate"] * t_M, ":", color=GREY, lw=2, label=r"elastic at slip $V_{pl} t_M$ (scale only)")
    a.set(ylabel=name, xlim=(-4, 4))
    a.axhline(0, color=GREY, lw=0.6)
    a.grid(alpha=0.3)
ax[0].legend(frameon=False, loc="lower right")
ax[1].set_xlabel(r"$x / w$")
xx = np.linspace(-4, 4, 400)
inset = ax[1].inset_axes([0.02, 0.72, 0.22, 0.25])
inset.plot(xx, hat(xx), color=ORANGE)
inset.set(xticks=[], yticks=[], title="fault trace", xlim=(-4, 4))
plt.show()

# %% [markdown]
# - **Normal traction.** The side above the fault moves to the right. The rising flank of the hat ($x < 0$) is a
#   restraining bend and is compressed; the falling flank is a releasing bend and is in tension. The pattern is
#   the elastic one; its size grows as the channel thins.
# - **Shear traction.** It has the same sign along the whole bend, the sign of the elastic back stress that
#   resists the slip. For $H = 1$ and 2 it is largest on the steep flanks, where the material has to turn. In the thin
#   channel it is largest at the crest, where the gap to the wall is narrowest.
# - **The whole-space limit** is the steady flow of an incompressible viscous fluid past the bend. By the
#   correspondence principle it equals the elastic solution with $\nu = 1/2$ and $\mu V_{pl} t_M$ in place of
#   $\mu s$. It therefore has the shape of the dotted line and is about 1.5 times larger, the ratio
#   $(1 - 0.25) / (1 - 0.5)$ of the plane-strain dislocation stresses.
# - **A finite channel.** At $H = 2$ the tractions are already close to the whole-space limit. A thinner channel
#   holds much more: at $H = 0.4$, twice the amplitude of the hat, the steady shear is more than ten times
#   the whole-space value, because the elastic walls confine the flow.
#
# ## Notes
# - **No far field.** The closed loop replaces the two semi-infinite planar faults exactly, so the result does not
#   depend on how far anything extends. (With an open fault the clamped far tips at $\pm L_f$ load the channel with
#   a stress that grows like $\mu V_{pl} t / L_f$, and the relaxed channel turns it into a steady shear error of
#   order $\eta V_{pl} L_c / (\pi H L_f)$.)
# - **Channel length.** For an infinite channel take $L_c \to \infty$. The caps at $|x| = L_c + H$ are far from the
#   bend compared with its width and with $H$.
# - **Resolution.** Twenty elements per unit width on the bend. The steady tractions converge at second order in
#   the element length; at this resolution they are within about 0.5 % of the converged values (shear 0.2 to
#   0.35 %, normal 0.1 to 0.5 %, as a fraction of their largest value on the bend). Channel elements are at most
#   half the channel thickness.
#   The closure is three elements; refining it changes nothing (to $10^{-10}$).
# - **Geometry is fixed.** The model is linear: the bend does not move as slip accumulates. A real bend would be
#   carried along once the slip is comparable with its width $w$.
# - **Closed form and matrix exponentials.** The zero eigenvalues of $\mathbf A$ (the jump states and the trapped
#   pressure) make its eigenvectors ill-conditioned, so `relax` uses matrix exponentials, one per time. That is
#   most of the run time; the direct steady-state solve is a single SVD.
