# %% [markdown]
# # Mesh for the layered half-space example (`example_Rybicki_layered.py`)
# A compliant layer (shear modulus `MU1`, thickness `H`) over a stiff half-space (`MU2`), with a
# vertical strike-slip fault that breaks the free surface. Two faults:
# - `D_IN` < H: the fault stays inside the layer;
# - `D_CROSS` > H: the fault cuts through the layer-half-space interface.
#
# **Two files per mesh.** The elements and their boundary conditions are in a mesh file; the slip hats
# are in a connectivity file:
#
# - `<name>.csv`, one row per element: `x1, z1, x2, z2, label, BC_type, value, mu_minus, mu_plus`
#   (geometry, source type `s` slip or `f` force, boundary condition, moduli):
#   - fault, `s`: prescribed slip `slip_profile(depth)` (1 at the surface, tapering to 0 at depth D);
#   - free surface, `t`: traction-free;
#   - interface, `h`: material interface; elements run left to right, so the unit normal points up:
#     `mu_minus` = MU2 (below), `mu_plus` = MU1 (above);
# - `<name>_slip_connectivity.csv`, one row per slip hat: `e1, e2, e3, e4, BC_type, value` (the hat's
#   centre element is `e2`; its condition, repeated from the mesh file, is imposed at the centre of `e2`).
#
# Element indices are 0-based rows of the mesh file. The interface carries one quadratic force hat per
# element (bemcs's default force basis), built from the mesh topology: it needs no connectivity file.
#
# **The triple junction.** The fault breaks the free surface at x = 0, where three slip elements meet:
# the two surface elements on either side and the top fault element. Their hats have a third
# neighbour, listed in `e4` (`-1` on every other row). Without it the hat would force the surface
# displacement to be continuous across the fault (bemcs warns, `HatConnectivityWarning`).
#
# The free surface and the interface extend to |x| = L = 1000 H, far enough that the clamped (tapered)
# ends of these lines do not affect the comparison with the half-space solution near the fault (the
# example checks this). Away from the fault the elements are log-spaced: each is 8% longer than the
# previous one, up to 5 H. The cap keeps the surface and the interface (H apart) resolved; longer
# elements would put collocation points within 0.1 element lengths of the other line
# (`CollocationProximityWarning`).
#
# **Force hats at the crossing.** Where the fault crosses the interface the force density steps, so the
# force hats are cut there (`mesh.fault_crossings`): each side has a free force value at the crossing.
#
# The fault does not get a node on the interface: it crosses it inside one of its elements, and the
# interface has a node there. (A node shared by the fault and the interface would be treated as an
# open, clamped node for both, forcing zero slip at the crossing.)
#
# Running this file writes the mesh files `fault_in_layer.csv` and `fault_through_interface.csv` and
# their connectivity files `*_slip_connectivity.csv`, read by `example_Rybicki_layered.py`, which also
# imports the parameters and `layered_mesh` from here.

# %% imports
import numpy as np
import pandas as pd
import bemcs

H = 1.0  # layer thickness
MU1, MU2 = 1.0, 4.0  # layer, half-space
D_IN, D_CROSS = 0.6, 1.63  # fault depths: inside the layer, through the interface
L = 1000.0  # half-width of the free surface and the interface (truncation)
H_MAX = 5.0  # longest element (log-spaced elements stop growing here)
H_EL = 0.05  # element length near the fault (free surface and interface: |x| < 2) and on the fault


def slip_profile(depth, D):
    """Slip cos^2(pi depth / 2D): 1 at the surface, zero slip and slope at depth D."""
    depth = np.asarray(depth, float)
    return np.where(depth < D, np.cos(0.5 * np.pi * depth / D) ** 2, 0.0)


def graded_nodes(h, L, ratio=1.08, flat=2.0, h_max=H_MAX):
    """Nodes on [-L, L], symmetric with a node at 0: spacing h for |x| < flat, then log-spaced
    (each element `ratio` times longer than the previous one) up to a length h_max."""
    x, step = list(np.arange(0.0, flat, h)), h
    while x[-1] < L:
        x.append(x[-1] + step)
        step = min(step * ratio, h_max)
    x = np.array(x)
    return np.r_[-x[:0:-1], x]


def mesh_table(D, h=H_EL, L=L):
    """One row per element: fault, free surface, interface (see the top of this file), with the
    boundary condition of every element. The files split it into the mesh file and the connectivity
    files (`write_files`)."""
    n_f = max(2, int(round(D / h)))
    zf = np.linspace(0.0, -D, n_f + 1)
    frac = (H / (D / n_f)) % 1.0
    if D > H and min(frac, 1 - frac) < 0.1:
        raise ValueError(f"the interface is within 0.1 element lengths of a fault node (D = {D}, h = {h})")
    xs = graded_nodes(h, L)
    n = len(xs) - 1
    zc = 0.5 * (zf[:-1] + zf[1:])
    mu_fault = np.where(zc > -H, MU1, MU2)  # not used by "s" rows; for plots and checks
    return pd.DataFrame({
        "x1": np.r_[np.zeros(n_f), xs[:-1], xs[:-1]],
        "z1": np.r_[zf[:-1], np.zeros(n), np.full(n, -H)],
        "x2": np.r_[np.zeros(n_f), xs[1:], xs[1:]],
        "z2": np.r_[zf[1:], np.zeros(n), np.full(n, -H)],
        "label": ["s"] * n_f + ["s"] * n + ["f"] * n,
        "BC_type": ["s"] * n_f + ["t"] * n + ["h"] * n,
        "value": np.r_[slip_profile(-zc, D), np.zeros(2 * n)],
        "mu_minus": np.r_[mu_fault, np.full(n, MU1), np.full(n, MU2)],
        "mu_plus": np.r_[mu_fault, np.full(n, MU1), np.full(n, MU1)],
    })


BASIS = {"slip": "hat", "force": "hat"}  # slip hats from a connectivity file; force hats from the topology


def _els(t):
    els = bemcs.initialize_els()
    els.x1, els.y1, els.x2, els.y2 = (t[c].to_numpy(float) for c in ("x1", "z1", "x2", "z2"))
    bemcs.standardize_els_geometry(els, reorder=False)
    return els


def connectivity_table(t):
    """The slip-hat connectivity table (DataFrame, BC columns included) of the element table t: the
    one-ring hats, with the third branch of the triple junction in e4."""
    m = bemcs.Mesh(_els(t), bc_type=t["BC_type"].to_numpy(), bc_value=t["value"].to_numpy(),
                   mu_minus=t["mu_minus"].to_numpy(), mu_plus=t["mu_plus"].to_numpy(), basis=BASIS)
    return m.connectivity_table("slip", geometry="antiplane")


def layered_mesh(D, h=H_EL, L=L):
    """The same mesh as a bemcs.Mesh, without going through files."""
    t = mesh_table(D, h, L)
    return bemcs.Mesh(_els(t), labels=t["label"].to_numpy(), bc_type=t["BC_type"].to_numpy(),
                      bc_value=t["value"].to_numpy(), mu_minus=t["mu_minus"].to_numpy(),
                      mu_plus=t["mu_plus"].to_numpy(), basis=BASIS, connectivity={"slip": connectivity_table(t)})


def write_files(name, D):
    """<name>.csv (elements: geometry, boundary conditions and moduli) and its slip connectivity file."""
    t = mesh_table(D)
    t[["x1", "z1", "x2", "z2", "label", "BC_type", "value", "mu_minus", "mu_plus"]].to_csv(f"{name}.csv", index=False)
    table = connectivity_table(t)
    table.to_csv(f"{name}_slip_connectivity.csv", index=False)
    return t, table


# %% write the mesh files
if __name__ == "__main__":
    for name, D in (("fault_in_layer", D_IN), ("fault_through_interface", D_CROSS)):
        t, slip = write_files(name, D)
        print(f"wrote {name}.csv and {name}_slip_connectivity.csv: fault depth {D}, layer thickness {H}, "
              f"mu {MU1} over {MU2}; {len(slip)} slip hats, {(t['label'] == 'f').sum()} force hats")
        print("  hats at the triple junction (e4 is the third branch):")
        print(slip[slip["e4"] >= 0].to_string(index=False))
