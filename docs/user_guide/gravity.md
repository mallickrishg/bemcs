# Gravity

Gravity is available in **plane strain**, for elastic solves (`solve`) and for viscoelastic operators
(`ViscoelasticOperator`). In antiplane strain the displacement has no vertical component, so gravity has no effect
and passing it raises an error.

Gravity acts on **boundaries only**: the surfaces where the density jumps. A free surface that moves up feels its
own weight pull it back; a density interface that moves carries a buoyancy force. Nothing is added inside a region
of uniform density. The derivation is in {doc}`../theory/gravity`.

## What you provide

1. **Densities**, per element side, in a companion table (see {doc}`mesh_input`):

   ```python
   density = {"element": [0, 1, 2], "side": ["minus", "minus", "minus"], "rho": [2700.0, 2700.0, 2700.0]}
   mesh = bemcs.Mesh(els, ..., density=density)          # or Mesh.from_csv("mesh.csv", density="density.csv")
   ```

   Sides not listed are void (density 0). That is what a free surface needs on its outside.

2. **The gravity field**, as an argument of the solver (it is not mesh data):

   ```python
   x = bemcs.solve(mesh, geometry="planestrain", nu=0.25, gravity={"g": 9.8})
   fields = bemcs.evaluate_fields(mesh, x, x_obs, y_obs, geometry="planestrain", nu=0.25, gravity={"g": 9.8})
   ```

   Pass the same `gravity` to `evaluate_fields`, which then returns physical stresses.

## The gravity dict

| Key | Flat | Circular | Meaning |
| --- | --- | --- | --- |
| `"g"` | required, a number > 0 | a number, a callable `g(r)`, or `"self"` (default) | Acceleration. Flat: along $-y$. Circular: towards the centre. `"self"`: the field of the mesh densities, $g(r) = 2 G m(r)/r$ with $m(r)$ the mass per unit length inside radius $r$. |
| `"center"` | not given | required, `(xc, yc)` | Its presence selects circular (radial) gravity. |
| `"self_gravity"` | not available | `False` (default) or `True` | Adds the change of the gravitational potential caused by the displaced density surfaces. |
| `"G"` | not available | default `6.674e-11` | Gravitational constant in the units of the mesh. Needed for `"g": "self"` and for self-gravity. |
| `"gauge_length"` | optional | optional | Reference length $r_0$ of the logarithmic displacement kernels (default: 10 times the mesh diameter). Leave it alone unless a `SpuriousGrowthWarning` names it. |

Unknown keys raise a `ValueError`.

## How each element is treated

| Element | Densities on its two sides | Gravity term |
| --- | --- | --- |
| Traction boundary (free surface, ocean floor) | different (material and void, or rock and water) | a restoring traction proportional to the vertical (radial) displacement of the surface and to the density difference |
| Interface (`"h"`) | different | a buoyancy line force along the normal, proportional to the density jump and to the vertical (radial) displacement |
| Interface (`"h"`) | equal | none |
| Fault with prescribed slip (`"s"`) inside uniform density | equal | none: the gravity terms on the two faces cancel |
| Fault with prescribed slip on a density jump | different, both non-zero | **refused** (`NotImplementedError`) |
| Boundary element with the same non-zero density on both sides | equal | none, with a `GravityGeometryWarning`: its outside is usually meant to be void, so list only the material side |

An interface may have equal shear moduli on its two sides when only the density (or the rheology) jumps.

**An ocean** is a density on the outside of the free surface. It acts as a static load: the restoring force uses
$\rho_{\mathrm{rock}} - \rho_{\mathrm{water}}$. A meshed fluid layer is not supported.

## What goes in and what comes out

- **Prescribed tractions are physical tractions.**
- **Displacements and tractions are changes** from a hydrostatic background state. You never give the absolute
  (lithostatic) stress, and terms that would need it are dropped.
- **`evaluate_fields(..., gravity=...)` returns physical stress changes.** Internally the unknowns describe a
  modified stress, $\sigma' = \tau - \rho\,(g\,u_g + \phi_1)\,I$, which obeys the ordinary elastic equations.
  `evaluate_fields` adds the gravity part back, with the density at each point from `mesh.density_at(x, y)`.
- **Free bodies.** Buoyancy resists the rigid motions that move a density boundary vertically, so `solve` gauges
  only the remaining rigid modes (see {doc}`solving`).

## An example: a loaded tank

A closed box of width 4 and depth 2 with a free top, roller walls and a clamped base, loaded on top:

```python
import numpy as np
import bemcs

def line(x1, y1, x2, y2, n):
    t = np.linspace(0, 1, n + 1)
    return x1 + (x2 - x1) * t[:-1], y1 + (y2 - y1) * t[:-1], x1 + (x2 - x1) * t[1:], y1 + (y2 - y1) * t[1:]

W, D, h = 4.0, 2.0, 0.25
nt, nw = int(W / h), int(D / h)
# clockwise, so that the -n side of every element is the inside of the box
parts = [line(0, 0, W, 0, nt), line(W, 0, W, -D, nw), line(W, -D, 0, -D, nt), line(0, -D, 0, 0, nw)]
els = bemcs.initialize_els()
els.x1, els.y1, els.x2, els.y2 = (np.concatenate([p[k] for p in parts]) for k in range(4))
bemcs.standardize_els_geometry(els, reorder=False)

n = len(els.x1)
top, right = np.arange(nt), np.arange(nt, nt + nw)
bottom, left = np.arange(nt + nw, 2 * nt + nw), np.arange(2 * nt + nw, n)
bc_type = np.empty((n, 2), dtype=object)
bc_value = np.zeros((n, 2))
bc_type[top] = ["t", "t"]
bc_value[top, 1] = -np.cos(np.pi * els.x_centers[top] / W)        # a vertical surface load
bc_type[right] = bc_type[left] = ["t_local", "u_local"]           # rollers
bc_type[bottom] = ["u", "u"]                                      # clamped

density = {"element": np.arange(n), "side": ["minus"] * n, "rho": np.ones(n)}   # material inside, void outside
mesh = bemcs.Mesh(els, basis={"slip": "hat"}, bc_type=bc_type, bc_value=bc_value,
                  mu_minus=np.ones(n), mu_plus=np.ones(n), density=density)

gravity = {"g": 1.0}
x = bemcs.solve(mesh, geometry="planestrain", nu=0.25, gravity=gravity)
fields = bemcs.evaluate_fields(mesh, x, np.array([1.0]), np.array([-0.5]),
                               geometry="planestrain", nu=0.25, gravity=gravity)
```

The same mesh, with a rheology table, is used in {doc}`viscoelastic`.

## Circular bodies

```python
gravity = {"center": (0.0, 0.0), "g": "self", "self_gravity": True, "G": 1.0}
```

- The domain is a disk or an annulus about `center` (a cylinder in 3-D, not a sphere: the potential is
  logarithmic).
- `"g": "self"` assumes the density boundaries are circles about the centre.
- **Use self-gravity for whole bodies.** Without it the central field is fixed in space and resists a rigid
  translation of the body, which is unphysical. With it, every rigid mode is free and is gauged by `solve`.
- Self-gravity needs a bounded body: on an unbounded (truncated) material region the mesh does not conserve the
  displaced mass, and `solve` warns.

## Warnings

| Warning | When | What to do |
| --- | --- | --- |
| `GravityGeometryWarning` | a density boundary with a free normal traction is more than 30 degrees from level (flat) or from a circle about the centre (circular); a density interface ends at a bare tip; with `"g": "self"`, a density boundary more than 10 degrees from a circle; the centre is not inside material; self-gravity on an unbounded region; a boundary with equal non-zero densities on both sides; a prescribed-slip element with density on one side only | Keep density boundaries normal to gravity, close density interfaces on other elements (walls, the surface), or support steep boundaries with a normal displacement condition. |
| `GravityInstabilityWarning` | a density surface has the denser material above it (flat) or outside it (circular) | Elastic solves are fine. In a viscoelastic operator, growth there is physical (Rayleigh-Taylor) unless an elastic layer above holds the step. |

Both follow from the background state. Gravity assumes a **hydrostatic background**, which exists only when
density boundaries are level (or circular). See {doc}`../limitations`.
