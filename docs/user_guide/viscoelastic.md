# Viscoelasticity

`bemcs.ViscoelasticOperator` turns a mesh with viscous regions into a small linear model in time,

$$
\dot{\mathbf y} = \mathbf A\,\mathbf y + \mathbf G\,\mathbf v ,
$$

where $\mathbf y$ are **boundary states** (tractions, and in plane strain pressures, at the collocation points that
touch viscous material) and $\mathbf v$ are the **rates of the prescribed boundary data** (slip rates, traction
rates, displacement rates). Nothing is meshed inside the viscous regions. The elastic matrix of `solve` is reused
unchanged. The derivation is in {doc}`../theory/viscoelastic`.

What is offered:

- **Rheologies:** linear Maxwell and Burgers, per region. Elastic regions need no entry.
- **Geometries:** antiplane and plane strain. Plane strain can include gravity ({doc}`gravity`).
- **Time dependence:** closed-form relaxation for constant rates, or the matrices for your own integrator.

Read {doc}`../limitations` before trusting long runs: some layouts are refused, some warn, and a few need a
refinement check.

## Rheology input

Viscous parameters go in a companion table keyed to the mesh rows, one row per **viscous element side**:

```text
element,side,model,eta_M,mu_K,eta_K
12,minus,maxwell,1e19,,
12,plus,burgers,1e19,3e10,1e17
```

| Column | Meaning |
| --- | --- |
| `element` | 0-based row of the mesh file |
| `side` | `minus` or `plus`: the $-n$ or $+n$ side of the element |
| `model` | `maxwell` (needs `eta_M`) or `burgers` (needs `eta_M`, `mu_K`, `eta_K`) |
| `eta_M` | Maxwell viscosity |
| `mu_K`, `eta_K` | modulus and viscosity of the Kelvin element (Burgers only) |

Pass it as a CSV path, a pandas DataFrame or a dict of columns:

```python
mesh = bemcs.Mesh(els, ..., rheology=table)
mesh = bemcs.Mesh.from_csv("mesh.csv", rheology="rheology.csv", density="density.csv")
```

Rules:

- Sides not listed are elastic.
- A missing required value, a value the model does not use, a side listed twice, an element out of range, or an
  unknown model or side is an error that names the file line.
- **Interfaces (`"h"`):** list each viscous side. The two shear moduli may be equal when only the rheology (or the
  density) jumps.
- **Traction and displacement boundaries of a viscous region:** give the material's parameters on **both** sides,
  as for `mu_minus` and `mu_plus`.
- **Faults (`"s"`) inside a viscous region:** give the parameters of the material on each side (the same on both
  for a fault inside one region).
- `mesh.rheology_table()` writes the table back. `mesh.domain(geometry=...)` checks the properties for
  consistency and warns (`MeshPropertyWarning`) with the elements and the fix.

The elastic shear modulus of each region is the one in `mu_minus` / `mu_plus`. The relaxation rates are
$\mu/\eta_M$ and $\mu/\eta_K$, so time has the units of viscosity over modulus.

## Building an operator

```python
ve = bemcs.ViscoelasticOperator(mesh, geometry="antiplane")
ve = bemcs.ViscoelasticOperator(mesh, geometry="planestrain", nu=0.25, gravity={"g": 9.8})
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `geometry` | `"antiplane"` | `"antiplane"` or `"planestrain"` |
| `nu` | none | Poisson's ratio, required in plane strain, below 1/2. It is the elastic value; only the viscous flow is incompressible. |
| `gravity` | `None` | plane strain only; the same dict as for `solve` |
| `side`, `dr` | `-1`, `1e-9` | the sampled side and offset, as in `solve`. The result does not depend on the side. |
| `h_rows`, `t_rows` | `None`, `"mean"` | the row rules of `solve` ({doc}`solving`), used for the elastic matrix and for the traction states |
| `fault_states` | `"mean"` | plane strain: the fault-face traction states are read as element means near kinks, junctions, tips and crossings (`"mean"`; every element of a curved fault, centres elsewhere), just off the face at the element centre (`"point"`, the former default) or as element means everywhere (`"all"`). With `"point"`, slip that varies along a curved fault leaves a first-order term from the polygon's kinks in the normal traction; under uniform slip the point value converges slightly faster. This default is to be revisited after the fault-in-VE-channel example. |
| `driven` | `None` | bodies driven by a prescribed force or torque, as in `solve`. Their elements must sample an elastic side. |
| `pressure_offset` | `0.5` | plane strain: the pressure states are sampled this many element lengths into each side |
| `check_stability` | `True` | plane strain: check the eigenvalues of $\mathbf A$ at construction (up to 3000 states; `"always"` for larger) |
| `use_numba` | `None` | as in `solve` |

The mesh needs `bc_type`, `mu_minus`, `mu_plus` and `rheology`. Both slip bases and both force bases work.

Building the operator is the expensive step. Everything after it is dense matrix algebra.

## States and inputs

| Attribute | Meaning |
| --- | --- |
| `ve.A`, `ve.G` | the system matrix and the response to input rates |
| `ve.n_y` | number of states |
| `ve.state_info` | what each state is: `"kind"`, `"element"`, `"x"`, `"y"`, and more (below) |
| `ve.fault`, `ve.interface`, `ve.traction` | indices of the traction states at fault points, interface points, and (antiplane) viscous traction boundaries or (plane strain) all traction states |
| `ve.fault_on_interface` | plane strain: indices of the traction states under a fault that lies on an interface (a subset of `ve.interface`) |
| `ve.pressure` | plane strain: indices of the pressure states |
| `ve.inputs` | the prescribed rows that are inputs: `"row"`, `"element"`, `"component"`, `"type"` |
| `ve.input_vector(values)` | an input vector from an array shaped like `mesh.bc_value` |

**Antiplane states.** The true traction at every interface (`"h"`) and fault (`"s"`) collocation point and at
every traction row on a viscous side, then one Kelvin-filtered traction per Burgers side.

**Plane-strain states** (`state_info["kind"]`):

| Kind | What |
| --- | --- |
| `"traction"` | the traction vector ($x$, $y$) at each point that touches viscous material |
| `"pressure"` | the mean stress, one per viscous side of each point |
| `"kelvin_traction"`, `"kelvin_pressure"` | the Kelvin-filtered versions, on Burgers sides |
| `"fault_jump"` | the jump of the traction across a fault inside viscous material |
| `"density_jump"` | with gravity: the jump of the modified traction across a density interface |

All states are **changes** from a relaxed, hydrostatic reference state.

**Inputs.** Every prescribed row (`"s"`, `"u"`, `"u_local"`, `"t"`, `"t_local"`) is an input, through its rate. A
zero rate means the value is held: fixed slip, fixed displacement, fixed traction. Interface (`"h"`) rows are not
inputs. Driven bodies add one input per driven mode, after the prescribed rows.

## Methods

| Method | Returns |
| --- | --- |
| `initial_state(values=None, background=None)` | the elastic state $\mathbf y(0^+)$ for the prescribed data (default `mesh.bc_value`, for example a coseismic slip) and an optional background stress field |
| `elastic_displacement(x_obs, y_obs, values=None, background=None)` | the elastic displacement at $t = 0^+$ |
| `relax(y0, t, v=None, g_r=None)` | the states at times `t`, closed form, for constant input rates `v` |
| `displacement_change(y0, t, x_obs, y_obs, v=None)` | $u(t) - u(0^+)$ at the observation points, closed form; the kernels at the points are built once for all times `t` |
| `velocity(x_obs, y_obs, y, v=None)` | the displacement rate for state `y` |
| `integral(y0, t, forcing=None)` | the time integral of the state |
| `asymptote(y0)` | the fully relaxed state and the integral of the transient, from the eigenvalues. Raises when there is a growing mode, or when there is no finite relaxed state. |
| `relaxed_displacement_change(y0, x_obs, y_obs)` | $u(\infty) - u(0^+)$, from `asymptote` |
| `rhs(y, v=None, g_r=None)` | $\dot{\mathbf y}$, for your own integrator |
| `xdot(y, v=None)` | the rates of the unknowns of `solve` |
| `evolve(y0, t_eval, v=None, g_r=None, method="BDF")` | the states from `scipy.integrate.solve_ivp`; `v` may be a function of time |
| `modes()`, `modes_reliable` | eigenvalues and eigenvectors of $\mathbf A$, and whether the eigenvectors are well conditioned (if not, `relax` and `integral` use matrix exponentials) |
| `state_space(x_obs, y_obs, remote_mu=None)` | the matrices `A`, `B`, `C`, `D` of the model with velocity outputs (below) |
| `background_rate(background)` | the forcing `g_r` of a background stress rate |
| `rigid_rate(y, v=None)` | the rigid-motion rates of driven bodies |
| `check_stability()` | **plane strain only:** the largest real part of the eigenvalues; warns (`SpuriousGrowthWarning`) when it is positive |

Displacements are `uz`, shape `(len(t), n_obs)`, in antiplane and `(ux, uy)`, shape `(len(t), n_obs, 2)`, in plane
strain. The total displacement at time $t$ is `elastic_displacement + displacement_change`.

Observation points exactly on a node of a slip element return `nan`, as in `evaluate_fields`. Put surface points just
inside the material.

## Example: postseismic relaxation below a strike-slip fault (antiplane)

A strike-slip fault in an elastic layer of thickness 1 over a Maxwell half-space, with unit slip imposed at
$t = 0$ and held:

```python
import numpy as np
import bemcs

def line(x1, y1, x2, y2, n):
    t = np.linspace(0, 1, n + 1)
    return x1 + (x2 - x1) * t[:-1], y1 + (y2 - y1) * t[:-1], x1 + (x2 - x1) * t[1:], y1 + (y2 - y1) * t[1:]

L, H, h = 20.0, 1.0, 0.25
parts = [line(-L, 0, L, 0, int(2 * L / h)),       # free surface
         line(-L, -H, L, -H, int(2 * L / h)),     # interface: its +n side (up) is the layer, -n the half-space
         line(0, -0.8, 0, -0.2, 6)]               # fault inside the layer
n_s, n_i, n_f = (len(p[0]) for p in parts)
els = bemcs.initialize_els()
els.x1, els.y1, els.x2, els.y2 = (np.concatenate([p[k] for p in parts]) for k in range(4))
bemcs.standardize_els_geometry(els, reorder=False)

n = n_s + n_i + n_f
bc_type = np.array(["t"] * n_s + ["h"] * n_i + ["s"] * n_f)
bc_value = np.r_[np.zeros(n_s + n_i), np.ones(n_f)]
interface = np.arange(n_s, n_s + n_i)
rheology = {"element": interface, "side": ["minus"] * n_i,           # the half-space side of the interface
            "model": ["maxwell"] * n_i, "eta_M": np.ones(n_i)}
mesh = bemcs.Mesh(els, basis={"slip": "hat"}, bc_type=bc_type, bc_value=bc_value,
                  mu_minus=np.ones(n), mu_plus=np.ones(n), rheology=rheology)

ve = bemcs.ViscoelasticOperator(mesh, geometry="antiplane")           # warns: see below
y0 = ve.initial_state()                                               # the coseismic state
x_obs, y_obs = np.linspace(-5, 5, 41), np.full(41, -1e-6)
u0 = ve.elastic_displacement(x_obs, y_obs)                            # coseismic uz
du = ve.displacement_change(y0, [1.0, 10.0], x_obs, y_obs)            # (2, 41): postseismic change
```

Only the interface carries states here, on its viscous side: with one modulus everywhere and the fault in the
elastic layer, the half-space needs no other description.

This mesh issues a `TruncatedPlateWarning`: the interface ends at the mesh truncation ($x = \pm 20$). Once the
half-space relaxes, the layer above carries its load to those ends without decay, so the ends matter at leading
order. Extend the mesh until the result near the fault stops changing, or close the layer ends with elements that
carry a condition.

## Example: a Maxwell tank under gravity (plane strain)

Take the mesh of {doc}`gravity` and make the whole box Maxwell. Boundary elements carry the rheology on both
sides and the density on the material side only:

```python
both = np.r_[np.arange(n), np.arange(n)]
rheology = {"element": both, "side": ["minus"] * n + ["plus"] * n,
            "model": ["maxwell"] * (2 * n), "eta_M": np.ones(2 * n)}
mesh = bemcs.Mesh(els, basis={"slip": "hat"}, bc_type=bc_type, bc_value=bc_value,
                  mu_minus=np.ones(n), mu_plus=np.ones(n), rheology=rheology, density=density)

ve = bemcs.ViscoelasticOperator(mesh, geometry="planestrain", nu=0.25, gravity={"g": 1.0})
y0 = ve.initial_state()                                    # the elastic response to the surface load
x_obs, y_obs = np.array([0.5, 2.0]), np.full(2, -1e-6)
u0 = ve.elastic_displacement(x_obs, y_obs)                 # (2, 2): ux, uy
du = ve.displacement_change(y0, [1.0, 30.0, 300.0], x_obs, y_obs)    # (3, 2, 2)
uy = u0[:, 1] + du[:, :, 1]                                # settles towards isostasy, -load / (rho g)
```

The surface load is held, so there are no input rates: the tank relaxes from `y0`.

## Coupling to a fault law

The operator gives the linear part of the mechanics. A friction or creep law is yours:

```python
ss = ve.state_space(x_obs, y_obs)          # dy/dt = A y + B u, velocity = C y + D u

def rhs(t, state):
    y, theta = split(state)                # bemcs states, and the states of your fault law
    tau = y[ss.fault]                      # fault tractions: elastic, viscous and loading effects included
    v_fault = fault_law(tau, theta)        # a local law per fault point
    u = np.zeros(ss.B.shape[1])
    u[fault_inputs] = v_fault              # slip rates of the fault rows (ss.input_labels says which)
    return join(ss.rhs(y, u), state_law(v_fault, theta))
```

- `ss.input_labels` lists the inputs as `(type, element, component)`, in the order of the columns of `ss.B`. With
  `remote_mu` the remote stress rates in a medium of that modulus follow: `sxz`, `syz` (antiplane) or `sxx`,
  `syy`, `sxy` (plane strain).
- `ss.fault`, `ss.interface`, `ss.traction` index the states; `ss.state_info` gives their positions.
- The fault tractions are states, so at any instant they do not depend on the slip rate at that instant. A law
  with radiation damping is a scalar root-find per fault point.
- An elastic mesh is the special case with no relaxing states.

### Plane strain

The model has the same form. What differs:

- **States.** Each traction state is a vector in global components: `ss.fault[0::2]` are the $x$ components and
  `ss.fault[1::2]` the $y$ components at the fault points, on the face the operator samples (`side`, the $-n$ face
  by default). `ss.state_info["element"][ss.fault[0::2] // 2]` gives their elements. Rotate to the element's frame
  for the shear and normal traction. After the tractions come the pressures, the Kelvin states and the traction
  jumps (`state_info["kind"]`).
- **Inputs.** A fault element has two slip-rate inputs, `("s", element, 0)` along the element and
  `("s", element, 1)` normal to it.
- **Outputs.** `ss.output(y, u)` interleaves the components: row `2 i` is $\dot u_x$ and row `2 i + 1` is
  $\dot u_y$ at point `i`, so `ss.output(y, u).reshape(-1, 2)` equals `ve.velocity(x_obs, y_obs, y, v)`.
- **Sign.** A positive tangential slip rate lowers the shear traction read this way on its own element, so a
  resisting law is $v = +f(\tau)$.

```python
ss = ve.state_space()
tx, ty = ss.fault[0::2], ss.fault[1::2]
el = ss.state_info["element"][tx // 2]                      # the element of each fault point
e = mesh.els
col = {label: k for k, label in enumerate(ss.input_labels)}
shear_inputs = np.array([col[("s", int(q), 0)] for q in el])

def fault_rates(y, c_f):                                    # a linear viscous fault, v = tau / c_f
    tau = y[tx] * e.x_shears[el] + y[ty] * e.y_shears[el]
    sigma = y[tx] * e.x_normals[el] + y[ty] * e.y_normals[el]   # for laws that use the normal traction
    u = u_prescribed.copy()                                 # the rates that stay prescribed (loading)
    u[shear_inputs] = tau / c_f
    return u
```

Only fault elements with viscous material on a side carry states. On a fault in elastic rock, prescribe the slip
rate, as the loading does in this check: a planar fault with $v = \tau / c_f$ inside a Maxwell channel of
half-thickness $H$ and viscosity $\eta$, between elastic walls moving at $V_{pl}$ relative to each other, reaches
the Couette partition $v = V_{pl} / (1 + 2 H c_f / \eta)$ to a few parts in a thousand
(`tests/test_viscoelastic_ps_state_space.py`).

A steady state solves $(\mathbf A + \mathbf B_f \mathbf K)\,\mathbf y = -\mathbf B\,\mathbf u$ with the
zero modes set aside: the `"fault_jump"` states, which have no dynamics of their own, and the trapped mean
pressure of a sealed viscous region.

The remote stress-rate columns (and `background_rate`) are verified without gravity. With gravity, the
`"density_jump"` states get the BEM response only, not the buoyancy of the background's own displacement, as in
`initial_state(background=...)`.

## Faults in viscous material

- **Antiplane.** A fault inside a uniform viscous region adds no viscous source. Its tractions are states and
  relax. Where a fault crosses an interface with a viscosity contrast, put a fault node at the crossing: a fault
  element crossed near its centre samples an ambiguous viscosity and warns (`MeshPropertyWarning`).
- **Plane strain.** A fault with prescribed slip inside a viscous region is supported. The pressure jumps across
  it, so both faces carry states, and the fault-normal traction relaxes toward the pressure rather than to zero. A
  fault law that uses normal stress must read it from the states.
- **A fault lying on an interface** (plane strain): an elastic material over a viscous one, or two viscous
  materials with different moduli or viscosities. Mesh it as in the elastic bimaterial case: prescribed-slip
  elements with coincident force (`"h"`) elements, each side carrying its material's `mu` and rheology. The
  fault's nodes must be identical to the interface's nodes (take them from the same array; `MeshGapWarning`
  fires otherwise). The traction is continuous across the fault, so the interface points under it carry one
  traction vector for both faces: read it at `ve.fault_on_interface` (`ve.fault` is empty for such a fault).
  The result is the limit of a fault moved toward the interface from either side.
- **Not supported:** cracks with a traction condition inside viscous material (plane strain, refused), and a
  fault on a density interface with gravity (refused). Prescribe slip instead, and close the loop with your own
  law.

## Meshing a viscous region

These rules come from the operator's stability checks ({doc}`../limitations`):

- **Close viscous regions** where you can. An open (truncated) region warns.
- **Element length at most the gap** to a facing surface, for example the thickness of a lid, and about a fifth of
  the gap at open chain ends (`ThinLayerResolutionWarning`).
- **Grade toward corners** and sharp changes of dip of a viscous region.
- **Extend half-space meshes** far from the sources, and grade the elements down toward the truncation.
- **Do not end an interface exactly on the open tip of a clamped (`"u"`) boundary** that stops inside continuous
  material (`ClampedTipWarning`). Stop the interface one element short, or carry the boundary through.
- **Use gravity for surface loads on a viscous region.** Without it nothing stops a relaxed region from creeping
  under a load that is not self-equilibrated, and the late response measures the mesh extent.

## Warnings

| Warning | Raised by | Meaning |
| --- | --- | --- |
| `TruncatedPlateWarning` | both geometries | a viscous interface or region ends at a truncation |
| `ClampedTipWarning` | both geometries | an interface ends on the open tip of a clamped boundary |
| `ThinLayerResolutionWarning` | plane strain | elements longer than the gap to a facing surface |
| `SpuriousGrowthWarning` | plane strain, `check_stability` | $\mathbf A$ has a growing mode that is not physical; the message says where it lives and the likely cause |
| `GravityInstabilityWarning` | plane strain with gravity | denser material above lighter: growth there is physical |
| `MeshPropertyWarning` | `mesh.domain` | inconsistent rheology or density around a node, on a fault or on a traction boundary |
| `NetLoadWarning` | `initial_state` | a closed traction loop carries a net load; the operator adds no point source for it, so the state is not reliable |
