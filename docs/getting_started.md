# Getting started

## Installation

`bemcs` is not on PyPI yet. Clone the repository and install it in development mode. The conda environment file
sets up all dependencies:

```bash
git clone https://github.com/mallickrishg/bemcs.git
cd bemcs
conda config --prepend channels conda-forge
conda env create
conda activate bemcs
```

The environment installs `bemcs` itself in editable mode (`pip install -e .`), so changes to the source take effect
without reinstalling. [numba](https://numba.pydata.org) is included and used by default for the kernels; pass
`use_numba=False` (or set `BEMCS_NUMBA=0`) to use plain numpy.

`bemcs` no longer needs `quadpy`. To bring an existing environment in line with `environment.yml` (this removes
`quadpy` and anything else the file no longer lists):

```bash
conda env update --file environment.yml --prune
```

## A first solve

A straight crack of length 2 in an infinite plane-strain medium, loaded by a uniform shear traction:

```python
import numpy as np
import bemcs

# A straight crack from x = -1 to 1, split into 20 elements
n = 20
xs = np.linspace(-1.0, 1.0, n + 1)
els = bemcs.initialize_els()
els.x1, els.y1 = xs[:-1], np.zeros(n)
els.x2, els.y2 = xs[1:], np.zeros(n)
bemcs.standardize_els_geometry(els, reorder=False)

# Uniform shear traction (local shear, normal) on every element; one modulus everywhere
mesh = bemcs.Mesh(
    els,
    basis={"slip": "hat"},
    bc_type=["t_local"] * n,
    bc_value=np.tile([1.0, 0.0], (n, 1)),
    mu_minus=np.ones(n),
    mu_plus=np.ones(n),
)
x = bemcs.solve(mesh, geometry="planestrain", nu=0.25)

# Slip along the crack (slip[:, 0] is x, slip[:, 1] is y), and the stress field around it
xs_eval, ys_eval, slip = mesh.values_on_elements(x, "slip", geometry="planestrain")
fig, axes, fields = bemcs.plot_fields(
    mesh, x, geometry="planestrain", nu=0.25,
    xlim=(-2, 2), ylim=(-2, 2), components=["sxy"],
)
```

What happened:

1. **Geometry.** `initialize_els` and `standardize_els_geometry` build the element container: centres, lengths,
   unit tangents and normals. Element orientation matters; see {doc}`user_guide/concepts`.
2. **Mesh.** `bemcs.Mesh` attaches a boundary condition to every element, the shear modulus on each side, and the
   basis. `"hat"` is the reduced form (one unknown per element and direction); `"quadratic"` (the default) is the
   general form with explicit continuity conditions. Both give the same answer.
3. **Solve.** `bemcs.solve` assembles and solves the collocation system and returns the coefficient vector `x`.
4. **Results.** `values_on_elements` gives slip along the elements; `evaluate_fields` and `plot_fields` give
   displacements and stresses anywhere.

The two crack-tip elements carry no boundary condition: fault tips are clamped (slip and slip gradient go to zero),
so the tip elements only taper the slip. See {doc}`user_guide/solving`.

## What to add next

Each of these builds on the same `Mesh`:

| To model | Add | Read |
| --- | --- | --- |
| a free surface, a wall, a cavity | slip elements with a traction or displacement condition | {doc}`user_guide/mesh_input` |
| regions of different shear modulus | interface elements (`bc_type` `"h"`) with `mu_minus` and `mu_plus` | {doc}`user_guide/heterogeneous` |
| gravity (plane strain) | a density table, and `gravity={"g": ...}` in `solve` | {doc}`user_guide/gravity` |
| viscous regions | a rheology table, and `bemcs.ViscoelasticOperator(mesh, ...)` | {doc}`user_guide/viscoelastic` |
| responses to unit slip, for inversions or earthquake cycles | `bemcs.get_greens_functions` | {doc}`user_guide/greens_functions` |

## Next steps

- {doc}`capabilities`: what is supported, what warns and what is refused.
- {doc}`user_guide/index`: conventions, the mesh CSV format, boundary condition types, bases, the solver.
- {doc}`examples_index`: worked problems, run on every build.
- {doc}`limitations`: read before trusting a result.

Run the tests with `pytest` (`pytest --no-numba` for the plain-numpy kernels).
