# Quadratic force hats and element-mean rows

The line force on a material interface ({doc}`heterogeneous`) is carried by quadratic hats, and the interface
condition is imposed as a mean over each element where the geometry requires it. This page explains both choices.

## Why not trapezoids

The first force basis was piecewise linear: trapezoids centred on every other element. Such a layout cannot
represent a linear force density: the best it can do is a sawtooth around it. The traction kernel of a line force
couples that sawtooth into the shear traction at the collocation points, with a bias of about

$$
-0.56\,\frac{1-2\nu}{2(1-\nu)}\,h\,F_n'
$$

for element length $h$ and a normal force density with gradient $F_n'$. The interface row multiplies the traction
by $\kappa = \mu_{\mathrm{side}}(1/\mu_- - 1/\mu_+)$, which is 99 for a 100:1 contrast. So the error is first
order in $h$ **and** grows with the stiffness contrast. A thin stiff lid over a layer 100 times softer came out
19.5 % too stiff at $h = 0.1$.

## Quadratic line-force elements

On a straight element of half-length $w$, with local coordinate $s \in [-w, w]$, the force density is

$$
f(s) = \sum_{j=0}^{2} F_j N_j(s), \qquad
N_0 = \frac{s(s-w)}{2w^2},\quad N_1 = 1 - \frac{s^2}{w^2},\quad N_2 = \frac{s(s+w)}{2w^2},
$$

with nodal values at the start node, the midpoint and the end node (Figure 1a). The kernels are the integrals of
the point-force solutions over the element:

- **antiplane:** $u_z = \dfrac{1}{2\pi\mu}\displaystyle\int f \ln r\,ds$ (the sign convention of `bemcs`:
  $\mu\nabla^2 u = f\,\delta$);
- **plane strain (Kelvin):**
  $u_i = \dfrac{1}{8\pi\mu(1-\nu)}\displaystyle\int f_j\left[-(3-4\nu)\ln r\,\delta_{ij} + \frac{r_i r_j}{r^2}\right]ds$,
  with the stress from Hooke's law.

Both are combinations of the element moments

$$
G_k[\phi](x, y) = \int_{-w}^{w} s^k\,\phi(x - s, y)\,ds,\qquad k = 0, 1, 2,\qquad
\phi \in \{\ln r,\ t\ln r,\ y\ln r\},
$$

and their derivatives, which have closed forms. Each moment is a difference of two primitives evaluated at the
element ends, and each primitive carries its own distance to that end, so nothing is formed as a difference of
large numbers when a point approaches a node. Beyond 4 half-lengths the moments are evaluated by 16-point
Gauss-Legendre quadrature instead, where the two primitives would cancel. A point exactly on the element gets the
average of the two sides.

The kernels agree with high-precision quadrature of the point source to a relative error of $10^{-11}$ or better,
from $10^{-6}$ element lengths off a node to the far field. The same moments serve the pressure layer of
{doc}`viscoelastic`. Functions and layouts are listed in {doc}`../kernels`.

## The hat basis

Along each chain of force elements, the force density is a $C^1$ piecewise-quadratic spline in arc length, with
knots at the nodes, times one constant global vector per basis function. The basis functions are the quadratic
B-splines of the chain (Figure 1b):

- **Interior.** The hat of element $k$ is the B-spline on the knots $(t_{k-1}, t_k, t_{k+1}, t_{k+2})$: non-zero
  on the element and its two neighbours, zero with zero slope at the ends of that support. It is the slip one-ring
  hat up to scale. It is normalised to unit value at the centre of its own element, along that element's local
  $t$ or $n$ direction.
- **Closed loops** use the periodic B-splines: $n$ hats for $n$ elements.
- **Free ends.** The force density is not zero where a chain ends. An open chain of $n$ elements has $n + 2$
  B-splines: the $n$ hats and one extra function per end, which equals 1 at the end node. Centre collocation
  gives only $n$ rows, so the end coefficient is not a new unknown. It is extrapolated from the nearest hat
  coefficients through the polar form of a polynomial of degree $p = \min(2, n-1)$, which reproduces every
  polynomial of that degree. Each hat near an end therefore carries a share of the end function. The basis then
  contains every quadratic up to the end of a chain of three or more elements, every linear function on two
  elements, and constants on one.

```{figure} ../figures/force_hats.png
:width: 100%

**Figure 1. Force hats.** (a) The three quadratic shape functions of one force element. (b) The hats of an open
chain of 7 elements, one per element, each equal to 1 at its own centre (dots). The three hats nearest each end
carry a share of the end value, so the force density is free there.
```

Chains are cut at force junctions (three or more force elements at a node), at fault crossings, and at the ends
of an overlap with a traction crack: the force density jumps there. Each side of a cut is a free end. Tapering the
force to zero at such points, as the trapezoids did at first, cost a factor of 10 to 20 in accuracy in plane
strain.

With this basis, a prescribed linear normal force on a straight chain leaves a shear-traction bias of $10^{-17}$
at the element centres, where trapezoids gave $-0.28\,hF'$ at $\nu = 0$.

## Element-mean rows

Hats alone do not make a curved interface second order. The remaining error comes from the mesh, not the basis.

A curved interface is meshed as a polygon. A continuous force (or slip) density across a kink of angle $\theta$
leaves the end singularities of the two straight elements uncancelled: a stress proportional to
$\theta F \ln r$ at the node. At a point $s_0$ on an element, the nodes contribute
$\sum_j \theta_j \ln|s_j - s_0|$, where the smooth curve would give $\int \kappa_c \ln|s - s_0|\,ds$ with
$\kappa_c$ the curvature. The difference is local:

- **at the element centre** it is $2\theta(1 - \ln 2)$ per element: a traction error of order $h$, which an
  interface row multiplies by the contrast;
- **averaged over the element** it is exactly zero.

So the interface row is imposed as a mean over its element,

$$
\operatorname{mean}_e\big(F - \kappa\,(S_{\mathrm{ref}}\cdot n)\big) = 0 .
$$

The mean of the force density is $(F_0 + 4F_1 + F_2)/6$. The mean of the traction uses 8 Gauss points mapped by a
quintic smoothstep, whose Jacobian vanishes at both ends and damps the logarithmic singularities there.

The same argument holds for the **traction rows of slip elements** on a boundary that bends: a free surface with
topography, a cavity, or the corner where a roller wall meets an interface. These rows are averaged too.

### Where the mean is used

Centre collocation is better on straight runs: it is exact for the straight geometry, and loads are usually given
at element centres. The default therefore averages only the rows near a singular node:

| Rule | Interface rows (`h_rows`) and slip traction rows (`t_rows`) |
| --- | --- |
| `"mean"` (default) | element means within 2 element lengths of a kink, junction, tip or crossing; centre elsewhere |
| `"all"` | every row an element mean |
| `"point"` | every row at the element centre; warns (`PointRowsWarning`) next to a singular node |

## Measured accuracy

**The row rule alone.** A uniform radial line force on an $n$-gon, normal traction against the exact circle, for
$n$ = 64 / 128 / 256:

| Sampling | Error |
| --- | --- |
| element centre | 3.1e-3 / 1.6e-3 / 8.4e-4 (first order) |
| element mean | 8.7e-5 / 2.4e-5 / 6.3e-6 (second order) |

**Basis and row rule together.** A stiff circular inclusion at 100:1, stress at its centre, with 64 / 128 / 256
elements, in the current code:

| Force basis and rows | Error |
| --- | --- |
| trapezoids (centre rows) | 28 / 17 / 9 % |
| force hats, `h_rows="point"` | 34 / 17 / 8 % |
| force hats, default rows | 7.8 / 1.9 / 0.5 % |

Hats with point rows are no better than trapezoids: the basis and the row rule are both needed.

**Before and after.** The trapezoid code as it was before the change, against force hats with the default rows
(from the development log):

| Case | Trapezoids, before | Force hats, default rows |
| --- | --- | --- |
| Inclusion at 100:1, stress inside, 64 / 128 / 256 elements | 73 / 35 / 17 % | 8.9 / 2.2 / 0.53 % |
| Inclusion at 4:1, 256 elements | 3.6e-3 | 1.2e-4 |
| Stiff lid over a soft layer in a tank with roller walls, 100:1, $\nu = 0.25$, surface displacement, $h$ = 0.1 / 0.05 / 0.025 | 19.5 / 10.5 / about 6 % | 0.13 / 0.03 / 0.01 % |
| Same lid at 1000:1, $\nu = 0.25$, $h$ = 0.1 to 0.025 | 45 to 13 % | 0.18 to 0.019 % |

## What remains

- At 1000:1 with $\nu = 0$, the lid converges more slowly than second order (0.04 % at $h = 0.025$).
- An interface that ends exactly on the open tip of a clamped boundary is not cured by mean rows: the rows there
  are displacement rows. See {doc}`../limitations`.
- Slip collocation rows (`"s"`) and displacement rows are not averaged.
