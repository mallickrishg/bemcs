# API reference

The functions and classes below are the public interface. Those under `bemcs` are re-exported at the top level
(`bemcs.Mesh`, `bemcs.solve`, ...). The lower-level modules at the end may change more often.

## Mesh and solver

```{eval-rst}
.. currentmodule:: bemcs

.. autosummary::
   :toctree: generated
   :nosignatures:

   Mesh
   solve
   assemble
   interface_kappa
   uniform_background
   completion_sources
   CoefficientLayout
   close_collocation_points
   one_ring_connectivity
   force_junctions
```

### Mesh methods

```{eval-rst}
.. currentmodule:: bemcs

.. autosummary::
   :nosignatures:

   Mesh.from_csv
   Mesh.domain
   Mesh.modulus_at
   Mesh.density_at
   Mesh.values_on_elements
   Mesh.patch_connectivity
   Mesh.connectivity_table
   Mesh.rheology_table
   Mesh.density_table
   Mesh.split_force_trapezoids
   Mesh.trapezoid_restart_points
```

## Viscoelasticity

`ViscoelasticOperator(mesh, geometry="planestrain", nu=...)` returns a `PlaneStrainViscoelasticOperator`, which has
the same interface.

```{eval-rst}
.. currentmodule:: bemcs

.. autosummary::
   :toctree: generated
   :nosignatures:

   ViscoelasticOperator

.. currentmodule:: bemcs.viscoelastic_ps

.. autosummary::
   :toctree: generated
   :nosignatures:

   PlaneStrainViscoelasticOperator

.. currentmodule:: bemcs.viscoelastic

.. autosummary::
   :toctree: generated
   :nosignatures:

   StateSpace
```

## Green's functions

```{eval-rst}
.. currentmodule:: bemcs

.. autosummary::
   :toctree: generated
   :nosignatures:

   get_greens_functions
   GreensFunctions
```

## Fields and plotting

```{eval-rst}
.. currentmodule:: bemcs

.. autosummary::
   :toctree: generated
   :nosignatures:

   evaluate_fields
   plot_fields
   plot_mesh
```

## Warnings

Every warning names the elements involved and a fix. None of them changes the mesh.

```{eval-rst}
.. currentmodule:: bemcs

.. autosummary::
   :toctree: generated
   :nosignatures:

   MeshGapWarning
   HatConnectivityWarning
   OverlapRefinementWarning
   ReorderedElementsWarning
   MeshPropertyWarning
   CollocationProximityWarning
   PointRowsWarning
   CrossingRefinementWarning
   TrapezoidCrossingWarning
   PinnedForceWarning
   NetLoadWarning
   InconsistentSystemWarning
   GravityGeometryWarning
   GravityInstabilityWarning
   TruncatedPlateWarning
   ClampedTipWarning
   ThinLayerResolutionWarning
   SpuriousGrowthWarning
```

## Kernels

See {doc}`kernels` for what each kernel represents.

```{eval-rst}
.. currentmodule:: bemcs

.. autosummary::
   :toctree: generated
   :nosignatures:

   get_kernels
   get_slip_kernels
   get_force_kernels
   KernelInfo
   traction_kernels
   kernel_matrix
```

## Geometry helpers

```{eval-rst}
.. currentmodule:: bemcs

.. autosummary::
   :toctree: generated
   :nosignatures:

   initialize_els
   standardize_els_geometry
   label_nodes
   plot_els_geometry
   discretized_line
```

## Point sources

```{eval-rst}
.. currentmodule:: bemcs

.. autosummary::
   :toctree: generated
   :nosignatures:

   kelvin_point_source_disp
   kelvin_point_source_stress
   laplacian_pointforce_disp
   laplacian_pointforce_sx
   laplacian_pointforce_sy
```

## Lower-level API

These functions are not re-exported at the top level. They build the pieces that `solve` and the viscoelastic
operators assemble: basis transforms, element kernels, continuity operators and border rows. Use them to build
custom systems (for example with friction) or to inspect a basis. They may change more often than the functions
above.

### Bases (`bemcs.bemAssembly`, `bemcs.force_hats`)

```{eval-rst}
.. currentmodule:: bemcs.bemAssembly

.. autosummary::
   :toctree: generated
   :nosignatures:

   basis_transform
   one_ring_hat_coefficients
   hat_coefficients
   hat_elements
   one_ring_support
   hat_connectivity_issues
   trapezoid_coefficients
   trapezoid_connectivity
   patch_elements

.. currentmodule:: bemcs.force_hats

.. autosummary::
   :toctree: generated
   :nosignatures:

   force_hat_coefficients
   force_node_matrix_quadratic
   chain_tips
```

### Element kernels (`bemcs.bemAssembly`, `bemcs.force_quadratic`)

```{eval-rst}
.. currentmodule:: bemcs.bemAssembly

.. autosummary::
   :toctree: generated
   :nosignatures:

   element_kernels_slip
   element_kernels_force

.. currentmodule:: bemcs.force_quadratic

.. autosummary::
   :toctree: generated
   :nosignatures:

   element_kernels_force_quadratic
```

### Pressure layer (`bemcs.pressure_layer`)

```{eval-rst}
.. currentmodule:: bemcs.pressure_layer

.. autosummary::
   :toctree: generated
   :nosignatures:

   element_kernels_pressure_q
   element_kernels_line_force_q
   laplace_q
   element_kernels_pressure
   laplace_element_integrals
   moments
   run_trace
   dtn_one_point
```

`dtn_two_point`, the Dirichlet-to-Neumann map used by the operator, is documented in its docstring.

### Operators and rows (`bemcs.bemAssembly`)

```{eval-rst}
.. currentmodule:: bemcs.bemAssembly

.. autosummary::
   :toctree: generated
   :nosignatures:

   continuity_rows
   slip_node_matrices
   force_node_matrix
   plane_strain_compliance
   mean_rule
   gauge_border
   driven_border
   reaction_sources
   row_field_values
```

### Mesh helpers (`bemcs.bemAssembly`, `bemcs.domain`)

```{eval-rst}
.. currentmodule:: bemcs.bemAssembly

.. autosummary::
   :toctree: generated
   :nosignatures:

   tip_elements
   fault_crossings
   coincident_force_elements
   overlap_refinement_issues
   node_gaps
   values_on_elements
   rheology_from_table
   density_from_table

.. currentmodule:: bemcs.domain

.. autosummary::
   :toctree: generated
   :nosignatures:

   analyze
   Domain
   Region
   Body
   property_issues
   viscous_tips
```
