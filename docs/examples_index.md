# Examples

Each example is a script in the repository's `examples/` folder, run when the documentation is built; the figures
below are its output. Run a script from its own folder, since some read or write files next to it.

Most examples are elastic. Two are viscoelastic: a surface load on a cylinder and on a half-space (with and
without gravity), and steady creep on a non-planar fault inside a Maxwell channel. The user guide has shorter
runnable scripts: {doc}`user_guide/viscoelastic` and {doc}`user_guide/gravity`.

## Antiplane

```{toctree}
:maxdepth: 1

examples/antiplane/antiplane101
examples/antiplane/example_Rybicki_bimaterial
```

## Plane strain

```{toctree}
:maxdepth: 1

examples/planestrain/example_freesurface_fault
examples/planestrain/example_subduction_bimaterial
examples/planestrain/example_viscoelastic_surface_load
examples/planestrain/example_viscoelastic_fault_channel
```

## Both geometries

```{toctree}
:maxdepth: 1

examples/general/example_greens_functions
```
