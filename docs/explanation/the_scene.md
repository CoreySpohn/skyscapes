---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# What a scene holds

A {class}`skyscapes.Scene` is one `equinox` module that holds everything the
telescope sees around a star and the rules that turn it into light. The other
explanation pages each take one part of it in depth; this page shows how the parts
fit.

```{code-cell} ipython3
import jax
import jax.numpy as jnp

from skyscapes import AYOZodi, Scene
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import FlatStar, Planet

jax.config.update("jax_enable_x64", True)

scene = Scene.from_classical(
    FlatStar(flux_phot_per_nm_m2=1e9),
    Planet(jnp.ones(1), LambertianPhysicalModel(jnp.array([0.3]))),
    star_mass_Msun=1.0,
    planet_mass_Msun=3e-6,
    dist_pc=10.0,
    a_AU=1.0,
    e=0.0,
    i_rad=jnp.deg2rad(60.0),
    W_rad=0.0,
    w_rad=0.0,
    M0_rad=0.0,
    local_zodi=AYOZodi(),
)
print(scene)
```

## Sources and the dynamics that place them

The scene's fields fall into two groups.

- Emitters: `star`, `planets`, an optional `disk`, an optional `local_zodi`, and
  optional `field_sources` and `field_galaxies` for background stars and
  galaxies. Each is a module with its own physical parameters, described in
  [source models](source_models.md), and each carries one dimensionless
  [`flux_scale`](flux_scale.md).
- Dynamics: `scene.dynamics`, an `orbix.system.System`, holds the masses, the
  orbits and the observer distance. It is the only place geometry lives, so an
  emitter never stores its own position.

The split keeps each part replaceable. A planet's physical model knows nothing of
its orbit; it receives a phase angle and a distance when the scene asks for light.
A star knows nothing of the distance; the scene passes it. Because every part is a
PyTree, `eqx.tree_at` swaps one piece and leaves the rest.

## How a question becomes an answer

A request for a contrast or an image takes the same three steps.

1. The scene solves the orbits at the requested times, through `scene.dynamics`.
2. It turns the ephemeris into the quantities each source needs: separation,
   phase angle, star-planet distance.
3. It calls each source's own method with those quantities and combines the
   results, applying every `flux_scale` once.

Point reads (`Scene.contrasts`, `Scene.planet_flux_densities`) evaluate at one
wavelength. Band quantities go through `Scene.sources` and
`Scene.band_contrasts`, which integrate tabulated spectra exactly over a band; see
[band integrals](band_integrals.md).

## Geometry and units

- Times are days from the scene epoch; absolute dates are converted once on the
  host with `scene.epoch.days(jd=...)`.
- Photon flux densities are photons s$^{-1}$ m$^{-2}$ nm$^{-1}$, radiances are per
  steradian, and wavelengths are nanometres.
- Disk orientation, scattering angle and the views drawn from them are in
  [scene geometry and views](scene_geometry.md).

## Batching scenes

`Scene.from_scenes` packs unbatched scenes into one batch, and `to_scenes`
unpacks it. Every leaf of the result is a `jax.Array` in the active dtype
(integers and booleans keep their kind). The `device` argument of both
(and of `from_table`) says where those leaves live. The default, `None`,
uses the JAX default device and leaves the arrays uncommitted, so a
computation places them as it needs (a scene that was never packed comes
back from `to_scenes` unchanged, with its arrays' own placement).

`device="cpu"` commits the batch to the
CPU device: a jitted computation follows its committed arguments, so it runs
on the CPU, or raises when it also receives arrays committed to an
accelerator. Pass a JAX device or sharding to commit the batch there.

## Where ExoVista fits

ExoVista generates systems; skyscapes holds them. {func}`skyscapes.from_exovista`
fills the slots above from a file, with a tabulated `Star`, tabulated planet
contrast models and a stored disk, so a loaded scene answers the same questions as
one assembled by hand. [The ExoVista page](exovista.md) lists the conversions.

## Used downstream

The same scene is read by the coronagraphoto image simulator and by the jaxedith
exposure-time calculator, so the astrophysical content of an image and of an
exposure-time estimate are the same by construction.
