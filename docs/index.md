# skyscapes

JAX-native astrophysical scene modeling for HWO direct imaging. A
{class}`skyscapes.Scene` holds what is on the sky around one star (the star,
its planets, a disk, the local zodiacal light, background sources) and the
physical models that turn it into light. The orbits belong to
[orbix](https://orbix.readthedocs.io); skyscapes composes them into a scene. The
same scene feeds the [coronagraphoto](https://coronagraphoto.readthedocs.io)
image simulator and the [jaxedith](https://github.com/CoreySpohn/jaxedith)
exposure-time calculator. Generators such as
[ExoVista](https://github.com/nasa/ExoVista) feed into skyscapes through
{func}`skyscapes.from_exovista`.

Orbits say where a planet is; a scene says how bright it is there. The
smallest useful question is the contrast of an Earth twin around a Sun-like
star at 10 pc, asked at three times:

```python
import jax.numpy as jnp
from skyscapes import Scene
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet

star = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)
# One radius per planet, in Earth radii.
earth = Planet(jnp.ones(1), LambertianPhysicalModel(Ag=jnp.array([0.3])))
scene = Scene.from_classical(
    star,
    earth,
    star_mass_Msun=1.0,
    planet_mass_Msun=3e-6,
    dist_pc=10.0,
    a_AU=1.0,
    e=0.0167,
    i_rad=jnp.deg2rad(60.0),
    W_rad=0.0,
    w_rad=0.0,
    M0_rad=0.0,
)
times_d = jnp.array([0.0, 90.0, 180.0])  # days from the scene epoch
contrast = scene.contrasts(550.0, times_d)  # planet-to-star flux ratio at 550 nm
assert contrast.shape == (1, 3)  # one row per planet, one column per time
print(contrast)
```

The planet's contrast changes from one time to the next because it moves
around its tilted orbit and changes phase. Two back-of-envelope numbers
bound it. The separation is at most about the semi-major axis in AU divided by the
distance in parsecs, here 0.1 arcsec. The contrast is at most about the
geometric albedo times the squared ratio of planet radius to orbital radius,
about five ten-billionths here. The
[first scene tutorial](tutorials/first_scene.md) checks the contrast estimate against
the library, and the [season tutorial](tutorials/system_through_time.md) checks the
separation estimate.

## Where to go next

- New here: [build a scene one piece at a time](tutorials/first_scene.md), then
  [follow a system over an observing season](tutorials/system_through_time.md).
- Doing a task: the [how-to guides](how-to/add_a_disk.md) cover disks, zodiacal light,
  ExoVista files, band contrasts, populations, habitable zones, PHOENIX stars,
  thermal emission, published atmospheres and reflected light.
- Understanding the model: start with [what a scene holds](explanation/the_scene.md).
- Looking something up: the [API reference](autoapi/index).

## Installation

```bash
pip install skyscapes
```

Plotting and both tutorials need the `viz` extra. Run `pip install 'skyscapes[viz]'`.

```{toctree}
:maxdepth: 1
:caption: Tutorials
:hidden:

tutorials/first_scene
tutorials/system_through_time
```

```{toctree}
:maxdepth: 1
:caption: How-to
:hidden:

how-to/add_a_disk
how-to/add_zodi_and_sky_position
how-to/load_exovista
how-to/band_contrasts
how-to/draw_a_population
how-to/habitable_zone
how-to/phoenix_star
how-to/standard_star
how-to/thermal_emission
how-to/grid_atmospheres
how-to/reflected_light
how-to/planet_that_turns
```

```{toctree}
:maxdepth: 1
:caption: Explanation
:hidden:

explanation/the_scene
explanation/source_models
explanation/physical_models
explanation/scene_geometry
explanation/local_zodi_geometry
explanation/field_sources
explanation/exovista
explanation/flux_scale
explanation/disk_calibration
explanation/band_integrals
```

```{toctree}
:maxdepth: 2
:caption: API Reference
:hidden:

autoapi/index
```
