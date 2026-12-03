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

A Sun-like star at 10 pc with an Earth-like planet at 1 AU:

```python
import jax.numpy as jnp
from skyscapes import Scene
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet

star = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)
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
print(scene.contrasts(550.0, jnp.array([0.0, 90.0, 180.0])))
```

## Where to go next

- New here: [build a scene one piece at a time](tutorials/first_scene.md), then
  [follow a system over an observing season](tutorials/system_through_time.md).
- Doing a task: the [how-to guides](how-to/band_contrasts.md) cover band contrasts,
  ExoVista files, populations, habitable zones, PHOENIX stars and thermal emission.
- Understanding the model: start with [what a scene holds](explanation/the_scene.md).
- Looking something up: the [API reference](autoapi/index).

## Installation

```bash
pip install skyscapes
```

Plotting needs the `viz` extra: `pip install 'skyscapes[viz]'`.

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

how-to/load_exovista
how-to/band_contrasts
how-to/draw_a_population
how-to/habitable_zone
how-to/phoenix_star
how-to/thermal_emission
```

```{toctree}
:maxdepth: 1
:caption: Explanation
:hidden:

explanation/the_scene
explanation/source_models
explanation/physical_models
explanation/flux_scale
explanation/band_integrals
explanation/scene_geometry
explanation/local_zodi_geometry
explanation/field_sources
explanation/exovista
migration
```

```{toctree}
:maxdepth: 2
:caption: API Reference
:hidden:

autoapi/index
```
