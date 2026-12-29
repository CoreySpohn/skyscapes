<p align="center">
  <a href="https://pypi.org/project/skyscapes/"><img src="https://img.shields.io/pypi/v/skyscapes.svg?style=flat-square&logo=pypi" alt="PyPI"/></a>
  <a href="https://skyscapes.readthedocs.io"><img src="https://readthedocs.org/projects/skyscapes/badge/?version=latest&style=flat-square" alt="Documentation Status"/></a>
  <a href="https://github.com/CoreySpohn/skyscapes/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/skyscapes/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/skyscapes/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/skyscapes/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
  <a href="https://doi.org/10.5281/zenodo.20819385"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20819385-blue?style=flat-square" alt="DOI"/></a>
</p>

# skyscapes

JAX-native astrophysical scene modeling for HWO direct imaging.

## What skyscapes is

An Earth-like planet around a Sun-like star at 10 pc is, half lit, about two
ten-billionths as bright as the star and at most a tenth of an arcsecond from it.
`skyscapes` holds everything on the sky
that a telescope sees around one star (the star, its planets, a disk, the
local zodiacal light and background sources) together with the physical
models that turn it into light. The same `Scene` feeds the
[coronagraphoto](https://github.com/CoreySpohn/coronagraphoto) image
simulator and the [jaxEDITH](https://github.com/CoreySpohn/jaxedith)
exposure-time calculator, so the astrophysical content is the same across
downstream products.

- A `Scene` holds a star with planets, an optional disk and optional local
  zodiacal light.
- Source models (`Star`, `Planet`, `Disk`, physical models, backgrounds) are
  composable `eqx.Module`s: swap any one without touching the rest.
- Loaders such as `from_exovista` bring in the output of scene generators like
  [ExoVista](https://github.com/nasa/ExoVista), which skyscapes does not try to
  replace.

Orbits are not computed here. They belong to
[orbix](https://github.com/CoreySpohn/orbix), and a `Scene` composes them.
`ExoJaxPhysicalModel` uses [ExoJAX](https://github.com/HajimeKawahara/exojax)
for opacities. With a number of directions it solves for the reflected light
in skyscapes. With `directions="column"` it uses ExoJAX's two-stream solver.

## Quick start

A Sun-like star at 10 pc with an Earth-like planet at 1 AU, asked for its
contrast at three times:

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

Loading a generated system is one call:

```python notest
from skyscapes import from_exovista

scene = from_exovista("path/to/exovista_system.fits", planet_spectra="auto")
```

The [documentation](https://skyscapes.readthedocs.io) has a tutorial that builds
a scene one piece at a time, how-to guides for disks, zodiacal light, ExoVista
files and populations, and the explanation pages for the time and unit
conventions of imported files.

## Installation

```bash
pip install skyscapes
```

Both tutorials use the plotting extra. Install it with `pip install 'skyscapes[viz]'`.
