---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# A planet that turns under its map

The Earth is brighter when Africa is in view than when the Pacific is. A planet whose light goes up and down in a
regular way tells how long its day is, and where its bright and dark places lie. This page puts land on one side of a planet and computes
its light through a day.

## Two kinds of place and where they are

The first column of an {class}`~skyscapes.physical_model.atmosphere.Atmosphere` is the planet itself, here an ocean. The second is land, which
differs by its ground. {class}`~skyscapes.physical_model.atmosphere.MapCover` says how much of each cell of a map is land.

```{code-cell} ipython3
import hwostyle
import jax
import matplotlib.pyplot as plt
import numpy as np

from skyscapes.geometry import Geometry, Spin
from skyscapes.physical_model import LayeredPhysicalModel, PrecomputedPhysicalModel
from skyscapes.physical_model.atmosphere import (
    Atmosphere,
    Column,
    FlatSurface,
    GasOpacity,
    MapCover,
    Opacities,
    PartialPressureProfile,
    PowerLawTPProfile,
)

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

latitude = np.arange(-87.5, 90, 5)
longitude = np.arange(-177.5, 180, 5)
east, north = np.meshgrid(longitude, latitude)
land = (np.hypot(east - 20, north - 5) < 45).astype(float)[None]

planet = Atmosphere(
    gases={"N2": PartialPressureProfile(0.0)},
    tp_profile=PowerLawTPProfile(288.0, 0.15),
    surface=FlatSurface(np.log10(0.06)),
    columns=(Column(surface=FlatSurface(np.log10(0.35))),),
    cover=MapCover(land, places=32),
    log_gravity_cgs=np.log10(981.0),
)
print(land.mean().round(3))
```

The map is read at Gauss points of the disk, 16 across each way for light scattered once, unless `places` says another number, and twice
as many for the rest. A continent with a sharp coast
needs more.

## Solve the air once

Turning the planet changes which place is seen, and not what the air does. So the layers are solved once for each kind of
place. Nitrogen absorbs nothing here and scatters blue light, as the sky does.

```{code-cell} ipython3
nu = np.linspace(1e7 / 900, 1e7 / 400, 40)  # cm^-1
nitrogen = GasOpacity(28.0, None, 4.0e-27 * (nu / 18000.0) ** 4)  # cm^2 that scatter
opacities = Opacities(nu, np.geomspace(1e-3, 1.1, 21), {"N2": nitrogen}, {})
model = LayeredPhysicalModel(planet, opacities, 6, lights={"reflected"})
kept = PrecomputedPhysicalModel.from_physical_model(model)
```

## Let it turn

{class}`~skyscapes.geometry.Spin` holds the length of the day, the tilt of the axis and the longitude in view at the start. In a `Scene` it
belongs to the {class}`~skyscapes.scene.Planet`, as `Planet(radius, kept, spin=spin)`, and the axis is measured from the orbit. Here one
planet is seen half lit without an orbit. An obliquity and an azimuth of 90 degrees put the north pole up.

```{code-cell} ipython3
hours = np.linspace(0, 24, 97)
quarter = np.pi / 2
spin = Spin([86164.0], [quarter], [quarter], [0.0])
view = Geometry.at_phase(
    np.full((1, hours.size), quarter), 1.0, 1.0, time_d=hours / 24, spin=spin
)
light = np.asarray(kept.reflected_contrast(np.array([450.0, 850.0]), view))[0]

fig, ax = plt.subplots(figsize=(5.2, 3.2))
for column, name in ((0, "450 nm"), (1, "850 nm")):
    ax.plot(hours, light[:, column] * 1e10, label=name)
ax.set(xlabel="Time [h]", ylabel="Contrast [1e-10]", xlim=(0, 24), ylim=(0, None))
ax.legend()
fig.tight_layout()
print((light.max(0) / light.min(0)).round(2))
```

At 850 nm the air is clear, and the planet is several times as bright when the land is lit and in view. At 450 nm the
air itself is bright and hides most of that. The color changes with the hour, so one spectrum of this planet says little
about it as a whole.

**Check it.** A day in which the light is added up evenly sees every longitude alike. For a planet with its axis across the line of
sight, the mean over the day is then that of a planet whose land is spread out along each circle of latitude.

```{code-cell} ipython3
import equinox as eqx

belts = np.broadcast_to(land.mean(-1, keepdims=True), land.shape)
even = eqx.tree_at(lambda m: m.cover, kept, MapCover(belts, places=32))
mean = light[:-1].mean(0)
spread = np.asarray(even.reflected_contrast(np.array([450.0, 850.0]), view))[0, 0]
print((mean / spread).round(3))
assert np.all(abs(mean / spread - 1) < 0.01)
```

## What is left out

- **The glint of an ocean.** Every ground here is matte. Water mirrors the star at a crescent, and an ocean is then
  brighter than this.
- **The heat of a turning planet** follows the temperatures that each column states. The model does not work out how the day side warms.
- **Detail.** A disk with one point of light does not show small places. Different maps can give one light curve, so a fit needs a prior on the
  map.

## See also

- [Physical models](../explanation/physical_models.md): what goes into an `Atmosphere`
- [The spectrum of an Earth at two phases](reflected_light.md)
