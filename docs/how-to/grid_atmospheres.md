# Use published atmospheres for a planet, a companion or a star

A family of model atmospheres is a table of spectra against temperature, gravity and a
few more numbers, such as clouds or mixing. A reader of {mod}`skyscapes.io` averages the
photons of each model over the bins of your instrument and gives a
{class}`~skyscapes.atmosphere_grid.SpectralGrid`.
{class}`~skyscapes.atmosphere_grid.GridAtmosphere` is an atmosphere at a place in it, and
each of its numbers can be fitted.

The archives are large and are not downloaded for you. The blocks that read them are
shown and not executed.

## A cloudy companion

Sonora Diamondback covers 900 to 2400 K with and without clouds. A list makes an axis
of the grid, and a single number does not.

```python notest
import numpy as np
from skyscapes.atmosphere_grid import GridAtmosphere
from skyscapes.io import read_diamondback_grid
from skyscapes.physical_model import GridEmissionModel
from skyscapes.scene import Planet

edges_nm = 2900 * np.exp(np.arange(1500) / 2700)  # bins of R = 2700
cloudy = read_diamondback_grid(
    "spectra.zip", edges_nm, teff_K=[1100, 1200, 1300], log_gravity_cgs=[4, 4.5], f_sed=2
)
air = GridAtmosphere(cloudy, teff_K=[1180.0])
companion = Planet([12.0], GridEmissionModel(air))  # 12 Earth radii
```

Gravity is left out here. The scene knows the mass and the radius of the companion, and
takes its gravity from them. A gravity that is stated has to agree with both.

Sonora Elf Owl reaches down to 275 K, without clouds, and
{func}`~skyscapes.io.read_elf_owl_grid` reads its second version.

## From mass and age

An object without hydrogen burning cools for ever, and a cooling track gives its temperature and radius from its mass and its
age. {class}`~skyscapes.scene.CoolingPlanet` takes the place of `Planet` and has an age where that has a radius. The mass is that
of the orbit in the scene. The atmosphere then states neither temperature nor gravity.

```python notest
from skyscapes.io import read_sonora_tracks
from skyscapes.scene import CoolingPlanet

tracks = read_sonora_tracks("hybrid-grav_f2_m0.0_mass")
light = GridEmissionModel(GridAtmosphere(cloudy))
companion = CoolingPlanet(age_Gyr=[0.01], tracks=tracks, physical_model=light)
```

One mass now moves the star, the radius and the spectrum, and a fit of the orbit and the light together has one number for it.
`planet_geometry(scene, time_s)` shows the radius and the temperature that were read. A temperature that the atmosphere does state is
kept, so that a fit can ask whether the spectrum agrees with the tracks.

To read the tracks without a scene, use `tracks.at(mass_Msun, age_Gyr)`.

## A star

{class}`~skyscapes.scene.GridStar` takes the same record and a radius. Its gravity is
stated.

```python notest
from hwoutils.constants import Rsun2m
from skyscapes.io import read_phoenix_grid
from skyscapes.scene import GridStar

dwarfs = read_phoenix_grid(edges_nm, teff_K=[3500, 3600], log_gravity_cgs=[4.5, 5.0])
star = GridStar(
    GridAtmosphere(dwarfs, teff_K=3550.0, log_gravity_cgs=4.8), radius_m=0.4 * Rsun2m
)
```

## A family of your own

Any table of means over bins makes a grid. The axes can have any names.

```python
import numpy as np
from skyscapes.atmosphere_grid import GridAtmosphere, GridAxis, SpectralGrid

axes = [GridAxis("teff_K", (300.0, 400.0)), GridAxis("haze", (0.0, 1.0, 2.0))]
photon_flux = np.full((2, 3, 4), 1e18)  # ph/s/m^2/nm that leave the surface
grid = SpectralGrid(axes, [3000.0, 3010, 3020, 3030, 3040], photon_flux)
air = GridAtmosphere(grid, teff_K=350.0, haze=0.4)
assert air.in_bins().shape == (4,)
```

## What to check

- **Resolving power.** Choose bins no wider than those of the instrument. The bin means
  are exact, and detail inside a bin is gone. The published step has to be finer than
  your bins.
- **Energy.** {meth}`~skyscapes.atmosphere_grid.SpectralGrid.light_share` is the light in
  the bins over $\sigma T^4$, for each model. It has to stay below one. Some published
  spectra give off more light than their temperature says.
- **The places between models.** The logarithm of the flux is a straight line in
  $1/T$, in $1/f_\mathrm{sed}$ and in the value of any other axis. A value outside the
  models raises an error. Leave every second model out of a grid and compare, to see how
  good the lines are for your family.
