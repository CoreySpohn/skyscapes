# Get the heat that a planet sends out

In the thermal infrared a planet is seen by its own heat. Where the air is clear of gas that absorbs, the warm ground is seen, and
in a band of lines the cold air high above it. {class}`~skyscapes.physical_model.LayeredPhysicalModel` computes this light from the
same layers, clouds and ground as the light that the planet reflects.
The blocks on this page need lists of lines from HITRAN, which are downloaded at their first use, so they are shown and not executed.

## Compute an Earth at 10 pc

The temperature is a polynomial in the logarithm of the pressure,
$T(P) = \sum_i a_i (\log_{10} P[\mathrm{bar}])^i$
({class}`~skyscapes.physical_model.atmosphere.PolynomialTPProfile`). The coefficients below and the amounts of the gases describe an Earth
without clouds (Alei et al. 2024, A&A 689, A245). An amount is the logarithm of the part of the molecules. Nitrogen has no lines. It
makes the weight of the air, so it is given by its pressure at the ground.

```python notest
import numpy as np
from hwoutils.precision import enable_x64
from skyscapes.geometry import Geometry
from skyscapes.physical_model import LayeredPhysicalModel
from skyscapes.physical_model.atmosphere import (
    Atmosphere,
    ConstantProfile,
    FlatSurface,
    Opacities,
    PartialPressureProfile,
    PolynomialTPProfile,
)

enable_x64()  # lines need float64

earth = Atmosphere(
    gases={
        "N2": PartialPressureProfile(0.0),
        "H2O": ConstantProfile(-2.79),
        "CO2": ConstantProfile(-3.57),
        "O3": ConstantProfile(-6.74),
        "CH4": ConstantProfile(-5.51),
        "N2O": ConstantProfile(-6.67),
    },
    tp_profile=PolynomialTPProfile([285.218, 146.626, 99.703, 23.120, 1.674]),
    surface=FlatSurface(log_albedo=-1.0),
    log_gravity_cgs=2.9917,
)
opacities = Opacities.from_hitran(
    tuple(earth.gases),
    low_nm=10000.0,
    high_nm=11000.0,
    edges_bar=np.geomspace(1e-4, 1.1, 81),
)
model = LayeredPhysicalModel(earth, opacities, directions="column", lights=("own",))

seen = Geometry.at_phase([[0.0]], 1.0, 1.0, dist_pc=10.0)
wavelength_nm = model.knots.nm
flux = model.own_flux_density(wavelength_nm, seen)[0, 0]  # photons/s/m^2/nm
```

That is every line on its own. An instrument sees means over its bins. For a resolution of 100:

```python notest
def in_bins(values, wavelength_nm, edges_nm):
    """Mean of a spectrum over each bin, by the trapezium rule."""
    steps = (values[1:] + values[:-1]) / 2 * np.diff(wavelength_nm)
    area = np.concatenate([[0.0], np.cumsum(steps)])
    return np.diff(np.interp(edges_nm, wavelength_nm, area)) / np.diff(edges_nm)


edges_nm = np.geomspace(10000.0, 11000.0, 10)
binned = in_bins(np.asarray(flux), wavelength_nm, edges_nm)
```

`directions="column"` solves two streams. Clear air is exact with it, because heat that is not scattered is followed along six directions.
Under a cloud that scatters much, give a number of directions ([how the layers are solved](../explanation/physical_models.md#how-the-layers-are-solved-directions)).

## Reflected light and heat of one planet

`lights` names the lights that are solved. Leave it out and the model has both, from one set of layers. Then
`model.photon_flux_density(wavelength_nm, seen, star)` adds them, and a `Scene` does so for every planet. Near 3 to 4 microns an
Earth reflects about as much as it glows, and both come through the same bands.

One `Atmosphere` may serve two models with opacities of their own, one for the visible and one for the infrared. In a fit the
two then share one amount of each gas and one temperature profile.

**Clouds** hide the warm air below them, and what they scatter back stays in the warm layers. The emissivity of the
ground is one less its albedo, and the ground sends back what the air sends down. `temperature_K` of the surface gives the ground a temperature of its own.

(collision-induced-absorption)=
## Absorption by colliding pairs

Two molecules absorb together while they collide, also where neither absorbs alone. The
depth goes as the square of the density. `Opacities.from_hitran` takes every pair of the gases that
has a table in the range. HITRAN has no interface to fetch the tables, so you place the
[files](https://hitran.org/cia/) in `~/.cache/skyscapes/cia/` yourself, or name another folder with `cia_dir`:

| Pair | Cached filename |
| --- | --- |
| N2-N2 | `N2-N2_2021.cia` |
| O2-O2 | `O2-O2_2024.cia` |
| O2-N2 | `O2-N2_2024.cia` |
| CO2-CO2 | `CO2-CO2_2024.cia` |
| N2-H2O | `N2-H2O_2018.cia` |
| H2-H2 | `H2-H2_2011.cia` |
| H2-He | `H2-He_2011.cia` |

A missing file raises `FileNotFoundError`, which says where the file belongs and where it comes from. To do without a pair, name it in
`without_pairs`; `model.left_out()` then lists it with the size of what is missing. HITRAN has more pairs, of carbon dioxide and
methane with other gases, which are not read here. `left_out()` names them too.

The HITRAN CIA set is described by Karman et al. (2019), *Icarus* **328**,
160-175. ExoJAX 2.5's native reader handles N2-H2O, and a local block reader
handles the other files, whose grids vary between bands and temperatures.
Coefficients are interpolated linearly in wavenumber and temperature,
with zero absorption outside tabulated spectral blocks. Negative experimental
baseline samples are floored at zero before interpolation. Temperatures outside
a band's tabulated range use its nearest endpoint. This avoids ExoJAX
`OpaCIA`'s next-bin spectral lookup and preserves positive tabulated values.

Blocks overlapping by at least half the narrower spectral interval are treated
as measurements of the same band. At repeated temperatures, later measurements
replace earlier ones only within their own coverage; adjacent bands remain
separate and add where their edges overlap.

(thermal-spectral-grid)=
## How fine the grid must be

`resolving_power` says how close the points stand: a wavelength over the step between two of them. The default is 600000, as for
reflected light and for the same reason. High up, where the air is thin, a line is no wider than the motion of its molecules makes
it, and [the grid must follow that](../explanation/physical_models.md#spectral-grid-notes). A coarser grid makes such lines too
wide.

This is the largest error of the flux of the Earth above, averaged at a resolution of 100, in percent. It is measured against a grid of
2000000 or more:

| `resolving_power` | H2O 6.3 um | CO2 15 um | O3 9.6 um | CH4 7.7 um | CO2 4.3 um | window at 11 um |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50000 | +9.5 | +5.1 | -0.8 | +3.0 | +57 | 0.0 |
| 100000 | +4.2 | +2.6 | -0.2 | +1.8 | +28 | 0.0 |
| 300000 | +0.3 | +0.5 | +0.1 | +0.2 | +5.5 | 0.0 |
| 500000 | +0.1 | +0.1 | 0.0 | 0.0 | +0.6 | 0.0 |
| **600000** | +0.1 | 0.0 | 0.0 | 0.0 | -0.3 | 0.0 |

The light at 4.3 microns comes from the thinnest air, so that band is the hardest. Below 500000 it is off by more than 1 percent, and
the library warns. At a resolution of 1000 the default is within 0.8 percent. For 6 mbar of CO2, as on Mars, it is within 0.4 percent at 100
and 0.9 at 1000, and 300000 gives 7 and 10 percent too little. Next to a complete sum of Voigt functions over the same lines, the
default is within 0.1 percent in each of the five bands.

**Layers.** With twice the layers of the example the flux, averaged at a resolution of 100, changes by less than 0.01 percent.

**Cost.** The example has 57000 points, 80 layers and five gases with lines. It took 170 seconds and 1.2 GB of memory on one core of a laptop,
and nearly all of that goes into adding up lines. While the temperatures stay as they are, `opacities.at_state(earth)` adds them up once for many
calls.

A fit needs slopes too. With `"column"` the arrays that grow with the spectrum hold about 2 numbers for each point and layer for the light, and 3 for
the light and its slopes, whatever the number of gases. At 8 bytes a number the slopes of this example take 110 MB for them, and those of 919000
points and 100 layers 2.2 GB. To this comes what one gas needs at one pressure, which is more for a short spectrum.

## What is left out

- The planet glows evenly: there is no day and night, and no change with phase.
- The continuum of water, which fills the window at 11 microns of a humid planet.
- Winds, and the round shape of the air at the limb.
