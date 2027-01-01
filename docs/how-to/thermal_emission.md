# Get the thermal-emission spectrum of a planet

{class}`~skyscapes.physical_model.ExoJaxEmissionModel` computes the thermal-infrared
spectrum of a planet. It shares the species records, HITRAN opacity engines and
mixing-ratio profiles of the reflected-light
{class}`~skyscapes.physical_model.ExoJaxPhysicalModel`, and it needs the HITRAN line
lists for each molecule in the ExoJAX cache (they are downloaded on first use).
The blocks on this page need those line lists, so they are shown and not executed.

## Compute an Earth twin at 10 pc

The temperature-pressure profile is the polynomial
$T(P) = \sum_i a_i (\log_{10} P[\mathrm{bar}])^i$ of
{class}`~skyscapes.physical_model.exojax.PolynomialTPProfile`; the
coefficients and mass-mixing ratios below describe a cloud-free Earth twin
(Alei et al. 2024, A&A 689, A245).

Line opacities need float64. The line list of a gas is downloaded from HITRAN the first
time that it is used, to `~/.cache/skyscapes/exojax`: a few minutes and 90 MB for water.
All isotopologues of a gas are read, in the shares found on Earth.
`from_engines` accepts prebuilt opacity implementations and calls their
`xsmatrix(temperature, pressure, share)` for one layer at a time, with arrays of one number, where `share` is the part of the
molecules that are the gas. It returns an array of shape `(1, n_nu)`. External engines retain their own precision requirements.

```python notest
import jax.numpy as jnp
import numpy as np
from hwoutils.precision import enable_x64
from skyscapes.physical_model import ExoJaxEmissionModel
from skyscapes.physical_model.exojax import (
    Atmosphere,
    FlatSurface,
    PolynomialTPProfile,
)

enable_x64()  # HITRAN line opacity requires float64

air = Atmosphere(
    species={
        "H2O": jnp.array([-3.0]),
        "CO2": jnp.array([-3.387]),
        "O3": jnp.array([-6.523]),
        "CH4": jnp.array([-5.770]),
        "N2O": jnp.array([-6.495]),
    },
    tp_profile=PolynomialTPProfile(
        coefficients=jnp.array([[285.218, 146.626, 99.703, 23.120, 1.674]])
    ),
    surface=FlatSurface(log_albedo=jnp.array([-1.0])),
    log_gravity_cgs=jnp.array([2.9917]),
)
model = ExoJaxEmissionModel.from_default_setup(
    air, surface_pressure_bar=10**0.006
)

nu = np.asarray(model.nu_grid.values)  # wavenumbers [cm^-1], ascending
flux_jy = model.flux_density_jy(
    1e7 / nu, Rp_Rearth=jnp.array([1.0]), distance_pc=10.0
)  # shape (n_nu, K)
```

That is every line on its own: 919000 points. An instrument sees means over its bins. For a resolution of 100:

```python notest
def in_bins(values, nu, edges_nm):
    """Mean of a spectrum over each bin, by the trapezium rule."""
    steps = (values[1:] + values[:-1]) / 2 * np.diff(nu)
    area = np.concatenate([[0.0], np.cumsum(steps)])
    at = 1e7 / edges_nm
    return np.diff(np.interp(at, nu, area)) / np.diff(at)


edges_nm = np.geomspace(4000.0, 18500.0, 154)
seen_jy = in_bins(np.asarray(flux_jy[:, 0]), nu, edges_nm)
```

The window at 11 microns sees the warm ground, the band of CO2 at 15 microns sees the cold tropopause, and the band of ozone
at 9.6 microns sits in between. `model.brightness_temperature()`, of shape `(K, n_nu)`, gives the temperature that each point of the
grid sees.

(thermal-spectral-grid)=
## Thermal spectral grid

How fine must the grid be, and what does it cost?

`resolving_power` says how close the points stand: a wavelength over the step between two of them. The default is 600000, as for
reflected light and for the same reason. High up, where the air is thin, a line is no wider than the motion of its molecules makes
it, and [the grid must follow that](../explanation/physical_models.md#exojax-spectral-grid-notes). A coarser grid makes such lines too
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

The other choices matter less. The four angles of the engine give the flux within 0.07 percent of what 32 give, and 100 layers
within 0.14 percent of 200. 25 layers are off by up to 3 percent.

A right spectrum takes time. The model above, with its five gases and 100 layers, takes about five minutes on one core of a laptop and
2.4 GB. Its reverse slope takes some four times as long and 3 to 4.5 GB. The time grows with the number of
points, layers and gases, so take only the part of the spectrum that you need. Lines up to 600 cm$^{-1}$ beyond the ends are
summed too, for their wings, so half the range takes more than half the time:

```python notest
window = ExoJaxEmissionModel.from_default_setup(
    air, surface_pressure_bar=10**0.006, low_nm=10000.0, high_nm=11000.0
)
```

For a look at a whole spectrum, `resolving_power=5e4, n_layers=25` takes ten seconds. The table says how wrong it is, and the library
warns. `n_wavenumbers` sets the number of points itself and overrides `resolving_power`.

## One atmosphere for reflected and thermal light

{class}`~skyscapes.physical_model.exojax.Atmosphere` states each fact of the
planet once: gravity, gases, bulk gas, temperatures, clouds and ground. Hand
the same record to both models. A
{class}`~skyscapes.physical_model.SumPhysicalModel` of the two then holds it at
`model.atmosphere`, so a fit moves one gravity, one amount of each gas and one
temperature profile; `model.parts` gives each component with the record again.

The emissivity of the ground is one minus the albedo of `surface`. Leave
`log_gravity_cgs` as None for a planet read through a `Scene`, whose mass and
radius give it.

## Collision-induced absorption

Two molecules absorb together while they collide, also where neither absorbs alone. The
depth goes as the square of the density. The thermal and the reflected-light model take
the same `cia_pairs` and read the same depth from one `Atmosphere`. No pair is on by
default, and `model.left_out()` names the pairs that the air holds and the model lacks,
with their sizes.

To include the O2-O2 and N2-N2 absorption, name the pairs when the model is built. The
block below goes on from the model above.

```python notest
import equinox as eqx

air = eqx.tree_at(lambda a: a.cia_vmr, air, {"O2": jnp.array(0.21)})
model = ExoJaxEmissionModel.from_default_setup(
    air, surface_pressure_bar=10**0.006, cia_pairs=("O2-O2", "N2-N2")
)
```

Each partner has to be known. A gas of `species` counts with its own profile, and the
bulk gas with what the others leave. `cia_vmr` gives the constant **volume** mixing ratio
of a partner that is not a gas of `species`. A missing partner raises an error. The mean
molecular weight is that of the gases and the bulk gas, unless `mean_molecular_weight`
states it.

HITRAN supplies coefficients in cm^5 molecule^-2. The loader converts them
on the host to nm^5 molecule^-2 before building the table.
`coefficient_matrix_nm5` returns these nanometer-based coefficients. CIA uses
`k_CIA * n_a * n_b * dz`, with densities in molecules per nm^3 and
hydrostatic layer thickness in nm. Identical partners contribute once.

Place the desired [HITRAN CIA](https://hitran.org/cia/) files in
`~/.cache/skyscapes/cia/`, or supply `cia_dir`:

| Pair | Cached filename |
| --- | --- |
| N2-N2 | `N2-N2_2021.cia` |
| O2-O2 | `O2-O2_2024.cia` |
| O2-N2 | `O2-N2_2024.cia` |
| CO2-CO2 | `CO2-CO2_2024.cia` |
| N2-H2O | `N2-H2O_2018.cia` |
| H2-H2 | `H2-H2_2011.cia` |
| H2-He | `H2-He_2011.cia` |

CIA files are never downloaded automatically. A missing file raises
`FileNotFoundError` with its expected path and the HITRAN link. For reusable
engines, pass `cia_pairs` and `cia_dir` to `build_exojax_emission_engines` or
`build_exojax_engines`, then `from_engines(engines, air)`.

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

## What the model solves

Ozone and sulfur dioxide use cross-section tables in the reflected-light
model, and those tables stop short of the infrared. The thermal builder always
uses HITRAN lines, so the 9.6 micron ozone band is present.

Atmospheric layer boundaries span `pressure_top_bar` to exactly
`surface_pressure_bar`. Opacity and atmospheric temperatures use the geometric
layer centers; the default ground temperature uses the profile at the exact
surface boundary. The hydrostatic column mass is the pressure difference
divided by gravity (Pierrehumbert 2010, *Principles of Planetary Climate*, Ch. 4).
The formal transfer solution and angular flux integral follow Rybicki and
Lightman (1979), *Radiative Processes in Astrophysics*, Sec. 1.4.

`flux_density_jy` uses linear interpolation in wavenumber to preserve
nonnegative flux. Requested wavelengths outside the engine's spectral grid
return NaN, including under JIT.

## Reflected light on the same axis

`ExoJaxPhysicalModel.contrast_cube` returns planet-to-star flux ratios, with
wavelength first; how that model is lit is its `directions`
([reflected light](reflected_light.md)). Multiplying by the stellar flux density in Jy puts reflected
and thermal light on one axis. Each model covers the range that it is built
for with `low_nm` and `high_nm`: 400 to 1000 nm for reflected light and 4000 to
18500 nm for thermal light unless you say otherwise.

## What is left out

- There is no scattering (clouds and Rayleigh) in the thermal solver.
- The planet is a uniformly emitting disk: no day-night contrast and no phase
  dependence.
