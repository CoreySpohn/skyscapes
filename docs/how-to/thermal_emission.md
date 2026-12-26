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
`xsmatrix(temperature, pressure, share)` directly, where `share` is the part of the molecules that are the gas. External engines retain their own precision
requirements.

```python notest
import jax.numpy as jnp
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

wavelength_nm = jnp.linspace(4000.0, 18500.0, 1000)
flux_jy = model.flux_density_jy(
    wavelength_nm, Rp_Rearth=jnp.array([1.0]), distance_pc=10.0
)  # shape (W, K)
tb = model.brightness_temperature()  # shape (K, n_nu), on model.nu_grid
```

The 11 micron window sees the warm ground, the 15 micron CO2 band sees the
cold tropopause, and the 9.6 micron ozone band sits in between. Plot `tb`
against the wavelength grid to read those temperatures off the model.

**The default grid is a sketch.** Its 6000 points stand 0.14 to 0.64 cm$^{-1}$ apart, and most lines are narrower than that. The
flux is then too high where lines are dense. For this Earth, averaged at a resolution of 100, it is 46 percent too high in the band
of water from 5.9 to 6.9 microns and 12 percent in that of CO2 from 13.8 to 16.5 microns, and at single places up to 75 and 26
percent. For a number that counts, take one band at a time and a point for every 1/300000 of the wavelength:

```python notest
import numpy as np

low_nm, high_nm = 5900.0, 6900.0
band = ExoJaxEmissionModel.from_default_setup(
    air,
    surface_pressure_bar=10**0.006,
    low_nm=low_nm,
    high_nm=high_nm,
    n_wavenumbers=int(3e5 * np.log(high_nm / low_nm)),
)
```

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

CIA is optional: `cia_pairs=()` leaves the line-only spectrum unchanged.
To include the O2-O2 fundamental near 6.4 microns and N2-N2 absorption, name
the pairs when the model is built and the partners that no gas of the
atmosphere supplies on the atmosphere:

This fragment extends the configured model above.

```python notest
import equinox as eqx

air = eqx.tree_at(
    lambda a: (a.cia_vmr, a.mean_molecular_weight),
    air,
    ({"N2": jnp.array(0.78), "O2": jnp.array(0.21)}, jnp.array(28.97)),
)
model = ExoJaxEmissionModel.from_default_setup(
    air, surface_pressure_bar=10**0.006, cia_pairs=("O2-O2", "N2-N2")
)
```

`cia_vmr` specifies constant **volume** mixing ratios for partners absent
from the atmosphere's `species`. A modeled partner always uses its existing layer-dependent
mass-mixing-ratio profile, converted as `VMR = MMR * mean_molecular_weight /
molmass`; a `cia_vmr` entry cannot override that profile. Missing partners
raise an error. The mean molecular weight [u] is constant across layers and
planets and defaults to dry air; set it for a different bulk composition.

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

CIA files are never downloaded automatically. A missing file raises
`FileNotFoundError` with its expected path and the HITRAN link. For reusable
engines, pass `cia_pairs` and `cia_dir` to `build_exojax_emission_engines`,
then `from_engines(engines, air)`.

The HITRAN CIA set is described by Karman et al. (2019), *Icarus* **328**,
160-175. ExoJAX 2.5's native reader handles N2-H2O; a local block reader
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
