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

`Scene.ephemeris` returns orbix's barycentric (east, north, away)
states, with scene-order planet indices for relative observables. This
frame is right-handed: z is positive away from the observer, and dz/dt is positive receding. The standard phase angle
beta satisfies `cos(beta) = z / r` for the star-relative vector
(zero at full phase).
`Scene.positions` returns rows 0 and 1 as (Delta alpha*, Delta Dec), where
Delta alpha* = Delta RA cos Dec. ExoVista positions and velocities are
converted from (west, north, toward) with `(-x, y, -z)` before deriving
elements; the header midplane mapping remains `(-PA) % 360`.

## What skyscapes is

`skyscapes` provides the **scene representation** that downstream HWO
simulation tools consume -- a forward model that runs at variable
fidelity, from analytic sandbox models for fast iteration up to
research-grade physics for retrievals. High-fidelity scene generators
like [ExoVista](https://github.com/nasa/ExoVista) feed *into*
skyscapes through loaders (`from_exovista`); skyscapes does not try to
replace them.

- A `Scene` is "everything on the sky that the telescope sees" -- a
  star with planets, an optional disk (the exozodi) and optional local
  zodiacal light, held by one `Scene`.
- Source models (`Star`, `Planet`, `Disk`, physical models, backgrounds)
  are composable `eqx.Module`s -- swap any one without touching the rest,
  or swap the whole class for a higher-fidelity variant.
- Loaders bridge external simulation outputs (ExoVista FITS) into the
  workspace via `from_exovista(...)`.

The same `Scene` flows through both the
[coronagraphoto](https://github.com/CoreySpohn/coronagraphoto) image
simulator and the [jaxEDITH](https://github.com/CoreySpohn/jaxedith)
ETC, so the astrophysical content is consistent across all downstream
science products.

## What skyscapes is *not*

- **Not a radiative transfer engine.** The `ExoJaxPhysicalModel` is a
  thin adapter over [ExoJAX](https://github.com/HajimeKawahara/exojax);
  skyscapes does not implement its own RT.
- **Not an orbit propagator.** Orbital mechanics live in
  [orbix](https://github.com/CoreySpohn/orbix); `Scene` holds an
  `orbix.system.System` for dynamics.
- **Not a simulator.** Downstream tools
  ([coronagraphoto](https://github.com/CoreySpohn/coronagraphoto),
  [jaxEDITH](https://github.com/CoreySpohn/jaxedith)) consume a `Scene`
  to produce images / count rates.

## Ecosystem position

```mermaid
flowchart LR
    src["External sources<br/>ExoVista · spectra · catalogues"]
    sky(["<b>skyscapes</b><br/>Scene · Star · Planet · Disk · PhysicalModel"])
    opt["<b>optixstuff</b><br/>Instrument"]
    cor["<b>coronagraphoto</b><br/>2D image simulation"]
    jet["<b>jaxedith</b><br/>Scalar count rates"]

    src --> sky
    sky --> cor
    sky --> jet
    opt --> cor
    opt --> jet
```

## Architecture

A `Scene` holds a star, planets, an optional disk and an optional
`AbstractLocalZodi` background:

- **Stars** -- `Star` (wavelength- and time-dependent spectrum, ExoVista-
  backed) and `FlatStar` (constant-flux sandbox). Imported stars retain
  FITS metadata and optional `StarSpots` geometry and temperatures.
- **Planets** -- `Planet` owns radii (`Rp_Rearth`) and an
  `AbstractPhysicalModel`; `Scene.dynamics` owns masses, orbital state,
  and observer distance.
- **Physical models** -- `LambertianPhysicalModel`,
  `GridPhysicalModel` (wavelength/phase contrast tables),
  `TimeSeriesPhysicalModel` (wavelength/time-offset contrast tables),
  `PrecomputedPhysicalModel` (cached reflectivity for hot loops),
  `ExoJaxPhysicalModel` (full 2-stream RT via ExoJAX),
  `BlackbodyPhysicalModel` and `ExoJaxEmissionModel` (thermal emission),
  and `SumPhysicalModel` (additive radiative contributions).
- **Disks** -- `ExovistaDisk`, `ExovistaParametricDisk`, `GraterDisk`,
  `CompositeDisk`, `AYOExozodi` (the analytic AYO exozodi).
- **Backgrounds** -- `AYOZodi` (AYO-convention defaults), `LeinertZodi`
  (full sightline-dependent Leinert+1998), `PrecomputedZodi` (cached
  flux array).
- **Populations** -- `draw_population` and `OccurrencePopulation` draw planets
  around a target list from occurrence rates.

Every leaf is an `eqx.Module` PyTree, so JAX transforms (`jit`, `vmap`,
`grad`) compose end-to-end.

## Quick start

The easiest path is loading an ExoVista FITS file:

Requires a user-supplied ExoVista FITS file.

```python notest
from skyscapes import from_exovista

# A Scene: star, planets and disk, plus a default AYOZodi (scene.local_zodi)
scene = from_exovista("path/to/exovista_system.fits", planet_spectra="auto")
```

The importer supports float32 and float64. It subtracts the stellar position
and velocity on the host before converting the relative states to the scene
precision. ExoVista's elapsed years map to Julian Dates as
`2451545.0 + 365.25 * elapsed_years`. The importer assigns simulation
time zero to J2000.0; this origin is not a measured observation date.
By default, the first stellar timestamp sets `system.epoch` (the file has
no time scale, so the default label is `tdb`). Stellar and planetary table
knots, spot records and orbital elements use days from that first timestamp.

Pass `epoch=shared_epoch` to read multiple scenes on one observation clock.
Scene reads, stellar flux, time-series contrast and `system.dynamics.solve`
take days from `system.epoch`. Pass the NumPy float64 offsets from
`system.epoch.days(jd=absolute_dates)` directly so the first-sample offset
is subtracted before conversion to the working precision. For varying
float32 time arguments inside JIT, load with the default epoch and convert
dates to days from the first sample on the host.

`from_exovista` identifies the stellar and planetary extensions from
their FITS headers, supporting both the legacy layout and the newer
layout with a starspot extension. `planet_spectra="auto"` keeps the
legacy phase-based model for older files and uses physical-time
contrast tables for newer files. Select `"time"` explicitly to retain
the sampled history in an older file, or `"phase"` to request a
phase-only approximation that discards activity history.

Imported stellar spectra use linear interpolation to preserve
nonnegative tabulated flux (`Star(interpolation_method="linear")`).
Multi-epoch stellar and time-series planet models return NaN outside
their recorded time range; a single epoch is
a static snapshot. Spectral queries remain bounded by the supplied
wavelength grid. Directly constructed `Star` objects retain cubic
interpolation by default.

`Star.spots` preserves the source spot records; `skyscapes.io.exovista_header(path)`
returns the stellar FITS header as a plain dictionary. Loading spot
geometry does not yet provide resolved stellar-surface propagation or
asymmetric stellar leakage through a coronagraph. Scene contrast methods call
`contrast_at_time(..., time_d=..., star=..., dist_pc=...)`; phase-dependent models inherit
a default hook that delegates to `contrast`. `Scene.planet_flux_densities`
calls the model's `photon_flux_density(wavelength_nm, time_d, *,
phase_angle_rad=..., star_planet_distance_AU=..., Rp_Rearth=..., star=...,
dist_pc=...)`, returning `(K, T)` plus the wavelength shape, in ph/s/m²/nm. Thermal models evaluate flux directly;
`SumPhysicalModel` adds component fluxes, including through bin integration.

Building one from scratch:

```python
import jax.numpy as jnp
from hwoutils.constants import Mearth2kg, Msun2kg

from skyscapes import Scene
from skyscapes.scene import FlatStar, Planet
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes import AYOZodi

star = FlatStar(
    flux_phot_per_nm_m2=1e9,
)

physical_model = LambertianPhysicalModel(Ag=jnp.array([0.3]))
planet = Planet(
    Rp_Rearth=jnp.array([1.0]),
    physical_model=physical_model,
)

zodi = AYOZodi(surface_brightness_mag_arcsec2=22.0)

scene = Scene.from_classical(
    star=star,
    planets=(planet,),
    star_mass_Msun=1.0,
    planet_mass_Msun=jnp.array([Mearth2kg / Msun2kg]),
    dist_pc=10.0,
    a_AU=jnp.array([1.0]),
    e=jnp.array([0.0]),
    W_rad=jnp.array([0.0]),
    i_rad=jnp.array([jnp.pi / 3]),
    w_rad=jnp.array([0.0]),
    M0_rad=jnp.array([0.0]),
    local_zodi=zodi,
)
```

## Installation

```bash
pip install skyscapes
```

Upgrading from skyscapes 6.x: see the [migration guide](docs/migration.md).

## Status

This package is in early development.
