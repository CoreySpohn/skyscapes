# skyscapes

JAX-native astrophysical scene modeling for HWO direct imaging.

`skyscapes` provides the **scene representation** that downstream
HWO simulation tools consume -- a forward model that runs at variable
fidelity, from analytic sandbox models for fast iteration up to
research-grade physics for retrievals. High-fidelity scene generators
like [ExoVista](https://github.com/nasa/ExoVista) feed *into* skyscapes
through loaders ({func}`~skyscapes.from_exovista`); skyscapes does not
try to replace them.

- A `Scene` is "everything on the sky that the telescope sees" --
  a star with planets, an optional disk (the exozodi) and optional local
  zodiacal light, held by one `Scene`.
- Source models (`Star`, `Planet`, `Disk`, physical models,
  backgrounds) are composable `eqx.Module`s -- swap any one without
  touching the rest, or swap the whole class for a higher-fidelity
  variant.
- Loaders bridge external simulation outputs (ExoVista FITS) into
  the workspace via {func}`~skyscapes.from_exovista`.

The same {class}`~skyscapes.Scene` flows through both the
{mod}`coronagraphoto` image simulator and the
[jaxedith](https://github.com/CoreySpohn/jaxedith) ETC, so the
astrophysical content is consistent across all downstream science
products.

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

## Quick start

The easiest path is loading an ExoVista FITS file into a `Scene`:

Requires a user-supplied ExoVista FITS file.

```python notest
from skyscapes import from_exovista

scene = from_exovista("path/to/exovista_system.fits")  # with a default AYOZodi
```

Building one from scratch is a little more involved -- a `Scene`
holds a star, planets, an optional disk and an optional
`AbstractLocalZodi`. `Planet` owns its radii and physical model, while
`Scene.dynamics` owns masses, orbital state, and observer distance:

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

zodi = AYOZodi(
    surface_brightness_mag_arcsec2=22.0,
)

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

## What you find here

**Scene primitives**:
- [`skyscapes.scene`](explanation/source_models) -- `Star`, `Planet`,
  `Scene`
- [`skyscapes.disk`](explanation/source_models) -- `AbstractDisk`,
  `ExovistaDisk`, `GraterDisk`, `CompositeDisk`, ...
- [`skyscapes.physical_model`](explanation/physical_models) --
  `LambertianPhysicalModel`, `ExoJaxPhysicalModel`,
  `ExoJaxEmissionModel` ([how-to](how-to/thermal_emission)),
  `GridPhysicalModel`, `BlackbodyPhysicalModel`, `SumPhysicalModel`, ...;
  all expose observer photon flux through `photon_flux_density`.
- [local zodi](explanation/source_models) -- `AbstractLocalZodi`
  (base class), `AYOZodi`, `LeinertZodi`, `PrecomputedZodi`

**Views** (the `viz` extra, `pip install 'skyscapes[viz]'`):
- [`skyscapes.viz`](explanation/scene_geometry) -- `plot_system`,
  `plot_disk_radiance`, `plot_disk_geometry`, `plot_local_zodi_geometry`,
  `plot_scattering_angle`

**Loaders**:
- `from_exovista` (top-level) -- one-call ingestion of ExoVista FITS
- [`from_phoenix`](how-to/phoenix_star) -- a `Star` from a PHOENIX model
  atmosphere by Teff and `logg`

**Populations**:
- [`skyscapes.population`](how-to/draw_a_population) -- `draw_population`,
  `PopulationConfig`, `OccurrencePopulation`: planets drawn from occurrence rates

**Habitable zone**:
- [`skyscapes.habitable_zone`](how-to/habitable_zone) -- `eeid_AU`,
  `habitable_zone_AU`, `kopparapu_habitable_zone_AU`

**See also**:
- [Source models](explanation/source_models) -- what each source type
  represents and when to use which
- [Physical models](explanation/physical_models) -- the physical-model
  hierarchy (reflective, emissive, joint) and how contrast is computed
- [Local zodi + telescope geometry](explanation/local_zodi_geometry)
  -- the geometry required for position-dependent zodi models
- [Scene geometry and views](explanation/scene_geometry) -- the sky
  and disk frames, drawn from one synthetic system
- [Moving from 6.x](migration) -- the breaking changes of skyscapes 7.0

```{toctree}
:maxdepth: 1
:caption: Explanation
:hidden:

explanation/source_models
explanation/physical_models
explanation/local_zodi_geometry
explanation/scene_geometry
explanation/field_sources
migration
```

```{toctree}
:maxdepth: 1
:caption: How-to
:hidden:

how-to/habitable_zone
how-to/draw_a_population
how-to/phoenix_star
how-to/thermal_emission
```

<!-- TODO(post-1.0): write tutorials/01_loading_a_scene and re-add a "Get started" toctree. -->


```{toctree}
:maxdepth: 2
:caption: API Reference
:hidden:

autoapi/index
```
