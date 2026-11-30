# Field sources and galaxies

A scene can carry sources that are not bound to the host star: background
stars, and galaxies that are either point-like or resolved. They live in two
optional, keyword-only slots of {class}`~skyscapes.scene.Scene`.

- `field_sources` holds a {class}`~skyscapes.scene.FieldSources`: `F` stacked
  point sources (stars, and galaxies too small to resolve).
- `field_galaxies` holds a {class}`~skyscapes.scene.FieldGalaxies`: `G` stacked
  resolved galaxies with Sersic profiles.

Both stack their sources on a leading axis of a fixed capacity. A boolean
`valid` marks the real slots, and a padded slot (`False`) contributes no light,
so the number of real sources can change without recompiling.

## What each holds

| Leaf | Unit | Meaning |
|---|---|---|
| `east_arcsec`, `north_arcsec` | arcsec | position at the scene epoch, relative to the host system's barycentre, as seen from the solar system barycentre (no parallax included) |
| `pm_east_mas_per_yr`, `pm_north_mas_per_yr` | mas/yr | the source's own absolute proper motion; east includes the cos(dec) factor |
| `parallax_mas` | mas | the source's own absolute parallax; zero is a source at infinity |
| `spectrum` | Jy or flux density | the source's apparent spectrum, with leaves stacked on the leading axis |
| `valid` | none | real slots |

A galaxy adds `half_light_radius_arcsec` (the Sersic effective radius along
the major axis), `sersic_index`, `axis_ratio` (minor over major) and
`position_angle_deg` (the major axis, measured from north through east). Its
`spectrum` is its total flux density; the profile integrates to that total.
The host star's `flux_scale` never scales a field source or galaxy; the
source's own amplitude is `spectrum.flux_scale`.

## Position at time t

Times are days from the scene epoch. With `dt` in Julian years, the host's
proper motion `pm_host` and parallax `plx_host` (from the sky frame, whose
`dist_pc` gives the parallax), and the observer's parallax factor `P(t)` in AU,
the projection on the sightline of the observer's position relative to the solar
system barycentre, the offset of a source relative to the host star is

```text
offset(t) = offset + (pm - pm_host) dt + (plx - plx_host) P(t) - reflex(t)
```

The host's motion and parallax belong to the sky frame, so a field source moves
by minus the host's proper motion when it has none of its own. `reflex(t)` is
the host star's motion about the system barycentre. The scene must carry the
host proper motion and sky position (`pm_east_mas_per_yr=`,
`pm_north_mas_per_yr=`, `ra_deg=`, `dec_deg=`); zero is a value to give, not a
default. A galaxy's centre moves by exactly the same rule
(`Scene.field_galaxy_offsets`).

The observer is an argument, never part of the scene: `field_offsets(time_d,
observer)` takes an `orbix.observatory.AbstractObserver`, such as
`L2HaloObserver.from_default()` for a telescope at L2 or `GeocentricObserver()`
for data taken from the Earth. The scene describes the sky; where it is seen from
belongs to the observatory (`optixstuff.Observatory.observer`) or to the
astrometric measurement.

## The spectrum is apparent

A field source's spectrum is the flux at the observer, not a flux scaled to the
host's distance. Every star model declares which it is with the class trait
`apparent_spectrum`, which has no default. A tabulated `Star` or a `FlatStar` is
apparent. A model that dilutes its spectrum by the observer distance, such as
`BlackbodyStar`, declares `apparent_spectrum = False` and is refused, because the
distance it would read is the host's.

## A runnable example

```python
import jax.numpy as jnp
from hwoutils.epoch import Epoch
from orbix.observatory import L2HaloObserver
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FieldGalaxies, FieldSources, FlatStar, Planet, Scene

planet = Planet(
    jnp.ones(1),
    GridPhysicalModel(
        jnp.array([400.0, 700.0]), jnp.array([0.0, 180.0]), jnp.full((1, 2, 2), 1e-10)
    ),
)
stars = FieldSources.from_sources(
    east_arcsec=[3.1, -5.4],
    north_arcsec=[1.2, 6.0],
    parallax_mas=[0.0, 0.4],
    spectra=[FlatStar(1e-3), FlatStar(2e-4)],
    capacity=4,
)
galaxies = FieldGalaxies.from_galaxies(
    east_arcsec=[2.0],
    north_arcsec=[-3.0],
    half_light_radius_arcsec=0.4,
    sersic_index=2.0,
    axis_ratio=0.6,
    position_angle_deg=30.0,
    spectra=[FlatStar(5e-4)],
)
scene = Scene.from_classical(
    FlatStar(1e6),
    planet,
    star_mass_Msun=1.0,
    planet_mass_Msun=0.0,
    dist_pc=10.0,
    a_AU=1.0,
    e=0.0,
    i_rad=0.0,
    W_rad=0.0,
    w_rad=0.0,
    M0_rad=0.0,
    epoch=Epoch(2451545.0),
    ra_deg=100.0,
    dec_deg=-20.0,
    pm_east_mas_per_yr=100.0,
    pm_north_mas_per_yr=-50.0,
    field_sources=stars,
    field_galaxies=galaxies,
)
# Offsets of every slot after one year, shape (2, capacity, T), seen from
# a telescope on the L2 halo orbit.
observer = L2HaloObserver.from_default()
offsets = scene.field_offsets(jnp.array([0.0, 365.25]), observer)
assert offsets.shape == (2, 4, 2)
# A source at rest with the host's parallax moves by minus the host's motion.
centres = scene.field_galaxy_offsets(jnp.array([0.0, 365.25]), observer)
assert centres.shape == (2, 1, 2)
```

## Rendering

The renderer treats a field source like a planet without an orbit, and a galaxy
like a disk: its profile is sampled on the scene grid and passed through the
coronagraph's scene operator. Both put their light in the `field_sources` rate,
not in the exozodi. `Sources.field_sources` has shape `(W, Q, F, T)` and
`Sources.field_galaxies` shape `(W, Q, G, T)`, in photons s^-1 m^-2 nm^-1.
