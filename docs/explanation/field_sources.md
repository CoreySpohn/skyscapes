---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Field sources and galaxies

A telescope pointed at one star also sees whatever lies behind and around it:
background stars, and galaxies that are either too small to resolve or large
enough to show a profile. These are not bound to the host, so they do not move
with it. Let's build a scene that carries some and follow them across a year.

A scene holds them in two optional, keyword-only slots.

- `field_sources` holds a {class}`~skyscapes.scene.FieldSources`: $F$ stacked
  point sources (stars, and galaxies too small to resolve).
- `field_galaxies` holds a {class}`~skyscapes.scene.FieldGalaxies`: $G$ stacked
  resolved galaxies with Sersic profiles.

Both stack their sources on a leading axis of fixed capacity. A boolean `valid`
marks the real slots, and a padded slot (`False`) contributes no light, so the
number of real sources can change without recompiling.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from hwoutils.epoch import Epoch
from orbix.observatory import L2HaloObserver

from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FieldGalaxies, FieldSources, FlatStar, Planet, Scene

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
```

## Two background stars and a galaxy

Positions are offsets in arcsec from the host system, east and north, at the scene
epoch. Each star carries its own spectrum (a star model whose flux is the apparent
flux at the observer) and its own parallax; zero parallax is a source at infinity.
The galaxy adds a Sersic profile: a half-light radius, an index, an axis ratio
(minor over major) and a position angle of the major axis, north through east.

```{code-cell} ipython3
stars = FieldSources.from_sources(
    east_arcsec=[3.1, -5.4],
    north_arcsec=[1.2, 6.0],
    parallax_mas=[0.0, 40.0],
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
print(stars)
print(galaxies)
```

The stars have capacity four and two real slots. A field source's spectrum is its
total apparent flux density; a galaxy's profile integrates to that total. The host
star's `flux_scale` never scales a field source: its own amplitude is
`spectrum.flux_scale`.

## Put them in a scene

The host needs a sky position and a proper motion, because a field source's motion
relative to the host is defined against them. Zero is a value to give, not a
default.

```{code-cell} ipython3
planet = Planet(
    jnp.ones(1),
    GridPhysicalModel(
        jnp.array([400.0, 700.0]), jnp.array([0.0, 180.0]), jnp.full((1, 2, 2), 1e-10)
    ),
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
```

## Where each source is over time

The offset of a source from the host star at time $t$ is

$$
\mathrm{offset}(t) = \mathrm{offset}_0 + (\mu - \mu_{\rm host})\,\Delta t
+ (\varpi - \varpi_{\rm host})\,P(t) - \mathrm{reflex}(t),
$$

with $\mu$ the proper motion, $\varpi$ the parallax, $P(t)$ the observer's
parallax factor and $\Delta t$ in Julian years. The host's motion and parallax
belong to the sky frame, so a source with none of its own moves by minus the host's
proper motion. $\mathrm{reflex}(t)$ is the host's motion about the system
barycentre. A galaxy's centre moves by the same rule
(`Scene.field_galaxy_offsets`).

The observer is an argument, never part of the scene, because the scene describes
the sky and where it is seen from belongs to the observatory. It is any
`orbix.observatory.AbstractObserver`: `L2HaloObserver.from_default()` for a
telescope at L2, `GeocentricObserver()` for data taken from the Earth.

```{code-cell} ipython3
observer = L2HaloObserver.from_default()
times = jnp.linspace(0.0, 2 * 365.25, 60)
star_offsets = scene.field_offsets(times, observer)
galaxy_offsets = scene.field_galaxy_offsets(times, observer)
print(star_offsets.shape, galaxy_offsets.shape)
```

`field_offsets` returns `(2, F, T)` in arcsec: east and north, every slot, every
time. The sources sit seconds of arc apart, so the figure shows each one's
displacement from its first position, in milliarcseconds. Every source drifts with
the host's proper motion reflected, and loops once a year with the difference
between its parallax and the host's. The times span two years, so each track shows
two loops.

```{code-cell} ipython3
tracks = {
    "star, no parallax": star_offsets[:, 0],
    "star, 40 mas parallax": star_offsets[:, 1],
    "galaxy centre": galaxy_offsets[:, 0],
}
fig, ax = plt.subplots(figsize=(6, 4.4), layout="constrained")
styles = [dict(lw=4, alpha=0.5), dict(lw=2), dict(lw=1.5, ls="--", color="k")]
for (label, track), style in zip(tracks.items(), styles, strict=True):
    shift_mas = (track - track[:, :1]) * 1e3
    ax.plot(shift_mas[0], shift_mas[1], label=label, **style)
ax.invert_xaxis()
ax.set_aspect("equal")
ax.set_xlabel("East displacement [mas]")
ax.set_ylabel("North displacement [mas]")
ax.legend(fontsize="small")
plt.show()
```

The host is at 10 pc, a parallax of 100 mas. A source at infinity loops by the
full host parallax, and the star with 40 mas differs from the host by less, so its
loop is smaller. The star and the galaxy that are both at infinity share one track,
so the dashed galaxy line lies on top of the wide star line.

## What rendering does with them

The renderer treats a field source like a planet without an orbit, and a galaxy
like a disk: its profile is sampled on the scene grid and passed through the
coronagraph's scene operator. Both put their light in the field-source term of the image, not
in the exozodi. `Sources.field_sources` has shape `(W, Q, F, T)` and
`Sources.field_galaxies` shape `(W, Q, G, T)`, in photons s$^{-1}$ m$^{-2}$
nm$^{-1}$.

Every star model declares through the class trait `apparent_spectrum` whether its
spectrum is the flux at the observer. A tabulated `Star` or a `FlatStar` is
apparent. A model that dilutes its spectrum by the observer distance, such as
`BlackbodyStar`, declares `apparent_spectrum = False` and is refused as a field
source, because the distance it would read is the host's.

## The leaves of each source

| Leaf | Unit | Meaning |
|---|---|---|
| `east_arcsec`, `north_arcsec` | arcsec | position at the scene epoch relative to the host barycentre, seen from the solar system barycentre (no parallax) |
| `pm_east_mas_per_yr`, `pm_north_mas_per_yr` | mas/yr | the source's own proper motion; east includes the cos(dec) factor |
| `parallax_mas` | mas | the source's own parallax |
| `spectrum` | photons s$^{-1}$ m$^{-2}$ nm$^{-1}$ | the apparent photon flux density from the star model, leaves stacked on the leading axis |
| `valid` | none | real slots |

A galaxy adds `half_light_radius_arcsec`, `sersic_index`, `axis_ratio` and
`position_angle_deg`.
