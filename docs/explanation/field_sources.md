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
with it. This page builds a scene that carries some and follows them across a year.

A scene holds them in two optional, keyword-only slots. This page writes $F$ and $G$
for the numbers of stacked sources, $\mu$ for proper motion and $\Pi$ for parallax.

- `field_sources` holds a {class}`~skyscapes.scene.FieldSources`: $F$ stacked
  point sources (stars, and galaxies too small to resolve).
- `field_galaxies` holds a {class}`~skyscapes.scene.FieldGalaxies`: $G$ stacked
  resolved galaxies with Sersic profiles.

Both stack their sources on a leading axis of fixed capacity. A boolean `valid`
marks the real slots, and a padded slot (`False`) contributes no light. The reason is
compilation: JAX compiles a function for one array shape, so a stack whose length
changed with every field would recompile at every change. The count below shows it.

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

The stars have capacity four and two real slots. Now count compilations. A function
that reads the number of valid sources is traced once per array shape, so a third real
source in a spare slot reuses the compiled function, and a stack of a new capacity
does not.

```{code-cell} ipython3
traces = []


@jax.jit
def count_valid(sources):
    traces.append(1)  # runs only when JAX traces a new shape
    return sources.valid.sum()


def stack(n_real, capacity):
    return FieldSources.from_sources(
        east_arcsec=[1.0] * n_real,
        north_arcsec=[1.0] * n_real,
        spectra=[FlatStar(1e-3)] * n_real,
        capacity=capacity,
    )


for n_real, capacity in [(2, 4), (3, 4), (4, 4), (2, 5)]:
    print(f"{n_real} real slots, capacity {capacity}: {int(count_valid(stack(n_real, capacity)))} valid, "
          f"{len(traces)} compilation(s) so far")
```

Changing the real count within a capacity compiles nothing new, and a new capacity
compiles once more.

A field source's spectrum is its
total apparent flux density; a galaxy's profile integrates to that total. The host
star's `flux_scale` never scales a field source: its own amplitude is
`spectrum.flux_scale`.

## Put them in a scene

The host needs a sky position and a proper motion, because a field source's motion
relative to the host is defined against them. A host with no motion takes zeros.

```{code-cell} ipython3
planet = Planet(
    jnp.ones(1),
    GridPhysicalModel(
        jnp.array([400.0, 700.0]),
        jnp.array([0.0, 180.0]),
        jnp.full((1, 2, 2), 1e-10),
        held="linear",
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

Three effects move a background source relative to the host as seen from the
telescope. Let's isolate each one in its own scene and watch it alone before writing
the equation that adds them. The observer is an argument, never part of the scene,
because the scene describes the sky and where it is seen from belongs to the
observatory. It is any `orbix.observatory.AbstractObserver`:
`L2HaloObserver.from_default()` for a telescope at L2, `GeocentricObserver()` for data
taken from the Earth. A scene with field points or galaxies declares
`scene.requires_observer`. Call `observer.require_covers(scene.epoch, times, "times")`
with concrete dates before tracing the field tracks. It checks coverage relative
to the scene epoch.

```{code-cell} ipython3
observer = L2HaloObserver.from_default()
# A placeholder planet: a flat contrast table. The three-effects scenes below
# give it zero mass, so it does not move the host.
planet = Planet(
    jnp.ones(1),
    GridPhysicalModel(
        jnp.array([400.0, 700.0]),
        jnp.array([0.0, 180.0]),
        jnp.full((1, 2, 2), 1e-10),
        held="linear",
    ),
)


def one_source_scene(pm_mas_per_yr, parallax_mas, *, planet_mass=0.0, a_AU=1.0):
    """A host at 10 pc with no motion and one background star of the given motion."""
    source = FieldSources.from_sources(
        east_arcsec=[3.0],
        north_arcsec=[1.0],
        pm_east_mas_per_yr=[pm_mas_per_yr[0]],
        pm_north_mas_per_yr=[pm_mas_per_yr[1]],
        parallax_mas=[parallax_mas],
        spectra=[FlatStar(1e-3)],
        capacity=2,
    )
    return Scene.from_classical(
        FlatStar(1e6),
        planet,
        star_mass_Msun=1.0,
        planet_mass_Msun=planet_mass,
        dist_pc=10.0,
        a_AU=a_AU,
        e=0.0,
        i_rad=0.0,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.0,
        epoch=Epoch(2451545.0),
        ra_deg=100.0,
        dec_deg=-20.0,
        pm_east_mas_per_yr=0.0,
        pm_north_mas_per_yr=0.0,
        field_sources=source,
    )


def displacement_mas(scene, times):
    """Track of the first source, relative to its first position, in mas."""
    observer.require_covers(scene.epoch, times, "times")
    offsets = scene.field_offsets(times, observer)[:, 0]
    return (offsets - offsets[:, :1]) * 1e3


def plot_track(ax, track, **style):
    ax.plot(track[0], track[1], **style)
    ax.invert_xaxis()
    ax.set_aspect("equal")
    ax.set_xlabel("East displacement [mas]")
    ax.set_ylabel("North displacement [mas]")
```

### Proper motion moves a source along a line

A source moving at $\mu$ relative to the host drifts at a constant rate. Give the
background star 30 mas per year to the east, and give it the host's own parallax so
that nothing else acts.

```{code-cell} ipython3
years = jnp.linspace(0.0, 2.0, 60)
times = years * 365.25
track = displacement_mas(one_source_scene((30.0, 0.0), parallax_mas=100.0), times)

fig, ax = plt.subplots(figsize=(5.0, 3.0), layout="constrained")
ax.plot(years, track[0])
ax.set_xlabel("Time [yr]")
ax.set_ylabel("East displacement [mas]")
plt.show()
print(f"east displacement after two years: {track[0, -1]:.1f} mas")
```

The east displacement is a straight line against time, $\mu\,\Delta t$ with
$\Delta t$ in Julian years, which is 60 mas after two years. The north displacement
stays at zero, so a sky track of this source would lie along the east axis. The host's own proper motion enters with the opposite sign: a source
with none of its own moves by minus the host's proper motion, because the sky frame
carries the host's motion.

### Parallax moves a source around a loop

The observer circles the Sun once a year, so a nearby source shifts against a distant
one. A source's own parallax $\Pi$ sets the size of its loop. The host at 10 pc has
a parallax of 100 mas, so a background star at infinity (zero parallax) shows the
difference between zero and the host's.

```{code-cell} ipython3
track = displacement_mas(one_source_scene((0.0, 0.0), parallax_mas=0.0), times)

fig, ax = plt.subplots(figsize=(4.4, 4.4), layout="constrained")
plot_track(ax, track)
plt.show()
```

Its size is the difference $\Pi - \Pi_\mathrm{host}$ times the observer's parallax
factor $P(t)$, which traces the loop once a year. A source with the host's parallax would show no loop at all, which is why
the proper-motion scene above gave it exactly that.

### The host's reflex motion moves it the other way

A planet pulls its star about the system barycentre, and the telescope sees the host
wobble. A background source does not wobble, so relative to the host it seems to move
by minus the host's reflex. Take a Jupiter-mass planet at 5.2 AU, whose period is about
twelve years, so the figure spans twelve years.

```{code-cell} ipython3
long_times = jnp.linspace(0.0, 12.0 * 365.25, 120)
track = displacement_mas(
    one_source_scene((0.0, 0.0), parallax_mas=100.0, planet_mass=1e-3, a_AU=5.2),
    long_times,
)

fig, ax = plt.subplots(figsize=(4.4, 4.4), layout="constrained")
plot_track(ax, track)
plt.show()
print(f"estimated amplitude, (m/M) a / d: {1e-3 * 5.2 / 10.0 * 1e3:.2f} mas")
print(f"largest displacement from the start: {float(jnp.abs(track).max()):.2f} mas")
```

The reflex amplitude is estimated by the star's distance from the barycentre, $(m/M) a$,
seen from 10 pc. The track returns to the start after a full orbit, so its largest
displacement from the start is the loop's diameter, twice the amplitude. It is far smaller than the other two effects, which is why it is
only visible with a massive planet and a long baseline.

### The sum

The offset of a source from the host star at time $t$ adds the three effects to its
starting offset:

$$
\mathrm{offset}(t) = \mathrm{offset}_0 + (\mu - \mu_{\rm host})\,\Delta t
+ (\Pi - \Pi_{\rm host})\,P(t) - \mathrm{reflex}(t).
$$

The second term is the line, the third is the loop, and the fourth is the reflex curve
of the last figure. The host's motion and parallax belong to the sky frame, and
$\mathrm{reflex}(t)$ is the host's motion about the system barycentre. A galaxy's
centre moves by the same rule (`Scene.field_galaxy_offsets`). Now use the scene built
above, with two background stars and a galaxy, over two years.

```{code-cell} ipython3
times = jnp.linspace(0.0, 2 * 365.25, 60)
observer.require_covers(scene.epoch, times, "times")
star_offsets = scene.field_offsets(times, observer)
galaxy_offsets = scene.field_galaxy_offsets(times, observer)
print(star_offsets.shape, galaxy_offsets.shape)
```

`field_offsets` returns `(2, F, T)` in arcsec: east and north, every slot, every
time. The sources sit seconds of arc apart, so the figure shows each one's
displacement from its first position, in milliarcseconds. Each track is the line from
the host's proper motion plus the loop from the parallax difference.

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

The host is at 10 pc, a parallax of 100 mas. A source at infinity loops by the full
host parallax, and the star with 40 mas differs from the host by less, so its loop is
smaller. The star and the galaxy that are both at infinity share one track, so the
dashed galaxy line lies on top of the wide star line.

## Planet or background star

A point beside a star in one image can be either. A second date tells them apart: a
planet stays with its star on an orbit, and a background star is left behind.
`Scene.background_track` is the way that a source behind the star takes against it, by
default for one that is infinitely far away and has no motion of its own.
Its offsets in arcsec have shape `(..., T, 2)`. East and north come last here
and first in `Scene.field_offsets`, which returns `(2, F, T)`.

Say that a first image shows a point 0.30 arcsec east and 0.10 arcsec north of the
star. Take the track of that date away, and what is left is a trial place that holds
for all dates. Add the track of another date to it, and the sum is where to look then.

```{code-cell} ipython3
first, second = 0.0, 300.0
seen = jnp.array([0.30, 0.10])
trial = seen - scene.background_track(first, observer)[0]
later = trial + scene.background_track(second, observer)[0]
print(f"a background star would be at {later[0]:.3f} east, {later[1]:.3f} north")
```

A point that is still at its first place 300 days later is no background star. Between
the two answers stands the uncertainty of the source's own motion: give a few values of
`pm_mas_per_yr` and `parallax_mas` to see how far the place spreads.

## What a telescope reads

`skyscapes.light.sources` gives the light, the place and the motion of all points in
the sky in one exposure. The background stars have rows of their own after the planets.
It takes the observer, and refuses a scene with a field when there is none.
It returns `skyscapes.light.Sources`. The mean flux density has shape `(S, Q)`
for `S` source slots and `Q` wavelength nodes. The mean east and north offsets
in arcsec have shape `(S, 2)`.

```{code-cell} ipython3
from optixstuff.light import BandRule
from optixstuff.spectral import Band

from skyscapes.light import sources

rule = BandRule.from_band(Band(500.0, 550.0))
row = sources(scene, rule, 0.0, 3600.0, observer)
for name, present, (east, north) in zip(
    row.names, row.present, row.offset_arcsec, strict=True
):
    print(f"{name:9s} {east:7.3f} {north:7.3f}{'' if present else '  (empty slot)'}")
```

Galaxies are extended, so `skyscapes.light.galaxy_flux` puts them on the points of an
optic, as `lattice_flux` does with a disk. The core of a galaxy with a large Sersic
index is far steeper than such points can follow. It is integrated on rings around the
center, and the image is then right to 1e-4 of its peak for an index of 1 to 4 and a
half-light radius of 0.25 $\lambda/D$ or more.

## Their light in `Scene.sources`

`Scene.sources` returns a different class, `skyscapes.scene.sources.Sources`.
Its `planets`, `field_sources` and `field_galaxies` arrays have shapes `(W, Q, K, T)`,
`(W, Q, F, T)` and `(W, Q, G, T)` respectively. The third axis counts slots for
planets, field stars or galaxies. `W` counts bands, `Q` the quadrature nodes per
band (see [band integrals](band_integrals.md)) and `T` the times. The flux densities
are in photons s$^{-1}$ m$^{-2}$ nm$^{-1}$.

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

## Following a source across the sky

- A field source is a stacked, padded record, so the number of real sources can change
  without recompiling.
- Its offset from the host is the sum of a proper-motion line, a parallax loop and the
  host's reflex, each of which was drawn alone first.

The [ExoVista page](exovista.md) shows how a generated system fills these slots.
