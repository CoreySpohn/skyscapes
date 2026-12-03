---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# A planetary system over an observing season

A telescope does not see a planet once. It sees it again and again over a season,
and each visit finds the planet at a different place on the sky, at a different
phase, and so at a different brightness. Let's build a Sun-like star at 10 pc with
an Earth-like planet at 1 AU, place it in a {class}`skyscapes.Scene`, and follow it
for a year.

The orbit itself belongs to [orbix](https://orbix.readthedocs.io): the scene holds
an `orbix.system.System`, and every position, phase angle and separation below is
read from it. Its
[frame and angle conventions](https://orbix.readthedocs.io/en/latest/explanation/conventions.html)
(east, north, away; the node and phase-angle definitions) apply here unchanged, and
[the observatory page](https://orbix.readthedocs.io/en/latest/how-to/observatory.html)
covers where the telescope itself sits. This page adds what skyscapes owns: the
light. The orbix page
[Using orbix with skyscapes](https://orbix.readthedocs.io/en/latest/explanation/with_skyscapes.html)
points back here.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from hwoutils.constants import Mearth2kg, Msun2kg

from skyscapes import Scene, viz
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
```

## The Earth-like planet

The star is a solar blackbody. The planet is a one-Earth-radius Lambert sphere with
geometric albedo 0.3, on a nearly circular orbit tilted 60 degrees from face-on.
Every orbital angle other than the inclination is zero. The ascending node sits at
position angle $\Omega$, so the line of nodes runs north and south, and the planet
starts at the node.

```{code-cell} ipython3
star = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)
earth = Planet(
    Rp_Rearth=jnp.array([1.0]),
    physical_model=LambertianPhysicalModel(Ag=jnp.array([0.3])),
)
scene = Scene.from_classical(
    star,
    earth,
    star_mass_Msun=1.0,
    planet_mass_Msun=jnp.array([Mearth2kg / Msun2kg]),
    dist_pc=10.0,
    a_AU=jnp.array([1.0]),
    e=jnp.array([0.0167]),
    i_rad=jnp.deg2rad(jnp.array([60.0])),
    W_rad=jnp.array([0.0]),
    w_rad=jnp.array([0.0]),
    M0_rad=jnp.array([0.0]),
)
print(scene)
```

## Where the planet is on the sky

An observing season is a set of times, in days from the scene epoch. Let's take one
every five days for a year.

```{code-cell} ipython3
times = jnp.arange(0.0, 365.25, 5.0)
xy = scene.positions(times)
print(xy.shape)
```

{meth}`skyscapes.Scene.positions` returns the planet's offset from the star as
`(east, north)` in arcsec, one row per axis, then one per planet, then one per time.
The orbit seen on the sky is an ellipse, because the planet's circle is tilted.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.6, 4.6), layout="constrained")
viz.plot_system(scene, 0.0, ax=ax, track_time_d=times)
ax.scatter(*xy[:, 0], c=times, s=14, zorder=3)
plt.show()
```

The dots are the observing epochs, colored by time.

## How far from the star, and at what angle

Two numbers locate the planet for a coronagraph: its angular separation from the
star, and the position angle of that offset, measured from north through east.

```{code-cell} ipython3
separation, _ = scene.alpha_dMag(times)
position_angle = scene.position_angles(times)

fig, axes = plt.subplots(2, 1, figsize=(6, 5), sharex=True, layout="constrained")
axes[0].plot(times, separation[0] * 1e3)
axes[0].set_ylabel("Separation [mas]")
axes[1].plot(times, position_angle[0])
axes[1].set_ylabel("Position angle [deg]")
axes[1].set_xlabel("Time [days]")
plt.show()
```

## The phase angle sets the brightness

The planet shines by reflected starlight, so how much of its lit face the observer
sees decides its flux. That is the phase angle, zero when the planet is behind the
star. The ephemeris holds it directly.

```{code-cell} ipython3
ephemeris = scene.ephemeris(times)
index = ephemeris.scene_planet_indices
phase = jnp.rad2deg(ephemeris.phase_angle_rad(index, 0))

fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
ax.plot(times, phase[0])
ax.set_xlabel("Time [days]")
ax.set_ylabel("Phase angle [deg]")
plt.show()
```

For a nearly circular orbit the phase angle swings between 90 degrees minus
the inclination and 90 degrees plus it, so a face-on orbit would hold it at 90
degrees and an edge-on one would sweep it through the full range.

## Contrast over the season

Now the physical model does its job. {meth}`skyscapes.Scene.contrasts` takes the
phase angle and the star-planet distance from the orbit, hands them to each
planet's model, and returns the planet-to-star flux ratio.

```{code-cell} ipython3
contrast = scene.contrasts(550.0, times)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
axes[0].plot(times, contrast[0])
axes[0].set_xlabel("Time [days]")
axes[0].set_ylabel("Contrast at 550 nm")
axes[1].plot(separation[0] * 1e3, contrast[0])
axes[1].set_xlabel("Separation [mas]")
axes[1].set_ylabel("Contrast at 550 nm")
plt.show()
```

The right panel is the view a coronagraph cares about, contrast against
separation. The curve is a loop, not a line: the planet crosses each separation
twice a year, once approaching full phase and once receding from it, and the
contrast differs between the two crossings.

## Planet flux as a photon rate

Contrast is a ratio. The flux that reaches the telescope is that ratio times the
star's flux, in photons per second per square metre per nanometre.

```{code-cell} ipython3
flux = scene.planet_flux_densities(550.0, times)
star_flux = star.photon_flux_density(wavelength_nm=550.0, time_d=0.0, dist_pc=10.0)
print(flux.shape, float(star_flux))
print(float(jnp.max(jnp.abs(flux / star_flux - contrast))))
```

The last line checks that flux divided by the star's flux reproduces the contrast
to rounding.

## Adding a second planet

A second, outer planet joins the scene through a second `Planet` entry. Let's add
a Jupiter-like planet with a larger radius and albedo, at 5.2 AU. It moves slowly,
so over one year it covers only a short arc and its contrast barely changes.

```{code-cell} ipython3
jupiter = Planet(
    Rp_Rearth=jnp.array([11.2]),
    physical_model=LambertianPhysicalModel(Ag=jnp.array([0.5])),
)
two_planets = Scene.from_classical(
    star,
    (earth, jupiter),
    star_mass_Msun=1.0,
    planet_mass_Msun=jnp.array([Mearth2kg / Msun2kg, 9.5e-4]),
    dist_pc=10.0,
    a_AU=jnp.array([1.0, 5.2]),
    e=jnp.array([0.0167, 0.048]),
    i_rad=jnp.deg2rad(jnp.array([60.0, 60.0])),
    W_rad=jnp.array([0.0, 0.0]),
    w_rad=jnp.array([0.0, 0.0]),
    M0_rad=jnp.array([0.0, 1.0]),
)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
viz.plot_system(two_planets, 0.0, ax=axes[0], track_time_d=times)
contrasts = two_planets.contrasts(550.0, times)
axes[1].semilogy(times, contrasts[0], label="Earth-like")
axes[1].semilogy(times, contrasts[1], label="Jupiter-like")
axes[1].set_xlabel("Time [days]")
axes[1].set_ylabel("Contrast at 550 nm")
axes[1].legend()
plt.show()
```

Every method keeps the planets on an axis of their own, in the order they were
given to the scene, so `contrasts[1]` is the Jupiter-like planet.

## Where to go next

- [Source models](../explanation/source_models.md) and
  [physical models](../explanation/physical_models.md) describe the pieces swapped in
  and out above.
- [Compute band-integrated contrasts](../how-to/band_contrasts.md) replaces the
  monochromatic contrast with a band quantity.
- [Load an ExoVista system](../how-to/load_exovista.md) builds the same kind of scene
  from a simulated file.
