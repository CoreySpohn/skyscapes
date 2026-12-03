---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Build a scene, one piece at a time

A {class}`skyscapes.Scene` is everything on the sky that a telescope sees around
one star. Let's build one from nothing: a Sun-like star 10 pc away, an Earth-like
planet at 1 AU, and the zodiacal light the observer looks through. Each step adds
one piece and prints it, so the structure of the scene is visible before the
scene exists.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from hwoutils.constants import Mearth2kg, Msun2kg

from skyscapes import AYOZodi, Scene, viz
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
```

## A star

{class}`skyscapes.scene.BlackbodyStar` is a star defined by two numbers, an
effective temperature and a radius. Every star in skyscapes answers the same
question: how many photons per second per square metre per nanometre arrive at
the observer, given a wavelength, a time and a distance.

```{code-cell} ipython3
star = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)
print(star)
print(star.photon_flux_density(wavelength_nm=550.0, time_d=0.0, dist_pc=10.0))
```

The star owns its spectrum and nothing else. Where it sits and how far away it is
belong to the scene.

## A physical model for the planet

A planet's brightness comes from a physical model: a rule that turns geometry
into light. The simplest is a Lambert sphere with one geometric albedo; 0.3 is close
to the Earth's, and a larger albedo scales the whole curve up. Its contrast, the
planet flux divided by the star flux, depends on the phase angle and on the planet's
distance from the star. The phase angle is the star, planet, observer angle: zero
when the planet is behind the star and fully lit, and 180 degrees when it is between
the observer and the star. The
[orbix conventions page](https://orbix.readthedocs.io/en/latest/explanation/conventions.html)
draws it.

```{code-cell} ipython3
model = LambertianPhysicalModel(Ag=jnp.array([0.3]))
beta = jnp.linspace(0.0, jnp.pi, 181)[None, :]
contrast = model.contrast(
    phase_angle_rad=beta,
    star_planet_distance_AU=jnp.ones_like(beta),
    wavelength_nm=550.0,
    Rp_Rearth=jnp.ones(1),
)

fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
ax.plot(jnp.rad2deg(beta[0]), contrast[0])
ax.set_xlabel("Phase angle [deg]")
ax.set_ylabel("Contrast at 1 AU")
plt.show()
```

The contrast is largest at full phase and falls to zero at new phase. The
model holds only its own parameters (`Ag`); the planet radius and the geometry
are handed to it when a contrast is asked for.

## A planet

{class}`skyscapes.scene.Planet` pairs a radius with a physical model. Its fields
are arrays of length $K$, one entry per planet, so a single `Planet` can carry
several planets that share one kind of physical model.

```{code-cell} ipython3
planet = Planet(Rp_Rearth=jnp.array([1.0]), physical_model=model)
print(planet)
```

The planet still has no orbit. Orbits, masses and the distance to the observer
live together in the scene, because they have to be consistent with one another.

## The scene

{meth}`skyscapes.Scene.from_classical` assembles the pieces. Its inputs are:

- the `star` and the `planet` (or a sequence of `Planet` objects),
- `star_mass_Msun`, `planet_mass_Msun` and `dist_pc`,
- the orbital elements of each planet, `a_AU`, `e`, `i_rad`, `W_rad`, `w_rad`
  and `M0_rad`, in the conventions of
  [orbix](https://orbix.readthedocs.io/en/latest/explanation/conventions.html),
- optional extras: `disk`, `local_zodi`, and a sky position and proper motion
  (`ra_deg`, `dec_deg`, `pm_east_mas_per_yr`, `pm_north_mas_per_yr`).

```{code-cell} ipython3
scene = Scene.from_classical(
    star,
    planet,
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

The printout is the scene's structure: the star, the shared `dynamics` (an
`orbix.system.System` holding the masses, the orbits and the observer
distance), and the planet group. The slots for a disk and a local zodi are empty.

## Asking the scene questions

Every question about the sky takes times in days from the scene epoch.

```{code-cell} ipython3
times = jnp.linspace(0.0, 365.25, 5)
print("positions (east, north) [arcsec]:\n", scene.positions(times)[:, 0])
print("contrast at 550 nm:", scene.contrasts(550.0, times)[0])
```

The scene combined the orbit from `dynamics` with the planet's physical model:
it solved the orbit, found the phase angle and the star-planet distance at each
time, and passed them to the model. {func}`skyscapes.viz.plot_system` draws the
same orbit on the sky.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.6, 4.6), layout="constrained")
viz.plot_system(scene, 0.0, ax=ax, track_time_d=jnp.linspace(0.0, 365.25, 200))
plt.show()
```

## Light from the sky itself

The telescope also sees the zodiacal light of our own solar system, and the
coronagraph has to find the planet against it. {class}`skyscapes.AYOZodi` is a
fixed surface brightness, 22 AB magnitudes per square arcsecond at 550 nm by
default, with a wavelength dependence. Every part of the scene is an `equinox`
module, so `eqx.tree_at` returns a new scene with one piece swapped and the rest
untouched.

```{code-cell} ipython3
import equinox as eqx

zodi = AYOZodi(surface_brightness_mag_arcsec2=22.0)
scene = eqx.tree_at(lambda s: s.local_zodi, scene, zodi, is_leaf=lambda x: x is None)

radiance = scene.local_zodi.photon_radiance(550.0, scene.sky_frame, 0.0)
print("zodi radiance [ph/s/m^2/nm/sr]:", radiance)
```

The radiance is per steradian. To compare it with the planet, take the zodi in a
patch of sky one diffraction width across, $\lambda/D$ for a 6 m aperture at
550 nm, and the planet's flux at the same time.

```{code-cell} ipython3
import numpy as np

width_arcsec = np.degrees(550e-9 / 6.0) * 3600
patch_sr = (width_arcsec / 206265.0) ** 2
zodi_in_patch = radiance * patch_sr
planet_flux = scene.planet_flux_densities(550.0, times)[0]
print(f"patch width: {width_arcsec:.3f} arcsec")
print("zodi in the patch:", zodi_in_patch)
print("planet over the year:", planet_flux)
```

The planet is brighter than the zodi in its patch by less than a factor of ten at
best, and at its faintest phase it falls below it. A coronagraph removes the starlight but
not the zodi, which is why the zodi is a scene component. Swapping `AYOZodi` for
{class}`skyscapes.LeinertZodi` changes the model and needs a sky position; see
[add zodiacal light and a sky position](../how-to/add_zodi_and_sky_position.md).

## What you built

- A star, a planet with a physical model, and a scene that places them on an orbit.
- The scene answers questions about positions and contrasts at any times, in days
  from its epoch.
- Every piece is replaceable without rebuilding the others.

## Where to go next

- [A planetary system over an observing season](system_through_time.md) follows
  this system through a year: sky positions, phase angle and contrast against
  time.
- [Source models](../explanation/source_models.md) describes every kind of star,
  planet, disk and zodi.
- [Physical models](../explanation/physical_models.md) describes how a planet's
  light is computed, from a Lambert sphere to radiative transfer.
