---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Build a scene, one piece at a time

Before a telescope can look for a planet, someone has to say what is there to see: how
bright the star is, where the planet is and how much of it is lit, and what the sky
itself adds. A {class}`skyscapes.Scene` is the object that holds all of it around one
star. Let's build one from nothing: a Sun-like star 10 pc away, an Earth-like planet at
1 AU, and the zodiacal light the observer looks through. Each step adds one piece and
prints it, so the structure of the scene is visible before the scene exists.

Run `pip install 'skyscapes[viz]'` to install the plotting dependencies. The first
cell uses `eyepiece.style.SourceStyles` to choose a style for the planet. The
`styles` dictionary gives each body a consistent colour across plots.

```{code-cell} ipython3
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from hwoutils.constants import AU2m, Mearth2kg, Msun2kg, Rearth2m, nm2m, rad2arcsec
from hwoutils.conversions import jy_to_photons_per_nm_per_m2

from skyscapes import AYOZodi, Scene, viz
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
planet_styles = ep.style.SourceStyles(["Earth-like"])
styles = {"star": {"color": ep.style.role("star")}, "Earth-like": planet_styles["Earth-like"]}  # one color per body
```

## A star

{class}`skyscapes.scene.BlackbodyStar` is a star defined by two numbers, an effective
temperature and a radius. Every star in skyscapes answers the same question: how many
photons per second per square metre per nanometre arrive at the observer, given a
wavelength, a time and a distance.

```{code-cell} ipython3
star = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)
print(star)
flux = star.photon_flux_density(wavelength_nm=550.0, time_d=0.0, dist_pc=10.0)
print(f"photon flux density at 550 nm, 10 pc: {float(flux):.3e} ph/s/m^2/nm")
```

Estimate that number. The Sun seen from 10 pc has an apparent V magnitude of 4.83,
because that is what absolute magnitude means. A star of magnitude zero delivers about
$10^8$ photons per second per square metre per nanometre in V, and each magnitude
dims it by a factor $10^{-0.4}$.

```{code-cell} ipython3
zero_magnitude = jy_to_photons_per_nm_per_m2(3636.0, 550.0)  # Vega, Johnson V
print(f"zero-magnitude flux: {zero_magnitude:.2e}")
print(f"estimate for V = 4.83: {zero_magnitude * 10 ** (-0.4 * 4.83):.2e}")
```

The estimate and the blackbody agree to a few percent. The curve below is the star's
whole spectrum from 400 to 900 nm, with the 550 nm value printed above as a dot and
the magnitude estimate as a cross.

```{code-cell} ipython3
wavelength = jnp.linspace(400.0, 900.0, 300)
spectrum = star.photon_flux_density(wavelength_nm=wavelength, time_d=0.0, dist_pc=10.0)

fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
ax.plot(wavelength, spectrum / 1e6, color=styles["star"]["color"])
ax.plot(550.0, float(flux) / 1e6, "o", color=styles["star"]["color"], label="blackbody")
ax.plot(550.0, zero_magnitude * 10 ** (-0.4 * 4.83) / 1e6, "x", color="k", label="from V = 4.83")
ax.set_ylim(0.0, 1.4)
ax.set_xlabel("Wavelength [nm]")
ax.set_ylabel("Photon flux density\n" r"[$10^6$ ph s$^{-1}$ m$^{-2}$ nm$^{-1}$]")
ax.legend(frameon=False, loc="lower right")
plt.show()
```

The star owns its spectrum and nothing else. How far away it is belongs to the scene,
which hands the distance to the star: the flux falls as the inverse square, and the dot
marks 10 pc.

```{code-cell} ipython3
distance_pc = jnp.logspace(0.0, 2.0, 50)
by_distance = star.photon_flux_density(wavelength_nm=550.0, time_d=0.0, dist_pc=distance_pc)

fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
ax.loglog(distance_pc, by_distance, color=styles["star"]["color"])
ax.plot(10.0, float(flux), "o", color="k")
ax.set_xlabel("Distance [pc]")
ax.set_ylabel("Photon flux density at 550 nm\n" r"[ph s$^{-1}$ m$^{-2}$ nm$^{-1}$]")
plt.show()
```

Where the star sits on the sky belongs to the scene too.

## A physical model for the planet

A planet's brightness comes from a physical model: a rule that turns geometry into
light. The simplest is a Lambert sphere with one geometric albedo, and 0.3 is close to
the Earth's. Its contrast is the planet's flux divided by the star's flux, and the
rule needs two geometric inputs, the planet's distance from the star and the phase
angle $\beta$. The phase angle is defined and drawn on the
[orbix conventions page](https://orbix.readthedocs.io/en/latest/explanation/conventions.html).

Start with one instance. Full phase is when the planet is behind the star and fully
lit. A flat white disk of the planet's size would then be $(R/a)^2$ times as bright as
the star, and the geometric albedo $A_g$ is the planet's brightness over that of this
disk. So the contrast is $A_g (R/a)^2$. For an Earth-like planet at 1 AU:

```{code-cell} ipython3
full_phase = 0.3 * (Rearth2m / AU2m) ** 2
print(f"contrast at full phase: {full_phase:.2e}")
```

At other phase angles the lit fraction changes. The general statement is

$$
C(\beta) = A_g \left(\frac{R}{a}\right)^2 \Phi(\beta),
\qquad
\Phi(\beta) = \frac{\sin\beta + (\pi - \beta)\cos\beta}{\pi},
$$

where $\Phi$ is the Lambert phase function, one at $\beta = 0$ and zero at 180 degrees:
the brightness at a phase angle over that at full phase. Now ask the library for the
whole curve, for two albedos. A physical model's
`contrast` method is the phase-only question: a phase angle, a distance and a
wavelength in, a contrast out. The scene asks the time-aware `contrast_at_time`, which
the [physical models](../explanation/physical_models.md) page covers.

Phase and distance have shape `(K, T)` for `K` planets and `T` times. Here we
sample 181 phases in place of times. `[None, :]` adds a leading axis for one
planet. `jnp.ones(1)` gives one radius per planet in Earth radii.

```{code-cell} ipython3
beta = jnp.linspace(0.0, jnp.pi, 181)[None, :]


def lambert_contrast(albedo):
    model = LambertianPhysicalModel(Ag=jnp.array([albedo]))
    return model, model.contrast(
        phase_angle_rad=beta,
        star_planet_distance_AU=jnp.ones_like(beta),
        wavelength_nm=550.0,
        Rp_Rearth=jnp.ones(1),
    )


model, contrast = lambert_contrast(0.3)
_, contrast_bright = lambert_contrast(0.6)

fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
color = styles["Earth-like"]["color"]
ax.plot(jnp.rad2deg(beta[0]), contrast[0] / 1e-10, color=color, label=r"$A_g = 0.3$")
ax.plot(jnp.rad2deg(beta[0]), contrast_bright[0] / 1e-10, "--", color=color, label=r"$A_g = 0.6$")
ax.plot(0.0, full_phase / 1e-10, "o", color=color, label=r"$A_g (R/a)^2$, full phase")
ax.set_xlabel("Phase angle [deg]")
ax.set_ylabel(r"Contrast at 1 AU [$10^{-10}$]")
ax.legend(frameon=False)
plt.show()
print(f"peak of the first curve: {float(contrast.max()):.2e}")
```

The model holds only its own parameters (`Ag`); the planet radius and the geometry are
handed to it when a contrast is asked for.

The library implements the formula above, so agreeing with the formula would prove
little. A different route to the same curve is to build the phase function from the
geometry. Treat the planet as a sphere of small Lambert patches. Each patch returns
light in proportion to the cosine of the angle between its normal and the starlight, and
to the cosine of the angle between its normal and the direction to the observer, and only
patches that are both lit and visible count. Summing over the sphere and dividing by
the sum at full phase gives the phase function with no formula in it.

```{code-cell} ipython3
def phase_by_integration(beta, n=200):
    polar = (jnp.arange(n) + 0.5) * jnp.pi / n
    azimuth = (jnp.arange(2 * n) + 0.5) * jnp.pi / n
    pol, az = jnp.meshgrid(polar, azimuth, indexing="ij")
    normal = jnp.stack(
        [jnp.sin(pol) * jnp.cos(az), jnp.sin(pol) * jnp.sin(az), jnp.cos(pol)]
    )
    area = jnp.sin(pol) * (jnp.pi / n) ** 2
    toward_star = jnp.array([0.0, 0.0, 1.0])

    def reflected(b):
        toward_observer = jnp.array([jnp.sin(b), 0.0, jnp.cos(b)])
        lit = jnp.clip(jnp.tensordot(toward_star, normal, axes=1), 0.0)
        seen = jnp.clip(jnp.tensordot(toward_observer, normal, axes=1), 0.0)
        return jnp.sum(lit * seen * area)

    return jax.vmap(reflected)(beta) / reflected(0.0)


from_geometry = 0.3 * (Rearth2m / AU2m) ** 2 * phase_by_integration(beta[0])
print("largest difference, in units of the peak:",
      float(jnp.max(jnp.abs(from_geometry - contrast[0])) / contrast.max()))
```

The two routes agree to a few millionths of the peak, which is the accuracy of the
sum over patches.

## A planet

{class}`skyscapes.scene.Planet` pairs a radius with a physical model. Its fields are
arrays of length $K$, one entry per planet, so a single `Planet` can carry several
planets that share one kind of physical model.

```{code-cell} ipython3
planet = Planet(Rp_Rearth=jnp.array([1.0]), physical_model=model)
print(planet)
```

The planet still has no orbit. Orbits, masses and the distance to the observer live
together in the scene, because they have to be consistent with one another.

## The scene

{meth}`skyscapes.Scene.from_classical` assembles the pieces. Its inputs are:

- the `star` and the `planet` (or a sequence of `Planet` objects),
- `star_mass_Msun` and `planet_mass_Msun` in solar masses and `dist_pc` in parsecs.
  Earth has mass `3.0e-6` and Jupiter `9.5e-4` in these units. The constructor
  rejects an active planet mass above 0.5 when the masses are concrete.
- the orbital elements of each planet, `a_AU`, `e`, `i_rad`, `W_rad`, `w_rad` and
  `M0_rad`, in the conventions of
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
`orbix.system.System` holding the masses, the orbits and the observer distance), and
the planet group. The slots for a disk and a local zodi are empty.

## Asking the scene questions

Every question about the sky takes times in days from the scene epoch.
The default `Epoch()` marks an unspecified date. It is enough for elapsed times
but precedes 17 November 1858, the earliest date `LeinertZodi` accepts.

```{code-cell} ipython3
times = jnp.linspace(0.0, 365.25, 5)
print("east offset [arcsec]: ", scene.positions(times)[0, 0])
print("north offset [arcsec]:", scene.positions(times)[1, 0])
print("contrast at 550 nm:   ", scene.contrasts(550.0, times)[0])
```

The first row of positions is east and the second is north. At time zero the east
offset is zero and the north offset is positive, so the planet starts due north of the
star, at its ascending node. Here it crosses the sky plane moving away from the
observer. {func}`skyscapes.viz.plot_system` draws the same orbit on
the sky, with the five printed epochs marked and numbered by day.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.6, 4.6), layout="constrained")
viz.plot_system(
    scene, 0.0, ax=ax, track_time_d=jnp.linspace(0.0, 365.25, 200),
    styles=styles, planet_labels=["Earth-like"],
)
epoch_xy = scene.positions(times)[:, 0]
ax.plot(*epoch_xy, "o", ms=4, color="k", zorder=4)
for k, (day, east, north) in enumerate(zip(times[:-1], *epoch_xy[:, :-1])):
    text = "0 and 365 d" if k == 0 else f"{float(day):.0f} d"
    shift = (-10, 2) if k == 0 else (5, 4)
    ax.annotate(
        text, (east, north), xytext=shift, textcoords="offset points", fontsize=8,
        ha="right" if k == 0 else "left",
    )
ax.set_xlabel("East offset [arcsec]")
ax.set_ylabel("North offset [arcsec]")
plt.show()
```

## What the scene did for you

The scene combined the orbit from `dynamics` with the planet's physical model. The
steps can be taken by hand. Solve the orbit to get the ephemeris, read the phase angle
and the star-planet distance from it, and hand them to the model.

```{code-cell} ipython3
ephemeris = scene.ephemeris(times)
index = ephemeris.scene_planet_indices  # which bodies in the ephemeris are planets
phase = ephemeris.phase_angle_rad(index, 0)  # body 0, the star, is the reference
distance_AU = ephemeris.distance_AU(index, 0)
by_hand = model.contrast(
    phase_angle_rad=phase,
    star_planet_distance_AU=distance_AU,
    wavelength_nm=550.0,
    Rp_Rearth=planet.Rp_Rearth,
)
print("phase angle [deg]:", jnp.rad2deg(phase[0]))
print("star-planet distance [AU]:", distance_AU[0])
print("largest difference from the scene:", float(jnp.max(jnp.abs(by_hand - scene.contrasts(550.0, times)))))
```

The three quantities the model needs, over a dense year with the five printed epochs
marked, show the chain: the orbit supplies the first two, and the model turns them into
the third.

```{code-cell} ipython3
dense = jnp.linspace(0.0, 365.25, 150)
dense_eph = scene.ephemeris(dense)
dense_index = dense_eph.scene_planet_indices
series = [
    ("Phase angle [deg]", jnp.rad2deg(dense_eph.phase_angle_rad(dense_index, 0))[0], jnp.rad2deg(phase[0])),
    ("Star-planet distance [AU]", dense_eph.distance_AU(dense_index, 0)[0], distance_AU[0]),
    ("Contrast at 550 nm [$10^{-10}$]", scene.contrasts(550.0, dense)[0] / 1e-10, by_hand[0] / 1e-10),
]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), layout="constrained")
for ax, (label, curve, points) in zip(axes, series):
    ax.plot(dense, curve, color=color)
    ax.plot(times, points, "o", ms=4, color="k")
    ax.set_xlabel("Time [d]")
    ax.set_ylabel(label)
plt.show()
```

The ephemeris lists every body, the star first, so `scene_planet_indices` picks out the
planets and the second argument to `phase_angle_rad` and `distance_AU` names the
reference body, here the star. The difference is zero, because this is the route the
scene itself takes. That is all a scene's contrast is: the orbit supplies the
geometry and the model supplies the light.

## Swap one piece

The telescope also sees the zodiacal light of our own solar system, and the
coronagraph has to find the planet against it. Adding it shows the other useful
property of a scene. Every part of the scene is an `equinox` module, so `eqx.tree_at`
returns a new scene with one piece swapped and the rest untouched.
The empty `local_zodi` slot is `None`. By default it has no leaves in a JAX tree.
`is_leaf=lambda x: x is None` lets `tree_at` select and replace that slot.

```{code-cell} ipython3
import equinox as eqx

zodi = AYOZodi(surface_brightness_mag_arcsec2=23.0)
scene = eqx.tree_at(lambda s: s.local_zodi, scene, zodi, is_leaf=lambda x: x is None)
print(scene.local_zodi)
```

## Light from the sky itself

{class}`skyscapes.AYOZodi` is a fixed surface brightness with a wavelength dependence.
The default is 23 AB magnitudes per square arcsecond at 550 nm, about what a typical
nearby star has behind it when it is well placed. Stark et al. (2014) use that value in
AYO (Altruistic Yield Optimization), the exoplanet yield code whose sky convention this
class follows. In the ecliptic, 90 degrees from the Sun, the sky is a magnitude
brighter. A different sky is a different number, and the
[local zodi geometry](../explanation/local_zodi_geometry.md) page shows how it changes
with the sightline.

```{code-cell} ipython3
radiance = scene.local_zodi.photon_radiance(550.0, scene.sky_frame, 0.0)
print("zodi radiance [ph/s/m^2/nm/sr]:", radiance)
```

The printed radiance follows from the magnitude. An AB magnitude of 23 is a flux density
of 3631 Jy times $10^{-0.4 \cdot 23}$ per square arcsecond. A steradian holds
`rad2arcsec` squared square arcseconds, and the conversion to photons divides by the
photon energy.

```{code-cell} ipython3
per_arcsec2_jy = 3631.0 * 10 ** (-0.4 * 23.0)
estimate = jy_to_photons_per_nm_per_m2(per_arcsec2_jy * rad2arcsec**2, 550.0)
print(f"from the magnitude: {estimate:.3e} ph/s/m^2/nm/sr")
```

The radiance is per steradian, a brightness of the sky, and a planet is a point. To
compare the two, the sky has to be turned into a flux.

## Planet against zodi

A telescope cannot isolate a point source more finely than its diffraction limit, so
the zodi that competes with the planet is the zodi inside a patch about one diffraction
width, $\lambda/D$, across. Take a 6 m aperture, the scale of the large telescopes that
HWO studies, and 550 nm. The patch width in arcseconds is $\lambda/D$ in radians times
the number of arcseconds in a radian, and the patch is a square of that side.

```{code-cell} ipython3
width_rad = 550.0 * nm2m / 6.0
patch_sr = width_rad**2
zodi_in_patch = radiance * patch_sr
planet_flux = scene.planet_flux_densities(550.0, times)[0]
print(f"patch width: {width_rad * rad2arcsec:.3f} arcsec")
print("zodi in the patch:", zodi_in_patch)
print("planet over the year:", planet_flux)
print("planet over zodi:", planet_flux / zodi_in_patch)
```

The patch is the area the zodi is collected over, so the zodi it holds falls as the inverse
square of the aperture diameter; the dot marks the 6 m telescope used here.

```{code-cell} ipython3
aperture_m = jnp.linspace(2.0, 12.0, 60)
fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
ax.semilogy(aperture_m, radiance * (550.0 * nm2m / aperture_m) ** 2, color="gray")
ax.plot(6.0, float(zodi_in_patch), "o", color="k")
ax.set_xlabel("Aperture diameter [m]")
ax.set_ylabel("Zodi in the patch\n" r"[ph s$^{-1}$ m$^{-2}$ nm$^{-1}$]")
plt.show()
```

The last line is the ratio of the planet to the zodi, at each time. The dense year
below shows the planet's flux against the zodi in the patch.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
ax.semilogy(dense, scene.planet_flux_densities(550.0, dense)[0], color=color, label="planet")
ax.axhline(float(zodi_in_patch), ls="--", color="gray", label="zodi in the patch")
ax.set_xlabel("Time [d]")
ax.set_ylabel("Photon flux density\n" r"[ph s$^{-1}$ m$^{-2}$ nm$^{-1}$]")
ax.legend(frameon=False)
plt.show()
```

The planet rises to 24 times the zodi near its brightest phase and falls below it at
the faintest. A coronagraph removes the starlight
but not the zodi, which is why the zodi is a scene component. Swapping `AYOZodi` for
{class}`skyscapes.LeinertZodi` requires a sky position and a date. Give `ra_deg`,
`dec_deg` and `epoch=Epoch(jd)` to `Scene.from_classical`. Import `Epoch` from
`hwoutils.epoch` and supply the Julian date as `jd`. See
[add zodiacal light and a sky position](../how-to/add_zodi_and_sky_position.md).

## What you built

- A star, a planet with a physical model, and a scene that places them on an orbit.
- The scene answers questions about positions and contrasts at any times, in days from
  its epoch, and each answer can be rebuilt from the orbit and the model by hand.
- Every piece is replaceable without rebuilding the others, as the zodi swap showed.
- Headline numbers checked against estimates: the star's flux from its magnitude, the
  contrast from $A_g (R/a)^2$.

## Where to go next

- [A planetary system over an observing season](system_through_time.md) follows this
  system through a year: sky positions, phase angle and contrast against time.
- [Source models](../explanation/source_models.md) describes every kind of star,
  planet, disk and zodi.
- [Physical models](../explanation/physical_models.md) describes how a planet's light
  is computed, from a Lambert sphere to radiative transfer.
