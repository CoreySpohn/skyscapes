---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# A planetary system over an observing season

A telescope does not see a planet once. It sees it again and again over a season, and
each visit finds the planet at a different place on the sky, at a different phase, and
so at a different brightness. Some of those visits are not possible at all, because
the Sun is too close to the line of sight. Let's build a Sun-like star at 10 pc with an
Earth-like planet at 1 AU, place it in a {class}`skyscapes.Scene`, and ask three
things of it over a year: where is the planet, how bright is it, and on which days can
the telescope look?

The orbit itself belongs to [orbix](https://orbix.readthedocs.io), whose
[frame and angle conventions](https://orbix.readthedocs.io/en/latest/explanation/conventions.html)
apply unchanged below. This page adds what skyscapes owns, the light.

```{code-cell} ipython3
import equinox as eqx
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from hwoutils.constants import Mearth2kg, Msun2kg
from hwoutils.conversions import contrast_to_delta_mag
from hwoutils.epoch import Epoch

from skyscapes import Scene, viz
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
```

## The Earth-like planet

The star is a solar blackbody. The planet is a one-Earth-radius Lambert sphere with
geometric albedo 0.3 (close to the Earth's), on the Earth's nearly circular orbit,
tilted 60 degrees from face-on. The tilt is a middling one: it gives a visible phase
swing without hiding the orbit edge-on. Every orbital angle other than the inclination
is zero, so the planet starts at its ascending node, where it crosses the sky plane.

One more choice is needed for the last section of the page. The scene is placed on
the sky at a right ascension of 180 degrees and a declination of zero, close to the
ecliptic, and its epoch is the first day of 2030. The position and the epoch let the
observatory work out where the Sun is.

```{code-cell} ipython3
epoch = Epoch(2462502.5)  # 2030-01-01; time_d counts days from here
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
    epoch=epoch,
    ra_deg=180.0,
    dec_deg=0.0,
)
print(scene)
```

The printout lists the star, the shared `dynamics` (the `orbix.system.System` that
holds the masses, the orbit and the distance to the observer) and the planet group.
The zodi and disk slots are empty because this page does not need them.

## Where the planet is on the sky

An observing season is a set of times, in days from the scene epoch. Let's take one
every five days for a year.

```{code-cell} ipython3
times = jnp.arange(0.0, 365.25, 5.0)
xy = scene.positions(times)
print(xy.shape)
print("first position (east, north) [arcsec]:", xy[:, 0, 0])
```

{meth}`skyscapes.Scene.positions` returns the planet's offset from the star as
`(east, north)` in arcsec: the first axis is east then north, the second is the
planet, the third is time. At time zero the planet is at its ascending node and the
printout puts it due north of the star, with no east offset. It then moves through east
(on the left of the sky) and south, so it circles the star counterclockwise as
drawn. The orbit seen on the sky is an ellipse, because the planet's circle is tilted.
Each dot below is one observing epoch, colored by its time.

```{code-cell} ipython3
planet_styles = ep.style.SourceStyles(["Earth-like"])
styles = {"star": {"color": ep.style.role("star")}, "Earth-like": planet_styles["Earth-like"]}

fig, ax = plt.subplots(figsize=(4.4, 4.2), layout="constrained")
viz.plot_system(
    scene, 0.0, ax=ax, track_time_d=times, styles=styles, planet_labels=["Earth-like"]
)
ax.set_xlim(0.09, -0.09)
ax.set_ylim(-0.13, 0.13)
dots = ax.scatter(*xy[:, 0], c=times, s=14, zorder=3)
fig.colorbar(dots, ax=ax, label="Time [d]")
ax.set_xlabel("East offset [arcsec]")
ax.set_ylabel("North offset [arcsec]")
plt.show()
```

## How far from the star, and at what angle

Two numbers locate the planet for a coronagraph. The angular separation is its
distance from the star on the sky. The position angle is the direction of that
offset, measured from north through east as the
[orbix conventions page](https://orbix.readthedocs.io/en/latest/explanation/conventions.html)
defines it.

Before computing either, estimate the separation. One AU seen from 10 pc spans
$1/10$ arcsec. The orbit is tilted by 60 degrees, so its short axis on the sky is
shortened by $\cos 60^\circ = 0.5$ and the planet should range between about 0.05 and
0.1 arcsec.

```{code-cell} ipython3
separation, contrast, valid = scene.separation_contrast(times, wavelength_nm=550.0)
assert valid.all()
position_angle = scene.position_angles(times)

a_AU, dist_pc = 1.0, 10.0
print(f"one AU at {dist_pc:.0f} pc: {a_AU / dist_pc:.3f} arcsec")
print(f"estimated range: {a_AU / dist_pc * jnp.cos(jnp.deg2rad(60.0)):.3f}"
      f" to {a_AU / dist_pc:.3f} arcsec")
print(f"simulated range: {separation.min():.3f} to {separation.max():.3f} arcsec")
```

The simulated range matches. The two quantities over the year, with the estimated range
dashed:

```{code-cell} ipython3
fig, axes = plt.subplots(2, 1, figsize=(6, 5), sharex=True, layout="constrained")
axes[0].plot(times, separation[0] * 1e3)
axes[0].axhline(a_AU / dist_pc * jnp.cos(jnp.deg2rad(60.0)) * 1e3, ls="--", color="gray", label="estimated range")
axes[0].axhline(a_AU / dist_pc * 1e3, ls="--", color="gray")
axes[0].set_ylim(40, 118)
axes[0].legend(frameon=False, loc="upper center")
axes[0].set_ylabel("Separation [mas]")
axes[1].plot(times, position_angle[0])
axes[1].set_ylabel("Position angle [deg]")
axes[1].set_xlabel("Time [d]")
plt.show()
```

The separation oscillates twice per orbit, because the planet crosses the short axis
of the ellipse twice. The position angle turns once through 360 degrees, because the
planet goes once around the star. The second return value of
{meth}`skyscapes.Scene.separation_contrast` is the planet-to-star flux ratio at
the chosen wavelength. The third distinguishes a dark planet from a padded
slot. Both have zero contrast and only the planet is valid. This orbit stays
partly illuminated, so we can convert its positive contrast to a magnitude
difference with $\Delta\mathrm{mag} = -2.5\log_{10}(\mathrm{contrast})$.

## The phase angle sets the brightness

The planet shines by reflected starlight, so how much of its lit face the observer
sees decides its flux. The phase angle $\beta$ measures that. It is the star, planet,
observer angle, defined and drawn on the
[orbix conventions page](https://orbix.readthedocs.io/en/latest/explanation/conventions.html),
and it is zero when the planet is behind the star and fully lit.

It comes from the ephemeris, the orbit solved at the requested times. The ephemeris
numbers its bodies with the star as body 0, so the planet is body 1. A scene with
several planets keeps them in the order they were given, and `scene_planet_indices`
maps the scene's planets to their body numbers.

```{code-cell} ipython3
ephemeris = scene.ephemeris(times)
index = ephemeris.scene_planet_indices
print("bodies on the ephemeris: star = 0, planets =", index)
print("position array (body, time, xyz) [AU]:", ephemeris.position_AU.shape)
```

`phase_angle_rad(target, reference)` returns the reference, target, observer angle,
zero when the target is behind the reference. The reference is the second argument and
defaults to the star, so `phase_angle_rad(index, 0)` is the star, planet, observer
phase angle of each planet.

```{code-cell} ipython3
phase = jnp.rad2deg(ephemeris.phase_angle_rad(index, 0))
print("phase angle at time zero [deg]:", float(phase[0, 0]))
```

For a nearly circular orbit the phase angle swings between 90 degrees minus the
inclination and 90 degrees plus it. A face-on orbit would hold it at 90 degrees, and an
edge-on one would sweep it through the full range from 0 to 180. Check the bound against
the curve.

```{code-cell} ipython3
print(f"bound: {90 - 60:.0f} to {90 + 60:.0f} degrees")
print(f"simulated: {phase.min():.1f} to {phase.max():.1f} degrees")
```

The curve over the year, with the bound as the pair of dashed lines, touches both.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
ax.axhline(90 - 60, ls="--", color="gray", label=r"$90^\circ \pm i$")
ax.axhline(90 + 60, ls="--", color="gray")
ax.plot(times, phase[0], color=styles["Earth-like"]["color"])
ax.set_xlabel("Time [d]")
ax.set_ylabel("Phase angle [deg]")
ax.legend(frameon=False, loc="upper right")
plt.show()
```

## Contrast over the season

Now the physical model does its job. {meth}`skyscapes.Scene.contrasts` takes the phase
angle and the star-planet distance from the orbit, hands them to each planet's model,
and returns the planet-to-star flux ratio. Before reading the result, estimate its
size. A Lambert sphere of radius $R$ at distance $a$ from its star has contrast

$$
C = A_g \left(\frac{R}{a}\right)^2 \Phi(\beta),
\qquad
\Phi(\beta) = \frac{\sin\beta + (\pi - \beta)\cos\beta}{\pi},
$$

where $A_g$ is the geometric albedo and $\Phi$ the Lambert phase function, equal to
one at $\beta = 0$ and falling to zero at 180 degrees. The factor $A_g (R/a)^2$ is
the contrast at full phase. Let's compute it, and the contrast at the extremes of
the phase range, from this formula alone.

```{code-cell} ipython3
from hwoutils.constants import AU2m, Rearth2m


def lambert_phase(beta):
    return (jnp.sin(beta) + (jnp.pi - beta) * jnp.cos(beta)) / jnp.pi


full_phase = 0.3 * (Rearth2m / AU2m) ** 2
print(f"contrast at full phase: {full_phase:.2e}")
for beta_deg in (30.0, 150.0):
    estimate = full_phase * lambert_phase(jnp.deg2rad(beta_deg))
    print(f"estimate at beta = {beta_deg:.0f} deg: {estimate:.2e}")
```

The estimates sit on the Lambert curve, which is the full-phase contrast scaled by
$\Phi(\beta)$.

```{code-cell} ipython3
beta_curve = jnp.linspace(0.0, jnp.pi, 181)
fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
color = styles["Earth-like"]["color"]
ax.plot(jnp.rad2deg(beta_curve), full_phase * lambert_phase(beta_curve) / 1e-10, color=color)
for beta_deg in (30.0, 150.0):
    estimate = full_phase * lambert_phase(jnp.deg2rad(beta_deg))
    ax.plot(beta_deg, estimate / 1e-10, "o", color="k")
ax.plot(0.0, full_phase / 1e-10, "o", color="k")
ax.set_xlabel("Phase angle [deg]")
ax.set_ylabel(r"Contrast at 1 AU [$10^{-10}$]")
plt.show()
```

The scene's contrast should land close to these, up to the 3.4 percent change in
contrast that the 1.7 percent change in distance causes over the eccentric orbit, since
contrast goes as the inverse square of the distance.

```{code-cell} ipython3
print(f"scene contrast, maximum {contrast.max():.2e}, minimum {contrast.min():.2e}")
print(f"peak magnitude difference: {contrast_to_delta_mag(contrast.max()):.1f} mag")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
axes[0].semilogy(times, contrast[0], color=styles["Earth-like"]["color"])
axes[0].set_xlabel("Time [d]")
axes[0].set_ylabel("Contrast at 550 nm")
points = axes[1].scatter(separation[0] * 1e3, contrast[0], c=phase[0], s=14)
fig.colorbar(points, ax=axes[1], label="Phase angle [deg]")
axes[1].set_yscale("log")
axes[1].set_xlabel("Separation [mas]")
axes[1].set_ylabel("Contrast at 550 nm")
plt.show()
```

The right panel is the view a coronagraph cares about, contrast against separation,
with each epoch colored by its phase angle. Contrast is not a function of separation
alone. The separation oscillates twice per orbit, so a given separation is reached four
times per orbit: twice with the planet behind the star (phase angle below 90 degrees,
mostly lit and bright) and twice in front of it (a crescent, and faint). Those are the
upper and lower branches of the right panel.

## When can the telescope look?

Every date so far was observable. A telescope at the Sun-Earth L2 point cannot look
within a minimum angle of the Sun, so a planet that is bright on some day may be out
of reach on that day. The observatory half of this question belongs to orbix: its
`orbix.observatory.Spacecraft` combines the L2 halo orbit with the keepout limits and
answers whether a target at a given right ascension and declination is outside the
keepout. The scene already carries the target position and the epoch, so it hands both
over.

```{code-cell} ipython3
from orbix.observatory import L2HaloObserver, Spacecraft

spacecraft = Spacecraft(
    orbit=L2HaloObserver.from_default(),
    sun_keepout_min_deg=45.0,
    sun_keepout_max_deg=180.0,
)
visible = spacecraft.is_observable_at(
    scene.ra_deg, scene.dec_deg, scene.epoch, times
)
print(f"observable on {int(visible.sum())} of {visible.size} epochs")
```

The minimum Sun angle of 45 degrees is a value chosen for the example, and the far
side is unrestricted. Here is the contrast again with the unobservable epochs marked.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
ax.semilogy(times, contrast[0], color=styles["Earth-like"]["color"], label="all epochs")
ax.semilogy(
    times[visible], contrast[0][visible], "o", ms=4,
    color=styles["Earth-like"]["color"], label="observable",
)
ax.semilogy(
    times[~visible], contrast[0][~visible], "x", color="gray", label="in keepout"
)
ax.set_xlabel("Time [d]")
ax.set_ylabel("Contrast at 550 nm")
ax.legend(frameon=False)
plt.show()
```

An observing season is the set of epochs that survive this mask. The planet's phase
follows its own orbit and the keepout follows the Earth's orbit around the Sun, so the
two are independent. Here the blocked days happen to fall near the planet's faintest
phase, which costs little. Change `M0_rad` or the target's right ascension and the
same keepout would take away the brightest days, and a schedule has to land its visits
where both are favorable.

## Planet flux as a photon rate

Contrast is a ratio. What the telescope collects is a photon rate, the planet's flux
density times the collecting area times the bandwidth. Take a 6 m aperture, whose
collecting area is about 28 square metres, and a band 100 nm wide centered on 550 nm.
The planet's flux density is nearly constant across such a band for a Lambert sphere
around a blackbody star, so the monochromatic value times the width is a fair
estimate; [band contrasts](../how-to/band_contrasts.md) does the integral properly.

```{code-cell} ipython3
flux = scene.planet_flux_densities(550.0, times)
area_m2 = jnp.pi * (6.0 / 2) ** 2
rate = flux[0] * area_m2 * 100.0  # photons per second in the band

print(f"collecting area: {area_m2:.1f} m^2")
print(f"brightest: {rate.max():.2f} photons/s, faintest: {rate.min():.3f} photons/s")
print(f"photons in a one-hour exposure at the brightest phase: {rate.max() * 3600:.0f}")
```

The rate over the year, on a logarithmic axis because the phase swing is large:

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
ax.semilogy(times, rate, color=styles["Earth-like"]["color"])
ax.set_xlabel("Time [d]")
ax.set_ylabel("Planet photon rate in the band [ph/s]")
plt.show()
```

A few thousand photons per hour at the brightest phase, and a few percent of that at the
faintest, is the signal a coronagraph and detector have to separate from the
starlight and the zodiacal light. That budget is what the downstream image simulator
and exposure-time calculator need from the scene.

## Adding a second planet

A second, outer planet joins the scene through a second `Planet` entry. Let's add a
planet with Jupiter's radius, 11.2 Earth radii, and a higher albedo, at 5.2 AU. Its
mean anomaly of one radian places it away from the node.

Estimate first. The full-phase contrast is $A_g (R/a)^2$. Against the Earth-like
planet the radius is 11.2 times larger, which raises the contrast by a factor of
$11.2^2$, and the distance is 5.2 times larger, which lowers it by $5.2^2$. With the
higher albedo the net effect is a contrast about eight times the Earth-like peak, and
with the planet this far out the phase barely changes. Its period, from Kepler's
third law with the masses in solar units, is about twelve years, so a one-year season
covers only a short arc.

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
    epoch=epoch,
    ra_deg=180.0,
    dec_deg=0.0,
)
names = ["Earth-like", "Jupiter-like"]
planet_styles = ep.style.SourceStyles(names)
styles = {"star": {"color": ep.style.role("star")}, **{n: planet_styles[n] for n in names}}

jupiter_estimate = 0.5 * (11.2 * Rearth2m / (5.2 * AU2m)) ** 2
period_yr = 5.2**1.5 / (1.0 + 9.5e-4) ** 0.5
contrasts = two_planets.contrasts(550.0, times)
print(f"Jupiter-like full-phase estimate: {jupiter_estimate:.1e}")
print(f"Jupiter-like scene contrast: {contrasts[1].min():.1e} to {contrasts[1].max():.1e}")
print(f"Jupiter-like peak over Earth-like peak: {contrasts[1].max() / contrasts[0].max():.1f}")
print(f"Jupiter-like period: {period_yr:.1f} yr")

fig, axes = plt.subplots(
    1, 2, figsize=(10, 4.0), layout="constrained", gridspec_kw={"width_ratios": [1, 1.3]}
)
viz.plot_system(
    two_planets, 0.0, ax=axes[0], track_time_d=times, styles=styles, planet_labels=names
)
axes[0].set_xlim(0.29, -0.09)
axes[0].set_ylim(-0.14, 0.28)
axes[0].set_xlabel("East offset [arcsec]")
axes[0].set_ylabel("North offset [arcsec]")
for k, name in enumerate(names):
    axes[1].semilogy(times, contrasts[k], color=styles[name]["color"], label=name)
axes[1].set_xlabel("Time [d]")
axes[1].set_ylabel("Contrast at 550 nm")
axes[1].legend()
plt.show()
```

The full-phase estimate is a ceiling. The scene's values sit below it because the
planet is not at full phase over this arc, and the Lambert phase function
is below one there. The Jupiter-like contrast is nearly flat over the year because the planet covers only
a short arc of a twelve-year orbit. Every method keeps the planets on an axis of their
own, in the order they were given to the scene, so `contrasts[1]` is the Jupiter-like
planet.

## What you built

- A scene from a star and a planet, read for positions, separation, position angle,
  phase angle, contrast and photon rate over a season.
- Each headline number checked against an estimate: the separation from $a/d$ and
  $\cos i$, the contrast from $A_g (R/a)^2 \Phi(\beta)$.
- The reason contrast is not a function of separation alone, and the mask that the
  Sun's keepout puts on the season.

## Where to go next

- [Source models](../explanation/source_models.md) and
  [physical models](../explanation/physical_models.md) describe the pieces swapped in
  and out above.
- [Compute band-integrated contrasts](../how-to/band_contrasts.md) replaces the
  monochromatic contrast with a band quantity.
- [Load an ExoVista system](../how-to/load_exovista.md) builds the same kind of scene
  from a simulated file.
