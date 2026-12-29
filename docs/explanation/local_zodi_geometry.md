---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Local zodi and telescope geometry

The zodiacal light a telescope sees depends on where it looks relative to the
Sun, and a coronagraph that has found a planet still has to look through that
light. {class}`skyscapes.LeinertZodi` reads the Leinert et al. (1998) brightness
tables, which are indexed by two angles. The angles, how skyscapes gets them, and a third
angle that is easily confused with them are drawn below. Ecliptic latitude is written $\beta_\mathrm{ecl}$ and the helio-ecliptic
longitude difference $\Delta\lambda_\mathrm{ecl}$ throughout.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.epoch import Epoch
from orbix.observatory import ecliptic_pointing
from orbix.system import SkyFrame

from skyscapes import LeinertZodi, viz

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
```

## The two angles in a picture

Zodiacal light is sunlight scattered by dust spread through the inner solar
system, and the telescope sits inside that cloud. The brightness along a
sightline is the integral over every grain on it, and each grain is lit from the
Sun at its own distance. The sightline is fixed by two angles: its ecliptic
latitude $\beta_\mathrm{ecl}$, and the helio-ecliptic longitude difference
$\Delta\lambda_\mathrm{ecl}$ between the sightline and the Sun.

{func}`skyscapes.viz.plot_local_zodi_geometry` draws both. Seen from the ecliptic
pole, the sightline leaves the observer at $\Delta\lambda_\mathrm{ecl}$ from the Sun
direction. Seen in its own vertical plane, it rises at $\beta_\mathrm{ecl}$. The
panels also print the solar elongation, the angle between the sightline and the direction
of the Sun as the observer sees it on the sky, which is not an input to the table
(a later section returns to it). The side panel prints the latitude as a bare $\beta$ and
the top panel writes the longitude difference as $\Delta\lambda_\odot$. This page writes
them $\beta_\mathrm{ecl}$ and $\Delta\lambda_\mathrm{ecl}$, so that a bare $\beta$ is
only ever a phase angle.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
viz.plot_local_zodi_geometry(30.0, 135.0, ax=axes[0])
viz.plot_local_zodi_geometry(30.0, 135.0, view="side", ax=axes[1])
plt.show()
```

A third angle enters the picture once the sunlight is followed to a grain. The inset
shows one grain on the sightline: the scattering angle $\Theta$ between the sunlight it
receives and the light it sends to the observer. Passing several `grain_distance_AU`
values marks several grains, each with its own sunlight ray, and `show=` keeps only
the parts a figure needs. $\Theta$ is the angle that sets how strongly a grain
scatters toward the observer. The inset also prints $180^\circ - \Theta$ as $\beta$,
the grain's phase angle in the sense of the
[orbix conventions page](https://orbix.readthedocs.io/en/latest/explanation/conventions.html).
Both belong to a single grain. The ecliptic latitude is a property of the whole
sightline instead, $\beta_\mathrm{ecl}$ here and `ecl_lat` in code.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(5.2, 4.4), layout="constrained")
viz.plot_local_zodi_geometry(
    30.0,
    135.0,
    grain_distance_AU=[0.4, 1.0, 1.4],
    show=("orbit", "sun", "observer", "sightline", "grain", "incident", "inset"),
    ax=ax,
)
plt.show()
```

The inset's $\beta$ is the grain's phase angle, and $\Theta$ is the scattering angle that
the [scene geometry page](scene_geometry.md) draws for a disk grain.

## Getting the angles for a sky position

A scene that carries a sky position (`ra_deg`, `dec_deg`) supplies it through
`scene.sky_frame`, and `LeinertZodi.photon_radiance(wavelength_nm, sky_frame,
time_d)` derives both angles itself. A scene without a position raises a
`ValueError`. The Sun's position also requires a date. Pass `epoch=Epoch(jd)`
to `Scene.from_classical`. An epoch before 17 November 1858 is refused.
`time_d` counts days from that epoch.
`AYOZodi` and `PrecomputedZodi` ignore the frame.

The angles come from {func}`orbix.observatory.ecliptic_pointing`, which takes a
right ascension, a declination, the reference epoch and a time in days. It is
the call to use when a figure or a keep-out check needs the angles on their own.

```{code-cell} ipython3
zodi = LeinertZodi()
epoch = Epoch(2461000.5)
frame = SkyFrame(10.0, epoch, ra_deg=100.0, dec_deg=-20.0)

radiance = zodi.photon_radiance(jnp.array([500.0, 600.0]), frame, 120.0)
ecl_lat, helio_lon = ecliptic_pointing(frame.ra_deg, frame.dec_deg, frame.epoch, 120.0)
print("photon radiance [ph/s/m^2/nm/sr]:", radiance)
print("ecliptic latitude, helio-ecliptic longitude [deg]:", ecl_lat, helio_lon)
```

## One target over a year

The ecliptic latitude of a fixed target is nearly constant, because stellar
parallax and the drift of the obliquity are negligible. The helio-ecliptic
longitude is not: it sweeps through every value as the Sun's apparent longitude
goes around the ecliptic once a year. The brightness follows it.

```{code-cell} ipython3
days = jnp.arange(0.0, 365.25, 3.0)
targets = {"on the ecliptic": (90.0, 23.44), "off the ecliptic": (0.0, 60.0)}
latitudes = {}
closest_day = {}

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2), layout="constrained")
for name, (ra, dec) in targets.items():
    sky = SkyFrame(10.0, epoch, ra_deg=ra, dec_deg=dec)
    lat, lon = jax.vmap(lambda d: ecliptic_pointing(sky.ra_deg, sky.dec_deg, sky.epoch, d))(days)
    latitudes[name] = float(lat[0])
    closest_day[name] = float(days[jnp.argmin(jnp.abs(lon))])
    radiance = jax.vmap(lambda d: zodi.photon_radiance(550.0, sky, d))(days) / 1e10
    label = f"{name} (latitude {latitudes[name]:.0f} deg)"
    axes[0].plot(days, jnp.abs(lon), label=label)
    axes[1].plot(days, radiance, label=label)
axes[0].set_xlabel("Time [d]")
axes[0].set_ylabel(r"$|\Delta\lambda_\mathrm{ecl}|$ [deg]")
axes[1].set_xlabel("Time [d]")
axes[1].set_ylabel("Radiance at 550 nm\n" r"[$10^{10}$ ph s$^{-1}$ m$^{-2}$ nm$^{-1}$ sr$^{-1}$]")
fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
plt.show()
print(f"day of the smallest longitude difference, on the ecliptic: {closest_day['on the ecliptic']:.0f}")
```

Both targets reach a longitude difference near zero once a year, but the radiance
curves differ. The target off the ecliptic stays dim and nearly flat all year. The
target on the ecliptic brightens steeply as the Sun approaches, falls into a dip at
the day the printout gives (the closest approach in the left panel), and rises to a
second peak on the far side, so the curve has two maxima with a notch between them.

The notch is not real. Close to the Sun the Leinert table has no values, and the
`zodi` library fills each empty cell with the value at the nearest latitude that has
one, up to 15 degrees off the ecliptic, where the light is weaker. So the curve falls
within 15 degrees of the Sun, where the real light goes on rising. Only the ecliptic
target gets close enough to the Sun on the sky to reach those cells. At the other target the Sun
always passes to one side, at an angular distance set by the latitude, which is why
the longitude difference alone is not the angle between the Sun and the target.

## The solar elongation is not the Leinert input

The angular distance between the Sun and the target as the observer sees it, the
solar elongation, is what a telescope's keep-out logic wants. It is not the
Leinert input. On the ecliptic the elongation and the longitude difference are
the same angle. Away from the ecliptic they differ, because the elongation is the
great-circle distance and obeys
$\cos\epsilon = \cos\beta_\mathrm{ecl}\cos\Delta\lambda_\mathrm{ecl}$.

```{code-cell} ipython3
print("RA  Dec   ecl_lat  longitude  elongation")
for ra, dec in [(0.0, 0.0), (90.0, 23.44), (0.0, 60.0), (0.0, 80.0)]:
    sky = SkyFrame(10.0, epoch, ra_deg=ra, dec_deg=dec)
    lat, lon = (float(x) for x in ecliptic_pointing(sky.ra_deg, sky.dec_deg, sky.epoch, 120.0))
    elongation = np.degrees(np.arccos(np.cos(np.radians(lat)) * np.cos(np.radians(lon))))
    print(f"{ra:4.0f} {dec:5.1f} {lat:8.1f} {abs(lon):10.1f} {elongation:10.1f}")
```

The two columns agree at zero latitude and drift apart as the latitude grows.
Feeding the elongation into the Leinert lookup at high latitude returns the wrong
brightness. The keyword `helioecliptic_longitude_deg` names the longitude
difference and nothing else, so a call site cannot mix them up.

## Placing targets on the ecliptic

The ecliptic is tilted by 23.44 degrees from the celestial equator, so a target at
declination zero is generally off the ecliptic, and targets spaced equally in right
ascension do not have brightness peaks 90 days apart. The ecliptic latitude shows which
targets are on the plane.

```{code-cell} ipython3
for ra, dec in [(0.0, 0.0), (90.0, 0.0), (90.0, 23.44), (180.0, 0.0), (270.0, -23.44)]:
    sky = SkyFrame(10.0, epoch, ra_deg=ra, dec_deg=dec)
    lat, _ = ecliptic_pointing(sky.ra_deg, sky.dec_deg, sky.epoch, 0.0)
    print(f"RA {ra:5.1f}  Dec {dec:6.2f}  ecliptic latitude {float(lat):6.2f}")
```

To put all four targets on the ecliptic, use declination 0 degrees at right
ascensions 0 and 180 degrees, +23.44 degrees at 90 and -23.44 degrees at 270.

## Near the Sun

The cells that the `zodi` library fills close to the Sun are too dim, which gave the
notch in the ecliptic curve above. So
whether a target can be observed is a question for the telescope's keep-out
geometry, not for the zodi model; the orbix
[observatory page](https://orbix.readthedocs.io/en/latest/how-to/observatory.html)
covers that check.

## Further reading

- {func}`orbix.observatory.ecliptic_pointing` and
  {class}`orbix.observatory.L2HaloObserver` document the geometry used here.
- The coronagraphoto page
  [Exposure times through a year](https://coronagraphoto.readthedocs.io/en/latest/how-to/exposure_times_for_a_scene.html)
  follows the local sky of one star through its dates.
- [Leinert et al. 1998](https://ui.adsabs.harvard.edu/abs/1998A%26AS..127....1L/abstract)
  contains the tabulation.

## Which angle goes into the lookup

- The Leinert table is indexed by $\beta_\mathrm{ecl}$ and $\Delta\lambda_\mathrm{ecl}$,
  which skyscapes derives from the scene's sky position and the time.
- The solar elongation is a different angle, so it must not be fed to the lookup.

The [add zodiacal light how-to](../how-to/add_zodi_and_sky_position.md) attaches a
`LeinertZodi` to a scene.
