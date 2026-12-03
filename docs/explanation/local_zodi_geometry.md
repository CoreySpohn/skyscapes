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
Sun. {class}`skyscapes.LeinertZodi` reads the Leinert et al. (1998) brightness
tables, which are indexed by two angles, and this page shows what those angles
are, how skyscapes gets them, and how they are confused with a third angle that
looks similar.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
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
latitude, and the helio-ecliptic longitude difference between the sightline and
the Sun.

{func}`skyscapes.viz.plot_local_zodi_geometry` draws both. Seen from the ecliptic
pole, the sightline leaves the observer at the longitude difference from the Sun
direction. Seen in its own vertical plane, it rises at the latitude.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
viz.plot_local_zodi_geometry(30.0, 135.0, ax=axes[0])
viz.plot_local_zodi_geometry(30.0, 135.0, view="side", ax=axes[1])
plt.show()
```

The inset shows one grain on the sightline: the scattering angle between the
sunlight it receives and the light it sends to the observer. Passing several
`grain_distance_AU` values marks several grains, each with its own sunlight ray,
and `show=` keeps only the parts a figure needs. The angle $\beta$ in the inset is
the illumination angle at the grain. It is not the ecliptic latitude, which
this page writes as "latitude" in words and `ecl_lat` in code.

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

## Getting the angles for a sky position

A scene that carries a sky position (`ra_deg`, `dec_deg`) supplies it through
`scene.sky_frame`, and `LeinertZodi.photon_radiance(wavelength_nm, sky_frame,
time_d)` derives both angles itself. A scene without a position raises a
`ValueError`; `AYOZodi` and `PrecomputedZodi` ignore the frame.

The angles come from {func}`orbix.observatory.ecliptic_pointing`, which takes a
right ascension, a declination, the reference epoch and a time in days. It is
the call to use when a figure or a keep-out check needs the angles on their own.

```{code-cell} ipython3
zodi = LeinertZodi()
frame = SkyFrame(10.0, ra_deg=100.0, dec_deg=-20.0)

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

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5), layout="constrained")
for name, (ra, dec) in targets.items():
    sky = SkyFrame(10.0, ra_deg=ra, dec_deg=dec)
    lat, lon = jax.vmap(lambda d: ecliptic_pointing(sky.ra_deg, sky.dec_deg, sky.epoch, d))(days)
    latitudes[name] = float(lat[0])
    radiance = jax.vmap(lambda d: zodi.photon_radiance(550.0, sky, d))(days)
    label = f"{name} (latitude {latitudes[name]:.0f} deg)"
    axes[0].plot(days, jnp.abs(lon), label=label)
    axes[1].plot(days, radiance, label=label)
axes[0].set_xlabel("Time [days]")
axes[0].set_ylabel("Longitude difference [deg]")
axes[1].set_xlabel("Time [days]")
axes[1].set_ylabel("Radiance at 550 nm [ph/s/m$^2$/nm/sr]")
axes[1].legend(loc="center right")
plt.show()
```

Both targets reach a longitude difference near zero once a year, but the radiance
curves differ. The target off the ecliptic stays dim and nearly flat all year. The target on
the ecliptic brightens steeply as the Sun approaches, falls into a dip at the moment
of closest approach (day 117 in the left panel), and rises to a second peak on the
far side, so the curve has two maxima with a notch between them.

The notch is not noise. Close to the Sun the Leinert table is not defined, and
the `zodi` library fills those cells and clamps the lookup to the filled values (see
[Near the Sun](#near-the-sun)), so the radiance is flat there instead of rising
without limit. Only the ecliptic target gets close enough to the Sun on the sky to
reach those cells. At the other target the Sun always passes to one side, at an
angular distance set by the latitude, which is why the longitude difference alone is
not the angle between the Sun and the target.

## The solar elongation is not the Leinert input

The angular distance between the Sun and the target as the observer sees it, the
solar elongation, is what a telescope's keep-out logic wants. It is not the
Leinert input. On the ecliptic the elongation and the longitude difference are
the same angle. Away from the ecliptic they differ, because the elongation is the
great-circle distance and obeys $\cos\epsilon = \cos\beta\cos\Delta\lambda$ for
ecliptic latitude $\beta$ and longitude difference $\Delta\lambda$.

```{code-cell} ipython3
print("RA  Dec   ecl_lat  longitude  elongation")
for ra, dec in [(0.0, 0.0), (90.0, 23.44), (0.0, 60.0), (0.0, 80.0)]:
    sky = SkyFrame(10.0, ra_deg=ra, dec_deg=dec)
    lat, lon = (float(x) for x in ecliptic_pointing(sky.ra_deg, sky.dec_deg, sky.epoch, 120.0))
    elongation = np.degrees(np.arccos(np.cos(np.radians(lat)) * np.cos(np.radians(lon))))
    print(f"{ra:4.0f} {dec:5.1f} {lat:8.1f} {abs(lon):10.1f} {elongation:10.1f}")
```

The two columns agree at zero latitude and drift apart as the latitude grows.
Feeding the elongation into the Leinert lookup at high latitude returns the wrong
brightness. The keyword `helioecliptic_longitude_deg` names the longitude
difference and nothing else, so a call site cannot mix them up.

## Placing targets on the ecliptic

A check that spaces four targets equally in right ascension and expects their
brightness peaks to be 90 days apart goes wrong, because the ecliptic is tilted by
23.44 degrees from the celestial equator and an equatorial coordinate usually
lands off it. The ecliptic latitude shows which targets are on the plane.

```{code-cell} ipython3
for ra, dec in [(0.0, 0.0), (90.0, 0.0), (90.0, 23.44), (180.0, 0.0), (270.0, -23.44)]:
    sky = SkyFrame(10.0, ra_deg=ra, dec_deg=dec)
    lat, _ = ecliptic_pointing(sky.ra_deg, sky.dec_deg, sky.epoch, 0.0)
    print(f"RA {ra:5.1f}  Dec {dec:6.2f}  ecliptic latitude {float(lat):6.2f}")
```

To test the four phases of the year, set the declination to plus or minus 23.44
degrees as the right ascension requires, so each target has zero latitude.

## Near the Sun

Cells close to the Sun and pointings outside the table are clamped by the `zodi`
library to its filled table. The radiance stays finite there, and it is flat across
the filled cells, which produces the notch in the ecliptic curve above. So whether a target
can be observed is a question for the telescope's keep-out geometry, not for the
zodi model.

## Further reading

- {func}`orbix.observatory.ecliptic_pointing` and
  {class}`orbix.observatory.L2HaloObserver` document the geometry used here.
- The coronagraphoto page "Simulating zodi with a telescope orbit" threads the two
  angles through a per-frame simulation.
- [Leinert et al. 1998](https://ui.adsabs.harvard.edu/abs/1998A%26AS..127....1L/abstract)
  contains the tabulation.
