---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Add a sky position and Leinert zodi

The local zodiacal light depends on where the telescope looks, so a scene needs
a sky position before it can use {class}`skyscapes.LeinertZodi`. This page gives
a scene a position and a proper motion, attaches the zodi, and reads its
radiance. The geometry behind it is on
[local zodi and telescope geometry](../explanation/local_zodi_geometry.md).

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from hwoutils.epoch import Epoch

import skyscapes
from skyscapes import AYOZodi, LeinertZodi
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import FlatStar, Planet

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
```

```{code-cell} ipython3
:tags: [remove-cell]

plt.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

## Place the scene

These five keywords of `Scene.from_classical` place the system on the sky and in time.

- `ra_deg`, `dec_deg`: the host's right ascension and declination in ICRS degrees.
- `pm_east_mas_per_yr`, `pm_north_mas_per_yr`: the host's proper motion in
  milliarcseconds per year. Pass zeros for a host with no proper motion.
- `epoch`: the date from which the scene counts its days, an `Epoch` made from a Julian
  date.

Pass `local_zodi=LeinertZodi()` in the same call.

```{code-cell} ipython3
planet = Planet(
    Rp_Rearth=jnp.array([1.0]),
    physical_model=LambertianPhysicalModel(Ag=jnp.array([0.3])),
)
scene = skyscapes.Scene.from_classical(
    star=FlatStar(flux_phot_per_nm_m2=1e9),
    planets=(planet,),
    star_mass_Msun=1.0,
    planet_mass_Msun=3e-6,
    dist_pc=10.0,
    a_AU=jnp.array([1.0]),
    e=jnp.array([0.0]),
    i_rad=jnp.array([0.0]),
    W_rad=jnp.array([0.0]),
    w_rad=jnp.array([0.0]),
    M0_rad=jnp.array([0.0]),
    ra_deg=100.0,
    dec_deg=-20.0,
    pm_east_mas_per_yr=0.0,
    pm_north_mas_per_yr=0.0,
    epoch=Epoch(2461000.5),
    local_zodi=LeinertZodi(),
)
print(scene.ra_deg, scene.dec_deg)
```

## Read the radiance

The zodi model takes the scene's sky frame and a time in days from the scene
epoch, and derives the ecliptic latitude and the helio-ecliptic longitude
itself.

```{code-cell} ipython3
wavelengths_nm = jnp.array([500.0, 600.0])
radiance = scene.local_zodi.photon_radiance(wavelengths_nm, scene.sky_frame, 120.0)
print(radiance)
```

Over a year the same sightline moves relative to the Sun, so the Leinert radiance
changes while the `AYOZodi` value stays fixed:

```{code-cell} ipython3
year = jnp.linspace(0.0, 365.25, 366)
leinert = scene.local_zodi.photon_radiance(550.0, scene.sky_frame, year)
fig, ax = plt.subplots(figsize=(6.2, 3.2), layout="constrained")
ax.plot(year, leinert / 1e9, label="LeinertZodi")
ax.axhline(float(AYOZodi().photon_radiance(550.0, None, 0.0)) / 1e9, ls="--", color="gray", label="AYOZodi")
ax.set_xlabel("Time from the scene epoch [d]")
ax.set_ylabel("Radiance at 550 nm\n" r"[$10^9$ ph s$^{-1}$ m$^{-2}$ nm$^{-1}$ sr$^{-1}$]")
ax.legend(frameon=False)
plt.show()
```

The result is in ph s$^{-1}$ m$^{-2}$ nm$^{-1}$ sr$^{-1}$. A scene built without
`ra_deg` and `dec_deg` raises a `ValueError` here, because `LeinertZodi` cannot
guess a direction, and one without an `epoch` is refused, because it cannot guess
where the Sun is. `AYOZodi` needs neither and returns the same value for every
sightline.
