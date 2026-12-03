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
import jax
import jax.numpy as jnp

import skyscapes
from skyscapes import LeinertZodi
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import FlatStar, Planet

jax.config.update("jax_enable_x64", True)
```

## Place the scene

These four keywords of `Scene.from_classical` place the system on the sky.

- `ra_deg`, `dec_deg`: the host's right ascension and declination in ICRS degrees.
- `pm_east_mas_per_yr`, `pm_north_mas_per_yr`: the host's proper motion in
  milliarcseconds per year. Pass zeros for a host with no proper motion.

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

The result is in ph s$^{-1}$ m$^{-2}$ nm$^{-1}$ sr$^{-1}$. A scene built without
`ra_deg` and `dec_deg` raises a `ValueError` here, because `LeinertZodi` cannot
guess a direction. `AYOZodi` needs no position and returns the same value for
every sightline.
