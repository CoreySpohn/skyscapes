---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Add a disk to a scene

A scene holds at most one disk, the exozodi, and the scene owns its orientation.
The steps below build a {class}`skyscapes.disk.ParametricDisk` with {func}`skyscapes.disk.from_augereau`, attach it
to a scene with an inclination and a position angle, and read its radiance on a
sky grid. For how the angles are defined, see
[scene geometry and views](../explanation/scene_geometry.md).

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from optixstuff.grids import PixelGrid, SkyOrientation
from zodi import SurfaceBrightnessDust

import skyscapes
from skyscapes.disk import from_augereau
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import FlatStar, Planet

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
```

## Build the disk

A disk is a dust density profile times a scattering law.

- `sma_AU`, `alpha_in`, `alpha_out`: the radial profile, a broken power law
  that turns over at `sma_AU`, with inner and outer slopes.
- `ksi0_AU`, `gamma`, `beta`: the vertical scale height at `sma_AU` and how it
  flares with radius.
- `rmin_AU`, `rmax_AU`, `taper_width_AU`: the inner and outer edges, each a smooth
  ramp of the stated width inside the edge.
- `wavelengths_nm`, `g_HG_grid`, `Ag_grid`: the Henyey-Greenstein asymmetry
  and the albedo, tabulated against wavelength.
- `amplitude`: how bright the disk is. `SurfaceBrightnessDust(level=3,
  reference_radius_au=3.0)` fixes the level by the brightness at the
  reference radius, as in [disk calibration](../explanation/disk_calibration.md).
- `reference_wavelength_nm`: the wavelength at which the scattering spectrum is one.
- `n_los_nodes`: how many Gauss-Legendre nodes the line-of-sight integral uses.

```{code-cell} ipython3
disk = from_augereau(
    sma_AU=jnp.array(3.0),
    alpha_in=jnp.array(5.0),
    alpha_out=jnp.array(-3.0),
    ksi0_AU=jnp.array(0.1),
    gamma=jnp.array(2.0),
    beta=jnp.array(1.0),
    rmin_AU=jnp.array(1.5),
    rmax_AU=jnp.array(5.0),
    wavelengths_nm=jnp.array([400.0, 1000.0]),
    g_HG_grid=jnp.array([0.4, 0.4]),
    Ag_grid=jnp.array([0.3, 0.3]),
    amplitude=SurfaceBrightnessDust(level=3, reference_radius_au=3.0),
    taper_width_AU=0.1,
    reference_wavelength_nm=550.0,
    n_los_nodes=64,
)
```

## Attach it to a scene

Pass the disk to `Scene.from_classical` with the midplane angles. A parametric
disk carries no orientation of its own, so these two numbers are the only place
the tilt lives.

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
    disk=disk,
    midplane_inc_deg=60.0,
    midplane_position_angle_deg=60.0,
)
print(scene.midplane_inc_deg, scene.midplane_position_angle_deg)
```

## Read the radiance on a grid

`Scene.photon_radiance` returns an `Image` of the disk radiance in ph s$^{-1}$ m$^{-2}$
nm$^{-1}$ sr$^{-1}$ on a grid you choose; `.data` is the array. The standard grid is north-up with
east to the left.

```{code-cell} ipython3
grid = PixelGrid.regular((121, 121), 0.0085, "arcsec", orientation=SkyOrientation(0.0))
radiance = scene.photon_radiance(550.0, 0.0, grid=grid)
print(radiance.data.shape)

fig, ax = plt.subplots(figsize=(4.4, 4), layout="constrained")
skyscapes.viz.plot_disk_radiance(
    radiance.data,
    pixel_scale_arcsec=grid.step,
    incl_deg=60.0,
    position_angle_deg=60.0,
    dist_pc=10.0,
    ax=ax,
)
ax.set_xlabel("East offset [arcsec]")
ax.set_ylabel("North offset [arcsec]")
for child in ax.child_axes:
    child.set_ylabel(r"Disk radiance [ph s$^{-1}$ m$^{-2}$ nm$^{-1}$ sr$^{-1}$]")
plt.show()
```

To change the tilt, build the scene again with other angles, or use
`eqx.tree_at` on `scene.midplane_inc_deg`. A disk loaded from an ExoVista file
keeps its native geometry instead; see
[load an ExoVista system](load_exovista.md).
