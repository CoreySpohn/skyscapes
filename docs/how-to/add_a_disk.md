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
The steps below build a {class}`skyscapes.disk.ParametricDisk` from its typed
components, attach it to a scene with an inclination and a position angle, and read its radiance on a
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
from skyscapes.disk import (
    AnchoredHenyeyGreensteinPhase,
    GaussianVerticalProfile,
    ParametricDisk,
    TwoPowerLawRadialProfile,
)
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import FlatStar, Planet

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
```

In [optixstuff](https://optixstuff.readthedocs.io/en/latest/), `PixelGrid` sets the
pixel positions and `SkyOrientation` relates the grid axes to east and north.
The `zodi` package supplies `SurfaceBrightnessDust` for calibration by surface
brightness. See `help(SurfaceBrightnessDust)` for its parameters.

## Build the disk

A disk is a surface density, a vertical law and a phase function, under an
amplitude that sets how bright it is. Each is a typed component, so changing
one leaves the others alone.

- `TwoPowerLawRadialProfile`: the surface density, a broken power law with a
  `peak_radius_AU` and an `inner_slope` (positive) and `outer_slope` (negative)
  on either side of it. The `inner_radius_AU` and `outer_radius_AU` are the
  edges of its support, each a smooth ramp of `taper_width_AU` inside the edge.
  Its value is one at the peak.
- `GaussianVerticalProfile`: the vertical layer, with an e-folding height at a
  reference radius and a flaring index that sets how the height grows with
  radius. It integrates to one over height.
- `AnchoredHenyeyGreensteinPhase`: the scattering phase function, one at a
  scattering angle of 90 degrees, with asymmetry parameter `g`.
- `amplitude`: `SurfaceBrightnessDust(level=3, reference_radius_au=3.0)` fixes the
  level at 3 zodis by the brightness at 3 AU, as in
  [disk calibration](../explanation/disk_calibration.md).
- `n_los_nodes`: how many Gauss-Legendre nodes the line-of-sight integral uses. Leave it
  out and the disk chooses the number from the width of its ring, so that its image is
  right to a few thousandths of the peak at every tilt: 64 for this one, more for a ring
  that is much narrower than the space between `inner_radius_AU` and `outer_radius_AU`.
  The number stays with the finished disk. For a fit that may make the ring narrower, and
  for a disk built inside a compiled function, state it: about 2.5 times the steeper slope
  of the narrowest ring times the logarithm of the ratio of the two radii, and at least 64.
  Automatic selection raises `ValueError` if the density or vertical profile contains
  traced values or if 512 nodes miss the accuracy target. Set `n_los_nodes` explicitly
  in either case.

```{code-cell} ipython3
disk = ParametricDisk(
    surface_density=TwoPowerLawRadialProfile(
        peak_radius_AU=3.0,
        inner_slope=6.0,
        outer_slope=-2.0,
        inner_radius_AU=1.5,
        outer_radius_AU=5.0,
        taper_width_AU=0.1,
    ),
    vertical=GaussianVerticalProfile(
        e_folding_height_AU=0.1, flaring_index=1.0, height_radius_AU=3.0
    ),
    phase=AnchoredHenyeyGreensteinPhase(g=jnp.array([0.4])),
    amplitude=SurfaceBrightnessDust(level=3, reference_radius_au=3.0),
)
print(disk.n_los_nodes)
```

To fit a scattered-light disk in the literature's parametrization (Augereau et
al. 1999: `sma_AU`, `alpha_in`, `alpha_out`, `ksi0_AU`, `gamma`, `beta`), build it
with {func}`skyscapes.disk.from_augereau`, which returns the equivalent
`ParametricDisk` of these components. An ExoVista disk component has the
matching builder {func}`skyscapes.disk.from_exovista`. To load a whole file as a `Scene`,
use {func}`skyscapes.from_exovista`.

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
