---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Scene geometry and views

A disk image and a planet position look like two unrelated products, yet
both come from one three-dimensional scene seen from one direction. If a
reader cannot tell which way the disk is tilted, which half of it faces the
telescope, or why one side is brighter, the picture cannot be checked
against the physics. The geometry is drawn step by step below: the whole
system on the sky and side on, one grain and its two angles, then the disk
image that results. It uses {mod}`skyscapes.viz`, which needs the `viz`
extra:

```bash
pip install 'skyscapes[viz]'
```

Every figure below is drawn from the same synthetic system, built on the
page, so each view can be checked against the others. The first view shows
the system itself; the conventions it follows are collected after it.

```{code-cell} ipython3
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.constants import Mearth2kg, Msun2kg
from optixstuff.grids import PixelGrid, SkyOrientation
from zodi import SurfaceBrightnessDust

from skyscapes import Scene, viz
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

planet_styles = ep.style.SourceStyles(["b", "c"])
styles = {"star": {"color": ep.style.role("star")}, "b": planet_styles["b"], "c": planet_styles["c"]}  # one color per body


def tidy(fig):
    """Label sky axes East/North and write the colorbar units as mathtext."""
    every = [*fig.axes, *(child for ax in fig.axes for child in ax.child_axes)]
    for ax in every:
        if ax.get_xlabel().startswith("RA offset"):
            ax.set_xlabel("East offset [arcsec]")
        if ax.get_ylabel().startswith("Dec offset"):
            ax.set_ylabel("North offset [arcsec]")
        for label, setter in ((ax.get_ylabel(), ax.set_ylabel), (ax.get_xlabel(), ax.set_xlabel)):
            if label.startswith("disk radiance"):
                setter(r"Disk radiance [ph s$^{-1}$ m$^{-2}$ nm$^{-1}$ sr$^{-1}$]")

star = FlatStar(flux_phot_per_nm_m2=1e9)
planets = Planet(
    Rp_Rearth=jnp.array([1.0, 3.0]),
    physical_model=LambertianPhysicalModel(Ag=jnp.array([0.3, 0.3])),
)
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
    n_los_nodes=64,
)
grid = PixelGrid.regular((121, 121), 0.0085, "arcsec", orientation=SkyOrientation(0.0))
system = Scene.from_classical(
    star=star,
    planets=(planets,),
    star_mass_Msun=1.0,
    planet_mass_Msun=jnp.array([1.0, 10.0]) * Mearth2kg / Msun2kg,
    dist_pc=10.0,
    a_AU=jnp.array([1.0, 2.5]),
    e=jnp.array([0.05, 0.2]),
    W_rad=jnp.array([0.4, 0.6]),
    i_rad=jnp.deg2rad(jnp.array([55.0, 62.0])),
    w_rad=jnp.array([0.3, 1.2]),
    M0_rad=jnp.array([0.0, 2.0]),
    disk=disk,
    midplane_inc_deg=60.0,
    midplane_position_angle_deg=60.0,
)
```

## The system on the sky and side on

{func}`~skyscapes.viz.plot_system` draws a system in one physical frame.
The sky view is what a detector sees, in arcsec. The side view turns the
same scene so the line of sight runs left to right, with the observer to
the left (negative z); the vertical axis is the sky offset along the
disk's projected minor axis. The disk appears side on as its midplane, tilted from the sky
plane by the inclination, and each planet sits at its true distance
toward or away from the observer.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
track = jnp.linspace(0.0, 1500.0, 300)
viz.plot_system(system, 0.0, ax=axes[0], track_time_d=track, styles=styles)
viz.plot_system(system, 0.0, view="side", ax=axes[1], track_time_d=track, styles=styles)
tidy(fig)
plt.show()
```

The dashed line on the sky view is the line of nodes, the disk's major axis. It lies at
a position angle of 60 degrees, measured from north toward east, which is the same line
as 30 degrees from the east axis toward north. The label marks the near side, which the side view puts on
the observer's side of the sky plane.

Two numbers describe how the disk is turned: the inclination, which tilts
the midplane away from face-on, and the position angle, which says where
on the sky the tilt axis points. Let's check what each does by rendering
the disk at three inclinations with the position angle held fixed, and
measuring the shape of each image from its second moments.

```{code-cell} ipython3
def render(inclination_deg, position_angle_deg):
    return disk.photon_radiance(
        jnp.array(550.0), jnp.array(0.0), star=star,
        dist_pc=system.dist_pc, grid=grid,
        inclination_deg=jnp.array(inclination_deg),
        position_angle_deg=jnp.array(position_angle_deg),
    ).data


def axis_ratio(image):
    n = image.shape[0]
    y, x = jnp.mgrid[:n, :n] - (n - 1) / 2
    w = image / image.sum()
    cxx = (w * (x - (w * x).sum()) ** 2).sum()
    cyy = (w * (y - (w * y).sum()) ** 2).sum()
    cxy = (w * (x - (w * x).sum()) * (y - (w * y).sum())).sum()
    ev = jnp.linalg.eigvalsh(jnp.array([[cxx, cxy], [cxy, cyy]]))
    return float(jnp.sqrt(ev[0] / ev[1]))


for incl in (30.0, 60.0, 80.0):
    print(f"i = {incl:4.0f} deg: measured minor/major = "
          f"{axis_ratio(render(incl, 60.0)):.3f}, cos(i) = {np.cos(np.radians(incl)):.3f}")
```

The measured axis ratio follows the cosine of the inclination to within three
percent: a ring tilted by `i` is an ellipse whose minor axis is shorter by
`cos(i)`. The residual is the finite thickness of the disk and the pixel grid, and it
is largest at 60 degrees in this printout. The position angle only turns the ellipse, so it never changes
this ratio.

A tilt is ambiguous by itself. Tilting the near side toward the observer
by `i` gives the same plane as tilting the other half toward the observer
by `180 - i` about the opposite axis. The next cell renders both
descriptions.

```{code-cell} ipython3
same = render(60.0, 60.0)
mirror = render(120.0, 240.0)
other = render(120.0, 60.0)
scale = float(same.max())
print("(60, 60) vs (120, 240):", float(jnp.abs(same - mirror).max()) / scale)
print("(60, 60) vs (120,  60):", float(jnp.abs(same - other).max()) / scale)
```

The pair `(i, PA)` and `(180 - i, PA + 180)` render identically, while
changing only the inclination to `180 - i` swaps the bright half of the
image. The table below states both facts as conventions.

(scene-frames)=
## The conventions in the figures

| Quantity | Convention |
|---|---|
| Sky frame | East, north, away from the observer, star-centered: orbix's frame, defined on its [conventions page](https://orbix.readthedocs.io/en/latest/explanation/conventions.html), together with the phase angle. `Scene.positions` returns star-relative `(x, y)` in arcsec. |
| Sky images | Pixel centers and orientation come from the caller's `PixelGrid`. The standard north-up grid has `SkyOrientation(0, parity=-1)`, east to the left. Other rotations, parity and pixel bases are explicit. |
| Disk orientation | `Scene.midplane_inc_deg` and `Scene.midplane_position_angle_deg` are the one live orientation; the scene passes them to every disk read, and a parametric disk carries none. A standalone disk read takes `inclination_deg` and `position_angle_deg` as keyword arguments. Loaded cubes retain their native geometry and ignore them. |
| Inclination | Zero face-on; the projected axis ratio is `abs(cos(i))`. The representations `(i, PA)` and `(180-i, PA+180)` describe the same plane and near half. |
| Position angle | Astronomical, north through east: PA=0 places the major axis north-south, PA=90 east-west. |
| Near side | For inclination below 90, the near minor direction is `(-cos(PA), sin(PA))` in east/north; it reverses above 90. Grains toward the observer scatter forward. |
| Scattering angle | Zero for forward scattering. The planetary phase angle is defined on the orbix page and is the supplement of the scattering angle. |

`plot_disk_radiance` displays photon radiance in east/north coordinates,
resampling an oriented Image to a north-up display grid. Bare arrays are
already north-up radiance and need an explicit pixel scale.

Photon radiance is a surface brightness: photons per second, per square metre of
aperture, per nanometre, per steradian of sky. It does not depend on the distance to
the disk. Multiplying a pixel's radiance by the pixel's solid angle gives the photon
flux density that pixel delivers, which is what `image.integrated()` returns.

The ExoVista header's midplane angles convert to this convention as described on
the [ExoVista page](exovista.md).

## One grain, two angles

{func}`~skyscapes.viz.plot_scattering_angle` draws the definition in the
table above at full size: one grain in the plane its incident and
scattered directions span, the star behind the incident ray, the observer
ahead of the scattered one, and the scattering angle measured from the
forward continuation of the incident ray (dashed). It is the drawing the
geometry views magnify in their insets, so a figure can introduce the two
angles on their own before placing the grain in a disk.

```{code-cell} ipython3
incl = np.radians(60.0)
fig, ax = plt.subplots(figsize=(4.2, 2.2), layout="constrained")
viz.plot_scattering_angle([-np.sin(incl), np.cos(incl)], [-1.0, 0.0], ax=ax);
```

Here the incident ray reaches a near-side grain on the minor axis of a
disk inclined by 60 degrees, and the scattered ray leaves along the line
of sight, so the grain scatters at 30 degrees. Three-element directions
are also accepted and are laid into the plane they span.

## From the midplane to the projected image

{func}`~skyscapes.viz.plot_disk_geometry` draws the disk side on with one
sightline through one grain, and {func}`~skyscapes.viz.plot_disk_radiance`
renders the disk's `photon_radiance` on the sky. Passing both the same
`grain_radius_AU` marks the sightline's position on the image.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
viz.plot_disk_geometry(system, grain_radius_AU=3.0, thickness_AU=0.6, ax=axes[0])
viz.plot_disk_radiance(system, grid=grid, wavelength_nm=550.0, grain_radius_AU=3.0, ax=axes[1])
tidy(fig)
plt.show()
```

A grain on the minor axis of the near side scatters at `90 - i` degrees,
here 30 degrees, and its far-side mirror at `90 + i`. With the
Henyey-Greenstein asymmetry of this disk, `g = 0.4`, the forward-scattered
near side is the brighter half of the image. The inset magnifies the grain
and sets the scattering angle beside the illumination angle, the
quantity a planetary phase function takes; passing one where the other is
expected exchanges forward and back scattering.

## Sweeping the inclination

Each view returns an `update`. The geometry panel's `update(incl_deg)`
moves the midplane, the grain and its rays; the image panel's
`update(image, incl_deg=...)` swaps in a new rendering and moves the
outline. The science runs once, before the animation: the frames are
rendered first and the updates only move artists.

```{code-cell} ipython3
import eyepiece as ep
from IPython.display import HTML

inclinations = jnp.linspace(10.0, 80.0, 12)
frames = [
    disk.photon_radiance(
        jnp.array(550.0), jnp.array(0.0), star=star,
        dist_pc=system.dist_pc, grid=grid,
        inclination_deg=incl, position_angle_deg=jnp.array(60.0),
    ).data
    for incl in inclinations
]

fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
geometry = viz.plot_disk_geometry(
    system, incl_deg=float(inclinations[0]), grain_radius_AU=3.0, ax=axes[0]
)
image = viz.plot_disk_radiance(
    frames[0],
    vmax=max(float(frame.max()) for frame in frames),
    pixel_scale_arcsec=grid.step,
    incl_deg=float(inclinations[0]),
    position_angle_deg=60.0,
    dist_pc=10.0,
    radii_AU=(1.5, 5.0),
    grain_radius_AU=3.0,
    colorbar="figure",
    ax=axes[1],
)
tidy(fig)


def draw(fig, k):
    geometry.update(float(inclinations[k]))
    image.update(frames[k], incl_deg=float(inclinations[k]))


animation = ep.animate(fig, draw, len(frames), fps=4)
HTML(animation.jshtml(dpi=70))
```

The still below shows three of the frames side by side, on the shared
color scale of the animation.

```{code-cell} ipython3
picks = [0, 5, 11]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
for ax, k in zip(axes, picks, strict=True):
    viz.plot_disk_radiance(
        frames[k],
        vmax=max(float(frame.max()) for frame in frames),
        pixel_scale_arcsec=grid.step,
        incl_deg=float(inclinations[k]),
        position_angle_deg=60.0,
        dist_pc=10.0,
        radii_AU=(1.5, 5.0),
        grain_radius_AU=3.0,
        colorbar=False,
        ax=ax,
    )
    ax.set_title(f"inclination {float(inclinations[k]):.0f} deg")
tidy(fig)
plt.show()
```

The color scale is pinned to the brightest frame and kept for every
frame, so the image visibly brightens as the disk tilts: the same dust is
packed into fewer pixels, and the near side swings toward forward
scattering.

## Local zodiacal light is a different geometry

The same scattering physics makes the local zodiacal light, but the
observer is inside that cloud rather than far outside it. The
{doc}`local zodi geometry <local_zodi_geometry>` page draws that case with
{func}`~skyscapes.viz.plot_local_zodi_geometry`.

## Plotting options in detail

The views above take options that matter when a figure builds a drawing up in steps. They are collected here so that the geometry reads straight through.

### The scattering-angle drawing

`values="arcs"` prints the two values on the arc labels instead of in the
corners (`values=None` prints neither), and `theta_radius` and
`alpha_radius` set the arc radii in units of the ray length; a narrow
illumination wedge reads better on a larger arc. `gid_prefix="inset"`
gives the drawing the gids the geometry views' insets carry, so a figure
that introduces the grain on its own can restyle it with the same code
as the inset it later becomes.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.2, 2.3), layout="constrained")
viz.plot_scattering_angle(
    [-np.sin(incl), np.cos(incl)],
    [-1.0, 0.0],
    values="arcs",
    alpha_radius=0.55,
    ax=ax,
);
```

### Drawing part of a view

`plot_disk_geometry` and `plot_local_zodi_geometry` take `show=`, the
parts to draw, so a figure can build a view up one idea at a time with a
single constructor. The parts left out are created hidden and keep their
gids, so a later figure that shows them draws them from the same numbers.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
viz.plot_disk_geometry(
    system,
    grain_radius_AU=3.0,
    thickness_AU=0.6,
    show=("star", "sky_plane", "disk", "layer", "inclination", "observer"),
    ax=axes[0],
)
viz.plot_disk_geometry(system, grain_radius_AU=3.0, thickness_AU=0.6, ax=axes[1]);
```

The left panel is the tilted disk alone; the right adds the sightline, the
grain, its rays and the inset. Each view's docstring lists its part names.
The observer's mark and its label are separate parts, `"observer_mark"`
and `"observer_label"` (`"observer"` names both), so a figure that draws
its own observer can keep the label, renamed with `observer_text`. The
image view takes `show=` too, for its overlays: `"star"`, `"outline"` and
`"sightline"`. A small inset can print its angle values on the arcs
(`inset_values="arcs"`) rather than in its corners.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
viz.plot_disk_geometry(
    system,
    grain_radius_AU=3.0,
    observer_text="to the telescope",
    ax=axes[0],
)
viz.plot_disk_radiance(
    system,
    grid=grid,
    wavelength_nm=550.0,
    grain_radius_AU=3.0,
    show=("star", "outline"),
    ax=axes[1],
)
tidy(fig)
plt.show()
```

## Reading a disk view

- Read a skyscapes disk view: the line of nodes, the near half, and the
  inclination that sets the axis ratio `cos(i)`.
- Pass a disk orientation to a scene or a standalone read and know that
  `(i, PA)` and `(180 - i, PA + 180)` are the same plane.
- Build a geometry figure one part at a time with `show=`, and animate an
  inclination sweep from frames rendered once.

The {doc}`local zodi geometry <local_zodi_geometry>` page draws the case
where the observer sits inside the dust.
