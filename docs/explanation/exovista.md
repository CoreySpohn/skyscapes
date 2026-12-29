---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# ExoVista systems in skyscapes

A simulated system arrives as a FITS file in another code's conventions: its own flux
units, its own angle origin, its own time axis. Before the system can be a
{class}`skyscapes.Scene`, each of those has to be converted, and a wrong conversion
fails quietly by giving a star ten times too bright or a disk tilted the wrong way.

[ExoVista](https://github.com/nasa/ExoVista) generates a complete simulated planetary
system: a stellar spectrum, planets with time-resolved spectra, and a dust disk.
{func}`skyscapes.from_exovista` turns one FITS file into a scene; skyscapes does not
generate systems itself. The sections below follow the star, the planets, the disk and the time axis through the
conversion. The task-oriented steps are in
[load an ExoVista system](../how-to/load_exovista.md). The sky frame the importer
targets, east, north, away, is defined on the
[orbix conventions page](https://orbix.readthedocs.io/en/latest/explanation/conventions.html).

The importer fills the same slots as a hand-built scene (see
[what a scene holds](the_scene.md)): a tabulated `Star`, planets with a
`GridPhysicalModel` or `TimeSeriesPhysicalModel`, an `ExovistaDisk`, and a
shared `orbix.system.System`. The sections follow that order: the star, the
planets, the disk, then time, and last the optional starspots. The importer
locates the star and planets from their FITS headers, and reads both the older
layout (one stellar extension) and the newer one (a spot extension before the
star, including ExoVista v2.6) without relying on an extension-count header alone.

## The star

### The stellar diameter

The stellar angular diameter is $2 R_\star / d$, computed from the
header's `RSTAR` (solar radii) and `DIST` (pc). ExoVista's `ANGDIAM`
card is not used for it, because its meaning depends on the input: a
scene built from a system file stores the angular radius there, while a
scene built from the target catalog stores the angular diameter and
derives `RSTAR` from it. Every ExoVista version this importer reads
records `RSTAR` and `DIST`. Both must be finite. `DIST` must be positive and
`RSTAR` must be nonnegative. A zero `RSTAR` gives a point star of zero angular
diameter. The importer rejects invalid values without falling back on `ANGDIAM`.

### What the numbers are

Each stellar flux and planet contrast of a file is a mean over a spectral channel
(`generate_scene.py`), weighted by frequency, whose edges are the geometric means of
neighboring wavelengths. The importer therefore builds the `Star` and the planet tables
with `held="bins"` and those edges, so their wavelength range reaches half a channel
beyond the first and last wavelength of the file. A contrast is the ratio of the two
means, so contrast times star is the mean planet flux in each channel. The disk cube is
computed at its own wavelengths and is read as points. A file needs at least two
wavelengths.

### The stellar spectrum and its units

ExoVista documents the stellar spectral columns as observer flux density in Jy, but the
v2.5 and v2.6 writers store the PHOENIX emergent surface flux density $F_\lambda$ in
erg s$^{-1}$ cm$^{-2}$ cm$^{-1}$, multiplied by the area of their limb-darkening mask.
That mask covers 0.91091 of the geometric disk for the solar coefficients the writers
hard-code, a constant of the ExoVista writer. A stellar extension marked
`SPECUNIT='Jy'` is read as Jy. A newer-layout file without the marker is converted to
the observer flux density

$$F_\nu = \frac{F_\lambda^{\rm stored}}{0.91091}
\left(\frac{R_\star}{d}\right)^2 \frac{\lambda^2}{c},$$

using the header's `RSTAR` and `DIST`, with no factor of $\pi$ because PHOENIX
tabulates flux rather than intensity. Let's run the conversion on a file-free instance.
Take the PHOENIX surface flux of a Sun-like star as the writer would store it, convert
it with the equation, and compare with what a solar star at 10 pc should be.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.constants import Rsun2m, c, pc2m

from skyscapes.io import phoenix_surface_flux

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

wavelength_nm, surface_flux = phoenix_surface_flux(5800.0, 4.5)  # W / m^2 / nm
at_550 = np.argmin(abs(wavelength_nm - 550.0))

# What the writer stores: erg / s / cm^2 / cm, times the mask area.
to_erg_per_s_cm2_cm = 1e7 * 1e-4 * 1e7  # W/m^2/nm to erg/s/cm^2/cm
stored = surface_flux[at_550] * to_erg_per_s_cm2_cm * 0.91091

# The importer's conversion back, in CGS, to observer flux density in Jy.
wavelength_cm = wavelength_nm[at_550] * 1e-7
dilution = (Rsun2m / (10.0 * pc2m)) ** 2
f_nu_cgs = (stored / 0.91091) * dilution * wavelength_cm**2 / (c * 100.0)
f_nu_jy = f_nu_cgs / 1e-23  # one Jy is 1e-23 erg/s/cm^2/Hz
expected_jy = 3636.0 * 10 ** (-0.4 * 4.83)
print(f"converted flux density at 550 nm: {f_nu_jy:.1f} Jy")
print(f"flux of a V = 4.83 star:          {expected_jy:.1f} Jy")
print(f"the stored number read as Jy, over the star's flux: {stored / expected_jy:.1e}")
```

The converted flux sits within about ten percent of the flux of a star of V magnitude 4.83.
Reading the stored number as Jy instead would be wrong by the last printed factor.

The importer's own check uses this comparison: when the header carries a numeric `VMAG`
and a channel lies within 60 nm of 550 nm, the converted spectrum there must lie within
a factor of three of that magnitude's flux, or the import fails rather than guess the
units. Without a `VMAG`, the spectrum is converted with a warning
that it could not be checked. The check needs `RSTAR` and `DIST` to be finite numbers;
otherwise the import fails. Files in the older layout are read as Jy, and a file whose
`SPECUNIT` names a different unit is rejected.

## The planets

The `planet_spectra` argument determines the planet contrast model:

| Mode | Behavior |
|---|---|
| `"auto"` (default) | Older layout uses `GridPhysicalModel`; newer layout uses `TimeSeriesPhysicalModel`. |
| `"time"` | Retains contrast at recorded physical epochs in either layout. |
| `"phase"` | Converts the record to a phase-only `GridPhysicalModel`, discarding time-dependent activity history. |

The time-series model returns NaN outside a multi-epoch record and treats a single
epoch as a constant snapshot. Its spectral queries remain bounded by the wavelength
grid. See [physical models](physical_models.md) for the time-aware contrast API.

### Orbits of loaded planets

At the first stored epoch, each selected planet reproduces its FITS position and
velocity relative to the star, to rounding precision in the frame of the orbix
conventions. The scene's orbits form a Jacobi chain containing only the star and the
selected planets: each planet's orbit is measured about the centre of mass of the star and
every planet interior to it, rather than about the star alone, which is how a Kepler
hierarchy stays consistent when planets have mass.

In a two-planet v2.6 file, extension 5 holds the star and extensions 6 and 7
hold the planets. With the default scene epoch, day zero is the first stored
epoch.

```python notest
import jax
import numpy as np
from astropy.io import fits

from skyscapes.io import from_exovista

jax.config.update("jax_enable_x64", True)
path = "two_planets_v2.6.fits"
scene = from_exovista(path, planet_indices=[0, 1], load_disk=False)
with fits.open(path) as hdul:
    states = np.stack([hdu.data[0, 9:15].astype(np.float64) for hdu in hdul[5:8]])
relative = states[1:] - states[0]
axes = np.array([-1, 1, -1])  # west/north/toward to east/north/away
ephem = scene.ephemeris(np.array([0.0]))
bodies = ephem.scene_planet_indices  # scene order on the ephemeris body axis
r = ephem.position_AU[:, 0]
v = ephem.velocity_AU_per_d[:, 0]
np.testing.assert_allclose(r[bodies] - r[0], relative[:, :3] * axes, rtol=0, atol=1e-9)
np.testing.assert_allclose(
    v[bodies] - v[0], relative[:, 3:] * axes / 365.25, rtol=0, atol=1e-9
)
```

Dynamics stores the stellar and planetary masses and the observer distance.
These are available through
`Scene.star_mass_Msun`, `Scene.planet_mass_Msun`, and `Scene.dist_pc`.
`Scene.ephemeris(time_d)` propagates the shared system with Markley by
default. Its barycentric states support star-relative planet geometry,
stellar reflex motion, and radial velocity without separate orbit solves.

With `planet_spectra="phase"`, the importer evaluates the shared ephemeris
at each planet's recorded times. It uses the star-relative positions to
assign a star-planet-observer angle to each spectrum and interpolates the
contrast onto a regular phase grid. With `planet_spectra="time"`, the
contrasts retain their FITS timestamps.

## The disk

Parametric disks and visualization outlines use the scene's midplane angles, and the
hardest conversion on this page is the disk orientation. Take a header that says
inclination 60 and position angle 30. In the writer's convention the position angle is
measured from north toward the west, and the writer's second axis points toward the
observer. The astronomical position angle that `Scene.midplane_position_angle_deg`
carries is the major axis, measured from north through east, so the same disk is at 120
degrees in the astronomical convention, a rotation by 90 degrees. The figure draws that
disk on the sky.

```{code-cell} ipython3
import skyscapes
from skyscapes.disk import (
    AnchoredHenyeyGreensteinPhase,
    GaussianVerticalProfile,
    ParametricDisk,
    TwoPowerLawRadialProfile,
)
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet
from zodi import SurfaceBrightnessDust

header_inclination, header_pa = 60.0, 30.0
inclination = header_inclination
position_angle = (90.0 + header_pa) % 360.0
print(f"header (I, PA) = ({header_inclination:.0f}, {header_pa:.0f}) -> "
      f"astronomical ({inclination:.0f}, {position_angle:.0f})")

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
scene = skyscapes.Scene.from_classical(
    BlackbodyStar(teff_K=5772.0, radius_m=6.957e8),
    Planet(jnp.ones(1), LambertianPhysicalModel(jnp.array([0.3]))),
    star_mass_Msun=1.0, planet_mass_Msun=3e-6, dist_pc=10.0,
    a_AU=jnp.array([1.0]), e=jnp.array([0.0]), i_rad=jnp.array([0.0]),
    W_rad=jnp.array([0.0]), w_rad=jnp.array([0.0]), M0_rad=jnp.array([0.0]),
    disk=disk, midplane_inc_deg=inclination, midplane_position_angle_deg=position_angle,
)

fig, ax = plt.subplots(figsize=(4.6, 4.6), layout="constrained")
skyscapes.viz.plot_system(scene, 0.0, ax=ax, labels=False)
near = np.radians(header_pa)  # near half sits at astronomical position angle 30
ax.annotate("", xy=(0.4 * np.sin(near), 0.4 * np.cos(near)), xytext=(0.0, 0.0),
            arrowprops=dict(arrowstyle="->", color="k"))
ax.text(0.42 * np.sin(near), 0.42 * np.cos(near), "near half", ha="right")
ax.set_xlabel("East offset [arcsec]")
ax.set_ylabel("North offset [arcsec]")
plt.show()
```

The line of nodes drawn is the major axis at the astronomical position angle, and the
arrow marks the near half of the disk, the side tilted toward the observer. Negating the
writer's west and toward axes gives nodes `(-cos(PA), sin(PA), 0)` and near vector
`(cos(I) sin(PA), cos(I) cos(PA), -sin(I))`, and the converted angle preserves that
node line and near vector. Stored images and already on-sky orbital states are not
rotated again. The astronomical angles are defined on the
[scene geometry](scene_geometry.md) page.

## Time

The importer subtracts the stellar position
and velocity in NumPy float64 before converting the relative states to the
scene precision.

ExoVista stores elapsed simulation years. The importer assigns simulation time zero to
J2000.0 and converts Julian years using
`absolute_dates = 2451545.0 + 365.25 * elapsed_years`. This assigned origin is not a
measured observation date, and the year values are not calendar decimal years. Two
elapsed years, for example, become two Julian years after J2000.0:

```{code-cell} ipython3
from hwoutils.epoch import Epoch

epoch = Epoch(2451545.0)
absolute_dates = 2451545.0 + 365.25 * 2.0
print("scene time of two elapsed years [d]:", epoch.days(jd=absolute_dates))
```

The first stellar timestamp sets `scene.epoch`, split
into whole and fractional days on the host. The file states no time scale;
the default `tdb` label applies without conversion. Stored stellar, spot
and planet-table times are always days from the first stellar timestamp. The
orbits count from the epoch of the scene, as those of every orbix system do.

To observe several files on a common clock, pass
`epoch=shared_epoch` to the importer. Scene reads, including stellar flux,
time-series planet contrast and `scene.dynamics.solve`, take offsets from
the shared epoch. Pass `scene.epoch.days(jd=absolute_dates)` as host float64
so each scene can subtract its own first-sample offset before narrowing.
For varying float32 time arguments inside JIT, use the default first-sample
epoch and difference the dates on the host first. The conventions for time in
any scene are on [what a scene holds](the_scene.md).

## Reference: starspots and the stellar header

`Star.spots` of an imported star is either `None` or a `StarSpots` object from the
optional ExoVista spot extension. (A star of your own can hold the law of its spots
there, see [source models](source_models.md).) It stores `times_d` and geometry
arrays with shape `(n_times, n_spots)`:

| Field | Meaning |
|---|---|
| `latitude_deg`, `longitude_deg` | Recorded positions in the source's stellar coordinate convention |
| `area_m2` | Total spot area, including the umbra, converted from the FITS area units |
| `area_ratio` | Total spot area divided by umbra area |
| `umbra_temperature_K`, `penumbra_temperature_K` | Component temperatures from the stellar header, or `None` when absent |

A `Star` carries no free-form header. Host data a scene does not model
(`TEFF`, a target name, the original west-based `PA`) stays in the file; `RA`
and `DEC` are read onto the scene's sky frame. `skyscapes.io.exovista_header(path)`
returns the star extension's cards as a plain dictionary under uppercase keys,
excluding blank, `COMMENT`, and `HISTORY` cards:

The block needs an ExoVista file on disk, so it is not executed.

```python notest
from skyscapes.io import exovista_header, from_exovista

path = "path/to/exovista_system.fits"
scene = from_exovista(path, load_disk=False, local_zodi=None)
teff_K = exovista_header(path)["TEFF"]
```

The header dictionary stays outside the scene, so differences in the dictionary
do not prevent batching. To stack otherwise compatible scenes, load exactly one
planet from each file with `load_disk=False, local_zodi=None`. For example,
`planet_indices=[0]` selects the first planet. `from_exovista` builds one `Planet`
group per selected planet. A batch requires exactly one group and excludes disks,
local zodi, field sources and field galaxies.

The header does not supply
spot evolution or an evaluator for spatially resolved stellar intensity. A downstream
diameter-only coronagraph response does not acquire asymmetric
starspot leakage merely by loading `Star.spots`. That calculation
requires a surface-brightness model and an optical response evaluated
across the stellar disk.

## What the importer guarantees

- The importer converts three things that fail quietly: the stellar flux units, the
  disk's angle convention and the simulation clock.
- Each conversion is checked on the page, against the flux of a V = 4.83 star, the
  astronomical position angle of a header disk, and the J2000.0 origin.

The [load an ExoVista system how-to](../how-to/load_exovista.md) applies them to a file.
