# Source models

skyscapes represents an astrophysical scene as a tree of `eqx.Module`
sources. This page covers what each source type is, how they compose,
and which variant to reach for in a given situation.

The sky frame, the phase-angle definition and the node conventions are
orbix's; they are written down once in the
[orbix conventions page](https://orbix.readthedocs.io/en/latest/explanation/conventions.html)
and not repeated here. [Scene geometry and views](scene_geometry.md) lists the
conventions that are specific to skyscapes (disk orientation, scattering angle).

## The hierarchy

```mermaid
flowchart TB
    Scene["<b>Scene</b><br/>= Star + Planets + dynamics + optional Disk + optional local zodi"]
    Star["<b>Star</b><br/>(AbstractStar)"]
    Planet["<b>Planet</b><br/>Rp + physical_model"]
    Disk["<b>AbstractDisk</b><br/>circumstellar dust"]
    Zodi["<b>AbstractLocalZodi</b><br/>(local-zodi models)"]
    PM["<b>AbstractPhysicalModel</b><br/>photon flux / contrast"]

    Scene --> Zodi
    Scene --> Star
    Scene --> Planet
    Scene --> Disk
    Planet --> PM
```

A complete `Scene` is:

Interface sketch; the concrete classes are defined in the package.

```python notest
class Scene(eqx.Module):
    star: AbstractStar
    planets: tuple[Planet, ...]
    dynamics: orbix.system.System
    disk: AbstractDisk | None = None  # the only exozodi
    local_zodi: AbstractLocalZodi | None = None
    midplane_inc_deg: Array = 0.0
    midplane_position_angle_deg: Array = 0.0
    ...
```

The sky position is not a star property: `scene.ra_deg` and `scene.dec_deg` read the
`dynamics.frame` (ICRS degrees, set with `Scene.from_classical(..., ra_deg=, dec_deg=)`),
and are `None` for an unplaced scene.

Every level is an `eqx.Module`, which means: PyTree-registered for
JAX, fields are checked at construction, and `eqx.tree_at` works
end-to-end.

## Stars

Three concrete `AbstractStar` implementations:

| Class | When to use |
|---|---|
| `Star` | Tabulated stellar spectral flux, interpolated over wavelength and time with `interpax`. A single epoch is a static spectrum. ExoVista-loaded systems use this. |
| `FlatStar` | Simplification: constant flux independent of wavelength or time. Sandbox / testing / closed-form sanity checks. |
| `BlackbodyStar` | Planck blackbody spectrum from effective temperature, stellar radius, and distance. Static physical approximation for converting planet contrast to flux. |

Requires user-supplied stellar flux-density measurements.

```python notest
import jax

jax.config.update("jax_enable_x64", True)

from skyscapes.scene import Star, FlatStar, BlackbodyStar
import jax.numpy as jnp

# Realistic: wavelength + time dependence; days from the scene epoch
star = Star(
    wavelengths_nm=jnp.linspace(400, 1000, 60),
    times_d=jnp.array([0.0, 730.5]),
    flux_density_jy=...,  # shape (n_wl, n_time)
)

# Sandbox: constant flux
flat = FlatStar(
    flux_phot_per_nm_m2=1e9,
)

# Physical approximation: a solar-temperature blackbody at 10 pc
blackbody = BlackbodyStar(
    teff_K=5772.0,
    radius_m=6.957e8,
)

# All implement the same interface
print(star.photon_flux_density(wavelength_nm=550.0, time_d=365.0, dist_pc=10.0))
print(flat.photon_flux_density(wavelength_nm=550.0, time_d=365.0, dist_pc=10.0))
print(
    blackbody.photon_flux_density(
        wavelength_nm=550.0,
        time_d=365.0,
        dist_pc=10.0,
    )
)
```

How a `Star` is filled from an ExoVista file, including units and starspots, is on the [ExoVista page](exovista.md).

`Star` is the canonical choice for any real target -- it ingests
ExoVista-style time- and wavelength-dependent flux tables. `FlatStar`
is the sandbox stand-in when you only need a single constant flux
value.

`BlackbodyStar` evaluates the Planck function in photon units and returns
the observer flux in photons/s/m^2/nm. Following Rybicki and Lightman
(1979), *Radiative Processes in Astrophysics*, the surface flux is
`pi * B_photon`, diluted by `(radius_m / (dist_pc * pc2m))**2` at the
observer. All stars expose `angular_diameter_arcsec(dist_pc)`, and
`photon_flux_density` multiplies the private `_photon_flux_density` hook by
`flux_scale` (see [source brightness](flux_scale.md)). Apparent-flux
`Star` and `FlatStar` ignore the supplied distance and return their
`fixed_diameter_arcsec` value. Wavelengths are in nanometers,
and the result retains their shape. The spectrum is static, so `time_d` is ignored. Both `jax.jit`
and `jax.vmap` over wavelength are supported.

`flux_density_jy` is the observer's disk-integrated spectral flux
density, shape `(n_wl, n_time)`. `Star` converts this table once to photon
density at construction. `photon_flux_density` interpolates that photon table
and returns photons/s/m^2/nm.
`spectral_breaks_nm()` exposes table breakpoints for every interpolation method.
A Gauss-Legendre rule split at the knots integrates a linear photon table
exactly, even at order one. A rule that is not split at the knots integrates
the table exactly through `Scene.sources` instead (see
[band integrals](band_integrals.md)). Direct construction uses cubic interpolation by
default; stars imported with `from_exovista` use linear interpolation
(`interpolation_method="linear"`) to avoid overshooting nonnegative
samples. Multi-epoch tables return NaN outside their time range.
A single-epoch table is static at any
time, while the wavelength range remains bounded.
`Star.wavelengths_nm` exposes the tabulated wavelength grid in nm without
copying it. `Star.wavelength_range_nm` returns its minimum and maximum
as a tuple of Python floats. Both properties are read-only.

## Planets

`Planet` owns the planet radii (`Rp_Rearth`) and a physical model
(from `skyscapes.physical_model`). Orbital state, masses, and observer
distance live on the shared `Scene.dynamics` object.

```python
import jax.numpy as jnp

from skyscapes.scene import Planet
from skyscapes.physical_model import LambertianPhysicalModel

physical_model = LambertianPhysicalModel(Ag=jnp.array([0.3]))
planet = Planet(
    Rp_Rearth=jnp.array([1.0]),
    physical_model=physical_model,
)
```

A single `Planet` instance carries `K` planets that share the same
physical-model type -- every per-planet field
(``Rp_Rearth``, model parameters)
is an array of length `K`. This is the "per-Planet-type batching"
convention; heterogeneous planets (different physical-model classes)
go into `Scene.planets` as a tuple of `Planet` instances.

`Scene.from_scenes` packs unbatched scenes into one batch, and `to_scenes`
unpacks it. Every leaf of the result is a `jax.Array` in the active dtype
(integers and booleans keep their kind). The `device` argument of both
(and of `from_table`) says where those leaves live. The default, `None`,
uses the JAX default device and leaves the arrays uncommitted, so a
computation places them as it needs (a scene that was never packed comes
back from `to_scenes` unchanged, with its arrays' own placement).
`device="cpu"` commits the batch to the
CPU device: a jitted computation follows its committed arguments, so it runs
on the CPU, or raises when it also receives arrays committed to an
accelerator. Pass a JAX device or sharding to commit the batch there.

`Scene.from_classical` takes masses in solar masses and orbital-element
arrays in flattened scene order. It sorts the Jacobi chain by `a_AU` on
the host by default; supply an explicit `order` permutation when building
from traced elements. The scene keeps the original planet order for
observables. `epoch_d`, `time_d`, and stored `times_d` are days from the
scene epoch. The read-only `system.epoch` returns `dynamics.frame.epoch`.
Convert absolute dates once on the host with
`time_d = system.epoch.days(jd=absolute_dates)`; pass only offsets to JAX.

```python
import jax.numpy as jnp

from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import Planet

# Two planets sharing a Lambertian physical model
two_planet = Planet(
    Rp_Rearth=jnp.array([1.0, 11.2]),
    physical_model=LambertianPhysicalModel(Ag=jnp.array([0.3, 0.5])),
)
```

`Scene.planet_flux_densities` delegates to each physical model's
photon-flux method, supplying geometry and observer distance.
`SumPhysicalModel` combines reflected and thermal components for one planet; see [Physical models](physical_models.md) for its common
`(K, T)` flux and contrast interfaces.

## Disks

`AbstractDisk` has several concrete implementations under
`skyscapes.disk`:

| Class | What it is |
|---|---|
| `ExovistaDisk` | Disk loaded from an ExoVista FITS file; runtime-tabulated brightness map |
| `ExovistaParametricDisk` | Three-component Henyey-Greenstein fit to an ExoVista disk; differentiable surrogate |
| `GraterDisk` | Two-power-law density × Henyey-Greenstein scattering; parametric / synthetic |
| `CompositeDisk` | Sum of any other disks (e.g. main disk + a clump) |

Disks return `photon_radiance(wavelength_nm, time_d, *, star, dist_pc,
inclination_deg, position_angle_deg, grid)`:
an `Image` in ph s^-1 m^-2 nm^-1 sr^-1 on a caller-owned arcsec `PixelGrid`
with `SkyOrientation`. Call `image.integrated()` for per-pixel photon flux density. Leading image axes match the wavelength array.
The native ExoVista cube is host contrast per pixel; its radiance divides by
the native pixel solid angle before resampling as a density. Composites ask
every component to render on the requested grid before summation.

Parametric disks carry a typed `amplitude` and no orientation. The orientation
belongs to the scene: `Scene.midplane_inc_deg` (zero face-on) and
`Scene.midplane_position_angle_deg` (major axis north through east) are array
leaves, so a fit can free them, and the scene passes them to every disk read.
A disk read on its own takes the same two angles as required keyword arguments
(`inclination_deg`, `position_angle_deg`). A composite reads every component at
the one orientation. Stored cubes retain their native sky geometry and accept
and ignore the angles. No detector handedness is implicit.

```python
import jax.numpy as jnp
from zodi import SurfaceBrightnessDust
from optixstuff.grids import PixelGrid, SkyOrientation
from skyscapes.disk import GraterDisk
from skyscapes.scene import FlatStar

star = FlatStar(flux_phot_per_nm_m2=1e9)

disk = GraterDisk(
    sma_AU=1.0,
    alpha_in=5.0,
    alpha_out=-5.0,
    ksi0_AU=0.03,
    gamma=2.0,
    beta=1.0,
    rmin_AU=0.1,
    rmax_AU=3.0,
    wavelengths_nm=jnp.array([400.0, 1000.0]),
    g_HG_grid=jnp.array([0.3, 0.3]),
    Ag_grid=jnp.array([0.5, 0.5]),
    amplitude=SurfaceBrightnessDust(level=3),
    n_slices_los=48,
)
grid = PixelGrid.regular((101, 101), 0.01, "arcsec", orientation=SkyOrientation(0.0))
image = disk.photon_radiance(
    550.0,
    0.0,
    star=star,
    dist_pc=10.0,
    grid=grid,
    inclination_deg=0.0,
    position_angle_deg=0.0,
)
```

A standalone read tilts the same disk by passing other angles; a scene holds
the same two angles as `midplane_inc_deg` and `midplane_position_angle_deg`
and reads the same image:

```python continuation
tilted = disk.photon_radiance(
    550.0,
    0.0,
    star=star,
    dist_pc=10.0,
    grid=grid,
    inclination_deg=60.0,
    position_angle_deg=35.0,
)
```

`DensityDust` instead supplies a multiplier of the named profile, with
`profile_id="grater-1999"` or `"exovista-parametric"`. Conversion requires
`density_level(amplitude, profile, star=star, dist_pc=distance)`; its inverse
is `surface_brightness_level(density, profile, calibration=template, ...)`.
The face-on LOS integral at the calibration radius fixes the normalization.
The default Vega V zero point is 3636 Jy, flat in frequency; `zero_point_jy`
overrides it for another calibration. AB uses the hwoutils AB definition.

A magnitude is a band quantity, so the calibration averages over a
`calibration_band` (an `optixstuff.spectral.Band` centred on the passband
center; construction checks it). The default for V is a top hat from 506 to
594 nm, and the zero-magnitude photon density is its mean over that band. Which
star enters depends on `luminosity_rule`:

- The default `"band"` rule builds the host magnitude from the same flux that
  divides the level, so the flux cancels: `density_level` does not read the
  star, a star with no flux at 550 nm is no special case, and the level is
  the same for any star. The rendered disk is that level times the star at
  each wavelength.
- The `"bolometric"` rule divides by the host flux in the band, so a point
  sample on a spectral line would put the line into the level. The star is
  averaged instead: `star.calibration_flux_density(band, time_d, dist_pc=...)`.
  A smooth star uses an eight-point Gauss rule. A tabulated `Star` refuses, and
  the mean comes from `Scene.sources`: build one quadrature per band of
  `Scene.calibration_bands()`, `Quadrature.build((band,))`, and pass them with
  the exposure's to `Resolution.build((quadrature, *calibration), *scene.spectral_tables())`.
  `Sources.node_star()` then carries the band means, and
  `density_level(..., star=sources.node_star())` reads them. The calibration is
  at the scene epoch, as before. A passband other than V needs an explicit
  `calibration_band` under this rule.

Set the band on a parametric disk (`GraterDisk(..., calibration_band=Band(...))`).

For retrievals on a real disk, fit `ExovistaParametricDisk` to the
ExoVista data once, then use the parametric form in the inference
loop.

### Analytic exozodi

`scene.disk` is the scene's only exozodi. An analytic exozodi is a disk too:
`AYOExozodi(level_zodis=3.0)` is the AYO analytic exozodi, whose radiance depends only on the projected physical separation from the
star. It ignores time, the star and the midplane angles, and diverges at
zero separation.

## Zodi (backgrounds)

Backgrounds are anything in the field of view that is not part of the
planetary system itself. Local zodiacal-light models live in skyscapes and
are attached to the `Scene`; the `zodi` library supplies their physics.

Three variants implement `AbstractLocalZodi.photon_radiance(wavelength_nm,
sky_frame, time_d)`, returning ph/s/m^2/nm/sr (the public method applies
`flux_scale` to the private `_photon_radiance` hook each variant implements). The model is given the scene's
`SkyFrame` and the time in days from its epoch, and derives what it needs:

| Class | What it is |
|---|---|
| `AYOZodi` | AYO-convention defaults: fixed V-band magnitude × Leinert wavelength-dependent colour correction. Sightline-independent; the frame and time are ignored. |
| `LeinertZodi` | Full Leinert+1998 position-dependent model: surface brightness varies with ecliptic latitude and solar longitude, which it derives from the frame's position and the time. Raises when the scene has no sky position. |
| `PrecomputedZodi` | Wraps an externally computed photon-radiance array in per-steradian units (e.g. from EXOSIMS) for fast lookup. The frame and time are accepted but ignored. |

Requires user-supplied zodiacal flux arrays and a configured system.

```python notest
from skyscapes import AYOZodi, LeinertZodi, PrecomputedZodi
import jax.numpy as jnp

# Sandbox / AYO-compatible
zodi = AYOZodi(
    surface_brightness_mag_arcsec2=22.0,
)

# Realistic position-dependent
zodi = LeinertZodi()

# Externally computed
zodi = PrecomputedZodi(
    wavelengths_nm=...,
    radiance_phot_per_s_m2_nm_sr=...,
)

scene = eqx.tree_at(lambda s: s.local_zodi, scene, zodi, is_leaf=lambda x: x is None)
# or pass local_zodi=zodi to Scene(...) / Scene.from_classical(...)
```

The `AbstractLocalZodi` base class covers all three:

```python
from skyscapes import AbstractLocalZodi


def my_function(zodi: AbstractLocalZodi):
    # accepts any local-zodi model
    ...
```

For the geometry `LeinertZodi` derives (ecliptic latitude, helioecliptic
longitude), see
[local zodi + telescope geometry](local_zodi_geometry.md).
