---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Source models

A scene needs a star, planets, perhaps a disk and always some zodiacal light, and
each has more than one reasonable model. A planet-finding yield calculation wants the
cheapest model that is not wrong, a retrieval wants the most detailed one, and the
reader has to choose. This page opens each kind of source, shows what its variants look like, and ends each section
with which one to pick. skyscapes represents an astrophysical scene as a tree of
`eqx.Module` sources.

The sky frame, the phase-angle definition and the node conventions are orbix's; they
are written down once in the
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

A `Scene` holds one star, a tuple of planets, the shared `dynamics`, and the optional
`disk` (the only exozodi) and `local_zodi`. [The scene](the_scene.md) describes it in
full. The sky position is not a star property: `scene.ra_deg` and `scene.dec_deg` read
the `dynamics.frame` (ICRS degrees, set with
`Scene.from_classical(..., ra_deg=, dec_deg=)`), and are `None` for an unplaced scene.

Every level is an `eqx.Module`, which means: PyTree-registered for JAX, fields are
checked at construction, and `eqx.tree_at` works end-to-end.

## Stars

### Three stars, one question

Every star answers one question: how many photons per second per square metre per
nanometre arrive at the observer, given a wavelength, a time and a distance. Three
concrete `AbstractStar` implementations answer it at different levels of detail. Let's
build one of each for a Sun-like star at 10 pc and ask them all.

```{code-cell} ipython3
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.constants import (
    Rsun2m,
    c,
    h,
    k_B,
    nm2m,
    pc2m,
)
from hwoutils.conversions import jy_to_photons_per_nm_per_m2

from skyscapes.io import from_phoenix
from skyscapes.scene import BlackbodyStar, FlatStar

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

blackbody = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)
phoenix = from_phoenix(
    5800.0, 4.5, dist_pc=10.0, radius_m=Rsun2m, wavelength_range_nm=(400.0, 900.0)
)
level = blackbody.photon_flux_density(wavelength_nm=550.0, time_d=0.0, dist_pc=10.0)
flat = FlatStar(flux_phot_per_nm_m2=level)

wavelength_nm = jnp.linspace(400.0, 900.0, 1500)
stars = {"FlatStar": flat, "BlackbodyStar": blackbody, "Star (PHOENIX table)": phoenix}

fig, ax = plt.subplots(figsize=(6.6, 3.6), layout="constrained")
for name, star in stars.items():
    flux = star.photon_flux_density(wavelength_nm, 0.0, dist_pc=10.0)
    ax.plot(wavelength_nm, flux / 1e6, label=name, lw=0.8 if "Star (" in name else 1.4)
ax.set_xlabel("Wavelength [nm]")
ax.set_ylabel("Photon flux density\n" r"[$10^6$ ph s$^{-1}$ m$^{-2}$ nm$^{-1}$]")
ax.legend(frameon=False)
plt.show()

for name, star in stars.items():
    print(f"{name:22s} at 550 nm: {float(star.photon_flux_density(550.0, 0.0, dist_pc=10.0)):.3e}")
```

The flat star is a single number, chosen here to match the blackbody at 550 nm. The
blackbody is a smooth curve set by a temperature and a radius. The tabulated star
has the lines of a real atmosphere. The flat star matches the blackbody at 550 nm by
construction; the blackbody and the tabulated star differ by about ten percent there
and by more elsewhere. They all implement the same interface, so a
scene can swap one for another with `eqx.tree_at`.

- `FlatStar`: constant flux independent of wavelength or time. A sandbox for
  testing and closed-form sanity checks.
- `BlackbodyStar`: a Planck spectrum from an effective temperature, a stellar radius
  and the distance. A static physical approximation for converting planet contrast to
  flux.
- `Star`: a tabulated spectral flux over wavelength and time. A single epoch is a static spectrum. ExoVista-loaded systems and PHOENIX
  stars (`skyscapes.io.from_phoenix`, see [the PHOENIX how-to](../how-to/phoenix_star.md))
  use this.

### What the blackbody computes

Before trusting the blackbody number, estimate it. The Sun's absolute V magnitude is
4.83, so at 10 pc it has V of 4.83. A zero-magnitude source has a flux of about
$10^8$ photons per second per square metre per nanometre in V, and 4.83 magnitudes
dim it by $10^{-0.4 \times 4.83}$.

```{code-cell} ipython3
zero_magnitude = jy_to_photons_per_nm_per_m2(3636.0, 550.0)  # Vega, Johnson V
print(f"zero-magnitude flux in V: {zero_magnitude:.2e}")
print(f"estimate for the Sun at 10 pc: {zero_magnitude * 10 ** (-0.4 * 4.83):.2e}")
print(f"BlackbodyStar:                {float(level):.2e}")
```

The estimate and the blackbody agree to a few percent. The blackbody follows
Rybicki and Lightman (1979), *Radiative Processes in Astrophysics*. The photon
radiance of a blackbody is

$$
B_\mathrm{ph}(\lambda) = \frac{2c}{\lambda^4}\,\frac{1}{e^{hc/\lambda k_B T} - 1},
$$

the surface flux is $\pi B_\mathrm{ph}$, and the observer sees it diluted by
$(R/d)^2$ for stellar radius $R$ and distance $d$. In words: the star's surface sends
$\pi B_\mathrm{ph}$ photons per second per square metre per nanometre, and a distant
observer collects the fraction of that spread over a sphere of radius $d$ that fits
the star's disk. The cell below evaluates the three factors by hand.

```{code-cell} ipython3
wl_m = 550.0 * nm2m
planck = 2 * c / wl_m**4 / np.expm1(h * c / (wl_m * k_B * 5772.0))  # per m, per sr
by_hand = np.pi * planck * (6.957e8 / (10.0 * pc2m)) ** 2 * nm2m  # per nm
print(f"by hand: {by_hand:.6e}   BlackbodyStar: {float(level):.6e}")
```

The same three factors over the whole band. The factor of $\pi$ changes the scale of the
Planck curve and not its shape, so the first panel draws the surface flux $\pi B_\mathrm{ph}$
and the second dilutes it to the observer, where the dots are `BlackbodyStar` itself.

```{code-cell} ipython3
wl = np.linspace(400.0, 900.0, 200)
planck_nm = 2 * c / (wl * nm2m) ** 4 / np.expm1(h * c / (wl * nm2m * k_B * 5772.0)) * nm2m
dilution = (6.957e8 / (10.0 * pc2m)) ** 2
steps = [
    (np.pi * planck_nm / 1e23, r"Surface flux $\pi B_\mathrm{ph}$ [$10^{23}$ ph s$^{-1}$ m$^{-2}$ nm$^{-1}$]"),
    (np.pi * planck_nm * dilution / 1e6, r"At the observer [$10^6$ ph s$^{-1}$ m$^{-2}$ nm$^{-1}$]"),
]
color = ep.style.role("star")
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), layout="constrained")
for ax, (curve, label) in zip(axes, steps):
    ax.plot(wl, curve, color=color)
    ax.set_xlabel("Wavelength [nm]")
    ax.set_ylabel(label)
axes[1].plot(wl[::25], blackbody.photon_flux_density(jnp.asarray(wl[::25]), 0.0, dist_pc=10.0) / 1e6, "o", ms=4, color="k")
plt.show()
```

### The table behind a `Star`

`flux_density_jy` is the observer's disk-integrated spectral flux density, shape
`(n_rows, n_time)`. `Star` converts this table once to photon density at construction,
and `photon_flux_density` reads that photon table and returns photons/s/m$^2$/nm.
`held` says what the numbers of the table are and has no default: see
[Bring a spectrum](#bring-a-spectrum). Multi-epoch tables return NaN outside their time
range, while a single-epoch table is static at any time and its wavelength range remains
bounded. `Star.wavelengths_nm` and `Star.wavelength_range_nm` expose the grid, which
for a table of bins is their edges. `spectral_breaks_nm()` exposes the same grid, which
the [band integrals](band_integrals.md) page uses.

```{code-cell} ipython3
print(phoenix.wavelength_range_nm)
print("diameter [arcsec]:", float(phoenix.angular_diameter_arcsec(10.0)))
```

All stars expose `angular_diameter_arcsec(dist_pc)`, and `photon_flux_density`
multiplies the private `_photon_flux_density` hook by `flux_scale` (see
[source brightness](flux_scale.md)). Every `Star` table holds the flux at the
observer, including those read from ExoVista. Both `Star` and `FlatStar` ignore
`dist_pc` and return `fixed_diameter_arcsec` for the diameter. Wavelengths are in
nanometres, the result retains their shape, and both `jax.jit` and `jax.vmap` over
wavelength are supported. How a `Star` is filled from an ExoVista file, including
units and starspots, is on the [ExoVista page](exovista.md).

### A star that turns and has spots

A dark spot takes light from the star. As the star turns it also shifts the spectral
line: while the spot is on the half that comes towards us, the light that is missing is
blue, and the star seems to recede.

Around a spot lies a larger region that is a little brighter than the rest, above all
near the limb. It gives light back, and it shifts the line more than the spot does on a
star like the Sun: less gas rises there, and gas that rises towards us is what makes the
line of a quiet star blue. Such shifts of a few m/s are larger than what an Earth does to
its star.

`SpotLaw` says how strong the spots are, how fast the star turns and how long a spot
lives. Pass it as `spots=` to a `BlackbodyStar`, a `FlatStar` or a single-date
`Star`. A `Star` tabulated at several dates refuses a law because its table
already includes the variations. Drawing spots or computing their velocities
requires a positive stellar radius. For `FlatStar` and `Star`, give a positive
`fixed_diameter_arcsec`. Let us draw some spots and look at the light and the
velocity that they make together.

```{code-cell} ipython3
from skyscapes.scene import SpotLaw

spots = SpotLaw(
    strength=1e-3,  # square root of the time mean of the sum of squared spot area fractions
    rotation_d=25.0,
    life_d=40.0,
    darkness=0.3,  # share of the light that is gone under a spot
    faculae=0.5,  # what the bright regions add at the limb, for each part of a spot
    convection_m_per_s=3000.0,
    inclination_deg=70.0,
)
spotted = BlackbodyStar(teff_K=5772.0, radius_m=Rsun2m, spots=spots)

dates_d = np.linspace(0.0, 150.0, 601)
drawn = spots.draw(jax.random.key(0), dates_d, spotted.radius_m, alive=6)
light, velocity = spots.light_and_velocity(drawn, spotted.radius_m)

fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.4), sharex=True, layout="constrained")
axes[0].plot(dates_d, -1e3 * light, color=color)
axes[0].set_ylabel("Change of light\n[parts per thousand]")
axes[1].plot(dates_d, velocity, color=color)
axes[1].set_ylabel("Velocity added [m/s]")
axes[1].set_xlabel("Date [d]")
plt.show()
```

The light falls when a spot comes to the front, and the velocity rises with it. The steps
are spots that appear. In the law they appear at full size, on a real star within days.

Nobody knows the spots of another star, but the law says what they have in common from
date to date. Over a turn, light and velocity are sums of a few waves with random
strengths, and the same strengths make both. So the law gives the covariance of any
velocities and any brightness of the star. A fit can use that covariance to model
the noise from spots.

```{code-cell} ipython3
when = jnp.zeros(1)
seen = jnp.concatenate(
    (spots.light(when), spots.velocity_m_per_s(when, spotted.radius_m))
)
covariance = spots.covariance(jnp.zeros(2), seen)
scatter = jnp.sqrt(jnp.diag(covariance))
print(f"scatter of the light {scatter[0]:.1e}, of the velocity {scatter[1]:.2f} m/s")
print(f"correlation at one date {covariance[0, 1] / scatter.prod():.2f}")
```

Leave out `faculae` on a star that has them, and a fit that reads the brightness takes
the light for that of dark spots alone. The error that it then quotes for a planet can be
nearly two times too small. What the law leaves out itself, such as the darkening of the
disk towards its limb, costs less and is in the documentation of `SpotLaw`. The spectrum
of the star is that with its usual spots and does not follow them, so an image of the star
does not change.

### Which star to use

Use `Star` for any real target, including every ExoVista system and every PHOENIX
model. Use `BlackbodyStar` when you need a physical flux and a smooth spectrum and a
temperature and radius are all you know. Use `FlatStar` only for tests.

## Planets

A `Planet` owns the planet radii (`Rp_Rearth`) and a physical model, one of the
classes in `skyscapes.physical_model`. Orbital state, masses and observer distance
live on the shared `Scene.dynamics` object. A single `Planet` instance carries $K$
planets that share the same physical-model type, so every per-planet field (`Rp_Rearth`,
model parameters) is an array of length $K$. Let's build one with two planets.

```{code-cell} ipython3
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import Planet

two_planet = Planet(
    Rp_Rearth=jnp.array([1.0, 11.2]),
    physical_model=LambertianPhysicalModel(Ag=jnp.array([0.3, 0.5])),
)
print(two_planet)
```

The printout reads `K=2`, one radius and one albedo per planet. The two planets'
Lambert contrast over phase angle, each at its own distance from the star (1 and
5.2 AU), shows what one entry per planet carries.

```{code-cell} ipython3
from skyscapes.geometry import Geometry

beta = jnp.linspace(0.0, jnp.pi * 0.98, 100)[None, :] * jnp.ones((2, 1))
distance_AU = jnp.array([[1.0], [5.2]]) * jnp.ones((2, 100))
seen = Geometry.at_phase(beta, distance_AU, two_planet.Rp_Rearth)
two_contrast = two_planet.physical_model.contrast(550.0, seen)
names = ["Earth-like", "Jupiter-like"]
planet_styles = ep.style.SourceStyles(names)
fig, ax = plt.subplots(figsize=(5.8, 3.2), layout="constrained")
for k, name in enumerate(names):
    ax.semilogy(jnp.rad2deg(beta[k]), two_contrast[k], color=planet_styles[name]["color"], label=name)
ax.set_xlabel("Phase angle [deg]")
ax.set_ylabel("Contrast at 550 nm")
ax.legend(frameon=False)
plt.show()
```

This is the per-planet-type batching convention. Planets whose physical models are different
classes go into `Scene.planets` as a tuple of `Planet` instances, one per class.

A `CoolingPlanet` has ages and cooling tracks where `Planet` has radii: see [from mass and age](../how-to/grid_atmospheres.md#from-mass-and-age).

The printout is the whole planet group. How a `Planet` is placed on an orbit and read
through a scene is on the [first scene tutorial](../tutorials/first_scene.md); the details
of ordering and time conversion are in the reference section at the end of this page.

## Disks

### What a disk looks like

A disk returns an `Image` of radiance on a caller-owned pixel grid. Let's render a
parametric disk (built from its components) face-on and tilted by 60 degrees to see what the classes
produce.

```{code-cell} ipython3
from optixstuff.grids import PixelGrid, SkyOrientation
from zodi import SurfaceBrightnessDust

import skyscapes
from skyscapes.disk import (
    AnchoredHenyeyGreensteinPhase,
    GaussianVerticalProfile,
    ParametricDisk,
    TwoPowerLawRadialProfile,
)

# A surface density that peaks at peak_radius_AU with inner and outer slopes, a Gaussian
# vertical layer of e-folding height 0.03 AU at 1 AU that flares linearly with radius,
# and a Henyey-Greenstein phase function, under a surface-brightness amplitude.
disk = ParametricDisk(
    surface_density=TwoPowerLawRadialProfile(
        peak_radius_AU=1.0,
        inner_slope=6.0,
        outer_slope=-4.0,
        inner_radius_AU=0.1,
        outer_radius_AU=3.0,
        taper_width_AU=0.1,
    ),
    vertical=GaussianVerticalProfile(
        e_folding_height_AU=0.03, flaring_index=1.0, height_radius_AU=1.0
    ),
    phase=AnchoredHenyeyGreensteinPhase(g=jnp.array([0.3])),
    amplitude=SurfaceBrightnessDust(level=3),
    n_los_nodes=48,
)
grid = PixelGrid.regular((81, 81), 0.01, "arcsec", orientation=SkyOrientation(0.0))

fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained")
for ax, (inclination, angle) in zip(axes, [(0.0, 0.0), (60.0, 35.0)]):
    image = disk.photon_radiance(
        550.0,
        0.0,
        star=blackbody,
        dist_pc=10.0,
        grid=grid,
        inclination_deg=inclination,
        position_angle_deg=angle,
    )
    skyscapes.viz.plot_disk_radiance(
        image.data,
        pixel_scale_arcsec=grid.step,
        incl_deg=inclination,
        position_angle_deg=angle,
        dist_pc=10.0,
        ax=ax,
    )
    ax.set_title(f"inclination {inclination:.0f} deg")
    ax.set_xlabel("East offset [arcsec]")
    ax.set_ylabel("North offset [arcsec]")
    for child in ax.child_axes:
        child.set_ylabel(r"Disk radiance [ph s$^{-1}$ m$^{-2}$ nm$^{-1}$ sr$^{-1}$]")
plt.show()
```

Each panel has its own color scale, so compare the two by their colorbars and not by their
colors. The same disk along a line through the star, face-on,
shows its radial profile: the radiance peaks just inside `peak_radius_AU`, where the surface density peaks (the
starlight it scatters dims as the inverse square of the radius), falls off with the
inner and outer slopes, and drops to zero at the outer truncation radius, 3 AU here.

```{code-cell} ipython3
face_on = disk.photon_radiance(
    550.0, 0.0, star=blackbody, dist_pc=10.0, grid=grid, inclination_deg=0.0, position_angle_deg=0.0
)
offset_AU = np.arange(1, 41) * 0.01 * 10.0  # arcsec per pixel times pc is AU
fig, ax = plt.subplots(figsize=(5.8, 3.2), layout="constrained")
ax.loglog(offset_AU, np.asarray(face_on.data)[40, 41:81] / 1e9)
ax.axvline(1.0, ls="--", color="gray", label="peak_radius_AU")
ax.set_xlabel("Offset from the star [AU]")
ax.set_ylabel("Disk radiance\n" r"[$10^9$ ph s$^{-1}$ m$^{-2}$ nm$^{-1}$ sr$^{-1}$]")
ax.legend(frameon=False)
plt.show()
```

Parametric disks carry a typed `amplitude` and no orientation: the scene owns it, as
`Scene.midplane_inc_deg` and `Scene.midplane_position_angle_deg`, and a disk read on its
own takes `inclination_deg` and `position_angle_deg` as required keywords, as above.
The conventions are on the [scene geometry page](scene_geometry.md). A disk returns
`photon_radiance(wavelength_nm, time_d, *, star, dist_pc, inclination_deg,
position_angle_deg, grid)` in ph s$^{-1}$ m$^{-2}$ nm$^{-1}$ sr$^{-1}$ on an arcsec
`PixelGrid` with `SkyOrientation`. Call `image.integrated()` for per-pixel photon flux
density. Leading image axes match the wavelength array.

### The disk classes

`AbstractDisk` has several concrete implementations under `skyscapes.disk`.

- `ExovistaDisk`: a disk loaded from an ExoVista FITS file, a runtime-tabulated
  brightness map. The native cube is host contrast per pixel; its radiance divides by
  the native pixel solid angle before resampling as a density.
- `ParametricDisk`: a disk composed of a surface density, a vertical law, a phase
  function, an optional scattering spectrum and an amplitude, all under
  `skyscapes.disk`. The line-of-sight integrator is shared by every composition.
  `from_augereau` builds the disk of the Augereau et al. (1999) parametrization, the
  literature convention for scattered-light disk fits, and `from_exovista` an ExoVista
  disk component; both return ordinary `ParametricDisk` instances, and any other composition (a spline radial profile, a
  Gaussian ring, a major-axis dipole) is built from the same components.
- `CompositeDisk`: the sum of any other disks, such as a main disk and a clump. It asks
  every component to render on the requested grid before summation.

The brightness calibration of parametric disks has its own page: [Disk
calibration](disk_calibration.md).

### Analytic exozodi

`scene.disk` is the scene's only exozodi, and an analytic exozodi is a disk too.
`AYOExozodi(level_zodis=3.0)` follows the analytic exozodi model of Altruistic
Yield Optimization (AYO, Stark et al. 2014, Eq. C4). The level is in zodis,
multiples of the Solar System's zodiacal dust. The radiance scales with the host
star's flux at 10 pc and follows the star's colour. It depends on projected
separation from the star and ignores the midplane angles.

The radiance rises as the inverse square of the separation down to the stellar
limb or `inner_radius_AU`, whichever is farther out. It is zero inside that edge.
For a point star, give a finite positive `inner_radius_AU` or integration over
the cells of a lattice fails.

The exozodi's radiance along a line through the star, for two levels, shows its
dependence on separation.

```{code-cell} ipython3
from skyscapes.disk import AYOExozodi

fig, ax = plt.subplots(figsize=(5.8, 3.2), layout="constrained")
for level_zodis in (1.0, 3.0):
    exozodi = AYOExozodi(level_zodis=level_zodis).photon_radiance(
        550.0, 0.0, star=blackbody, dist_pc=10.0, grid=grid, inclination_deg=0.0, position_angle_deg=0.0
    )
    ax.loglog(offset_AU, np.asarray(exozodi.data)[40, 41:81] / 1e9, label=f"{level_zodis:.0f} zodi")
ax.set_xlabel("Projected separation [AU]")
ax.set_ylabel("Exozodi radiance\n" r"[$10^9$ ph s$^{-1}$ m$^{-2}$ nm$^{-1}$ sr$^{-1}$]")
ax.legend(frameon=False)
plt.show()
```

### Which disk to use

Use `ExovistaDisk` to reproduce a simulated system exactly. Use a `ParametricDisk` when the disk's parameters are fitted or varied. Use
`AYOExozodi` for a yield calculation that needs only a level in zodis.

## Zodi (backgrounds)

### The three zodi models

Backgrounds are anything in the field of view that is not part of the planetary
system itself. Local zodiacal-light models live in skyscapes and are attached to the
`Scene`; the `zodi` library supplies their physics. Three variants implement
`AbstractLocalZodi.photon_radiance(wavelength_nm, sky_frame, time_d)`, returning
ph/s/m$^2$/nm/sr (the public method applies `flux_scale` to the private
`_photon_radiance` hook each variant implements). The model is given the scene's
`SkyFrame` and the time in days from its epoch, and derives what it needs.

- `AYOZodi`: the default surface brightness is 23 AB magnitudes per square arcsecond
  at 550 nm (Stark et al. 2014). The colour follows Table 19 of Leinert et al. (1998).
  The model ignores the frame and time.
- `LeinertZodi`: the full Leinert et al. (1998) position-dependent model. The surface
  brightness varies with ecliptic latitude and solar longitude, which it derives from
  the frame's position and the time. It raises when the scene has no sky position or
  no date.
- `PrecomputedZodi`: wraps an externally computed photon-radiance array in
  per-steradian units (for example from EXOSIMS) for fast lookup. It takes `held`, as
  in [Bring a spectrum](#bring-a-spectrum). The frame and time
  are accepted but ignored.

### How much the choice matters

The two analytic models differ in whether the sightline matters. The cell below
evaluates the Leinert table at two longitudes from the Sun, measured along the ecliptic
(the plane of the planets' orbits), as the ecliptic latitude above that plane
grows (the [local zodi geometry](local_zodi_geometry.md) page draws both angles), and draws the constant `AYOZodi` beside it.

```{code-cell} ipython3
import zodi

from skyscapes import AYOZodi

latitude_deg = jnp.linspace(0.0, 90.0, 91)
fig, ax = plt.subplots(figsize=(6.2, 3.6), layout="constrained")
for longitude_deg in (90.0, 135.0):
    radiance = zodi.specific_intensity(
        longitude_deg, latitude_deg, 550.0, photon_units=True, anchor="table19"
    ) / 1000.0  # per micron to per nm
    ax.plot(latitude_deg, radiance / 1e9, label=rf"Leinert, $\Delta\lambda_\mathrm{{ecl}}$ = {longitude_deg:.0f} deg")
ayo = AYOZodi().photon_radiance(550.0, None, 0.0)
ax.axhline(float(ayo) / 1e9, ls="--", color="gray", label="AYOZodi")
ax.set_xlabel(r"Ecliptic latitude $\beta_\mathrm{ecl}$ [deg]")
ax.set_ylabel("Radiance at 550 nm\n" r"[$10^9$ ph s$^{-1}$ m$^{-2}$ nm$^{-1}$ sr$^{-1}$]")
ax.legend(frameon=False)
plt.show()
```

A target near the ecliptic sits in a zodiacal light a few times brighter than one at
the pole, which the constant model cannot show. At 90 degrees from the Sun the constant
model equals the table at a latitude of 45 degrees. On the ecliptic the table is 2.5 times
brighter, and at the pole it is a quarter dimmer. How the two angles are derived for a
given target is on the [local zodi geometry page](local_zodi_geometry.md).

### Which zodi to use

Use `AYOZodi` for yield estimates that follow the AYO conventions or when the sky
position is unknown. Use `LeinertZodi` when the target position and the time of year
matter, and `PrecomputedZodi` to reuse radiances computed elsewhere. The base class
`AbstractLocalZodi` covers all three, so a function that accepts a zodi can be written
once against it. A zodi is swapped into a scene with
`eqx.tree_at(lambda s: s.local_zodi, scene, zodi, is_leaf=lambda x: x is None)`, or
passed as `local_zodi=` to `Scene.from_classical`.

## Reference: planets inside a scene

`Scene.from_classical` takes masses in solar masses and orbital-element arrays in
flattened scene order. It sorts the Jacobi chain (each planet placed relative to the barycentre of the star and the planets inside it) by `a_AU` on the host by default;
inside a compiled function (`jax.jit`, `vmap`, `grad`) the axes have no values yet, so several
planets need their `order` stated: the indices from the innermost planet outward, such as
`order=(1, 0)` if the second of two is the inner one. The scene
keeps the original planet order for observables. `epoch_d`, `time_d` and stored
`times_d` are days from the scene epoch, and the read-only `scene.epoch` returns
`dynamics.frame.epoch`. Convert absolute dates once on the host with
`time_d = scene.epoch.days(jd=absolute_dates)`; pass only offsets to JAX.

`Scene.planet_flux_densities` delegates to each physical model's photon-flux method,
supplying geometry and observer distance. `SumPhysicalModel` combines reflected and
thermal components for one planet; see [Physical models](physical_models.md) for its
common `(K, T)` flux and contrast interfaces. Scenes can carry leading batch axes; see
[The scene](the_scene.md).

## Choosing a source model

- The stars differ in how much of the spectrum they carry, and the blackbody's flux is
  a number that can be checked against a magnitude.
- Planets come in per-model arrays, disks are rendered on a grid, and the zodi
  choice matters when the target sits near the ecliptic.

The next page, [physical models](physical_models.md), describes how a planet's light is
computed.

(bring-a-spectrum)=
## Bring a spectrum

A table of a spectrum holds one of two things: points of a curve, or means over
bins. Radiative transfer codes that give a planet at a resolving power of 70 or
140 usually give means. The three tables of a spectrum, `Star`,
`GridPhysicalModel` (the contrast of a planet) and `PrecomputedZodi`, and the
`TimeSeriesPhysicalModel`, take the word `held`, without a default:

| `held` | A number is | The wavelengths are | Between them |
| --- | --- | --- | --- |
| `"linear"` | the value at a wavelength | one for each number | a straight line |
| `"bins"` | the mean over wavelength of the quantity, in the unit of the table, over one bin | the edges, one more than the numbers | the number, across the bin |

The quantity is the flux density in Jy for `Star`, the contrast for a planet and
the photon radiance for the local zodi. A star turns a mean in Jy into photons at
the middle of its bin, so the curve it holds has that mean over wavelength in Jy.
For a spectrum that goes as `wavelength**n` this differs in photons by about
`(n - 1) (width / wavelength)**2 / 12`. For `n = 4` that is 1.3e-5 at a resolving
power of 140, and 9 percent for one bin from 500 to 1000 nm.

Three bins of one width that hold 1, 0.4 and 1 show the difference. A channel on
the middle bin reads 0.4. The same three numbers taken as points at the middles
of the bins read 0.55, which is 0.4 plus a quarter of the step of 0.6:

```{code-cell} ipython3
from optixstuff.spectral import Band, Quadrature, Resolution

from skyscapes.scene import PrecomputedZodi

edges = [700.0, 710.0, 720.0, 730.0]
channel = Quadrature.build([Band(710.0, 720.0)])
for name, table in [
    ("bins", PrecomputedZodi(edges, jnp.array([1.0, 0.4, 1.0]), held="bins")),
    ("points", PrecomputedZodi([705.0, 715.0, 725.0], jnp.array([1.0, 0.4, 1.0]), held="linear")),
]:
    nodes = table.node_radiance(channel, Resolution.build(channel, table), None, 0.0)
    print(name, float(jnp.sum(channel.weights_nm * nodes) / 10.0))
```

The mistake hides well. Take an oxygen band made of 60 lines, whose deepest
channel at a resolving power of 140 is 0.67 deep, read by channels of 140. The
depth of that channel over the true one, for channels that lie on the bins of the
table and for channels moved by half a channel:

| The table holds | Table at 140 | at 280 | at 420 |
| --- | --- | --- | --- |
| Means, read as points | 0.84, 0.80 | 0.96, 0.94 | 0.99, 1.00 |
| Means, read as bins | 1.00, 0.80 | 1.00, 1.00 | 1.00, 1.00 |
| A spectrum smoothed to that resolving power | 0.89, 0.86 | 0.99, 0.97 | 1.00, 0.99 |
| Points of the line spectrum itself, never averaged | 0.41 to 1.48 | 0.50 to 1.49 | |

The light summed over all channels is right in every case, so nothing looks
wrong.

1. Say `"bins"` if the numbers are means, and give the edges.
2. The table needs twice the resolving power of what reads it if it holds bins,
   and three times if it holds points or was smoothed. Bins that are the channels
   need no more than that.
3. Points of a line spectrum that lie farther apart than its lines are wide are no
   spectrum. Average them first.

A contrast in bins times a star in bins is the product of two means. It is not the
mean of the product where both have lines inside one bin. Then tabulate the
planet's light and not its contrast.

The readers say what their files hold. `from_exovista` builds bins: ExoVista
averages each stellar flux and planet contrast over a channel around the
wavelength it writes. `from_phoenix` builds bins: the STScI files were resampled
so as to conserve flux. The Castelli and Kurucz files do not say, so
`from_castelli_kurucz` takes `held` from you.

A computed atmosphere gives points too, on the wavenumber grid it was built on,
with a straight line in wavenumber between two of them. So what is said above about
points holds for the spacing of that grid, for `LayeredPhysicalModel` and
`PrecomputedPhysicalModel`.
