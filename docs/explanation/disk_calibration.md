---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Disk calibration

How bright is an exozodiacal disk? A disk drawn from a density profile and a
scattering law has a shape but no brightness until the density is multiplied by an
amplitude. Stating that amplitude as a dust density would be unhelpful, because no
observer measures a dust density. Observers state a brightness, in magnitudes per
square arcsecond, and a disk that is "three zodis" bright should look the same
brightness around any star at the same distance in stellar insolation. The
calibration is the step that turns a requested brightness level into a dust amplitude
and back. This page works through it for `skyscapes.disk.ParametricDisk`, built here from its
components. The disk classes themselves are described in
[Source models](source_models.md#disks).

## One level, read back as a surface brightness

Let's calibrate a parametric disk at a level of three zodis and measure what it does on
the sky. A `zodi.SurfaceBrightnessDust` amplitude states the level, in zodis, and the
radius at which that level applies. One zodi is the Stark et al. (2014) convention:
22 magnitudes per square arcsecond in V at 1 AU around the Sun.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import skyscapes
from hwoutils.constants import arcsec2rad
from optixstuff.grids import PixelGrid, SkyOrientation
from zodi import SurfaceBrightnessDust

from skyscapes.disk import (
    AnchoredHenyeyGreensteinPhase,
    GaussianVerticalProfile,
    ParametricDisk,
    TabulatedScatteringSpectrum,
    TwoPowerLawRadialProfile,
)
from skyscapes.disk.amplitude import (
    default_calibration_band,
    zero_magnitude_photon_flux_density,
)
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

star = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)
planet = Planet(jnp.ones(1), LambertianPhysicalModel(jnp.array([0.3])))


def face_on_scene(level):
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
        spectrum=TabulatedScatteringSpectrum(
            jnp.array([400.0, 1000.0]), jnp.array([0.3, 0.3]), 550.0
        ),
        amplitude=SurfaceBrightnessDust(level=level, reference_radius_au=3.0),
        n_los_nodes=64,
    )
    return skyscapes.Scene.from_classical(
        star,
        planet,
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
    )


# A strip of pixels from the star out to 3 AU = 0.3 arcsec at 10 pc.
grid = PixelGrid.regular((61, 61), 0.01, "arcsec", orientation=SkyOrientation(0.0))
amplitude = face_on_scene(3.0).disk.amplitude
band = default_calibration_band(amplitude.passband)
zero_point = zero_magnitude_photon_flux_density(amplitude.passband, band=band)

for level in (1.0, 3.0):
    radiance = face_on_scene(level).photon_radiance(550.0, 0.0, grid=grid).data
    # Row 30 is the centre row of the 61-pixel grid; column 60 is 30 pixels, 0.3 arcsec,
    # from the centre, which is 3 AU at 10 pc, the reference radius of this disk.
    per_arcsec2 = radiance[30, 60] * arcsec2rad**2  # ph/s/m^2/nm per arcsec^2
    print(f"level {level:.0f} zodi: {-2.5 * np.log10(per_arcsec2 / zero_point):.2f} mag/arcsec^2 at 3 AU")
```

Each printed value is the face-on surface brightness at the reference radius, read
from the rendered disk and converted to magnitudes with the zero point of the V
band. Estimate it. One zodi is 22 magnitudes per square arcsecond at 1 AU, and starlight
dims as the inverse square of the distance, so at 3 AU a level of $n$ zodis reads

$$
m = 22 - 2.5\log_{10} n + 5\log_{10}\!\left(\frac{r}{1\ \mathrm{AU}}\right).
$$

At level 1 that is 24.4 and at level 3 it is 23.2, which the render reproduces. A
brighter level is a smaller magnitude. The calibration did the work in between: it
chose the dust amplitude whose rendered face-on brightness at 3 AU is the one asked
for.

## The two directions of the calibration

Two amplitudes can describe a disk, and the calibration converts between them.
`zodi.SurfaceBrightnessDust` states the brightness directly, as above.
`zodi.DensityDust` instead supplies a multiplier of the named profile, with
`profile_id="parametric-disk"`, whose unit is one differential scattering optical depth
at 90 degrees per steradian (the phase is one at 90 degrees, so a dust-mass conversion
must keep a factor of 4 pi). The function
`skyscapes.disk.density_level(amplitude, profile, star=star, dist_pc=distance)` turns
a brightness amplitude into that multiplier, and its inverse is
`skyscapes.disk.surface_brightness_level(density, profile, calibration=template, ...)`.
The face-on line-of-sight integral at the calibration radius fixes the normalization.
For retrievals on a real disk, fit a `ParametricDisk` (for example from `from_exovista`) to
the ExoVista data once, then use the parametric form in the inference loop.

## Why a magnitude is a band quantity

A magnitude is defined over a passband. The `calibration_band` used for the
average must be an `optixstuff.spectral.Band` centred on the passband centre.
A `SurfaceBrightnessDust` calibration requires a face-on view and a `reference_star`.
A different centre, a nonzero inclination or a missing reference star raises `ValueError`.

The default for Johnson V is a top hat from 506 to 594 nm. The zero-magnitude
photon density is its mean over that band. For Vega V at 550 nm the default
zero point is 3636 Jy, flat in frequency. Give `zero_point_jy` to override it.
Other Vega passbands require `zero_point_jy`. AB uses the hwoutils AB definition.

Why average rather than read the star at 550 nm? Suppose the host star has a spectral
line at exactly 550 nm. Here is a solar blackbody with a narrow absorption line placed
there for illustration, and the band that a magnitude averages over.

```{code-cell} ipython3
wavelength_nm = np.linspace(480.0, 620.0, 561)
continuum = np.asarray(star.photon_flux_density(wavelength_nm, 0.0, dist_pc=10.0))
line = 1.0 - 0.9 * np.exp(-0.5 * ((wavelength_nm - 550.0) / 0.8) ** 2)
spectrum = continuum * line
in_band = (wavelength_nm >= 506.0) & (wavelength_nm <= 594.0)

point = spectrum[np.argmin(abs(wavelength_nm - 550.0))]
mean = spectrum[in_band].mean()

fig, ax = plt.subplots(figsize=(6.2, 3.4), layout="constrained")
ax.plot(wavelength_nm, spectrum / 1e6)
ax.axvspan(506.0, 594.0, color="gray", alpha=0.2, label="V calibration band")
ax.plot([550.0], [point / 1e6], "o", label="point sample at 550 nm")
ax.axhline(mean / 1e6, ls="--", color="gray", label="band mean")
ax.set_xlabel("Wavelength [nm]")
ax.set_ylabel("Photon flux density\n" r"[$10^6$ ph s$^{-1}$ m$^{-2}$ nm$^{-1}$]")
ax.legend(frameon=False, loc="lower right")
plt.show()
print(f"point sample over band mean: {point / mean:.2f}")
```

The point sample sits at the bottom of the line and would put the line into a level
that is supposed to describe the whole V band. The calibration averages instead, and
the choice of which star enters is the `luminosity_rule`.

## The `"band"` rule: the star cancels

The default `"band"` rule builds the host magnitude from the same flux that divides
the level, so the flux cancels. A disk whose colour does not change across the band
gets the same level around any star. A disk whose colour does change (every disk with a
scattering spectrum, such as the one built here) is
calibrated on the band mean of the star's photon flux times the disk's response, over
the band mean of the star's flux. The level then depends on the star's spectral shape in
the band, and never on its brightness. The rendered disk is that level times the star
at each wavelength, so a disk of a given level around a brighter star is brighter in
absolute terms.

```{code-cell} ipython3
import equinox as eqx

scene = face_on_scene(3.0)
brighter = eqx.tree_at(lambda s: s.star.flux_scale, scene, 2.0)
a = scene.photon_radiance(550.0, 0.0, grid=grid).data[30, 60]
b = brighter.photon_radiance(550.0, 0.0, grid=grid).data[30, 60]
print("radiance with the star's flux_scale doubled, over the original:", float(b / a))
```

Doubling the star's brightness doubles the disk's, because the calibration does not see
`flux_scale`; [source brightness](flux_scale.md) explains why.

## The `"bolometric"` rule: the star is averaged

The `"bolometric"` rule divides by the host flux in the band, so a point sample on a
spectral line would put the line into the level. The star is averaged instead, with
`star.calibration_flux_density(band, time_d, dist_pc=...)`.

- A smooth star uses an eight-point Gauss rule.
- A tabulated `Star` refuses, because its lines are narrower than any affordable
  rule. Build the resolution with `scene.resolution(quadrature)`. It gives
  the star its own rule for each distinct calibration band. A planet table
  only has to cover the science bands.
- `Sources.node_star()` then carries the band means, and
  `density_level(..., star=sources.node_star())` reads them.

A scene route that reads the disk against `Sources.node_star` holds band-rule values
and no knots to weight the band by, so the scene calibrates once against its own full
star, fixes the resulting density level, and renders with it. A read of a chromatic
surface-brightness disk against a node star directly is refused for the same reason.

The calibration is at the scene epoch. A passband other than V needs an explicit
`calibration_band` under this rule. Set the band on a parametric disk with
`ParametricDisk(..., calibration_band=Band(...))`.

## From zodis to a pixel

- A disk's brightness is stated as a level at a reference radius, and the calibration
  chooses the dust amplitude that reproduces it; the render read back matches the
  inverse-square estimate.
- A magnitude is a band quantity, so the calibration averages the zero point and, under
  the bolometric rule, the star over a band.

The next page, [band integrals](band_integrals.md), explains how such band means are
computed exactly for a tabulated spectrum.
