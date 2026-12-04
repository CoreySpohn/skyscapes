---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Compute band-integrated contrasts

{meth}`skyscapes.Scene.contrasts` reads the contrast at one wavelength. A band
quantity, such as the contrast an instrument measures through a filter, needs the
spectra integrated over the band and weighted by the filter's response. This page
builds a scene with a tabulated star, defines a triangular response, and asks for
the band contrast.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from optixstuff.spectral import Band, Quadrature, Resolution, Transmission

from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import Planet, Scene, Star

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

wavelengths_nm = np.linspace(400.0, 900.0, 2001)
star = Star(
    wavelengths_nm=wavelengths_nm,
    times_d=np.zeros(1),
    # A deliberately wiggly table: its fine structure is what a point read cannot follow.
    flux_density_jy=(1.0 + 0.5 * np.sin(wavelengths_nm))[:, None],
    interpolation_method="linear",
)
scene = Scene.from_classical(
    star,
    Planet(jnp.ones(1), LambertianPhysicalModel(jnp.array([0.3]))),
    star_mass_Msun=1.0,
    planet_mass_Msun=0.0,
    dist_pc=10.0,
    a_AU=1.0,
    e=0.0,
    i_rad=jnp.deg2rad(60.0),
    W_rad=0.0,
    w_rad=0.0,
    M0_rad=0.3,
)
```

```{code-cell} ipython3
:tags: [remove-cell]

plt.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

## Define the band and its response

The response is a `Transmission`, a table of throughput against wavelength. The
quadrature rule is built from the band and the response, and splits the band at
the response's knots so the integral over each piece is smooth.

```{code-cell} ipython3
response = Transmission([500.0, 550.0, 600.0], [0.0, 1.0, 0.0])
rule = Quadrature.build([Band(500.0, 600.0)], response)
print(rule)
```

The table's flux and the response over the band, with the rule's nodes marked:

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6.4, 3.2), layout="constrained")
in_band = (wavelengths_nm >= 480.0) & (wavelengths_nm <= 620.0)
ax.plot(wavelengths_nm[in_band], (1.0 + 0.5 * np.sin(wavelengths_nm))[in_band], lw=0.6, label="star table")
ax.plot([500.0, 550.0, 600.0], [0.0, 1.0, 0.0], color="k", label="response")
ax.set_xlabel("Wavelength [nm]")
ax.set_ylabel("Flux density [Jy] and throughput")
ax.set_ylim(-0.05, 1.9)
ax.legend(frameon=False, loc="upper center", ncols=2)
plt.show()
```

## Build the resolution and read the contrast

A `Resolution` integrates every tabulated spectrum in the scene over each piece of
the rule. It is built once on the host from the scene's spectral tables, and then
used inside traced code.

```{code-cell} ipython3
resolution = Resolution.build(rule, *scene.spectral_tables())
times = jnp.linspace(0.0, 60.0, 4)
band = scene.band_contrasts(rule, times, resolution=resolution, transmission=response)
print(band.shape)
print(band)
```

The band contrast over a longer stretch of the orbit, with the four printed times as
dots:

```{code-cell} ipython3
dense = jnp.linspace(0.0, 60.0, 61)
dense_band = scene.band_contrasts(rule, dense, resolution=resolution, transmission=response)
fig, ax = plt.subplots(figsize=(6.4, 3.2), layout="constrained")
ax.plot(dense, dense_band[0, 0] / 1e-10)
ax.plot(times, band[0, 0] / 1e-10, "o", color="k", ms=4)
ax.set_xlabel("Time [d]")
ax.set_ylabel(r"Band contrast [$10^{-10}$]")
plt.show()
```

The result has shape `(bands, planets, times)`. Omit `transmission` for a unit
response. Every band must lie inside every spectral table of the scene. The
reason the point read is not enough for a tabulated star, and how the band
integral is made exact, is in [band integrals](../explanation/band_integrals.md).
{func}`skyscapes.io.transmission_from_table` reads a response from a file.

## Where the band and the point read differ

A Lambert planet has the same contrast at every wavelength, so its band contrast equals
the contrast at 550 nm. A tabulated planet whose contrast varies across the band separates
them. The planet below has the Lambert phase curve scaled by a factor that grows away from
550 nm, so the response-weighted band contrast sits above the point read.

```{code-cell} ipython3
from skyscapes.physical_model import GridPhysicalModel

phase_nodes = jnp.linspace(0.0, jnp.pi, 19)
lambert = LambertianPhysicalModel(Ag=jnp.array([0.3])).contrast(
    phase_angle_rad=phase_nodes[None, :],
    star_planet_distance_AU=jnp.ones((1, 19)),
    wavelength_nm=550.0,
    Rp_Rearth=jnp.ones(1),
)
knots = np.linspace(400.0, 900.0, 11)
tilt = 1.0 + ((knots - 550.0) / 50.0) ** 2
tabulated = GridPhysicalModel(
    knots=knots,
    phase_angle_deg=jnp.rad2deg(phase_nodes),
    contrast_grid=lambert[0][None, None, :] * jnp.asarray(tilt)[None, :, None],
)
tilted = Scene.from_classical(
    star,
    Planet(jnp.ones(1), tabulated),
    star_mass_Msun=1.0,
    planet_mass_Msun=0.0,
    dist_pc=10.0,
    a_AU=1.0,
    e=0.0,
    i_rad=jnp.deg2rad(60.0),
    W_rad=0.0,
    w_rad=0.0,
    M0_rad=0.3,
)
tilted_resolution = Resolution.build(rule, *tilted.spectral_tables())
tilted_band = tilted.band_contrasts(rule, dense, resolution=tilted_resolution, transmission=response)

fig, ax = plt.subplots(figsize=(6.4, 3.2), layout="constrained")
ax.plot(dense, tilted_band[0, 0] / 1e-10, label="band contrast")
ax.plot(dense, tilted.contrasts(550.0, dense)[0] / 1e-10, "--", color="gray", label="point read, 550 nm")
ax.set_xlabel("Time [d]")
ax.set_ylabel(r"Contrast [$10^{-10}$]")
ax.legend(frameon=False)
plt.show()
```
