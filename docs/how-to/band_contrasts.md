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
import jax
import jax.numpy as jnp
import numpy as np
from optixstuff.spectral import Band, Quadrature, Resolution, Transmission

from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import Planet, Scene, Star

jax.config.update("jax_enable_x64", True)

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

## Define the band and its response

The response is a `Transmission`, a table of throughput against wavelength. The
quadrature rule is built from the band and the response, and splits the band at
the response's knots so the integral over each piece is smooth.

```{code-cell} ipython3
response = Transmission([500.0, 550.0, 600.0], [0.0, 1.0, 0.0])
rule = Quadrature.build([Band(500.0, 600.0)], response)
print(rule)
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

The result has shape `(bands, planets, times)`. Omit `transmission` for a unit
response. Every band must lie inside every spectral table of the scene. The
reason the point read is not enough for a tabulated star, and how the band
integral is made exact, is in [band integrals](../explanation/band_integrals.md).
{func}`skyscapes.io.transmission_from_table` reads a response from a file.
