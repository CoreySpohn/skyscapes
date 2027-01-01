# Predict a standard star through a filter

The [CALSPEC archive](https://www.stsci.edu/hst/instrumentation/reference-data-for-calibration-and-tools/astronomical-catalogs/calspec)
holds the spectra of the stars that calibrate Hubble and JWST, as flux at the
observer. {func}`skyscapes.io.from_calspec` reads one file into a
{class}`~skyscapes.scene.Star`.

```python notest
# p330e_mod_009.fits from the archive, and a filter curve from its instrument team
from optixstuff.spectral import Transmission
from skyscapes.io import from_calspec
from skyscapes.photometry import mean_flux_density_jy

star = from_calspec("p330e_mod_009.fits", wavelength_range_nm=(3400.0, 5600.0))
curve = Transmission(curve_nm, curve_throughput)
flux_jy = mean_flux_density_jy(star, curve, dist_pc=1.0)
```

The number is the mean of the flux density $F_\nu$ weighted by photons,

$$
\langle F_\nu \rangle = \frac{\int F_\nu\, T\, d\lambda / \lambda}
{\int T\, d\lambda / \lambda} ,
$$

which is the definition of the JWST flux calibration and of AB magnitudes. A source
with the same $F_\nu$ at every wavelength gives that $F_\nu$. Three things change the
number, so state all three with it:

- **The version of the file.** The versions of one star differ by up to a percent.
- **The curve.** Two published curves of one filter can differ in their wings. The same
  filter name on two instruments is two filters.
- **The steps of the sum.** The models have a resolving power of 200000. Reading one only
  at the few hundred points of a filter curve misses most of its lines. The function
  integrates between all points of both tables.
