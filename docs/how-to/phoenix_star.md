# Build a star from a PHOENIX model atmosphere

{func}`skyscapes.io.from_phoenix` returns a {class}`~skyscapes.scene.Star` whose
spectrum is a PHOENIX BT-Settl model atmosphere chosen by effective
temperature and surface gravity. The models come from the solar-metallicity
(`phoenixm00`) grid of the STScI reference atlases, which covers 1.3 nm to
77.6 micron, so it reaches the 3.9 to 5.0 micron window where the CO
absorption of M dwarfs makes a blackbody wrong in shape as well as amplitude.

## Grid and cache

Each Teff node, 2000 K to 12000 K, is one file of 9 to 12 MB holding every
tabulated `logg`. All 76 nodes are registered with their SHA-256 hashes in
{mod}`skyscapes.datasets`. A node is downloaded from archive.stsci.edu the
first time a model needs it, checked against its hash, and cached in the
`skyscapes` directory of the OS cache; a call needs one file at a node Teff
and two between nodes.

```python
from skyscapes.datasets import list_phoenix

nodes = list_phoenix()
assert nodes[0] == 2000 and nodes[-1] == 12000 and 3500 in nodes
```

## A star at a distance

The surface flux is diluted by `(radius_m / distance)**2`, the same
normalization as `BlackbodyStar`. Only solar metallicity is registered, so
`mh` must be 0.

```python notest
# downloads two files of 12 MB from archive.stsci.edu on first use
import jax.numpy as jnp
from hwoutils.constants import Rsun2m

from skyscapes.io import from_phoenix

star = from_phoenix(
    3550.0,
    5.0,
    dist_pc=5.0,
    radius_m=0.4 * Rsun2m,
    wavelength_range_nm=(3000.0, 6000.0),
)
wavelength_nm = jnp.linspace(3900.0, 5000.0, 200)
photon_flux = star.photon_flux_density(
    wavelength_nm, jnp.zeros(()), dist_pc=5.0
)  # ph/s/m^2/nm
```

`phoenix_surface_flux(teff_K, logg)` returns the model surface flux in
W/m^2/nm on the native wavelength grid, for normalizing to a magnitude or a
luminosity instead of a radius and distance.

## Use a local grid

For STScI tables at one composition, supply a mapping from integer
temperature in K to FITS path. Interpolation uses log flux in the two
coordinates temperature and log gravity. The returned vectors are in nm
and W/m^2/nm. Once the spectrum is chosen, gravity and composition have
already done their work. The radius and distance set the dilution.

```python
from hwoutils.constants import Rsun2m
from skyscapes.io import atmosphere_surface_flux, from_surface_flux

def local_star(paths):
    wave, flux = atmosphere_surface_flux(4800, 3.8, sorted(paths), paths.__getitem__)
    return from_surface_flux(
        wave, flux, teff_K=4800, dist_pc=5, radius_m=0.8 * Rsun2m,
        wavelength_range_nm=(1800, 4700), held="bins",
    )
```

This example assumes bin means. Choose `held="linear"` for point samples.

## What the numbers are

The STScI files were resampled so as to conserve flux, so each value is a mean over a bin
around its wavelength, and the loader builds the `Star` with `held="bins"`. See
[Bring a spectrum](../explanation/source_models.md#bring-a-spectrum). The files of
`from_castelli_kurucz` do not say what their values are, so it takes `held` from the
caller.

## Interpolation

Between nodes the loader interpolates log flux linearly in Teff and in `logg`,
and a parameter that sits on a node returns that node unchanged. Linear
interpolation in flux itself would lift the midpoint between 3500 and 3600 K by 7
percent at 200 nm and 0.1 percent at 1000 nm, because the
ultraviolet flux changes exponentially with temperature. A `logg` outside the
range tabulated for the node file (the range is narrower for hot and for cool
nodes) raises `ValueError`.
