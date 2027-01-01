"""Spectrophotometric standard stars of the CALSPEC archive at STScI.

Reference: Bohlin, R. C., Gordon, K. D. and Tremblay, P.-E. (2014), PASP 126, 711,
and https://www.stsci.edu/hst/instrumentation/reference-data-for-calibration-and-tools.
A file holds the flux at the observer in ``FLAM`` (erg/s/cm^2/Angstrom) at vacuum
wavelengths in ``ANGSTROMS``. Files with ``_mod_`` in their name are models at a
resolving power of 2e5 and the others join measured pieces to a model. Each name ends
in a version, and versions of one star differ by up to a percent: state the version
with any number that is taken from one.
"""

from os import PathLike

import astropy.units as u
import jax.numpy as jnp
import numpy as np
from astropy.io import fits
from optixstuff.spectral import same_wavelength

from ..scene.star import Star

_UNITS = {"WAVELENGTH": ("ANGSTROM", "ANGSTROMS"), "FLUX": ("FLAM",)}


def from_calspec(
    path: str | PathLike,
    *,
    wavelength_range_nm: tuple[float, float] | None = None,
    fixed_diameter_arcsec: float = 0.0,
    luminosity_Lsun: float = 1.0,
) -> Star:
    """Read a CALSPEC file into a ``Star`` with its flux at the observer.

    The values are points of a curve, with straight lines in photon density between
    them. Where the models were joined two points can lie closer than four parts in
    1e7, and the second is left out. The file says neither the distance nor the size
    nor the luminosity.

    Args:
        path: A FITS file of the archive.
        wavelength_range_nm: Range to keep [nm], or None for all. The points next to
            its ends are kept too, so the star covers the whole range.
        fixed_diameter_arcsec: Apparent diameter of the star [arcsec], zero for a point.
        luminosity_Lsun: Luminosity of the star [solar luminosities].

    Returns:
        The star.

    Raises:
        ValueError: For other units, for a range that the file does not cover, and for
            a flux in the range that is negative or not a number.
    """
    with fits.open(path) as hdul:
        table, header = hdul[1].data, hdul[1].header
        for name, known in _UNITS.items():
            unit = str(header[f"TUNIT{table.columns.names.index(name) + 1}"])
            if unit.strip().upper() not in known:
                raise ValueError(f"{path}: {name} is in {unit!r}, expected {known[0]}")
        wavelength_nm = np.asarray(table["WAVELENGTH"], dtype=np.float64) / 10
        flux_flam = np.asarray(table["FLUX"], dtype=np.float64)
    if wavelength_range_nm is not None:
        low, high = wavelength_range_nm
        if not wavelength_nm[0] <= low < high <= wavelength_nm[-1]:
            raise ValueError(
                f"{path} covers {wavelength_nm[0]:g} to {wavelength_nm[-1]:g} nm, "
                f"not {low:g} to {high:g} nm"
            )
        first = np.searchsorted(wavelength_nm, low, side="right") - 1
        last = np.searchsorted(wavelength_nm, high)
        wavelength_nm = wavelength_nm[first : last + 1]
        flux_flam = flux_flam[first : last + 1]
    if not np.all(np.isfinite(flux_flam) & (flux_flam >= 0)):
        raise ValueError(
            f"{path} has fluxes that are negative or not a number. Choose a "
            "wavelength_range_nm without them"
        )
    apart = ~same_wavelength(wavelength_nm[:-1], wavelength_nm[1:])
    keep = np.concatenate(([True], apart))
    wavelength_nm, flux_flam = wavelength_nm[keep], flux_flam[keep]
    flux_jy = (flux_flam * u.erg / u.s / u.cm**2 / u.AA).to_value(
        u.Jy, equivalencies=u.spectral_density(wavelength_nm * u.nm)
    )
    return Star(
        wavelengths_nm=wavelength_nm,
        times_d=jnp.zeros(1),
        flux_density_jy=flux_jy[:, None],
        fixed_diameter_arcsec=fixed_diameter_arcsec,
        luminosity_Lsun=luminosity_Lsun,
        held="linear",
    )
