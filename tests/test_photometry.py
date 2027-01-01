"""Flux of a star through a filter, and the CALSPEC reader that feeds it."""

import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from optixstuff.spectral import Transmission

from skyscapes.io import from_calspec
from skyscapes.photometry import mean_flux_density_jy
from skyscapes.scene import BlackbodyStar

pytestmark = pytest.mark.float64_only(reason="band rules are built in float64")
C_ANGSTROM_PER_S = 2.99792458e18
CURVE = Transmission([3900.0, 4000.0, 4700.0, 4900.0], [0.0, 0.6, 0.4, 0.0])


def write_calspec(path, flux_jy, step=1e-4, unit="ANGSTROMS"):
    """A file of the archive's form on a log grid from 3.5 to 5.5 micron."""
    wave = np.exp(np.arange(np.log(35000.0), np.log(55000.0), step))
    # The archive's models have pairs of points that are nearly one.
    wave = np.insert(wave, 20, wave[20] * (1 - 1e-7))
    flam = flux_jy(wave) * 1e-23 * C_ANGSTROM_PER_S / wave**2
    columns = [
        fits.Column("WAVELENGTH", "1D", unit=unit, array=wave),
        fits.Column("FLUX", "1D", unit="FLAM", array=flam),
    ]
    hdus = [fits.PrimaryHDU(), fits.BinTableHDU.from_columns(columns)]
    fits.HDUList(hdus).writeto(path)
    return path


def test_a_flat_spectrum_gives_itself_and_a_slope_gives_its_photon_mean(tmp_path):
    """The mean weighs by photons: for F_nu = a w it is a * int(T) / int(T / w).

    The table is straight in photon density, so F_nu between two points lies above by
    at most ``step**2 / 4`` = 2.5e-9 of itself. The scale of the curve drops out.

    Fails if the mean weighs by energy or by wavelength alone (1 percent for the
    slope), or if the file's Angstrom or erg is misread.
    """
    flat = from_calspec(write_calspec(tmp_path / "flat.fits", lambda w: 5e-3 + 0 * w))
    mean = mean_flux_density_jy(flat, CURVE, dist_pc=1.0)
    np.testing.assert_allclose(mean, 5e-3, rtol=1e-8)

    slope = from_calspec(write_calspec(tmp_path / "slope.fits", lambda w: 1e-7 * w))
    knots, t = CURVE.wavelength_nm.nm, np.asarray(CURVE.transmission)
    gain = np.diff(t) / np.diff(knots)
    over_w = np.sum(
        (t[:-1] - gain * knots[:-1]) * np.log(knots[1:] / knots[:-1]) + np.diff(t)
    )
    expected = 1e-6 * np.trapezoid(t, knots) / over_w
    mean = mean_flux_density_jy(slope, CURVE, dist_pc=1.0)
    np.testing.assert_allclose(mean, expected, rtol=1e-8)
    half = Transmission(knots, t / 2)
    np.testing.assert_allclose(
        mean_flux_density_jy(slope, half, dist_pc=1.0), expected, rtol=1e-8
    )


def test_a_smooth_star_is_averaged_over_the_curve():
    """A blackbody against a trapezium rule on 20000 points, to 1e-5.

    Fails if a star without a table is read at the middle of the band (2 percent).
    """
    star = BlackbodyStar(3000.0, 2e8)
    wave = np.linspace(3900.0, 4900.0, 20001)
    photons = star.photon_flux_density(jnp.asarray(wave), 0.0, dist_pc=5.0)
    curve = np.interp(wave, CURVE.wavelength_nm.nm, np.asarray(CURVE.transmission))
    jy = np.asarray(photons, float) * 6.62607015e-34 * wave / 1e-26
    expected = np.trapezoid(jy * curve / wave, wave) / np.trapezoid(curve / wave, wave)
    mean = mean_flux_density_jy(star, CURVE, dist_pc=5.0)
    np.testing.assert_allclose(mean, expected, rtol=1e-5)


def test_what_a_calspec_file_does_not_hold_is_refused(tmp_path):
    """Fails if a curve beyond the table, other units or a bad flux pass in silence."""
    path = write_calspec(tmp_path / "star.fits", lambda w: 1 + 0 * w, step=1e-2)
    star = from_calspec(path, wavelength_range_nm=(4000.0, 4800.0))
    low, high = star.wavelength_range_nm
    assert 3950.0 < low <= 4000.0 and 4800.0 <= high < 4850.0
    with pytest.raises(ValueError, match="leaves the table"):
        mean_flux_density_jy(star, CURVE, dist_pc=1.0)
    with pytest.raises(ValueError, match="covers 3500"):
        from_calspec(path, wavelength_range_nm=(3000.0, 4000.0))
    other = write_calspec(tmp_path / "um.fits", lambda w: 1 + 0 * w, 1e-2, "MICRONS")
    with pytest.raises(ValueError, match="MICRONS"):
        from_calspec(other)
    bad = write_calspec(tmp_path / "bad.fits", lambda w: 40000.0 - w, step=1e-2)
    with pytest.raises(ValueError, match="negative"):
        from_calspec(bad)
