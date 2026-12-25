"""The ExoVista disk pixel scale reads PIXSCALE (arcsec) or PXSCLMAS (mas)."""

import numpy as np
import pytest
from astropy.io import fits

from skyscapes.io.exovista import _load_disk


def _disk_hdul(header_cards):
    wavelengths_um = np.array([0.5, 0.6])
    cube = np.ones((3, 2, 2))  # two wavelength planes plus the precision plane
    return fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(wavelengths_um),
            fits.ImageHDU(cube, header=fits.Header(header_cards)),
        ]
    )


@pytest.mark.parametrize(
    "cards",
    [
        {"PIXSCALE": 0.00340337},
        {"PXSCLMAS": 3.40337},
        {"PIXSCALE": 0.00340337, "PXSCLMAS": 3.40337},
    ],
    ids=["arcsec", "mas", "both"],
)
def test_pixel_scale_from_either_key(cards):
    with _disk_hdul(cards) as hdul:
        disk = _load_disk(hdul, fits_ext=2)
    np.testing.assert_allclose(disk.native_grid.step, 0.00340337, rtol=1e-12)


@pytest.mark.parametrize("mas", [0.00340337, 3.42])
def test_disagreeing_keys_raise(mas):
    # The arcsec value under the mas key, as one ExoVista delivery wrote it.
    with (
        _disk_hdul({"PIXSCALE": 0.00340337, "PXSCLMAS": mas}) as hdul,
        pytest.raises(ValueError, match="disagrees"),
    ):
        _load_disk(hdul, fits_ext=2)


def test_missing_keys_raise():
    with _disk_hdul({}) as hdul, pytest.raises(KeyError, match="PIXSCALE"):
        _load_disk(hdul, fits_ext=2)
