"""Tables of published spectra, and their mean light in bins."""

import numpy as np
import pytest
from hwoutils.constants import c, h

from skyscapes.io import mean_photon_flux, read_model_spectrum


def lines(wave_nm):
    """Flux [W/m^2/nm] with lines far narrower than a bin of R = 2700."""
    return 2.0 + np.cos(wave_nm * 7.0) + 0.5 * np.cos(wave_nm * 31.0 + 1.0)


def test_one_spectrum_in_the_units_of_four_tables(tmp_path):
    """Micron rising, Angstrom falling with D exponents and logarithms, and Jansky.

    Fails if a unit, the order of the rows, the exponent letter or the logarithm is
    misread. 12 digits are written.
    """
    wave = np.linspace(3000.0, 3100.0, 50)
    flux = lines(wave)
    plain = tmp_path / "plain.txt"
    rows = [f"{w / 1e3:.13e} {f * 1e3:.13e}" for w, f in zip(wave, flux, strict=True)]
    plain.write_text("# micron, W/m2/micron\n" + "\n".join([*rows, rows[-1]]))
    falling = tmp_path / "falling.txt"
    # One W/m^2/nm is 100 erg/s/cm^2/Angstrom.
    falling.write_text(
        "title\n"
        + "\n".join(
            f"7 {w * 10:.13e} {np.log10(f * 100):.13e}".replace("e", "D")
            for w, f in zip(wave[::-1], flux[::-1], strict=True)
        )
    )
    jansky = tmp_path / "jy.txt"
    f_nu = flux * 1e9 * (wave * 1e-9) ** 2 / c / 1e-26
    np.savetxt(jansky, np.stack([wave, f_nu], axis=1), fmt="%.13e")
    for path, arguments in (
        (plain, dict(wavelength_unit="um", flux_unit="W / (m2 um)")),
        (falling, dict(wavelength_unit="AA", flux_unit="erg / (s cm2 AA)",
                       columns=(1, 2), log10_flux=True, skip_rows=1)),
        (jansky, dict(wavelength_unit="nm", flux_unit="Jy")),
    ):  # fmt: skip
        got_wave, got = read_model_spectrum(path, **arguments)
        np.testing.assert_allclose(got_wave, wave, rtol=1e-12)
        np.testing.assert_allclose(got, flux, rtol=1e-11)
    jansky.write_text("3000 -1\n3001 1\n")
    with pytest.raises(ValueError, match="negative"):
        read_model_spectrum(jansky, wavelength_unit="nm", flux_unit="Jy")


def test_bins_hold_all_the_light_between_their_edges():
    """Each bin equals the trapezium sum over its edges and the points between them.

    Edges fall between points of the table, and the sum is exact for straight lines.
    Fails if a bin takes whole cells of the table (1e-2 here), reads its middle, or
    weighs by energy.
    """
    wave = np.arange(2995.0, 3060.0, 0.05)
    flux = np.stack([lines(wave), 3.0 * lines(wave)])
    edges = 3000.0 * np.exp(np.arange(40) / 2700.0)
    means = mean_photon_flux(wave, flux, edges)
    photons = flux[0] * wave * 1e-9 / (h * c)
    for low, high, mean in zip(edges[:-1], edges[1:], means[0], strict=True):
        inside = wave[(wave > low) & (wave < high)]
        fine = np.concatenate(([low], inside, [high]))
        direct = np.trapezoid(np.interp(fine, wave, photons), fine) / (high - low)
        np.testing.assert_allclose(mean, direct, rtol=1e-10)
    np.testing.assert_allclose(means[1], 3 * means[0], rtol=1e-12)
    whole = mean_photon_flux(wave, flux[0], edges[[0, -1]])
    np.testing.assert_allclose(
        whole * (edges[-1] - edges[0]), np.sum(means[0] * np.diff(edges)), rtol=1e-12
    )
    with pytest.raises(ValueError, match="only from 2995"):
        mean_photon_flux(wave, flux, [2990.0, 3000.0])


def test_a_dark_bin_after_bright_light_keeps_its_photons():
    """Fails if a bin is the difference of two running sums, which is zero here.

    The dark half is 1e-20 of the bright one, as deep bands of cold objects are.
    """
    wave = np.linspace(1000.0, 1100.0, 1001)
    flux = np.where(wave < 1050.0, 1.0, 1e-20)
    means = mean_photon_flux(wave, flux, [1000.0, 1040.0, 1060.0, 1080.0])
    middle = 1070.0 * 1e-9 / (h * c)
    np.testing.assert_allclose(means[2], 1e-20 * middle, rtol=1e-12)
