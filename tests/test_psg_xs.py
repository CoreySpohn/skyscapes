"""Tests for :mod:`skyscapes.physical_model.atmosphere.psg_xs`.

Avoids network access by writing a small synthetic PSG-format file to
a tmp path and pointing the adapter at it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from skyscapes.physical_model.atmosphere import (
    EARTH_MODERN_VMRS,
    MOLECULE_RECIPES,
    Atmosphere,
    FlatSurface,
    PowerLawTPProfile,
    psg_xs,
    vmr_dict_to_earth_profile_dict,
)
from skyscapes.physical_model.atmosphere.molecules import default_molmass
from skyscapes.physical_model.atmosphere.psg_xs import (
    PsgCrossSectionOpacity,
    _load_psg_xs_table,
)


def _write_fake_psg_file(path):
    """Write a minimal PSG-format cross-section file.

    Three temperatures (200, 250, 300 K), five wavelengths spanning a
    fake Chappuis-like peak around 600 nm. The values are made up but
    exercise the parser and interpolator without a network fetch.
    """
    body = (
        "#MOLECULE:O3\n"
        "#REF:fake for tests\n"
        "#TYPE:3   ! 3=Cross_section[cm2/molecule]\n"
        "#TEMP: 200 250 300   ! Temperature(s) [K]\n"
        "#POINTS:5\n"
        "    0.400  1.000e-25  1.100e-25  1.200e-25\n"
        "    0.500  3.000e-22  3.100e-22  3.200e-22\n"
        "    0.600  5.000e-22  5.500e-22  6.000e-22\n"
        "    0.700  2.000e-22  2.200e-22  2.400e-22\n"
        "    0.800  1.000e-25  1.100e-25  1.200e-25\n"
    )
    with open(path, "w") as f:
        f.write(body)


def test_load_psg_xs_table_parses_header_and_data(tmp_path):
    """Parser pulls T-grid from #TEMP: line and a (N, T) sigma matrix.

    Columns in falling temperature are put in order, since the reader interpolates in
    temperature.
    """
    path = tmp_path / "fake_o3.txt"
    _write_fake_psg_file(path)
    falling = tmp_path / "falling.txt"
    falling.write_text("#TEMP: 300 200\n0.4 3e-25 2e-25\n0.5 6e-25 5e-25\n")
    _, T_grid, sigma = _load_psg_xs_table(falling)
    np.testing.assert_array_equal(T_grid, [200.0, 300.0])
    np.testing.assert_array_equal(sigma, [[2e-25, 3e-25], [5e-25, 6e-25]])

    wavelength_um, T_grid, sigma = _load_psg_xs_table(path)

    assert wavelength_um.shape == (5,)
    assert np.allclose(T_grid, [200.0, 250.0, 300.0])
    assert sigma.shape == (5, 3)
    # Sanity: the 600-nm row has the largest peak.
    assert sigma[2, 0] == 5.0e-22


def test_a_partial_download_is_never_served(tmp_path, monkeypatch):
    """Neither a cached file nor an unfinished download survives a failed fetch."""
    path = tmp_path / "fake_o3.txt"
    _write_fake_psg_file(path)

    def cut_off(url, path):
        _write_fake_psg_file(path)
        raise OSError

    monkeypatch.setattr(psg_xs.urllib.request, "urlretrieve", cut_off)
    monkeypatch.chdir(tmp_path)
    for _ in range(2):
        with pytest.raises(OSError):
            psg_xs.fetch_psg_xs("https://example.org/o3", "new.txt", ".")
        assert list(tmp_path.iterdir()) == [path]
    assert psg_xs.fetch_psg_xs("https://example.org/o3", path.name, ".") == path


def test_the_matrix_follows_the_file_in_wavenumber_and_temperature(tmp_path):
    """Linear between the rows and columns of the file, and constant beyond them.

    Fails if a layer outside the temperatures of the file is extrapolated, if light
    outside its wavelengths is absorbed, or if a file of one temperature is misread.
    """
    path, single = tmp_path / "fake_o3.txt", tmp_path / "single.txt"
    _write_fake_psg_file(path)
    single.write_text("#TEMP: 250\n0.4 1e-25\n0.5 3e-22\n0.6 5e-22\n")
    # 390 nm, the rows at 400 and 600 nm, and the middle between 500 and 600 nm.
    nu_grid = jnp.array([1e7 / 390, 25000.0, (20000 + 5e4 / 3) / 2, 5e4 / 3])
    layers_K, pressure = jnp.array([100.0, 200.0, 225.0, 300.0, 500.0]), jnp.ones(5)
    recipe = MOLECULE_RECIPES["O3"]

    def matrix(path):
        opacity = PsgCrossSectionOpacity(
            name=recipe.name,
            url=recipe.psg_xs_url,
            molmass=recipe.psg_xs_molmass,
            nu_grid=nu_grid,
            xs_table_path=path,
        )
        return jax.jit(opacity.xsmatrix)(layers_K, pressure)

    rows = [[0, 1e-25, 4e-22, 5e-22], [0, 1.05e-25, 4.15e-22, 5.25e-22]]
    rows.append([0, 1.2e-25, 4.6e-22, 6e-22])
    expected = np.array(rows)[[0, 0, 1, 2, 2]]
    np.testing.assert_allclose(matrix(path), expected, rtol=1e-12)
    np.testing.assert_allclose(matrix(single), [rows[0]] * 5, rtol=1e-12)


def test_molmass_attribute_matches_hitran_value(tmp_path):
    """``molmass`` is the standard HITRAN value for principal O3 isotope."""
    assert MOLECULE_RECIPES["O3"].psg_xs_molmass == 47.9982
    # The opacity stores the recipe molar mass as an instance attribute.
    path = tmp_path / "fake_o3.txt"
    _write_fake_psg_file(path)
    nu_grid = jnp.linspace(12500.0, 25000.0, 50)
    recipe = MOLECULE_RECIPES["O3"]
    adapter = PsgCrossSectionOpacity(
        name=recipe.name,
        url=recipe.psg_xs_url,
        molmass=recipe.psg_xs_molmass,
        nu_grid=nu_grid,
        xs_table_path=path,
    )
    assert adapter.molmass == recipe.psg_xs_molmass


def test_each_gas_has_its_molar_mass():
    """By hand from the standard atomic weights of the IUPAC, which are means.

    H 1.008, C 12.011, N 14.007, O 15.999, S 32.06. The means of HITRAN agree to 1 part
    in 10,000. The lightest isotopologues are 26 to 155 parts in 100,000 lighter.
    """
    masses = {
        "H2O": 18.015,
        "CO2": 44.009,
        "CH4": 16.043,
        "O2": 31.998,
        "O3": 47.997,
        "CO": 28.010,
        "N2O": 44.013,
        "SO2": 64.058,
        "N2": 28.014,
        "H2": 2.016,
        "He": 4.0026,
    }
    assert set(masses) == set(MOLECULE_RECIPES)
    for name, mass in masses.items():
        np.testing.assert_allclose(default_molmass(name), mass, rtol=1e-4)


def test_the_modern_earth_has_the_air_that_is_known():
    """380 parts of CO2 in a million, 1.7 of CH4 and 0.3 of N2O, to a tenth.

    The pressure at the ground is the one asked for, and ozone has the mean over the
    column that was asked for. Water stays behind below the cold trap at 0.1 bar, where
    a thousandth goes on, and ozone is most frequent at 10 mbar. Fails if a digit of the
    table is wrong or a profile is upside down.
    """
    gases = vmr_dict_to_earth_profile_dict(EARTH_MODERN_VMRS, 1.013)
    planet = Atmosphere(
        gases, tp_profile=PowerLawTPProfile(288.0, 0.1), surface=FlatSurface(-1.0)
    )
    np.testing.assert_allclose(planet.ground_pressure_bar(), 1.013, rtol=1e-12)
    parts = planet.number_shares(jnp.array([1.0e-3, 1.0e-2, 1.0]))
    known = dict(CO2=3.8e-4, CH4=1.7e-6, N2O=3e-7, O2=0.21, N2=0.78)
    for name, share in known.items():
        np.testing.assert_allclose(parts[name], share, rtol=0.1)
    high, middle, low = parts["H2O"]
    np.testing.assert_allclose([high / low, low], [1e-3, 3e-3], rtol=0.1)
    high, middle, low = parts["O3"]
    assert middle > 5 * high and middle > 100 * low
    even = jnp.linspace(0, 1.0, 20001)[1:]
    column = planet.number_shares(even)["O3"].mean()
    np.testing.assert_allclose(column, EARTH_MODERN_VMRS["O3"], rtol=1e-3)
    with pytest.raises(ValueError, match="leave nothing for N2"):
        vmr_dict_to_earth_profile_dict({"O2": 0.6, "CO2": 0.6})
    with pytest.raises(ValueError, match="leave it out"):
        vmr_dict_to_earth_profile_dict({"N2": 0.6})
