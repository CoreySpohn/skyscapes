"""Rayleigh scattering of the gases of an atmosphere against measured numbers."""

from dataclasses import replace
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

import skyscapes.physical_model.exojax.components.species as species_pm
from skyscapes.physical_model.exojax.components.species import _REFRACTION

# Measured Rayleigh cross-sections [1e-27 cm^2] and what they may differ by. He et al.
# (2021), Table 2, ACP 21, 14927, CC BY 4.0, whose own spread is 1 to 2 percent. For N2
# Naus and Ubachs (2000), Opt. Lett. 25, 347: 2.294e-44 nu^4.0624 between 560 and
# 650 nm, to 0.5 percent.
HE_NM = (330.0, 404.0, 532.0, 660.0, 710.0)
MEASURED_RAYLEIGH = {
    "N2": ((560.0, 650.0), (4.297, 2.345), 0.02),
    "O2": (HE_NM, (35.1, 14.8, 4.55, 1.95, 1.41), 0.03),
    "CO2": (HE_NM, (96.8, 41.6, 13.3, 5.52, 4.08), 0.03),
    "N2O": (HE_NM, (136.7, 57.9, 18.3, 7.47, 5.48), 0.03),
    "CH4": (HE_NM, (85.3, 35.9, 11.3, 4.68, 3.47), 0.03),
}


def _rayleigh(name, wavelength_nm):
    own = {**species_pm.MOLECULE_RECIPES, **species_pm.BULK_GAS_RECIPES}[name]
    nu = 1e7 / jnp.asarray(wavelength_nm)
    return species_pm._build_rayleigh_xs(nu, name, own.polarizability_override)


@pytest.mark.parametrize("name", MEASURED_RAYLEIGH)
def test_gases_scatter_as_much_as_was_measured(name):
    """Fails if a molecule counts as round, or if its polarizability is that of radio.

    The first is 3.5 percent for N2, 9 for O2 and 18 for N2O, the second 4 to 10.
    """
    wavelength_nm, measured, rtol = MEASURED_RAYLEIGH[name]
    got = _rayleigh(name, wavelength_nm) * 1e27
    np.testing.assert_allclose(got, measured, rtol=rtol, atol=0)


def test_dry_air_scatters_as_much_as_the_tables_say():
    """The mixture beyond the measured wavelengths, in the ultraviolet and infrared.

    Truth: Bodhaine et al. (1999), Table 3, dry air with 360 ppm of CO2. Its argon, 0.9
    percent, is left out here: it scatters 13 percent less than the rest, so that makes
    the sum 0.1 percent larger. Fails if a dispersion leaves the range of its formula,
    or if two digits of a constant are exchanged, which the measured ones above allow.
    Tolerance basis: the 0.5 percent that the module states.
    """
    shares = {"N2": 0.78084, "O2": 0.20946, "CO2": 0.00036}
    nm, table = (250.0, 300.0, 400.0, 750.0), (126.10, 56.525, 16.738, 1.2803)
    got = sum(share * _rayleigh(name, nm) for name, share in shares.items())
    np.testing.assert_allclose(
        got / sum(shares.values()) * 1e27, table, rtol=0.005, atol=0
    )


def test_light_below_180_nm_sees_the_index_of_180_nm():
    """Fails if a formula goes on to its pole: N2 has one at 83 nm.

    With one index and one King factor a cross-section goes as the fourth power of the
    wavenumber. For N2 the formula itself is a third larger at 130 nm.
    """
    for name in MEASURED_RAYLEIGH:
        far, near = _rayleigh(name, (130.0, 180.0))
        np.testing.assert_allclose(far / near, (180 / 130) ** 4, rtol=1e-12)


def test_a_stated_polarizability_is_taken(monkeypatch):
    """Fails if a recipe states a polarizability, and a known index is taken instead.

    By hand a cross-section is ``128 pi^5 nu^4 alpha^2 / 3`` for a round molecule, as
    ExoJAX takes N2 with a warning. The index of N2 gives 8 percent more than this.
    """
    alpha, nu = 1.74e-24, jnp.full(1, 2e4)
    for recipes in (species_pm.MOLECULE_RECIPES, species_pm.BULK_GAS_RECIPES):
        known = recipes.get("N2", species_pm.MoleculeRecipe("N2"))
        stated = replace(known, polarizability_override=alpha)
        monkeypatch.setitem(recipes, "N2", stated)
    monkeypatch.setattr(
        species_pm, "_read_lines", lambda **_: SimpleNamespace(molmass=28.0)
    )
    lines = dict(databases_dir=".", crit=0.0)
    with pytest.warns(UserWarning, match="No King correction factor .* 'N2'"):
        *_, one = species_pm.build_species_prebuilt(name="N2", nu_grid=nu, **lines)
        _, other = species_pm.build_bulk_prebuilt(name="N2", nu_grid=nu)
    due = 128 * np.pi**5 / 3 * 2e4**4 * alpha**2
    np.testing.assert_allclose([one, other], due, rtol=1e-12)
    assert _REFRACTION["N2"].cross_section(nu)[0] > 1.07 * due


def test_a_gas_without_a_king_factor_is_named():
    """Fails if a user is not told that hydrogen counts as round."""
    with pytest.warns(UserWarning, match="No King correction factor .* 'H2'"):
        _rayleigh("H2", (532.0,))
