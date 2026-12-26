"""Cross-sections summed over lines, against a sum of Voigt functions of scipy.

The lines are made up. Their strengths, widths and shifts have the sizes of water's near
940 nm, where the lines of the pure gas are five times as wide as those in air.
"""

import warnings
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import c, h, k_B
from scipy.special import voigt_profile

from skyscapes.physical_model import ExoJaxEmissionModel
from skyscapes.physical_model.exojax import (
    Atmosphere,
    ConstantMmr,
    FlatSurface,
    PolynomialTPProfile,
    emission,
    line_list,
    vmr_dict_to_log_mmr_dict,
)
from skyscapes.physical_model.exojax.components import species as species_pm
from skyscapes.physical_model.exojax.components.species import (
    _wavenumbers,
    recipe_default_molmass,
    volume_shares,
)
from skyscapes.physical_model.exojax.line_list import LineListOpacity

LOW, HIGH = 10_000.0, 10_060.0
GRAMS_PER_MOL, BAR_PER_ATM = 18.0, 1.01325
# Temperature [K], pressure [bar] and share of the gas in three layers.
LAYERS = np.array([[296.0, 1.0, 0.003], [250.0, 0.3, 0.1], [220.0, 0.02, 0.9]])


@pytest.fixture(scope="module")
def lines():
    """Seventy lines of two isotopologues; the last lies beyond the grid."""
    rng, count = np.random.default_rng(0), 70
    nu = np.sort(rng.uniform(LOW, HIGH, count))
    strength = 10 ** rng.uniform(-25.0, -21.5, count)
    nu[-1], strength[-1] = HIGH + 5.0, 1e-20
    air = rng.uniform(0.02, 0.1, count)
    temperature = np.arange(1.0, 1000.0)
    return SimpleNamespace(
        nu_lines=nu,
        line_strength_ref_original=strength,
        elower=rng.uniform(0.0, 1500.0, count),
        n_air=rng.uniform(0.2, 0.9, count),
        gamma_air=air,
        gamma_self=air * rng.uniform(4.0, 6.0, count),
        delta_air=rng.uniform(-0.03, 0.01, count),
        isoid=rng.integers(1, 3, count),
        T_gQT=np.stack([temperature] * 2),
        gQT=np.stack([temperature**1.5, temperature**2.5]),
        molmass=GRAMS_PER_MOL,
    )


def _voigt_sum(lines, nu, temperature, pressure, share):
    """Sum a Voigt function for each line, by the rules that HITRAN states."""
    warm = h * c * 100 / k_B * (1 / temperature - 1 / 296.0)
    emptied = [
        1 - np.exp(-h * c * 100 * lines.nu_lines / (k_B * t))
        for t in (temperature, 296.0)
    ]
    strength = (
        lines.line_strength_ref_original
        * (296.0 / temperature) ** np.where(lines.isoid == 1, 1.5, 2.5)
        * np.exp(-warm * lines.elower)
        * emptied[0]
        / emptied[1]
    )
    atm = pressure / BAR_PER_ATM
    width = share * lines.gamma_self + (1 - share) * lines.gamma_air
    width = width * atm * (296.0 / temperature) ** lines.n_air
    kg = GRAMS_PER_MOL * 1.66053907e-27
    doppler = lines.nu_lines * np.sqrt(k_B * temperature / kg) / c
    place = lines.nu_lines + lines.delta_air * atm
    return voigt_profile(nu[:, None] - place, doppler, width) @ strength


def _light_left(cross_section):
    """Mean of what a column lets through, in ten parts of the range."""
    column = 3.0 / np.median(cross_section, axis=-1, keepdims=True)
    left = np.exp(-column * cross_section)
    return left[..., : left.shape[-1] // 10 * 10].reshape(len(left), 10, -1).mean(-1)


def _grid(resolving_power=6e5):
    count = int(resolving_power * np.log(HIGH / LOW))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Resolution may be too small")
        return _wavenumbers(1e7 / HIGH, 1e7 / LOW, count)


def test_light_through_lines_is_that_of_a_sum_of_voigt_functions(lines, subtests):
    """In dense, middle and thin air the light left is right to 4e-3.

    Tolerance basis: spike. 0.0023 is measured at a sampling resolving power of 600000,
    from the lines that lie between two points of the grid. Fails if a line keeps the
    width that it has in air (0.17), if one isotopologue's partition sum serves both
    (0.15), if the shift by pressure (0.14) or the line beyond the end (1.1) is left
    out, or if sharing a line between two points widens it (0.016).
    """
    nu = _grid()
    summed = LineListOpacity(lines, nu).xsmatrix(*jnp.asarray(LAYERS).T)
    exact = np.stack([_voigt_sum(lines, nu, *layer) for layer in LAYERS])
    pairs = zip(LAYERS, _light_left(summed), _light_left(exact), strict=True)
    for layer, one, other in pairs:
        with subtests.test(layer=layer):
            np.testing.assert_allclose(one, other, rtol=4e-3)


@pytest.mark.parametrize("resolving_power", [1.5e5, 6e5, 2e6])
def test_no_cross_section_is_negative_and_none_is_lost(lines, resolving_power):
    """In air so thin that lines are narrower than the grid the sum stays positive.

    The area under the lines inside the grid is their strength, to 1 percent for the
    wings that leave it. Fails if the profile is cut at the highest frequency of the
    grid: up to a fifth of the points are then below zero.
    """
    nu = _grid(resolving_power)
    inside = np.arange(70) < 69
    kept = SimpleNamespace(**{k: v for k, v in vars(lines).items()})
    kept.line_strength_ref_original = np.where(
        inside, lines.line_strength_ref_original, 1e-40
    )
    state = jnp.array([296.0]), jnp.array([1e-4]), jnp.array([0.5])
    found = np.asarray(LineListOpacity(kept, nu).xsmatrix(*state)[0])
    assert np.min(found) > 0
    area = np.trapezoid(found, nu)
    assert area == pytest.approx(kept.line_strength_ref_original.sum(), rel=0.01)


def test_the_wing_of_a_line_is_a_lorentz_curve_to_the_end(lines, monkeypatch):
    """One line at the start of a grid that has no margin, 1 to 59 cm^-1 away from it.

    Tolerance basis: spike, 1e-4 measured. Fails if the lines that the Fourier transform
    repeats reach into the grid: at its far end the wing is then 2.5 times as strong.
    """
    monkeypatch.setattr(line_list, "REACH_CM", 0.0)
    alone = {
        name: value[:1] if isinstance(value, np.ndarray) and len(value) == 70 else value
        for name, value in vars(lines).items()
    }
    alone = SimpleNamespace(**{**alone, "nu_lines": np.array([LOW + 1.0])})
    alone.isoid, nu = np.array([1]), _grid()
    summed = LineListOpacity(alone, nu).xsmatrix(*jnp.asarray(LAYERS[:1]).T)[0]
    exact = _voigt_sum(alone, nu, *LAYERS[0])
    wing = nu > LOW + 2.0
    np.testing.assert_allclose(summed[wing], exact[wing], rtol=2e-4)


@pytest.mark.parametrize("moved", ["temperature", "pressure", "share"])
def test_slopes_by_the_state_of_a_layer(lines, moved):
    """Both slopes of the light left agree with differences to 1e-5.

    The temperature lies between two of the partition sum's, whose slope jumps there.
    Fails if the width is held while the share of the gas moves.
    """
    opacity = LineListOpacity(lines, _grid(3e5))
    at = {"temperature": 250.5, "pressure": 0.3, "share": 0.1}

    @eqx.filter_jit
    def light(value):
        state = [jnp.asarray([{**at, moved: value}[name]]) for name in at]
        return jnp.mean(jnp.exp(-3e22 * opacity.xsmatrix(*state)))

    value, step = jnp.asarray(at[moved]), 1e-5 * at[moved]
    difference = (light(value + step) - light(value - step)) / (2 * step)
    forward = jax.jvp(light, (value,), (jnp.ones_like(value),))[1]
    assert abs(difference * value) > 1e-3
    assert float(forward) == pytest.approx(float(difference), rel=1e-5)
    assert float(jax.grad(light)(value)) == pytest.approx(float(forward), rel=1e-10)


def test_a_line_without_a_width_takes_the_median(lines):
    """HITRAN lists some ozone lines with a width of zero.

    Fails if the logarithm of that width is taken: the number of widths is infinite.
    """
    some = SimpleNamespace(**vars(lines))
    some.gamma_air = np.where(np.arange(70) == 7, 0.0, lines.gamma_air)
    others = np.delete(lines.gamma_air, 7)
    opacity = LineListOpacity(some, _grid(3e5))
    np.testing.assert_array_equal(opacity.width_air[7], np.median(others))


def test_shares_by_volume_are_the_ones_asked_for():
    """The mixing ratios of a preset come back from its shares by mass.

    Fails if the shares are those of the mass, or if the bulk gas is not counted.
    """
    asked = {"H2O": 0.1, "CO2": 0.3, "O2": 0.2}
    pressure = jnp.array([1e-3, 1.0])
    gases = [
        SimpleNamespace(
            profile=ConstantMmr(log_mmr=log_mmr[0]),
            molmass=recipe_default_molmass(name),
        )
        for name, log_mmr in vmr_dict_to_log_mmr_dict(asked).items()
    ]
    shares = volume_shares(gases, pressure, "N2")
    np.testing.assert_allclose(
        np.stack(shares), np.tile(list(asked.values()), (2, 1)).T, rtol=1e-12
    )


@pytest.fixture
def warm_planet(monkeypatch):
    """Build a thermal model of an Earth between 2300 and 2310 cm^-1.

    Each gas has the same thirty lines, as strong as those of CO2 are there.
    """
    rng, count = np.random.default_rng(0), 30
    temperature = np.arange(1.0, 1000.0)
    lines = SimpleNamespace(
        nu_lines=np.sort(rng.uniform(2300.0, 2310.0, count)),
        line_strength_ref_original=10 ** rng.uniform(-20.5, -18.0, count),
        elower=rng.uniform(0.0, 1000.0, count),
        n_air=np.full(count, 0.7),
        gamma_air=rng.uniform(0.06, 0.09, count),
        gamma_self=np.full(count, 0.1),
        delta_air=np.zeros(count),
        isoid=np.ones(count, int),
        T_gQT=temperature[None],
        gQT=temperature[None],
        molmass=44.0,
    )
    monkeypatch.setattr(
        species_pm, "_read_lines", lambda nu_grid, **_: LineListOpacity(lines, nu_grid)
    )

    def build(names=("CO2",), n_layers=10, **grid):
        air = Atmosphere(
            species={name: jnp.array([-3.4]) for name in names},
            tp_profile=PolynomialTPProfile(
                coefficients=jnp.array([[285.2, 146.6, 99.7, 23.1, 1.7]])
            ),
            surface=FlatSurface(log_albedo=jnp.array([-1.0])),
            log_gravity_cgs=jnp.array([2.99]),
        )
        return ExoJaxEmissionModel.from_default_setup(
            air, low_nm=1e7 / 2310, high_nm=1e7 / 2300, n_layers=n_layers, **grid
        )

    return build


@pytest.mark.filterwarnings("ignore:R_grid=:UserWarning")
def test_the_default_grid_gives_the_thermal_flux(warm_planet):
    """The mean flux of the default grid is that of one three times finer.

    Tolerance basis: spike. A sampling of 600000 is off by 0.002, one of 150000 by 0.05,
    and one of 4000, a point for each cm^-1, sends out three times the light.
    """

    def flux(**grid):
        model = warm_planet(**grid)
        nu = model.nu_grid.values
        return np.trapezoid(model.emergent_flux()[0], nu) / (nu[-1] - nu[0])

    right = flux(resolving_power=1.8e6)
    assert flux() == pytest.approx(right, rel=0.005)
    assert flux(resolving_power=1.5e5) > 1.02 * right


def test_the_flux_does_not_depend_on_the_pieces(warm_planet, monkeypatch):
    """Followed 700 wavenumbers at a time, the light is that of all at once."""
    whole = warm_planet(resolving_power=5e5).emergent_flux()
    assert whole.shape[1] < emission._PIECE
    monkeypatch.setattr(emission, "_PIECE", 700)
    pieces = warm_planet(resolving_power=5e5).emergent_flux()
    np.testing.assert_allclose(pieces, whole, rtol=1e-12)


@pytest.mark.parametrize(("layers", "most"), [(2, 100), (300, 2000)])
def test_a_slope_holds_few_rows(warm_planet, monkeypatch, layers, most):
    """What the reverse slope of three gases keeps, in rows of one number a wavenumber.

    A matrix with every layer is as many rows as there are layers. Limits: spike, 61 and
    914 measured. Fails if each width of lines (201 rows with two layers), each gas and
    layer (13000 with 300) or each angle (16000) keeps arrays of its own.
    """
    monkeypatch.setattr(emission, "_PIECE", 16)
    monkeypatch.setattr(line_list, "REACH_CM", 5.0)
    model = warm_planet(("CO2", "CH4", "N2O"), n_layers=layers, resolving_power=5e5)

    def mean_flux(air):
        one = eqx.tree_at(lambda m: m.atmosphere, model, air)
        return jnp.mean(one.emergent_flux())

    slope = eqx.filter_jit(eqx.filter_grad(mean_flux)).lower(model.atmosphere)
    kept = slope.compile().compiled.memory_analysis().temp_size_in_bytes
    assert kept / (8 * model.n_nu) < most
