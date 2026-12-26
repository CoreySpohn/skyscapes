"""One atmosphere read by the reflected-light and the thermal model.

The real ExoJAX radiative-transfer engines are built without line lists; a
made-up cross section that depends on temperature stands for the one gas.
"""

from __future__ import annotations

from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils import constants as const
from hwoutils.constants import G_si, Mearth2kg, Msun2kg, Rearth2m

from skyscapes.physical_model import (
    ExoJaxEmissionModel,
    ExoJaxPhysicalModel,
    PrecomputedPhysicalModel,
    SumPhysicalModel,
)
from skyscapes.physical_model.exojax import (
    Atmosphere,
    FlatSurface,
    GrayCloud,
    NullScattering,
    PolynomialTPProfile,
    WavelengthDependentSurface,
    build_exojax_emission_engines,
    build_exojax_engines,
    vmr_dict_to_earth_profile_dict,
    vmr_dict_to_mmr_dict,
)
from skyscapes.physical_model.exojax.components.species import volume_shares

# A grid of this size tests the plumbing, not spectral convergence.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Resolution may be too small:UserWarning"
)

N_NU = 200
N_LAYERS = 30


class _WarmOpa:
    """A cross section [cm^2] that grows with temperature and the share of the gas."""

    def __init__(self, n_nu, strength):
        self.shape = jnp.linspace(0.2, 1.0, n_nu) * strength

    def xsmatrix(self, Tarr, pressure, share):
        return ((Tarr / 300.0) ** 2 * (1.0 + 4.0 * share))[:, None] * self.shape


@pytest.fixture(scope="module")
def engines():
    """Reflected and thermal engines, each with the made-up gas."""
    reflected = build_exojax_engines(
        molecules=(),
        bulk_gas="N2",
        low_nm=700.0,
        high_nm=800.0,
        n_wavenumbers=N_NU,
        n_layers=N_LAYERS,
    )
    thermal = build_exojax_emission_engines(
        molecules=(), n_wavenumbers=N_NU, n_layers=N_LAYERS
    )
    for built, strength in ((reflected, 3e-24), (thermal, 3e-23)):
        n_nu = built["n_nu"]
        built["species_prebuilt"] = {
            "H2O": {
                "molmass": 18.0,
                "opa": _WarmOpa(n_nu, strength),
                "rayleigh_xs": jnp.zeros(n_nu),
            }
        }
    return reflected, thermal


def _air(**changes):
    """One warm planet with one gas over a gray ground."""
    fields = dict(
        species={"H2O": jnp.array([-2.5])},
        tp_profile=PolynomialTPProfile(coefficients=jnp.array([[285.0, 40.0]])),
        surface=FlatSurface(log_albedo=jnp.log10(jnp.array([0.3]))),
        log_gravity_cgs=jnp.array([2.99]),
    )
    fields.update(changes)
    return Atmosphere(**fields)


def _pair(engines, air, directions="column"):
    """The reflected and the thermal model of one record."""
    reflected, thermal = engines
    return (
        ExoJaxPhysicalModel.from_engines(reflected, air, directions=directions),
        ExoJaxEmissionModel.from_engines(thermal, air),
    )


# A ground that is dark in the blue and in the far infrared: knots [nm] and shape.
COLOR = np.array([600.0, 900.0, 4000.0, 19000.0]), np.array([0.5, 1.0, 1.0, 0.2])


def _airless(engines, albedo, ground_K, directions="column", **changes):
    """A planet with no gas, no bulk gas and no cloud, on a ground with a color."""
    reflected, thermal = engines
    reflected = dict(reflected, bulk_prebuilt=None)
    air = _air(
        species={},
        bulk=None,
        surface=WavelengthDependentSurface(jnp.log10(jnp.array([albedo])), *COLOR),
        surface_temperature_K=jnp.array([ground_K]),
        **changes,
    )
    reflected, thermal = _pair((reflected, thermal), air, directions)
    # Without a gas there is nothing for Rayleigh's law to scatter from.
    reflected = eqx.tree_at(lambda m: m.scattering, reflected, NullScattering())
    return reflected, thermal


def _planck(nu_cm, temperature_K):
    """``pi B_nu`` [erg/s/cm^2/cm^-1] from the Planck law."""
    h, c, k = const.h * 1e7, const.c * 1e2, const.k_B * 1e7
    x = h * c * nu_cm / (k * temperature_K)
    return np.pi * 2.0 * h * c**2 * nu_cm**3 / np.expm1(x)


LEAVES = {
    "gravity": lambda a: a.log_gravity_cgs,
    "gas": lambda a: a.species[0].profile.log_mmr,
    "temperature": lambda a: a.tp_profile.coefficients,
}
# The step of the central difference, on the first entry of each leaf.
STEPS = {"gravity": 1e-4, "gas": 1e-4, "temperature": 1e-2}


def test_one_leaf_of_the_record_moves_both_spectra(engines):
    """Gravity, a gas and a temperature each move reflected and thermal light."""
    model = SumPhysicalModel(_pair(engines, _air()))

    def spectra(model):
        reflected, thermal = model.parts
        return (
            jnp.mean(reflected.reflectivity()),
            jnp.mean(thermal.emergent_flux()),
        )

    for i in range(2):
        slopes = eqx.filter_grad(lambda m, i=i: spectra(m)[i])(model).atmosphere
        value = spectra(model)[i]
        for name, leaf in LEAVES.items():

            def moved(step, leaf=leaf, i=i):
                x = leaf(model.atmosphere)
                return spectra(
                    eqx.tree_at(
                        lambda m: leaf(m.atmosphere),
                        model,
                        x.at[(0,) * x.ndim].add(step),
                    )
                )[i]

            step = STEPS[name]
            difference = (moved(step) - moved(-step)) / (2 * step)
            slope = leaf(slopes).ravel()[0]
            assert jnp.isfinite(slope), name
            # Each moves its spectrum by more than rounding.
            assert abs(slope) * step > 1e-9 * abs(value), (i, name)
            np.testing.assert_allclose(slope, difference, rtol=1e-5, err_msg=name)


def _depth(model):
    """Optical depth of the gas in each layer, top first."""
    engine = model.rt_engine
    gases, pressure = model._gases_at(0), jnp.asarray(engine.pressure)
    gas = model.absorption.compute(
        gases,
        volume_shares(gases, pressure, "N2"),
        model.layer_temperature(),
        pressure,
        model._gravity(0),
        engine,
    )
    return np.asarray(gas.dtau_total)


@pytest.mark.parametrize("albedo", [0.0, 0.3, 0.9])
@pytest.mark.parametrize("log_mmr", [-7.0, -2.0, 0.0])
def test_isothermal_air_and_ground_emit_what_they_do_not_reflect(
    engines, log_mmr, albedo
):
    """Known answer (Kirchhoff): the Planck function times one less the reflectance.

    Light from space passes the air twice and the ground once, so the reflectance is the
    albedo times the square of the transmission. Over black ground, and under thick air,
    that leaves the Planck function. Fails if the ground does not reflect the light that
    the air sends down.
    """
    air = _air(
        species={"H2O": jnp.array([log_mmr])},
        tp_profile=PolynomialTPProfile(coefficients=jnp.array([[280.0]])),
        surface=FlatSurface(log_albedo=jnp.log10(jnp.array([albedo]))),
    )
    model = ExoJaxEmissionModel.from_engines(engines[1], air)
    mus, weights = np.asarray(model.rt_engine.mus), np.asarray(model.rt_engine.weights)
    rays = np.exp(-_depth(model).sum(0) / mus[:, None])
    through = 2 * (mus * weights) @ rays
    planck = _planck(np.asarray(model.nu_grid.array()), 280.0)
    np.testing.assert_allclose(
        model.emergent_flux()[0], (1 - albedo * through**2) * planck, rtol=1e-6
    )


def test_the_ground_reflects_what_the_air_above_it_sends_down(engines):
    """Fails if the light that goes down is summed from the wrong end of the air.

    Air that is warm above and cold below, over a ground of albedo 0.6. The truth is one
    ray at a time through the layers, in plain sums.
    """
    albedo, ground_K = 0.6, 250.0
    air = _air(
        species={"H2O": jnp.array([-3.0])},
        tp_profile=PolynomialTPProfile(coefficients=jnp.array([[240.0, -15.0]])),
        surface=FlatSurface(log_albedo=jnp.log10(jnp.array([albedo]))),
        surface_temperature_K=jnp.array([ground_K]),
    )
    model = ExoJaxEmissionModel.from_engines(engines[1], air)
    engine, temperature = model.rt_engine, np.asarray(model.layer_temperature())
    assert temperature[0] > temperature[-1] + 20
    depth, nu = _depth(model), np.asarray(model.nu_grid.array())
    glow = [_planck(nu, one) for one in temperature]
    up = down = through = 0.0
    for mu, w in zip(engine.mus, engine.weights, strict=True):
        ray_up, ray_down = np.zeros(nu.size), np.zeros(nu.size)
        for one, tau in zip(glow, depth, strict=True):
            ray_down = ray_down * np.exp(-tau / mu) + one * -np.expm1(-tau / mu)
        for one, tau in zip(glow[::-1], depth[::-1], strict=True):
            ray_up = ray_up * np.exp(-tau / mu) + one * -np.expm1(-tau / mu)
        up, down = up + 2 * mu * w * ray_up, down + 2 * mu * w * ray_down
        through = through + 2 * mu * w * np.exp(-depth.sum(0) / mu)
    assert np.max(abs(up - down) / down) > 0.1
    truth = up + through * ((1 - albedo) * _planck(nu, ground_K) + albedo * down)
    np.testing.assert_allclose(model.emergent_flux()[0], truth, rtol=1e-9)


@pytest.mark.parametrize("directions", ["column", 4])
def test_planet_without_air(engines, directions):
    """It reflects by its albedo and glows by one less than it.

    A cloud of no depth changes nothing, and neither does moving it: its slope is zero,
    not NaN.
    """
    albedo, ground_K = 0.3, 280.0
    reflected, thermal = _airless(engines, albedo, ground_K, directions)
    phase, nm = jnp.array([[0.0, 1.0]]), jnp.array([720.0, 780.0])
    contrast = reflected.contrast_cube(phase, jnp.ones((1, 2)), nm, jnp.ones(1))[:, 0]
    alpha = phase[0]
    lambert = (jnp.sin(alpha) + (jnp.pi - alpha) * jnp.cos(alpha)) / jnp.pi
    ratio = const.Rearth2m / const.AU2m
    bright = albedo * np.interp(nm, *COLOR)[:, None]
    np.testing.assert_allclose(
        contrast, 2.0 / 3.0 * bright * lambert * ratio**2, rtol=2e-3
    )

    def seen(deck_bar):
        cloud = GrayCloud(deck_bar, jnp.array([-jnp.inf]))
        air = eqx.tree_at(lambda a: a.clouds, reflected.atmosphere, cloud)
        model = eqx.tree_at(lambda m: m.atmosphere, reflected, air)
        cube = model.contrast_cube(phase, jnp.ones((1, 2)), nm, jnp.ones(1))
        return cube[0, 0, 0] / contrast[0, 0]

    value, slope = jax.value_and_grad(seen)(jnp.array([-1.0]))
    assert value == pytest.approx(1.0, abs=1e-12) and slope[0] == 0.0
    nu = np.asarray(thermal.nu_grid.array())
    emitted = 1 - albedo * np.interp(1e7 / nu, *COLOR)
    np.testing.assert_allclose(
        thermal.emergent_flux()[0], emitted * _planck(nu, ground_K), rtol=1e-6
    )


@pytest.mark.parametrize("directions", ["column", 4])
def test_part_clouded_weighs_cloudy_and_clear(engines, directions, tmp_path):
    """Cloud cover mixes two skies over one gravity, gas and ground."""
    cloud = GrayCloud(
        log_pressure_bar=jnp.array([-0.3]), log_opt_depth=jnp.array([0.7])
    )
    args = (
        jnp.array([[0.4, 2.0]]),
        jnp.ones((1, 2)),
        jnp.array([720.0, 780.0]),
        jnp.array([1.0]),
    )

    def light(**sky):
        model = ExoJaxPhysicalModel.from_engines(
            engines[0], _air(**sky), directions=directions
        )
        return model, model.contrast_cube(*args)

    cloudy, clear = light(clouds=cloud)[1], light()[1]
    assert not np.allclose(clear, cloudy, rtol=1e-2, atol=0)
    part, mixed = light(clouds=cloud, cloud_cover=jnp.array([0.25]))
    np.testing.assert_allclose(mixed, 0.25 * cloudy + 0.75 * clear, rtol=1e-12)

    path = tmp_path / "part.npz"
    PrecomputedPhysicalModel.from_physical_model(part).save(path)
    stored = PrecomputedPhysicalModel.load(path)
    np.testing.assert_allclose(stored.contrast_cube(*args), mixed, rtol=1e-12)


def test_gravity_follows_from_mass_and_radius_unless_stated(engines):
    """One Earth mass in one Earth radius has Earth's gravity, and no other one."""
    planet = SimpleNamespace(
        present=jnp.array([True]),
        mass_Msun=jnp.array([Mearth2kg / Msun2kg]),
        Rp_Rearth=jnp.array([1.0]),
    )
    earth = np.log10(100.0 * G_si * Mearth2kg / Rearth2m**2)
    stated = _air(log_gravity_cgs=jnp.array([earth]))
    kept = stated.at_geometry(planet).log_gravity_cgs
    np.testing.assert_array_equal(kept, stated.log_gravity_cgs)
    heavy = _air(log_gravity_cgs=jnp.array([earth + 0.3]))
    with pytest.raises(Exception, match="another gravity"):
        heavy.at_geometry(planet)
    # An idle second slot has neither mass nor gravity to disagree about.
    idle = SimpleNamespace(
        present=jnp.array([True, False]),
        mass_Msun=jnp.full(2, Mearth2kg / Msun2kg),
        Rp_Rearth=jnp.ones(2),
    )
    two = _air(log_gravity_cgs=jnp.array([earth, earth + 0.3]))
    np.testing.assert_array_equal(
        two.at_geometry(idle).log_gravity_cgs, two.log_gravity_cgs
    )
    for mass in (jnp.nan, 0.0):
        free = SimpleNamespace(**{**vars(planet), "mass_Msun": jnp.array([mass])})
        kept = heavy.at_geometry(free).log_gravity_cgs
        np.testing.assert_array_equal(kept, heavy.log_gravity_cgs)
    model = ExoJaxEmissionModel.from_engines(engines[1], _air(log_gravity_cgs=None))
    with pytest.raises(ValueError, match="log_gravity_cgs"):
        model.emergent_flux()
    np.testing.assert_allclose(
        model.at_geometry(planet).emergent_flux(),
        ExoJaxEmissionModel.from_engines(engines[1], stated).emergent_flux(),
        rtol=1e-12,
    )


def test_a_cloud_reflects_as_the_two_stream_equations_say(engines):
    """Fails if a cloud loses the direction of its light, or a thin layer its depth.

    Truth: the hemispheric two-stream solution for one layer of depth d over black
    ground, ``b tanh(k d) / (k + a tanh(k d))``, where a = 2 - w (1 + g),
    b = w (1 - g) and k^2 = a^2 - b^2 for a cloud that scatters the share w.
    """
    depth, w, g = 1.5, 0.8, 0.6
    cloud = GrayCloud([-1.0], [np.log10(depth)], ssa=w, g=g)
    reflected, _ = _airless(engines, 0.0, 300.0, clouds=cloud)
    a, b = 2 - w * (1 + g), w * (1 - g)
    k = np.sqrt(a**2 - b**2)
    expected = b * np.tanh(k * depth) / (k + a * np.tanh(k * depth))
    np.testing.assert_allclose(reflected.reflectivity(), expected, rtol=1e-10)


def test_a_sum_holds_one_atmosphere_once(engines):
    """Two records are refused, and one is stored in one place."""
    reflected, thermal = _pair(engines, _air())
    model = SumPhysicalModel((reflected, thermal))
    assert all(part.atmosphere is None for part in model.components)
    # A sum of a sum, and a sum of its own parts, hold the same record.
    for again in (SumPhysicalModel((model,)), SumPhysicalModel(model.parts)):
        assert jax.tree.structure(again) == jax.tree.structure(model)
    amounts = [
        path
        for path, _ in jax.tree_util.tree_flatten_with_path(model)[0]
        if "log_mmr" in jax.tree_util.keystr(path)
    ]
    assert len(amounts) == 1
    warmer = eqx.tree_at(
        LEAVES["temperature"], reflected.atmosphere, replace_fn=lambda x: x + 1.0
    )
    for other in (_air(), warmer):
        with pytest.raises(ValueError, match="one atmosphere"):
            SumPhysicalModel((reflected, _pair(engines, other)[1]))
    with pytest.raises(ValueError, match="named once"):
        _air(species=reflected.atmosphere.species * 2)
    with pytest.raises(ValueError, match="built for 'N2'"):
        _pair(engines, _air(bulk="H2"))
    ground = WavelengthDependentSurface([-0.5], [300.0, 800.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="ground is given from 300 to 800 nm"):
        ground.compute_refl(0, np.array([700.0, 1000.0]))


def test_earth_profile_keeps_the_ozone_column():
    """The peaked ozone has the mean over the column that was asked for."""
    vmrs = {"O2": 0.21, "O3": 7e-7}
    edges = np.geomspace(1e-7, 1.0, 2001)
    centers = np.sqrt(edges[1:] * edges[:-1])
    ozone = vmr_dict_to_earth_profile_dict(vmrs)["O3"].evaluate(jnp.asarray(centers))
    mean = np.sum(np.asarray(ozone) * np.diff(edges))
    np.testing.assert_allclose(mean, vmr_dict_to_mmr_dict(vmrs)["O3"], rtol=1e-4)
