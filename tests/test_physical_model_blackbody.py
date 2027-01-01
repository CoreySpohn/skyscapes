"""BlackbodyPhysicalModel -- thermal contrast against the host star."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import Mearth2kg, Msun2kg, Rearth2m, Rsun2m
from hwoutils.testing import ulps

from skyscapes.geometry import Geometry
from skyscapes.physical_model import BlackbodyPhysicalModel, LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, FlatStar, Planet, Scene

# CODATA 2018 exact values, typed here so the expectation is independent.
H, C, KB = 6.62607015e-34, 299792458.0, 1.380649e-23
STAR = BlackbodyStar(teff_K=8840.0, radius_m=1.77 * Rsun2m)
T_D = jnp.array([0.0, 1.0])


def _seen(radius=15.7, dist_pc=107.5):
    """One planet at full phase, 1 AU from its star, at two times."""
    return Geometry.at_phase(
        jnp.zeros((1, 2)), 1.0, radius, dist_pc=dist_pc, time_d=T_D
    )


def _system(model, star=STAR, rp=15.7):
    planet = Planet(jnp.array([rp]), model)
    return Scene.from_classical(
        star=star,
        planets=(planet,),
        star_mass_Msun=1.96,
        planet_mass_Msun=jnp.array([2256.0 * Mearth2kg / Msun2kg]),
        dist_pc=107.5,
        a_AU=jnp.array([110.0]),
        e=jnp.array([0.0]),
        W_rad=jnp.array([2.6]),
        i_rad=jnp.array([1.87]),
        w_rad=jnp.array([0.0]),
        M0_rad=jnp.array([0.5]),
        epoch_d=0.0,
    )


@pytest.mark.parametrize("kind", [BlackbodyStar, FlatStar])
def test_star_flux_scale_divides_thermal_contrast_for_any_star(kind):
    """Fails if a star's ``flux_scale`` is dropped from the thermal contrast.

    The contrast is the planet's own flux over the star's scaled flux, so a
    star scale of two halves it and the planet flux (contrast times the scaled
    star flux) is unchanged, to rtol 1e-12, for every star model.
    """
    wl = jnp.asarray(10000.0)
    model = BlackbodyPhysicalModel(teff_K=jnp.array([150.0]))
    make = (
        (lambda scale: BlackbodyStar(8840.0, 1.77 * Rsun2m, flux_scale=scale))
        if kind is BlackbodyStar
        else (lambda scale: FlatStar(3.0e-3, flux_scale=scale))
    )
    contrast, flux = {}, {}
    for scale in (1.0, 2.0):
        star = make(scale)
        contrast[scale] = model.contrast(wl, _seen(), star)
        flux[scale] = contrast[scale] * star.photon_flux_density(wl, T_D, dist_pc=107.5)
    np.testing.assert_allclose(contrast[2.0], 0.5 * contrast[1.0], rtol=1e-12)
    np.testing.assert_allclose(flux[2.0], flux[1.0], rtol=1e-12)


@pytest.mark.parametrize(
    "temperature, wavelength", [(1560.0, 4400.0), (150.0, 10000.0), (100.0, 1650.0)]
)
def test_contrast_matches_planck_ratio(temperature, wavelength):
    """Fails if photon units change or Wien-tail flux underflows to zero.

    Allow 1e-12 relative error for exponent rounding up to x = 87 at 100 K.
    """
    star = BlackbodyStar(STAR.teff_K, STAR.radius_m)
    dist_pc = 107.5
    if temperature == 100.0:
        star = BlackbodyStar(1000.0, 0.1 * Rsun2m)
        dist_pc = 10.0
    model = BlackbodyPhysicalModel(teff_K=jnp.array([temperature]))
    wl, seen = jnp.asarray(wavelength), _seen(dist_pc=dist_pc)
    got = model.contrast(wl, seen, star)
    flat = FlatStar(
        flux_phot_per_nm_m2=star.photon_flux_density(wl, T_D, dist_pc=dist_pc),
    )
    generic = model.contrast(wl, seen, flat)
    x = H * C / (wavelength * 1e-9 * KB)
    area = (15.7 * 6.3781e6 / star.radius_m) ** 2
    expected = area * np.expm1(x / star.teff_K) / np.expm1(x / temperature)
    assert got.shape == (1, 2)
    rtol = 1e-12
    assert jnp.allclose(got, expected, rtol=rtol, atol=0.0)
    assert jnp.allclose(got, generic, rtol=rtol, atol=0.0)
    flux = model.photon_flux_density(wl, seen)
    # Planck photon radiance per nm, diluted by the apparent disk solid angle.
    radiance = 2 * C / (wavelength * 1e-9) ** 4 * 1e-9 / np.expm1(x / temperature)
    expected_flux = (
        radiance * np.pi * (15.7 * 6.3781e6 / (dist_pc * 3.085677581491367e16)) ** 2
    )
    assert flux.shape == (1, 2)
    np.testing.assert_allclose(flux, expected_flux, rtol=rtol, atol=0)
    assert Rearth2m == pytest.approx(6.3781e6, rel=1e-4)
    assert Rsun2m == pytest.approx(6.957e8, rel=1e-4)


def test_star_twin_has_unit_contrast():
    """A planet with the star's radius and temperature is as bright as the star."""
    model = BlackbodyPhysicalModel(teff_K=jnp.array([STAR.teff_K]))
    got = model.contrast(1000.0, _seen(STAR.radius_m / Rearth2m), STAR)
    assert jnp.allclose(got, 1.0, rtol=1e-5, atol=0.0)


def test_contrast_follows_the_star_model():
    """Against a flat star the contrast is the planet flux over the flat flux."""
    model = BlackbodyPhysicalModel(teff_K=jnp.array([1560.0]))
    flat = FlatStar(flux_phot_per_nm_m2=3.0)
    got = model.contrast(4400.0, _seen(), flat)
    flux = model.own_flux_density(4400.0, _seen())
    assert jnp.allclose(got, flux / 3.0, rtol=1e-6, atol=0.0)


def test_contrast_without_star_raises():
    """Own light has no contrast without a star, and no reflected light at all."""
    model = BlackbodyPhysicalModel(teff_K=jnp.array([1560.0]))
    with pytest.raises(ValueError, match="star"):
        model.contrast(4400.0, _seen())
    with pytest.raises(ValueError, match="no reflected light, only own"):
        model.reflected_contrast(4400.0, _seen())


def test_system_contrast_cube_stacks_wavelengths():
    """Check disk dilution and Planck contrast from SI primitives.

    Each Planck spectrum and solid angle has at most 16 effective roundings
    at these wavelengths (Wien exponent below 3). The contrast divides two
    such spectra. The magnitude and norm use a logarithm or sum of squares.
    """
    system = _system(BlackbodyPhysicalModel(teff_K=jnp.array([1560.0])))
    wavelength_m = 4400.0e-9
    x = H * C / (wavelength_m * KB)
    area = (15.7 * Rearth2m / (1.77 * Rsun2m)) ** 2
    expected_contrast = area * np.expm1(x / 8840.0) / np.expm1(x / 1560.0)
    expected_flux = (
        2
        * np.pi
        * C
        * 1e-9
        / wavelength_m**4
        / np.expm1(x / 1560.0)
        * (15.7 * Rearth2m / (107.5 * 3.085677581491367e16)) ** 2
    )
    np.testing.assert_allclose(
        system.contrasts(jnp.asarray(4400.0), jnp.array([0.0, 100.0])),
        [[expected_contrast, expected_contrast]],
        rtol=float(ulps(32, 1.0)),
        atol=0,
    )
    np.testing.assert_allclose(
        system.planet_flux_densities(jnp.asarray(4400.0), jnp.array([0.0, 100.0])),
        [[expected_flux, expected_flux]],
        rtol=float(ulps(16, 1.0)),
        atol=0,
    )
    wl = jnp.array([3900.0, 4400.0, 4900.0])
    cube = system.contrast_cube(wl, T_D)
    assert cube.shape == (3, 1, 2)
    for k in range(3):
        assert jnp.allclose(cube[k], system.contrasts(wl[k], T_D), rtol=1e-6, atol=0.0)
    assert cube[2, 0, 0] > cube[0, 0, 0]  # a cool planet is redder than a hot star


def test_system_contrast_cube_reflected_light():
    """A grey reflector gives the same contrast at every wavelength."""
    system = _system(LambertianPhysicalModel(Ag=jnp.array([0.3])), rp=1.0)
    cube = system.contrast_cube(jnp.array([500.0, 900.0]), T_D)
    assert cube.shape == (2, 1, 2)
    assert jnp.array_equal(cube[0], cube[1])


def test_temperature_gradient_matches_finite_difference():
    """d ln(contrast) / dT through the system against a central difference."""
    wl = jnp.asarray(4400.0)

    def log_contrast(teff):
        system = _system(BlackbodyPhysicalModel(teff_K=teff))
        return jnp.log(system.contrasts(wl, T_D))[0, 0]

    t0 = jnp.array([1560.0])
    auto = jax.grad(log_contrast)(t0)[0]
    x = H * C / (4400.0e-9 * KB)
    expected = x / 1560.0**2 / (1.0 - jnp.exp(-x / 1560.0))
    assert jnp.allclose(auto, expected, rtol=1e-4, atol=0.0)


@pytest.mark.parametrize(
    "temperature, wavelength", [(1560.0, 4400.0), (150.0, 10000.0)]
)
@pytest.mark.parametrize(
    "quantity", ["log_contrast", "log_contrast_star", "planet_flux", "star_flux"]
)
def test_temperature_derivatives_match_planck_law(temperature, wavelength, quantity):
    """Check the value, gradient and curvature against the SI Planck law.

    Allow 1e-12 relative error for exponentials and their first two
    derivatives, including cancellation in the log contrast curvature.
    """

    def reference(teff):
        x = H * C / (wavelength * 1e-9 * KB)
        if quantity in ("log_contrast", "log_contrast_star"):
            area = (15.7 * 6.3781e6 / STAR.radius_m) ** 2
            planet_t = temperature if quantity == "log_contrast_star" else teff[0]
            star_t = teff[0] if quantity == "log_contrast_star" else STAR.teff_K
            return jnp.log(area * jnp.expm1(x / star_t) / jnp.expm1(x / planet_t))
        radius = STAR.radius_m if quantity == "star_flux" else 15.7 * 6.3781e6
        dilution = (radius / (107.5 * 3.085677581491367e16)) ** 2
        return (
            2
            * jnp.pi
            * C
            / (wavelength * 1e-9) ** 4
            * dilution
            * 1e-9
            / jnp.expm1(x / teff[0])
        )

    variable_temperature = (
        STAR.teff_K if quantity == "log_contrast_star" else temperature
    )
    t64 = jnp.array([variable_temperature], jnp.float64)
    expected_value = reference(t64)
    expected_grad, expected_hvp = jax.jvp(
        jax.grad(reference), (t64,), (jnp.ones_like(t64),)
    )

    wl = jnp.asarray(wavelength, jnp.float64)
    seen = _seen()

    def observable(teff):
        model = BlackbodyPhysicalModel(
            teff_K=jnp.array([temperature]) if quantity == "log_contrast_star" else teff
        )
        if quantity == "planet_flux":
            return model.own_flux_density(wl, seen)[0, 0]
        if quantity == "star_flux":
            star = BlackbodyStar(teff[0], STAR.radius_m)
            return star.photon_flux_density(wl, T_D, dist_pc=107.5)
        star = (
            BlackbodyStar(teff[0], STAR.radius_m)
            if quantity == "log_contrast_star"
            else STAR
        )
        return jnp.log(model.contrast(wl, seen, star))[0, 0]

    def derivatives(teff):
        grad, hvp = jax.jvp(jax.grad(observable), (teff,), (jnp.ones_like(teff),))
        return observable(teff), grad, hvp

    t0 = jnp.array([variable_temperature], jnp.float64)
    for evaluate in (derivatives, jax.jit(derivatives)):
        value, auto, curvature = evaluate(t0)
        assert value.dtype == auto.dtype == curvature.dtype == jnp.float64
        np.testing.assert_allclose(value, expected_value, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(auto, expected_grad, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(curvature, expected_hvp, rtol=1e-12, atol=0.0)
