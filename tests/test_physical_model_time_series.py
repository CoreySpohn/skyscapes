"""Verification of contrast tables indexed by physical time, not orbital phase."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import Mearth2kg, Msun2kg
from hwoutils.epoch import Epoch
from hwoutils.testing import ulps
from hypothesis import given, settings
from hypothesis import strategies as st

from skyscapes import physical_model
from skyscapes.geometry import Geometry
from skyscapes.scene import FlatStar, Planet, Scene

from .test_layered_model import layered
from .test_physical_model_grid import _flat_grid
from .test_scene_system import _system


def _model(dtype=None):
    values = jnp.array([[1.0, 3.0, 15.0], [3.0, 7.0, 19.0]], dtype=dtype)
    return physical_model.TimeSeriesPhysicalModel(
        wavelengths_nm=jnp.array([500.0, 700.0], dtype=dtype),
        times_d=jnp.array([0.0, 1.0, 4.0], dtype=dtype),
        contrast_grid=jnp.stack([values, 4.0 * values]) * 1e-10,
        held="linear",
    )


def _evaluate(model, time_d, wavelength_nm=500.0):
    times = jnp.atleast_1d(time_d)
    shape = (model.contrast_grid.shape[0], times.size)
    return model.contrast(
        jnp.asarray(wavelength_nm),
        Geometry.at_phase(
            jnp.full(shape, jnp.pi / 3),
            jnp.ones(shape),
            jnp.ones(shape[0]),
            time_d=times,
        ),
    )


@vv.case("planet-phase", "code-verification")
def test_distinct_times_with_identical_phases_recover_table_knots():
    """Equal phases retain distinct knots, within two roundings for table scaling."""
    result = _evaluate(_model(), jnp.array([0.0, 1.0, 4.0]))
    expected = np.array([[1.0, 3.0, 15.0], [4.0, 12.0, 60.0]]) * 1e-10
    np.testing.assert_allclose(result, expected, rtol=float(ulps(2, 1.0)), atol=0)


@vv.case("planet-phase", "code-verification")
def test_interpolates_physical_time_and_wavelength():
    """Uneven epochs interpolate with two linear blends (eight roundings)."""
    result = _evaluate(_model(), jnp.array([0.5, 2.5]), 600.0)
    expected = np.array([[3.5, 11.0], [14.0, 44.0]]) * 1e-10
    np.testing.assert_allclose(result, expected, rtol=float(ulps(8, 1.0)), atol=0)


@vv.case("planet-phase", "code-verification")
def test_jit_promotes_query_without_changing_float32_storage():
    """A mixed-precision query agrees within the float32 table rounding floor."""
    model = _model(jnp.float32)
    time_d = jnp.array([0.5, 2.5], dtype=jnp.float64)
    result = eqx.filter_jit(_evaluate)(model, time_d, jnp.float64(600.0))
    assert model.contrast_grid.dtype == jnp.float32
    assert result.dtype == jnp.float64
    np.testing.assert_allclose(
        result, np.array([[3.5, 11.0], [14.0, 44.0]]) * 1e-10, rtol=2e-7, atol=0
    )


@vv.case("planet-phase", "code-verification")
def test_subday_offsets_remain_distinct():
    """Fails if seconds-scale offsets merge, even with float32 contrast storage."""
    times = jnp.array([0.0, 100.0 / 86400.0])
    model = physical_model.TimeSeriesPhysicalModel(
        wavelengths_nm=jnp.array([550.0], dtype=jnp.float32),
        times_d=times,
        contrast_grid=jnp.array([[[1e-10, 3e-10]]], dtype=jnp.float32),
        held="linear",
    )
    result = _evaluate(model, times, 550.0)
    np.testing.assert_allclose(result, [[1e-10, 3e-10]], rtol=2e-7, atol=0)


@vv.case("planet-phase", "code-verification")
def test_single_epoch_is_constant_and_spectral_interpolation_remains_bounded():
    """A snapshot is time-independent, with four roundings for one linear blend."""
    model = physical_model.TimeSeriesPhysicalModel(
        wavelengths_nm=[500.0, 700.0],
        times_d=[0.0],
        contrast_grid=[[[1e-10], [3e-10]]],
        held="linear",
    )
    result = eqx.filter_jit(_evaluate)(model, jnp.array([-1545.0, 8455.0]), 600.0)
    np.testing.assert_allclose(
        result, [[2e-10, 2e-10]], rtol=float(ulps(4, 1.0)), atol=0
    )
    assert jnp.isnan(_evaluate(model, jnp.array([0.0]), 701.0)).all()


def test_time_and_wavelength_support_return_nan_outside_the_record():
    """Unsupported time or spectral queries cannot acquire extrapolated evolution."""
    result = _evaluate(_model(), jnp.array([-1.0, 5.0]))
    assert jnp.isnan(result).all()
    for wavelength_nm in [499.0, 701.0]:
        assert jnp.isnan(_evaluate(_model(), jnp.array([1.0]), wavelength_nm)).all()


@pytest.mark.parametrize("times_d", [[0.0], [0.0, 1.0]])
def test_single_wavelength_is_supported_only_at_its_tabulated_wavelength(
    times_d, precision
):
    """A monochromatic table does not imply a flat spectrum outside its support."""
    model = physical_model.TimeSeriesPhysicalModel(
        wavelengths_nm=[550.0],
        times_d=times_d,
        contrast_grid=np.full((1, 1, len(times_d)), 1e-10),
        held="linear",
    )
    np.testing.assert_allclose(
        _evaluate(model, jnp.array(times_d), 550.0),
        precision.type(1e-10),
        rtol=1e-14,
        atol=0,
    )
    assert jnp.isnan(_evaluate(model, jnp.array(times_d), 551.0)).all()


@pytest.mark.parametrize(
    "kind",
    [
        "lambertian",
        "grid",
        "time_series",
        "blackbody",
        "sum",
        pytest.param("layered", marks=pytest.mark.medium(reason="solves layers")),
        "precomputed",
    ],
)
def test_every_model_reads_one_light_by_every_route(kind):
    """Flux, contrast and the two lights agree, and a scene gives the same numbers.

    Fails if a light is lost or counted twice, or if the axes of the planets, times or
    wavelengths are exchanged. Eight roundings cover the division by the star and the
    sum of the lights. A scene has every bit of a direct read on the same orbit, apart
    from its own compilation.
    """
    count = 2
    if kind == "lambertian":
        model = physical_model.LambertianPhysicalModel(Ag=jnp.array([0.3, 0.5]))
    elif kind == "grid":
        wave, phase, grid = _flat_grid()
        model = physical_model.GridPhysicalModel(
            wave, phase, jnp.stack([grid, grid]), held="linear"
        )
    elif kind == "time_series":
        model = _model()
    elif kind == "layered":
        model, count = layered(), 1
    elif kind == "precomputed":
        model = physical_model.PrecomputedPhysicalModel.from_physical_model(layered())
    else:
        model = physical_model.BlackbodyPhysicalModel(jnp.array([1560.0, 1700.0]))
        if kind == "sum":
            gray = physical_model.LambertianPhysicalModel(jnp.array([0.3, 0.5]))
            model = physical_model.SumPhysicalModel((gray, model))
    times, star = jnp.array([0.0, 1.0]), FlatStar(3.0)
    radius = jnp.array([1.0, 2.0])[:count]
    scene = _system(
        star,
        (Planet(radius, model),),
        a_AU=jnp.arange(1, count + 1, dtype=times.dtype),
        # The mass that has Earth's gravity at each radius, as the atmosphere states.
        planet_mass_Msun=radius**2 * (Mearth2kg / Msun2kg),
    )
    eph = scene.ephemeris(times)
    planets = eph.scene_planet_indices
    seen = Geometry.at_phase(
        eph.phase_angle_rad(planets, 0),
        eph.distance_AU(planets, 0),
        radius,
        dist_pc=scene.dist_pc,
        time_d=times,
    )
    waves = jnp.array([550.0, 590.0, 620.0])
    bright = star.photon_flux_density(550.0, times, dist_pc=scene.dist_pc)
    flux = model.photon_flux_density(waves, seen, star)
    assert isinstance(model, physical_model.AbstractPhysicalModel)
    assert flux.shape == (count, 2, 3)
    rtol = float(ulps(8, 1.0))
    contrast = model.contrast(waves, seen, star)
    np.testing.assert_allclose(contrast * bright[..., None], flux, rtol=rtol, atol=0)
    if kind == "time_series":  # a ratio with both lights in it
        with pytest.raises(ValueError, match="cannot tell the lights apart"):
            model.reflected_contrast(waves, seen)
    else:
        parts = 0.0
        if "reflected" in model.lights:
            parts = parts + model.reflected_contrast(waves, seen) * bright[..., None]
        if "own" in model.lights:
            parts = parts + model.own_flux_density(waves, seen)
        np.testing.assert_allclose(parts, flux, rtol=rtol, atol=0)
    loose = 1e-11 if kind == "layered" else rtol  # each route is its own compilation
    for w in range(3):
        one = model.photon_flux_density(waves[w], seen, star)
        np.testing.assert_allclose(one, flux[..., w], rtol=loose, atol=0)
    cube = scene.contrast_cube(waves, times, ephemeris=eph)
    np.testing.assert_allclose(jnp.moveaxis(cube, 0, -1), contrast, rtol=loose, atol=0)
    via_scene = scene.planet_flux_densities(waves[1], times, ephemeris=eph)
    np.testing.assert_allclose(via_scene, flux[..., 1], rtol=loose, atol=0)


@vv.case("planet-phase", "code-verification")
@settings(deadline=None, max_examples=30)
@given(step=st.integers(min_value=0, max_value=1024))
def test_linear_interpolation_preserves_nonnegative_contrast(step):
    """Dyadic queries are exact. Two linear blends allow eight rounding operations."""
    fraction = step / 1024
    model = physical_model.TimeSeriesPhysicalModel(
        wavelengths_nm=[500.0, 700.0],
        times_d=[0.0, 1.0],
        contrast_grid=[[[0.0, 4e-10], [2e-10, 6e-10]]],
        held="linear",
    )
    value = _evaluate(model, jnp.array([fraction]), 500.0 + 200.0 * fraction)
    np.testing.assert_allclose(
        value, 6e-10 * fraction, rtol=float(ulps(8, 1.0)), atol=0
    )
    assert jnp.all(value >= 0.0)


@vv.case("planet-phase", "code-verification")
def test_time_derivative_matches_piecewise_linear_slope():
    """The table slope allows four roundings for stored endpoints and differencing."""
    model = _model()
    derivative = jax.grad(lambda time: _evaluate(model, jnp.array([time]))[0, 0])(
        jnp.asarray(0.5)
    )
    np.testing.assert_allclose(derivative, 2e-10, rtol=float(ulps(4, 1.0)), atol=0)


@vv.case("planet-phase", "code-verification")
def test_system_contrast_and_magnitude_forward_physical_time():
    """Scene knots allow two roundings for table storage and photon normalization.

    Magnitudes allow two additional operations for log10 and scaling.
    """
    model = physical_model.TimeSeriesPhysicalModel(
        wavelengths_nm=[550.0],
        times_d=[0.0, 1.0],
        contrast_grid=[[[1e-10, 1e-8]]],
        held="linear",
    )
    planet = Planet(jnp.ones(1), model)
    star = FlatStar(flux_phot_per_nm_m2=1e9)
    system = Scene.from_classical(
        star,
        (planet,),
        star_mass_Msun=1.989e30 / Msun2kg,
        planet_mass_Msun=jnp.array([Mearth2kg / Msun2kg]),
        dist_pc=10.0,
        a_AU=jnp.array([1.0]),
        e=jnp.array([0.0]),
        W_rad=jnp.array([0.0]),
        i_rad=jnp.array([jnp.pi / 3]),
        w_rad=jnp.array([0.0]),
        M0_rad=jnp.array([0.0]),
        epoch_d=0.0,
        epoch=Epoch(2451545.0),
    )
    times = jnp.array([0.0, 1.0])
    np.testing.assert_allclose(
        system.contrasts(550.0, times),
        [[1e-10, 1e-8]],
        rtol=float(ulps(2, 1.0)),
        atol=0,
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("wavelengths_nm", [], "wavelengths_nm"),
        ("wavelengths_nm", [[500.0, 700.0]], "wavelengths_nm"),
        ("wavelengths_nm", [700.0, 500.0], "wavelengths_nm"),
        ("wavelengths_nm", [500.0, 500.0], "wavelengths_nm"),
        ("wavelengths_nm", [500.0, np.nan], "wavelengths_nm"),
        ("times_d", [], "times_d"),
        ("times_d", [[0.0, 1.0]], "times_d"),
        ("times_d", [1.0, 0.0], "times_d"),
        ("times_d", [0.0, 0.0], "times_d"),
        ("times_d", [0.0, np.inf], "times_d"),
        ("contrast_grid", np.ones((2, 2)), "contrast_grid"),
        ("contrast_grid", np.ones((1, 3, 2)), "contrast_grid"),
        ("contrast_grid", np.ones((1, 2, 3)), "contrast_grid"),
        ("contrast_grid", [[[1.0, 1.0], [-1.0, 1.0]]], "contrast_grid"),
        ("contrast_grid", [[[1.0, 1.0], [np.nan, 1.0]]], "contrast_grid"),
        ("contrast_grid", [[[1.0, 1.0], [np.inf, 1.0]]], "contrast_grid"),
    ],
)
def test_invalid_tables_fail_at_construction(field, value, message):
    """Malformed or unphysical tables fail before a traced evaluation."""
    args = {
        "wavelengths_nm": [500.0, 700.0],
        "times_d": [0.0, 1.0],
        "contrast_grid": np.ones((1, 2, 2)),
    }
    args[field] = value
    with pytest.raises(ValueError, match=message):
        physical_model.TimeSeriesPhysicalModel(**args, held="linear")
