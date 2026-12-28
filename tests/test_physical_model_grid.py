"""GridPhysicalModel -- 2D interpolation over (wavelength, phase-angle)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps

from skyscapes.physical_model import (
    GridPhysicalModel,
)
from skyscapes.scene import Star


def _flat_grid():
    """Constant-contrast grid: 0.1 everywhere."""
    wl = jnp.linspace(400.0, 1000.0, 10)
    phase_deg = jnp.linspace(0.0, 180.0, 19)
    contrast = jnp.full((wl.size, phase_deg.size), 0.1)
    return wl, phase_deg, contrast


def test_grid_returns_grid_value_on_nodes():
    """Querying inside a constant-0.1 grid returns 0.1 to interp precision."""
    wl, phase_deg, contrast = _flat_grid()
    model = GridPhysicalModel(
        knots=wl,
        phase_angle_deg=phase_deg,
        contrast_grid=contrast[None, ...],
        held="linear",
    )
    # Interior phase in radians: 90 deg = pi/2
    result = model.contrast(
        phase_angle_rad=jnp.array([[jnp.pi / 2]]),
        star_planet_distance_AU=jnp.array([[1.0]]),  # ignored by GridPhysicalModel
        wavelength_nm=jnp.array([600.0]),
        Rp_Rearth=jnp.array([1.0]),  # ignored by GridPhysicalModel
    )
    assert jnp.allclose(result, 0.1, rtol=1e-6)


def test_grid_multiple_planets_independent():
    """Two planets with different grids -- interp is per-planet."""
    wl = jnp.linspace(400.0, 1000.0, 10)
    phase_deg = jnp.linspace(0.0, 180.0, 19)
    # Planet 0: constant 0.1; Planet 1: constant 0.2
    grids = jnp.stack(
        [
            jnp.full((wl.size, phase_deg.size), 0.1),
            jnp.full((wl.size, phase_deg.size), 0.2),
        ],
        axis=0,
    )
    model = GridPhysicalModel(
        knots=wl, phase_angle_deg=phase_deg, contrast_grid=grids, held="linear"
    )
    result = model.contrast(
        phase_angle_rad=jnp.array([[jnp.pi / 3], [jnp.pi / 3]]),
        star_planet_distance_AU=jnp.array([[1.0], [1.0]]),
        wavelength_nm=jnp.array([600.0]),
        Rp_Rearth=jnp.array([1.0, 2.0]),
    )
    assert jnp.allclose(result[0], 0.1, rtol=1e-6)
    assert jnp.allclose(result[1], 0.2, rtol=1e-6)


def test_grid_handles_x64_query_against_float32_cube():
    """Regression: GridPhysicalModel tolerates float64 query under x64.

    The loaded ExoVista contrast cube is float32. The
    orbit propagator returns float64 phase angles. ``interpax.interp2d``
    requires matching output types in its switch branches, so ``contrast``
    promotes all interpolation inputs to a common dtype.
    """
    wl, phase_deg, contrast = _flat_grid()
    # Force the cube and grids to float32 (matches what the ExoVista
    # loader produces on disk).
    model = GridPhysicalModel(
        knots=wl.astype(jnp.float32),
        phase_angle_deg=phase_deg.astype(jnp.float32),
        contrast_grid=contrast[None, ...].astype(jnp.float32),
        held="linear",
    )

    result = model.contrast(
        phase_angle_rad=jnp.array([[jnp.pi / 2]], dtype=jnp.float64),
        star_planet_distance_AU=jnp.array([[1.0]], dtype=jnp.float64),
        wavelength_nm=jnp.array(600.0, dtype=jnp.float64),
        Rp_Rearth=jnp.asarray([1.0], dtype=jnp.float32),
    )
    # Result follows the promoted dtype (float64).
    assert result.dtype == jnp.float64
    assert jnp.allclose(result, 0.1, rtol=1e-5)


def test_grid_refuses_extrapolation():
    """Fails if a grid read leaves the table or refuses its own rounded edges.

    The table falls by 2 across each axis, so a read past either end can go
    negative. Neither 30 nor 105 degrees survives the round trip through
    radians, and a wavelength within the shared tolerance of an end is that end.
    Those reads return the corner values exactly and keep the table's slopes,
    -0.02 per nm and -2/75 per degree. A wavelength just inside the end keeps
    its linear value. Values and slopes allow eight roundings.
    """
    model = GridPhysicalModel(
        [500.0, 600.0],
        [30.0, 105.0],
        jnp.array([[[5.0, 3.0], [3.0, 1.0]]]),
        held="linear",
    )

    def read(wave, phase_deg):
        # The second date is inside: one bad date is enough for a refusal.
        phase = jnp.deg2rad(jnp.array([[phase_deg, 60.0]]))
        return model.contrast(phase, jnp.ones((1, 2)), wave, jnp.ones(1))[0, 0]

    for fn in (read, eqx.filter_jit(read)):
        for wave, phase, corner in (
            (500.0, 30.0, 5.0),
            (500.0, 105.0, 3.0),
            (499.9999, 30.0, 5.0),
            (600.0001, 105.0, 1.0),
        ):
            assert fn(jnp.asarray(wave), jnp.asarray(phase)) == corner
        inside = fn(jnp.asarray(500.00005), jnp.asarray(30.0))
        assert jnp.abs(inside - (5.0 - 1e-6)) <= ulps(8, inside)
        for wave, phase in ((499.9999, 60.0), (500.0, 30.0), (500.0, 105.0)):
            slopes = jax.grad(fn, argnums=(0, 1))(jnp.asarray(wave), jnp.asarray(phase))
            for slope, truth in zip(slopes, (-0.02, -2 / 75), strict=True):
                assert jnp.abs(slope - truth) <= ulps(8, truth)
        for wave in (499.999, 600.001):
            with pytest.raises(eqx.EquinoxRuntimeError, match="Use wavelengths"):
                fn(jnp.asarray(wave), jnp.asarray(60.0))
        for phase in (29.999, 105.001):
            with pytest.raises(eqx.EquinoxRuntimeError, match="Use phases"):
                fn(jnp.asarray(550.0), jnp.asarray(phase))


def test_grid_reads_an_integer_phase():
    """Fails if an integer phase table lookup truncates or refuses its input."""
    model = GridPhysicalModel(
        [500.0, 600.0],
        jnp.array([0.0, 90.0, 180.0]),
        jnp.ones((1, 2, 3)),
        held="linear",
    )
    read = (jnp.zeros((1, 1), dtype=jnp.int8), jnp.ones((1, 1)), 550.0, jnp.ones(1))
    for fn in (model.contrast, eqx.filter_jit(model.contrast)):
        assert fn(*read) == 1.0


def test_table_out_of_order_is_refused():
    """Fails if a table with dates or phases that fall is read at the wrong place."""
    wave = [500.0, 600.0]
    with pytest.raises(ValueError, match=r"phase_angle_deg .* increasing"):
        GridPhysicalModel(wave, [180.0, 90.0, 0.0], np.ones((1, 2, 3)), held="linear")
    with pytest.raises(ValueError, match=r"\(planets, wavelengths, 3\)"):
        GridPhysicalModel(wave, [0.0, 90.0, 180.0], np.ones((2, 3)), held="linear")
    curve = {"wavelengths_nm": wave, "flux_density_jy": np.ones((2, 3))}
    with pytest.raises(ValueError, match=r"times_d .* increasing"):
        Star(times_d=[20.0, 10.0, 0.0], held="linear", **curve)


def test_single_phase_keeps_spectral_interpolation():
    """At the sole sampled phase only wavelength needs interpolation."""
    model = GridPhysicalModel(
        [400.0, 600.0], [90.0], jnp.array([[[0.25], [0.75]]]), held="linear"
    )
    out = model.contrast(
        jnp.array([[jnp.pi / 2]]), jnp.ones((1, 1)), 500.0, jnp.ones(1)
    )
    np.testing.assert_array_equal(out, [[0.5]])
