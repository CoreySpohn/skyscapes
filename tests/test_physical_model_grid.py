"""GridPhysicalModel -- 2D interpolation over (wavelength, phase-angle)."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import pytest

from skyscapes.physical_model import (
    AbstractPhysicalModel,
    GridPhysicalModel,
)


def _flat_grid():
    """Constant-contrast grid: 0.1 everywhere."""
    wl = jnp.linspace(400.0, 1000.0, 10)
    phase_deg = jnp.linspace(0.0, 180.0, 19)
    contrast = jnp.full((wl.size, phase_deg.size), 0.1)
    return wl, phase_deg, contrast


def test_grid_is_abstract_physical_model():
    """GridPhysicalModel subclasses AbstractPhysicalModel."""
    wl, phase_deg, contrast = _flat_grid()
    model = GridPhysicalModel(
        knots=wl,
        phase_angle_deg=phase_deg,
        contrast_grid=contrast[None, ...],  # (K=1, n_wl, n_phase)
    )
    assert isinstance(model, AbstractPhysicalModel)


def test_grid_returns_grid_value_on_nodes():
    """Querying inside a constant-0.1 grid returns 0.1 to interp precision."""
    wl, phase_deg, contrast = _flat_grid()
    model = GridPhysicalModel(
        knots=wl,
        phase_angle_deg=phase_deg,
        contrast_grid=contrast[None, ...],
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
        knots=wl,
        phase_angle_deg=phase_deg,
        contrast_grid=grids,
    )
    result = model.contrast(
        phase_angle_rad=jnp.array([[jnp.pi / 3], [jnp.pi / 3]]),
        star_planet_distance_AU=jnp.array([[1.0], [1.0]]),
        wavelength_nm=jnp.array([600.0]),
        Rp_Rearth=jnp.array([1.0, 2.0]),
    )
    assert jnp.allclose(result[0], 0.1, rtol=1e-6)
    assert jnp.allclose(result[1], 0.2, rtol=1e-6)


@pytest.mark.float64_only(reason="float64 query against a float32 contrast table")
def test_grid_handles_x64_query_against_float32_cube():
    """Regression: GridPhysicalModel tolerates float64 query under x64.

    The loaded ExoVista contrast cube is float32. In the float64 lane the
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
    """Fails if a falling contrast grid can produce negative light on either axis."""
    model = GridPhysicalModel(
        [500.0, 600.0], [0.0, 90.0], jnp.array([[[5.0, 3.0], [3.0, 1.0]]])
    )

    def read(wave, phase):
        return model.contrast(phase, jnp.ones_like(phase), wave, jnp.ones(1))

    compiled = eqx.filter_jit(read)
    assert compiled(jnp.asarray(600.0), jnp.array([[jnp.pi / 2]]))[0, 0] == 1.0
    with pytest.raises(eqx.EquinoxRuntimeError, match="Use wavelengths"):
        compiled(jnp.asarray(700.0), jnp.array([[jnp.pi / 2]]))
    with pytest.raises(eqx.EquinoxRuntimeError, match="Use phases"):
        compiled(jnp.asarray(600.0), jnp.array([[jnp.pi]]))
