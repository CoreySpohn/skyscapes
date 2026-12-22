"""Sky-frame dynamics and a rotating, spatially resolved albedo law."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import AU2m, Msun2kg, Rearth2AU, d2s
from hwoutils.testing import ulps

from skyscapes.geometry import planet_geometry
from skyscapes.light import sources
from skyscapes.physical_model import TwoTonePhysicalModel
from tests.conftest import two_body_reference
from tests.test_light import AXIS, PERIOD, RULE, orbit
from tests.test_scene_system import _ephemeris_scene, _reference_elements

pytestmark = pytest.mark.float64_only(reason="planet geometry and rotation")
SPIN = (0.56, 0.09, 1.0, 0.62, 0.37, -0.28)


@vv.seam("orbix", "skyscapes")
@vv.case("planet-phase", "code-verification")
@pytest.mark.medium(
    reason="independent states, mapped source windows and two Jacobi chains"
)
def test_directions_and_reflex():
    """Fails if star-relative positions or velocities replace barycentric RVs.

    Independent Kepler states fix both signs. Allow 128 roundings at the
    orbital scale for the element conversion, two solves and rotations.
    """
    mass = 0.003
    sky = _ephemeris_scene(e=0.21, masses=(mass,))
    days = jnp.array([-45.0, 10.0, 197.0])
    truth = two_body_reference(
        days,
        **_reference_elements(sky),
        star_mass_kg=Msun2kg,
        planet_mass_kg=mass * Msun2kg,
        dist_pc=sky.dist_pc,
    )
    planet_rv = truth.velocity_AU_per_d[:, 2] * (AU2m / d2s) / (1 + mass)
    assert planet_rv.min() < 0 < planet_rv.max()
    times = days * d2s
    plain = planet_geometry(sky, times)
    compiled = eqx.filter_jit(planet_geometry)(sky, times)
    mapped = jax.vmap(lambda t: planet_geometry(sky, t))(times)
    result = jax.vmap(lambda t: sources(sky, RULE, t, t))(times).offset_arcsec[:, 1]
    for record in (plain, compiled):
        for value, expected in (
            (
                record.star_direction,
                -truth.position_AU.transpose(0, 2, 1) / truth.distance_AU[..., None],
            ),
            (record.star_planet_distance_AU, truth.distance_AU),
            (record.phase_angle_rad(), truth.phase_angle_rad),
            (record.offset_arcsec, truth.position_arcsec.transpose(1, 2, 0)),
            (record.planet_rv_m_per_s, planet_rv),
            (record.star_rv_m_per_s, truth.star_radial_velocity_m_per_s[0]),
        ):
            np.testing.assert_allclose(
                value, expected, rtol=0, atol=ulps(128, np.max(np.abs(expected)))
            )
        np.testing.assert_array_equal(record.observer_direction, [0, 0, -1])
        np.testing.assert_allclose(record.offset_arcsec[0], result, rtol=ulps(64, 1.0))
    np.testing.assert_allclose(
        mapped.planet_rv_m_per_s[:, 0, 0], planet_rv[0], rtol=ulps(128, 1.0)
    )
    np.testing.assert_allclose(
        mapped.star_rv_m_per_s[:, 0], -mass * planet_rv[0], rtol=ulps(128, 1.0)
    )
    reverse = planet_geometry(_ephemeris_scene(reverse=True), times)
    np.testing.assert_array_equal(reverse.mass_Msun, [0.005, 0.001])
    np.testing.assert_array_equal(reverse.Rp_Rearth, [2, 1])
    np.testing.assert_allclose(
        reverse.mass_Msun @ reverse.planet_rv_m_per_s,
        -reverse.star_rv_m_per_s,
        rtol=ulps(64, 1.0),
    )


def _surface(sky, parameters):
    north, south, period, tilt, azimuth, longitude = parameters
    model = TwoTonePhysicalModel(north, south, period * d2s, tilt, azimuth, longitude)
    return eqx.tree_at(lambda s: s.planets[0].physical_model, sky, model)


def _patches(days, inclination, n):
    """Equal-solid-angle midpoints about the patch pole, in body coordinates."""
    north, south, period, tilt, azimuth, longitude = SPIN
    z = (np.arange(n) + 0.5) * 2 / n - 1
    phi = (np.arange(2 * n) + 0.5) * np.pi / n
    r = np.sqrt(1 - z[:, None] ** 2)
    x, y = r * np.cos(phi), r * np.sin(phi)
    # Rotate the patch grid by 45 degrees toward the prime meridian.
    body = np.array([(x + z[:, None]) / np.sqrt(2), y, (z[:, None] - x) / np.sqrt(2)])
    albedo = np.where(z[:, None] > 0, north, south)

    def around_z(angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    c, s = np.cos(tilt), np.sin(tilt)
    axis = around_z(azimuth) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    observer = np.array([0, -np.sin(inclination), np.cos(inclination)])
    values = []
    for day in days:
        angle = 2 * np.pi * day / PERIOD
        star = -np.array([np.cos(angle), np.sin(angle), 0])
        spin = axis @ around_z(longitude + 2 * np.pi * day / period)
        illuminated = np.einsum("i,ijk->jk", star @ spin, body).clip(min=0)
        visible = np.einsum("i,ijk->jk", observer @ spin, body).clip(min=0)
        values.append(6 * np.mean(albedo * illuminated * visible))
    return np.array(values)


@vv.case("planet-phase", "code-verification")
@pytest.mark.medium(reason="two orbits and a mapped daily light curve")
def test_rotating_surface():
    """Fails for a reversed spin, fixed illumination or a sky-relative tilt.

    Four longitudes at each of three seasons. The tolerance is absolute
    in full-disk units. Refining from 128 to 256 to 512 latitude rows
    gave peak errors of 4.72e-5, 8.45e-6 and 1.68e-6 across both orbits.
    """
    days = (np.array([0, 7, 14])[:, None] + np.arange(4) / 4).ravel()
    inclinations = (0.32, 1.13)
    skies = [orbit([True, False], i) for i in inclinations]
    batch = jax.tree.map(lambda *rows: jnp.stack(rows), *skies)
    parameters = jnp.repeat(jnp.array(SPIN)[:, None], 2, axis=1)

    def read(scene, params):
        return _surface(scene, params).contrasts(550.0, jnp.asarray(days))

    mapped = jax.vmap(read, in_axes=(0, None))
    compiled = eqx.filter_jit(mapped)
    values = compiled(batch, parameters)
    uniform = parameters.at[:2].set(0.3).at[3].set(0.0)
    lambert = eqx.filter_jit(jax.vmap(lambda s: s.contrasts(550.0, jnp.asarray(days))))
    np.testing.assert_array_equal(compiled(batch, uniform), lambert(batch))
    for i, sky in enumerate(skies):
        truth = _patches(days, inclinations[i], 256)
        for actual in (read(sky, parameters), values[i]):
            np.testing.assert_array_equal(actual[1], 0.0)
            np.testing.assert_allclose(
                actual[0] * (AXIS / Rearth2AU) ** 2, truth, atol=3e-5, rtol=0
            )
        np.testing.assert_array_equal(read(sky, uniform), sky.contrasts(550.0, days))


@vv.case("planet-phase", "code-verification")
@pytest.mark.medium(
    reason="forward and reverse differentiation through the orbit and spin"
)
def test_surface_derivatives():
    """Fails for a frozen map, orbit or spin, or leakage from NaN padding.

    Central differences use dimensionless inputs and a short exposure.
    A 1e-5 step gives order 1e-9 truncation for the fastest angular term.
    """
    sky = orbit([True, False], 0.82)
    x = jnp.array([1.0, 0.04, *SPIN])
    padded = jnp.stack((x, jnp.full_like(x, jnp.nan)), axis=1)

    def light(p):
        scene = eqx.tree_at(
            lambda s: (s.dynamics.orbits.a_AU, s.dynamics.orbits.ex),
            sky,
            (AXIS * p[0], p[1]),
        )
        scene = _surface(scene, p[2:])
        result = sources(scene, RULE, 0.17 * d2s, 0.23 * d2s)
        return result.flux[1:, 0].sum() * (AXIS / Rearth2AU) ** 2 / 1e6

    step = 1e-5
    delta = jnp.eye(x.size)[:, :, None] * jnp.array([step, 0])
    expected = (jax.vmap(light)(padded + delta) - jax.vmap(light)(padded - delta)) / (
        2 * step
    )
    assert np.all(np.abs(expected) > 1e-5)
    batch = jnp.stack((padded, padded.at[2, 0].add(0.1)))
    forward = eqx.filter_jit(jax.vmap(jax.jacfwd(light)))(batch)
    for derivative in (jax.grad(light)(padded), forward[0]):
        np.testing.assert_array_equal(derivative[:, 1], 0)
        np.testing.assert_allclose(derivative[:, 0], expected, atol=2e-9, rtol=2e-8)
