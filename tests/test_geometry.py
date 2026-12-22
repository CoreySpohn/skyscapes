"""Sky-frame dynamics and a rotating, spatially resolved albedo law."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import GM_SUN_AU3_PER_D2, AU2m, Msun2kg, Rearth2AU, d2s
from hwoutils.leaves import as_float_leaf
from hwoutils.testing import ulps
from jax import Array

from skyscapes._sample_time import SampleOrigin, with_sample_origin
from skyscapes.geometry import Geometry, planet_geometry
from skyscapes.light import sources
from skyscapes.physical_model import AbstractPhysicalModel, lambert_phase
from skyscapes.scene import Scene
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
    unknown = planet_geometry(_ephemeris_scene(masses=(np.nan,)), times)
    assert np.isnan(unknown.mass_Msun[0])
    np.testing.assert_array_equal(unknown.star_rv_m_per_s, 0)
    np.testing.assert_allclose(
        reverse.mass_Msun @ reverse.planet_rv_m_per_s,
        -reverse.star_rv_m_per_s,
        rtol=ulps(64, 1.0),
    )


def _angle(left, right):
    """Cosine, sine and angle of unit vectors, including parallel pairs."""
    cosine = jnp.sum(left * right, axis=-1)
    x, y, z = jnp.moveaxis(jnp.cross(left, right), -1, 0)
    sine = jnp.hypot(jnp.hypot(x, y), z)
    return cosine, sine, jnp.arctan2(sine, cosine)


class _GrayContrast(AbstractPhysicalModel):
    """Disk integral shared by all wavelengths at the requested times."""

    values: Array

    def contrast(
        self, phase_angle_rad, star_planet_distance_AU, wavelength_nm, Rp_Rearth
    ):
        """Return the prepared (planet, time) ratios."""
        return self.values


class _TwoTonePhysicalModel(AbstractPhysicalModel):
    """Two gray hemispheres with their boundary fixed in the spinning body.

    All fields are vectors of length K. Ag_north and Ag_south are the
    geometric albedos a uniform sphere of each material would have. The
    north patch is centered at latitude 45 degrees on the prime meridian,
    so both rotation and the substellar latitude modulate its light.
    """

    Ag_north: Array = eqx.field(converter=as_float_leaf)
    Ag_south: Array = eqx.field(converter=as_float_leaf)
    period_s: Array = eqx.field(converter=as_float_leaf)
    obliquity_rad: Array = eqx.field(converter=as_float_leaf)
    azimuth_rad: Array = eqx.field(converter=as_float_leaf)
    longitude_rad: Array = eqx.field(converter=as_float_leaf)

    def at_geometry(self, geometry: Geometry) -> AbstractPhysicalModel:
        """Integrate the illuminated, visible part of each patch once.

        For star, observer and patch normals s, o, m the common hemisphere
        intersection has area A = 2 pi minus the three pair angles. On
        the unit sphere the Laplacian of F = (n.s)(n.o) is 2 s.o - 6 F.
        Integrating over the region leaves a boundary term on each great
        circle. Together they give 3 integral(F) = A s.o plus the cyclic
        sum of (m.o) sin(angle(m,s)). Divide by the full disk's 2 pi / 3.
        """

        def body(direction):
            return geometry.body_direction(
                direction,
                period_s=self.period_s,
                obliquity_rad=self.obliquity_rad,
                azimuth_rad=self.azimuth_rad,
                longitude_rad=self.longitude_rad,
            )

        pole = jnp.array([1.0, 0.0, 1.0]) / jnp.sqrt(2.0)
        observer = jnp.broadcast_to(
            geometry.observer_direction, geometry.star_direction.shape
        )
        star, view = jax.vmap(body)(jnp.stack((geometry.star_direction, observer)))
        a, sin_a, alpha = _angle(pole, star)
        b, sin_b, beta = _angle(pole, view)
        phase = geometry.phase_angle_rad()
        area = 2 * jnp.pi - (phase + alpha + beta)
        north = (area * jnp.cos(phase) + jnp.sin(phase) + b * sin_a + a * sin_b) / (
            2 * jnp.pi
        )
        whole = lambert_phase(phase)
        # Roundoff at a vanishing crescent cannot light a dark hemisphere.
        north = jnp.clip(north, 0, whole)
        light = (
            self.Ag_south[:, None] * whole
            + (self.Ag_north - self.Ag_south)[:, None] * north
        )
        size = (
            geometry.Rp_Rearth[:, None] * Rearth2AU / geometry.star_planet_distance_AU
        )
        return _GrayContrast(light * size**2)

    def contrast(
        self, phase_angle_rad, star_planet_distance_AU, wavelength_nm, Rp_Rearth
    ):
        """Refuse a phase-only read because it loses the substellar longitude."""
        raise ValueError("Use Scene or at_geometry for a rotating surface")


def _surface(sky, parameters):
    north, south, period, tilt, azimuth, longitude = parameters
    model = _TwoTonePhysicalModel(north, south, period * d2s, tilt, azimuth, longitude)
    return eqx.tree_at(lambda s: s.planets[0].physical_model, sky, model)


@vv.case("planet-phase", "code-verification")
@pytest.mark.medium(reason="three element epochs and batched sampled scenes")
def test_spin_uses_scene_epoch():
    """One physical orbit has one light curve at all three element epochs.

    Move the mean anomaly with the elements. Allow 128 roundings at peak
    contrast for the two frame rotations, orbital solve and disk integral.
    """
    template = _surface(orbit([True], 1.0), jnp.array(SPIN)[:, None])
    days = jnp.array([100.3, 100.55, 140.8, 300.0])
    scenes = []
    for epoch in (0.0, 30.0, 182.6):
        scene = Scene.from_classical(
            template.star,
            template.planets,
            star_mass_Msun=1.0,
            planet_mass_Msun=0.0,
            dist_pc=10.0,
            a_AU=1.0,
            e=0.2,
            i_rad=1.0,
            W_rad=0.6,
            w_rad=0.9,
            epoch_d=epoch,
            M0_rad=0.4 + np.sqrt(GM_SUN_AU3_PER_D2) * epoch,
        )
        scenes.append(scene)
    expected = scenes[0].contrasts(550.0, days)
    tolerance = ulps(128, np.max(expected))
    for scene in scenes[1:]:
        np.testing.assert_allclose(
            scene.contrasts(550.0, days), expected, rtol=0, atol=tolerance
        )

    # Imported orbits quote element dates relative to their first sample.
    sampled = []
    for scene, first in zip(scenes[1:], (30.0, 100.3), strict=True):
        local = eqx.tree_at(
            lambda s: s.dynamics.orbits.epoch_d,
            scene,
            scene.dynamics.orbits.epoch_d - first,
        )
        sampled.append(with_sample_origin(local, SampleOrigin(first)))
    batch = Scene.from_scenes(sampled, capacity=2)
    paired = jnp.stack((days, days[::-1]))
    compiled = eqx.filter_jit(Scene.contrasts)
    for scene in sampled:
        np.testing.assert_allclose(
            scene.contrasts(550.0, days), expected, rtol=0, atol=tolerance
        )
    shared = batch.contrasts(550.0, days)
    separate = compiled(batch, 550.0, paired)
    for curves in (shared, separate):
        np.testing.assert_array_equal(curves[:, 1], 0)
        np.testing.assert_allclose(curves[0, :1], expected, rtol=0, atol=tolerance)
    np.testing.assert_allclose(shared[1, :1], expected, rtol=0, atol=tolerance)
    np.testing.assert_allclose(
        separate[1, :1], expected[:, ::-1], rtol=0, atol=tolerance
    )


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
    # Two compiled programs may round their last digits differently.
    same = {"rtol": 16 * np.finfo(float).eps, "atol": 0}
    np.testing.assert_allclose(compiled(batch, uniform), lambert(batch), **same)
    for i, sky in enumerate(skies):
        truth = _patches(days, inclinations[i], 256)
        for actual in (read(sky, parameters), values[i]):
            np.testing.assert_array_equal(actual[1], 0.0)
            np.testing.assert_allclose(
                actual[0] * (AXIS / Rearth2AU) ** 2, truth, atol=3e-5, rtol=0
            )
        np.testing.assert_allclose(
            read(sky, uniform), sky.contrasts(550.0, days), **same
        )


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
    x = jnp.array([1.0, 0.04, 0.31, -0.13, *SPIN])
    padded = jnp.stack((x, jnp.full_like(x, jnp.nan)), axis=1)

    def light(p):
        scene = eqx.tree_at(
            lambda s: (
                s.dynamics.orbits.a_AU,
                s.dynamics.orbits.ex,
                s.dynamics.orbits.n_rad_per_d,
                s.dynamics.orbits.epoch_d,
            ),
            sky,
            (AXIS * p[0], p[1], p[2], p[3]),
        )
        scene = _surface(scene, p[4:])
        result = sources(scene, RULE, 0.17 * d2s, 0.23 * d2s)
        return result.flux[1:, 0].sum() * (AXIS / Rearth2AU) ** 2 / 1e6

    step = 1e-5
    delta = jnp.eye(x.size)[:, :, None] * jnp.array([step, 0])
    expected = (jax.vmap(light)(padded + delta) - jax.vmap(light)(padded - delta)) / (
        2 * step
    )
    assert np.all(np.abs(expected) > 1e-5)
    batch = jnp.stack((padded, padded.at[4, 0].add(0.1)))
    forward = eqx.filter_jit(jax.vmap(jax.jacfwd(light)))(batch)
    for derivative in (jax.grad(light)(padded), forward[0]):
        np.testing.assert_array_equal(derivative[:, 1], 0)
        np.testing.assert_allclose(derivative[:, 0], expected, atol=2e-9, rtol=2e-8)
