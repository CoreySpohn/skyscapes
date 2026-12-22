"""Absolute photometry, finite windows and padded survey scenes."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import GM_SUN_AU3_PER_D2, Rearth2AU, d2s
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid

from skyscapes.disk import AYOExozodi
from skyscapes.light import Scene
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.population import HostStars
from skyscapes.scene import FlatStar, LeinertZodi, Planet
from skyscapes.scene import Scene as System
from tests import test_population_process as population_tests

process = population_tests.process
pytestmark = pytest.mark.float64_only(reason="window photometry and orbit derivatives")
NODES = jnp.array([530.0, 570.0])
PERIOD = 21.0
AXIS = (GM_SUN_AU3_PER_D2 * (PERIOD / (2 * np.pi)) ** 2) ** (1 / 3)


def orbit(valid, inclination):
    count = len(valid)
    return System.from_classical(
        FlatStar(1e6, 0.001),
        Planet(jnp.ones(count), LambertianPhysicalModel(jnp.full(count, 0.3))),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=AXIS * jnp.arange(1, count + 1),
        e=0.0,
        i_rad=inclination,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.0,
        valid=jnp.array(valid),
    )


@vv.case("planet-phase", "code-verification")
def test_window():
    """Independent circular orbit and dense phase integral over two days.

    A midpoint misses 1.5 percent of the radius. At inclination 0.8 the
    spectral flux is also time dependent, even on this circular orbit.
    """
    sky = Scene(orbit([True], 0.8))
    times = jnp.array([0.0, 1.0, 7.0]) * d2s

    def read(start):
        return sky.sources(NODES, start, start + 2 * d2s)

    mapped = eqx.filter_jit(jax.vmap(read))(times)
    assert mapped.names == ("star", "planet[0]")
    for i, start in enumerate(times):
        phase = 2 * np.pi * (float(start) / d2s + 1) / PERIOD
        radius = AXIS / 10 * np.sinc(2 / PERIOD)
        expected = radius * np.array([np.sin(phase) * np.cos(0.8), np.cos(phase)])
        angle = phase + np.linspace(-1, 1, 32769) * 2 * np.pi / PERIOD
        beta = np.arccos(np.sin(angle) * np.sin(0.8))
        lambert = (np.sin(beta) + (np.pi - beta) * np.cos(beta)) / np.pi
        flux = 1e6 * 0.3 * (Rearth2AU / AXIS) ** 2 * np.trapezoid(lambert, dx=1 / 32768)
        for result in (read(start), jax.tree.map(lambda x, i=i: x[i], mapped)):
            np.testing.assert_array_equal(result.diameter_arcsec, [0.001, 0])
            np.testing.assert_allclose(result.offset_arcsec[1], expected, rtol=1e-11)
            np.testing.assert_allclose(result.flux[0], 1e6, rtol=float(ulps(8, 1.0)))
            np.testing.assert_allclose(result.flux[1], flux, rtol=2e-8)


@vv.case("planet-phase", "code-verification")
@pytest.mark.medium(reason="orbit solve and forward and reverse derivatives")
def test_padded_derivative():
    """Contaminated padding must contribute no light, support or derivative."""
    system = orbit([True, False], 0.7)

    def read(params):
        a, albedo = params
        moved = eqx.tree_at(
            lambda s: (s.dynamics.orbits.a_AU, s.planets[0].physical_model.Ag),
            system,
            (a, albedo),
        )
        return Scene(moved).sources(NODES, 0.0, d2s)

    params = jnp.array([[AXIS, jnp.nan], [0.3, jnp.nan]])
    result = read(params)
    np.testing.assert_array_equal(result.present, [True, True, False])
    np.testing.assert_array_equal(result.flux[-1], 0)
    np.testing.assert_array_equal(result.offset_arcsec[-1], 0)
    plain = Scene(orbit([True], 0.7)).sources(NODES, 0.0, d2s)
    np.testing.assert_allclose(result.flux[:2], plain.flux, rtol=float(ulps(64, 1.0)))

    def loss(p):
        values = read(p)
        return values.flux[1:].sum() + values.offset_arcsec.sum()

    step = 1.0e-6
    directions = jnp.eye(2)[:, :, None] * jnp.array([1.0, 0.0])
    expected = jnp.array(
        [
            (loss(params + step * v) - loss(params - step * v)) / (2 * step)
            for v in directions
        ]
    )
    batch = jnp.stack((params, params.at[1, 0].multiply(2)))
    mapped = eqx.filter_jit(jax.vmap(jax.jacfwd(loss)))(batch)
    for grad in (jax.grad(loss)(params), mapped[0]):
        np.testing.assert_array_equal(grad[:, 1], 0)
        np.testing.assert_allclose(grad[:, 0], expected, rtol=1e-8)
    np.testing.assert_allclose(mapped[1, 1, 0], expected[1], rtol=1e-8)
    assert np.isfinite(expected).all() and np.all(expected != 0)


@vv.case("local-zodi", "code-verification")
@pytest.mark.medium(reason="compile the population sampler and both mapped sky axes")
def test_dust_and_pointing(process):
    """Two identical stars have distinct sky positions and a 3:1 dust ratio."""
    stars = HostStars(
        jnp.array([17, 23]),
        jnp.ones(2),
        jnp.ones(2),
        jnp.array([10.0, 10.0]),
        FlatStar(1.0e6, 0.001),
    )

    def draw(key):
        return Scene.sample(
            process,
            key,
            stars,
            2,
            ra_deg=jnp.array([120.0, 210.0]),
            dec_deg=jnp.array([-20.0, 50.0]),
            disk=AYOExozodi(jnp.array([1.0, 3.0])),
            local_zodi=LeinertZodi(),
            ayo_inner_radius_AU=0.03,
        )

    batch = eqx.filter_jit(draw)(jax.random.key(7))
    np.testing.assert_array_equal(batch.star_id, [[17, 23], [17, 23]])
    cells = PixelGrid.regular((2, 2), 0.02, "arcsec")

    def light(scene):
        return (
            scene.sources(NODES, 0.0, 0.0),
            scene.cell_flux(NODES, 0.0, cells, 45.0),
            scene.background(NODES, 0.0),
            scene.background(NODES, 90 * d2s),
        )

    points, disk, first, last = eqx.filter_jit(jax.vmap(jax.vmap(light)))(batch)
    np.testing.assert_array_equal(points.present[..., 1:], batch.system.valid)
    assert np.unique(batch.system.valid.sum(-1)).size > 1
    assert np.all(disk > 0) and np.all(np.isfinite(first + last))
    np.testing.assert_allclose(disk[:, 1], 3 * disk[:, 0], rtol=float(ulps(64, 1.0)))
    assert np.all(first[:, 0] != first[:, 1]) and np.all(first != last)
    single = jax.tree.map(lambda x: x[0, 1], batch)
    direct = single.cell_flux(NODES, 0.0, cells, 45.0)
    np.testing.assert_allclose(direct, disk[0, 1], rtol=float(ulps(64, 1.0)))
    np.testing.assert_allclose(
        last[0, 1],
        LeinertZodi().photon_radiance(NODES, single.system.sky_frame, 90.0),
        rtol=float(ulps(256, 1.0)),
    )
