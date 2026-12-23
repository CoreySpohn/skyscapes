"""Absolute photometry, finite windows and padded survey scenes."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import GM_SUN_AU3_PER_D2, Rearth2AU, d2s
from hwoutils.epoch import Epoch
from hwoutils.testing import ulps
from optixstuff import Pointing
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, Lattice
from optixstuff.spectral import Band

from skyscapes.disk import AYOExozodi
from skyscapes.light import background, lattice_flux, place, sources
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.population import HostStars
from skyscapes.scene import FlatStar, LeinertZodi, Planet, PrecomputedZodi, Scene, Star
from tests import test_population_process as population_tests
from tests.test_parametric_disk import ported_disk

process = population_tests.process
pytestmark = pytest.mark.float64_only(reason="window photometry and orbit derivatives")
RULE = BandRule.from_band(Band(495.0, 605.0), order=2)
PERIOD = 21.0


def small_lattice():
    """A few points, with room for light within 0.03 arcsec of the star."""
    grid = PixelGrid.regular((18, 18), 0.02, "arcsec")
    return Lattice(grid, 12.5, half=8)


AXIS = (GM_SUN_AU3_PER_D2 * (PERIOD / (2 * np.pi)) ** 2) ** (1 / 3)


def orbit(valid, inclination):
    count = len(valid)
    return Scene.from_classical(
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

    A dark planet traces the plain mean. At inclination 0.8 the centroid
    of reflected light departs from it even on a circular orbit. The bound
    allows for time quadrature and the dense trapezoid reference. The ends come
    from a quartic through the five samples, good to 3e-5 over 0.6 radians.
    """
    sky = orbit([True], 0.8)
    times = jnp.array([0.0, 1.0, 7.0]) * d2s

    def read(start):
        return sources(sky, RULE, start, start + 2 * d2s)

    dark = eqx.tree_at(lambda s: s.planets[0].flux_scale, sky, jnp.zeros(1))
    center = sources(dark, RULE, -d2s, d2s).offset_arcsec[1]
    np.testing.assert_allclose(center, [0, AXIS / 10 * np.sinc(2 / PERIOD)], atol=1e-15)
    mapped = eqx.filter_jit(jax.vmap(read))(times)
    assert mapped.names == ("star", "planet[0]")
    for i, start in enumerate(times):
        phase = 2 * np.pi * (float(start) / d2s + 1) / PERIOD
        angle = phase + np.linspace(-1, 1, 32769) * 2 * np.pi / PERIOD
        beta = np.arccos(np.sin(angle) * np.sin(0.8))
        lambert = (np.sin(beta) + (np.pi - beta) * np.cos(beta)) / np.pi
        positions = AXIS / 10 * np.array([np.sin(angle) * np.cos(0.8), np.cos(angle)])
        expected = np.trapezoid(positions * lambert, axis=1) / np.trapezoid(lambert)
        flux = 1e6 * 0.3 * (Rearth2AU / AXIS) ** 2 * np.trapezoid(lambert, dx=1 / 32768)
        for result in (read(start), jax.tree.map(lambda x, i=i: x[i], mapped)):
            np.testing.assert_array_equal(result.diameter_arcsec, [0.001, 0])
            np.testing.assert_allclose(result.offset_arcsec[1], expected, rtol=2e-8)
            np.testing.assert_allclose(result.flux[0], 1e6, rtol=float(ulps(8, 1.0)))
            np.testing.assert_allclose(result.flux[1], flux, rtol=2e-8)
            np.testing.assert_array_equal(result.ends_arcsec[0], 0)
            ends = positions[:, [0, -1]].T
            error = abs(result.ends_arcsec[1] - ends).max()
            assert error < 3e-5 * AXIS / 10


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
        return sources(moved, RULE, 0.0, d2s)

    params = jnp.array([[AXIS, jnp.nan], [0.3, jnp.nan]])
    result = read(params)
    np.testing.assert_array_equal(result.present, [True, True, False])
    np.testing.assert_array_equal(result.flux[-1], 0)
    np.testing.assert_array_equal(result.offset_arcsec[-1], 0)
    np.testing.assert_array_equal(result.ends_arcsec[-1], 0)
    plain = sources(orbit([True], 0.7), RULE, 0.0, d2s)
    np.testing.assert_allclose(result.flux[:2], plain.flux, rtol=float(ulps(64, 1.0)))

    def loss(p):
        values = read(p)
        places = values.offset_arcsec.sum() + values.ends_arcsec.sum()
        return values.flux[1:].sum() + places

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
    process = replace(process, epoch=Epoch(2461000.5))
    stars = HostStars(
        jnp.array([17, 23]),
        jnp.ones(2),
        jnp.ones(2),
        jnp.array([10.0, 10.0]),
        FlatStar(1.0e6, 0.001),
    )

    dust = ported_disk("grater", 16, g_HG_grid=(0.5, 0.5, 0.5))

    def draw(key):
        systems = process.sample(key, stars, 2, stable=False, dust_free=True)

        def attach(system, ra, dec, scale):
            disk = eqx.tree_at(lambda d: d.flux_scale, dust, scale)
            return place(system, ra, dec, disk, LeinertZodi())

        return jax.vmap(jax.vmap(attach), in_axes=(0, None, None, None))(
            systems,
            jnp.array([120.0, 210.0]),
            jnp.array([-20.0, 50.0]),
            jnp.array([1.0, 3.0]),
        )

    batch = eqx.filter_jit(draw)(jax.random.key(0))
    lattice = small_lattice()

    def light(scene):
        return (
            sources(scene, RULE, 0.0, 0.0),
            lattice_flux(scene, RULE, 0.0, lattice, Pointing(45.0)),
            background(scene, RULE, 0.0),
            background(scene, RULE, 90 * d2s),
        )

    points, disk, first, last = eqx.filter_jit(jax.vmap(jax.vmap(light)))(batch)
    np.testing.assert_array_equal(points.present[..., 1:], batch.valid)
    assert np.unique(batch.valid.sum(-1)).size > 1
    # A point of a lattice may hold less than none; all of them hold the disk.
    assert np.all(disk.sum((-2, -1)) > 0) and np.all(np.isfinite(first + last))

    # Hosts have different drawn inclinations. Compare each at its own angles.
    def unit(scene):
        unscaled = eqx.tree_at(lambda s: s.disk, scene, dust)
        return lattice_flux(unscaled, RULE, 0.0, lattice, Pointing(45.0))

    reference = eqx.filter_jit(jax.vmap(jax.vmap(unit)))(batch)
    np.testing.assert_allclose(disk[:, 0], reference[:, 0], rtol=1e-11)
    np.testing.assert_allclose(disk[:, 1], 3 * reference[:, 1], rtol=1e-11)
    assert np.all(first[:, 0] != first[:, 1]) and np.all(first != last)
    single = jax.tree.map(lambda x: x[0, 1], batch)
    direct = lattice_flux(single, RULE, 0.0, lattice, Pointing(45.0))
    # A point holds a signed sum, so it rounds as the largest terms of its sum do.
    peak = np.abs(disk[0, 1]).max()
    np.testing.assert_allclose(direct, disk[0, 1], rtol=0, atol=float(ulps(16, peak)))
    np.testing.assert_allclose(
        last[0, 1],
        LeinertZodi().photon_radiance(RULE.nodes_nm, single.sky_frame, 90.0),
        rtol=float(ulps(256, 1.0)),
    )


@vv.case("stellar-photometry", "code-verification")
@pytest.mark.medium(
    reason="reduce stellar and foreground tables and compile all three reads"
)
def test_tabulated_light():
    """Fails if tabulated lines lose light across breaks or on coarser rules.

    Simpson integration per knot interval is exact for the quadratic product.
    Allow 32 ULPs for the change of basis and the two weighted sums.
    """
    knots = np.array(
        [495, 510, 511, 512, 543, 544, 545, 550, 571, 572, 573, 594, 595, 596, 605],
        dtype=float,
    )
    values = jnp.array([1.0, 1, 10, 1, 2, 8, 2, 2, 1, 16, 1, 1, 5, 1, 1])
    star = Star(
        wavelengths_nm=knots,
        times_d=jnp.zeros(1),
        flux_density_jy=values[:, None],
        held="linear",
    )
    disk = AYOExozodi(3.0, inner_radius_AU=0.1)
    base = place(
        orbit([True], 0.8),
        120.0,
        -20.0,
        disk,
        PrecomputedZodi(knots, values, held="linear"),
    )
    sky = eqx.tree_at(lambda s: s.star, base, star)
    rule = BandRule.from_band(RULE.band, order=2, breaks_nm=(520.0, 550.0, 580.0))
    lattice = small_lattice()

    def read(scene, rule):
        return (
            sources(scene, rule, 0.0, 0.0).flux,
            lattice_flux(scene, rule, 0.0, lattice, Pointing(0.0)).sum((1, 2)),
            background(scene, rule, 0.0),
        )

    def response(x):
        return 1 + jnp.abs(x - 550.0) / 55

    x = np.sort(np.r_[knots, (knots[:-1] + knots[1:]) / 2])
    weights = np.zeros_like(x)
    for i, width in enumerate(np.diff(knots)):
        weights[2 * i : 2 * i + 3] += width * np.array([1, 4, 1]) / 6
    line = star.photon_flux_density(x, 0.0, dist_pc=10.0)
    truth = (weights * response(x)) @ line
    foreground = (weights * response(x)) @ np.interp(x, knots, values)
    smooth, cells, _ = read(base, rule)
    w = rule.weights_nm * response(rule.nodes_nm)
    full = read(sky, rule)
    for flux, dust, zodi in (full, eqx.filter_jit(read)(sky, rule)):
        np.testing.assert_allclose(flux @ w, truth * smooth[:, 0] / 1e6, rtol=1e-12)
        np.testing.assert_allclose(dust @ w, truth * cells[0] / 1e6, rtol=1e-12)
        np.testing.assert_allclose(zodi @ w, foreground, rtol=1e-12)
    # Even identical nodes and weights cannot stand in for a declared layout.
    bare = BandRule(rule.nodes_nm, rule.weights_nm, rule.band)
    np.testing.assert_array_equal(sources(base, bare, 0.0, 0.0).flux, smooth)
    coarse, subset = rule.coarse(4), rule.subset(4)
    for reduced in (bare, coarse, subset):
        with pytest.raises(ValueError, match=r"rule\.coarse\(n\).*condense"):
            sources(sky, reduced, 0.0, 0.0)
    flux = full[0]
    for reduced in (coarse, subset):
        condensed = reduced.condense(flux, axis=1)
        np.testing.assert_array_max_ulp(
            condensed @ reduced.weights_nm, flux @ rule.weights_nm, maxulp=32
        )
