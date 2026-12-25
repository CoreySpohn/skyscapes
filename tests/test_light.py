"""Absolute photometry, finite windows and padded survey scenes."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import GM_SUN_AU3_PER_D2, Rearth2AU, arcsec2rad, d2s
from hwoutils.epoch import Epoch
from hwoutils.testing import ulps
from optixstuff import Pointing
from optixstuff.grids import PixelGrid, SkyOrientation
from optixstuff.light import BandRule, Lattice, Passband
from optixstuff.spectral import Band
from orbix.observatory import PrecomputedObserver
from orbix.testing import FixedObserver
from scipy.special import gammainc, gammaln
from zodi import DensityDust, SurfaceBrightnessDust

from skyscapes.disk import (
    AYOExozodi,
    CompositeDisk,
    ExovistaDisk,
    TabulatedScatteringSpectrum,
)
from skyscapes.light import (
    _cells_in_room,
    background,
    disk_radiance,
    galaxy_brightness,
    galaxy_flux,
    lattice_flux,
    place,
    sources,
)
from skyscapes.physical_model import GridPhysicalModel, LambertianPhysicalModel
from skyscapes.population import HostStars
from skyscapes.scene import (
    AYOZodi,
    FieldGalaxies,
    FieldSources,
    FlatStar,
    LeinertZodi,
    Planet,
    PrecomputedZodi,
    Scene,
    Star,
)
from tests import test_population_process as population_tests
from tests.test_disk import profile
from tests.test_parametric_disk import ported_disk

process = population_tests.process
pytestmark = pytest.mark.float64_only(reason="window photometry and orbit derivatives")
RULE = BandRule.from_band(Band(495.0, 605.0), order=2)
PERIOD = 21.0


def small_lattice():
    """A few points, with room for light within 0.03 arcsec of the star."""
    grid = PixelGrid.regular((18, 18), 0.02, "arcsec")
    return Lattice(grid, 12.5)


SUN = FixedObserver(jnp.zeros(3))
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
    with pytest.raises(eqx.EquinoxRuntimeError, match="Reversed"):
        sources(sky, RULE, 1.0, 0.0)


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
    # Its color bends within the band, which two values at the nodes would not hold.
    fine, weights = dense(LeinertZodi().spectral_breaks_nm(), RULE.band)
    whole = weights @ LeinertZodi().photon_radiance(fine, single.sky_frame, 90.0)
    np.testing.assert_allclose(RULE.weights_nm @ last[0, 1], whole, rtol=1e-9)


def dense(breaks_nm, band, step_nm=0.5):
    """Points and weights of six on every cell between breaks, not wider than a step."""
    even = np.arange(band.low_nm, band.high_nm, step_nm)
    edges = np.unique([*even, *np.asarray(breaks_nm), band.high_nm])
    edges = edges[(edges >= band.low_nm) & (edges <= band.high_nm)]
    x, w = np.polynomial.legendre.leggauss(6)
    half = np.diff(edges)[:, None] / 2
    return (edges[:-1, None] + half * (x + 1)).ravel(), (half * w).ravel()


BAND = Band(500.0, 600.0)
FILTER_NM = np.linspace(480.0, 612.0, 34)
FILTER = np.where(abs(FILTER_NM - 545) < 38, 0.7 + 0.25 * np.sin(FILTER_NM), 0.0)
YIELD_NM = np.array([450.0, 530.0, 570.0, 650.0])


class Counted(eqx.Module):
    """A filter with structure in front of a detector whose yield has kinks."""

    passed: jax.Array

    def __call__(self, nm):
        behind = jnp.interp(nm, YIELD_NM, jnp.array([0.4, 0.9, 0.5, 0.2]))
        return jnp.interp(nm, FILTER_NM, self.passed) * behind


def passband(nodes, passed=FILTER):
    """The nodes follow FILTER, whatever passes now."""
    rule = BandRule.from_band(BAND, order=nodes).following(FILTER_NM, FILTER)
    breaks = np.union1d(FILTER_NM, YIELD_NM)
    return Passband(rule.owned(), Counted(jnp.asarray(passed)), breaks, 2)


def rough_scene(kind):
    """A star with lines, a planet with bands, and dust with a color of its own."""
    rng = np.random.default_rng(0)
    edges, nm = np.linspace(490.0, 610.0, 241), np.linspace(495.0, 605.0, 57)
    lines = 100.0 * (1 - 0.9 * (rng.random((240, 1)) > 0.7))
    star = Star(
        wavelengths_nm=edges, times_d=jnp.zeros(1), flux_density_jy=lines, held="bins"
    )
    if kind == "table":
        dust = ported_disk("grater", 16, g_HG_grid=(0.5, 0.5, 0.5))
        color = TabulatedScatteringSpectrum(nm, 1 + 0.8 * np.cos(nm), 550.0)
        dust = replace(dust, spectrum=color)
    else:
        grid = PixelGrid.regular((9, 9), 0.03, "arcsec", orientation=SkyOrientation(0))
        dust = ExovistaDisk(grid, nm[::4], 1e-6 * rng.random((15, 9, 9)))
        dust = CompositeDisk((dust, AYOExozodi(3.0, inner_radius_AU=0.1)))
    contrast = 1e-8 * rng.random(57)[None, :, None] * jnp.ones((1, 1, 2))
    planet = GridPhysicalModel(nm, [0.0, 180.0], contrast, held="linear")
    sky = place(orbit([True], 0.8), 120.0, -20.0, dust, AYOZodi())
    sky = eqx.tree_at(lambda s: s.star, sky, star)
    sky = eqx.tree_at(lambda s: s.planets[0].physical_model, sky, planet)
    other = 3.0 * np.roll(lines, 100, axis=0)
    behind = Star(
        wavelengths_nm=edges, times_d=jnp.zeros(1), flux_density_jy=other, held="bins"
    )
    field = FieldSources.from_sources(
        east_arcsec=[0.1], north_arcsec=[0.0], spectra=[behind]
    )
    still = replace(sky.sky_frame, pm_east_mas_per_yr=0.0, pm_north_mas_per_yr=0.0)
    return eqx.tree_at(
        lambda s: (s.dynamics.frame, s.field_sources),
        sky,
        (still, field),
        is_leaf=lambda x: x is None,
    )


@vv.case("stellar-photometry", "code-verification")
@pytest.mark.medium(reason="compiles every read of the sky for three passbands")
@pytest.mark.parametrize("kind", ["table", "picture"])
@pytest.mark.parametrize(("nodes", "moved"), [(3, False), (6, False), (6, True)])
def test_a_band_holds_the_light_of_whole_spectra(kind, nodes, moved):
    """Sum over the nodes, against one integral of spectrum, filter, yield and image.

    A polynomial in wavelength stands for the image, up to the highest degree that the
    nodes hold. A curve that moved after the nodes were placed has to be as exact. The
    integral reads each model at its own wavelengths, on cells between all breaks. The
    dust scatters with one phase at all wavelengths. The allowance of 1e-9 is what six
    points leave of the zodi's color between its breaks.
    """
    sky, lattice = rough_scene(kind), small_lattice()
    passed = np.roll(FILTER, 2) * np.linspace(1.0, 0.4, FILTER.size)
    seen = passband(nodes, passed if moved else FILTER)
    at = jnp.array([0.04, -0.02])

    @eqx.filter_jit
    def read(seen):
        star, planet, behind = sources(sky, seen, 0.0, 0.0, SUN).flux
        light = lattice_flux(sky, seen, 0.0, lattice, Pointing(0.0)).sum((1, 2))
        dust = disk_radiance(sky, seen, 0.0, at)
        rows = star, planet, behind, light, dust, background(sky, seen, 0.0)
        return jnp.stack(rows), seen.response

    @eqx.filter_jit
    def dust_at(nm):
        where = {
            "star": sky.star,
            "dist_pc": sky.dist_pc,
            "inclination_deg": sky.midplane_inc_deg,
            "position_angle_deg": sky.midplane_position_angle_deg,
        }
        cells = _cells_in_room(lattice)
        light = sky.disk.light_on_lattice(
            nm, 0.0, lattice, cells, Pointing(0.0), **where
        )
        return light.sum((1, 2)), sky.disk.photon_radiance_at(nm, 0.0, *at, **where)

    model = sky.planets[0].physical_model
    breaks = [sky.star.knots.nm, model.knots.nm, seen.breaks_nm.values]
    nm, w = dense(np.concatenate([*breaks, sky.spectral_breaks_nm()]), BAND, 1.0)
    dust = [dust_at(jnp.asarray(some)) for some in np.array_split(nm, 6)]
    star = sky.star.photon_flux_density(nm, 0.0, dist_pc=sky.dist_pc)
    planet = star * np.interp(nm, model.knots.nm, model.contrast_grid[0, :, 0])
    zodi = sky.local_zodi.photon_radiance(nm, sky.sky_frame, 0.0)
    spectrum = jax.tree.map(lambda x: x[0], sky.field_sources.spectrum)
    behind = spectrum.photon_flux_density(nm, 0.0, dist_pc=sky.dist_pc)
    dust = (np.concatenate(x) for x in zip(*dust, strict=True))
    true = np.stack([star, planet, behind, *dust, zodi])
    true = true * w * np.asarray(seen.curve(nm))
    values, response = read(seen)
    for degree in range(nodes):
        image = np.polynomial.Legendre.basis(degree, domain=[500.0, 600.0])
        got = values @ (seen.weights_nm * response * image(seen.nodes_nm))
        want, scale = true @ image(nm), true.sum(axis=1)
        np.testing.assert_allclose(got / scale, want / scale, rtol=0, atol=1e-9)


@vv.case("stellar-photometry", "code-verification")
def test_dust_is_calibrated_without_the_filter():
    """Fails if the calibration of dust in the observed band sees the instrument.

    The brightness of the dust is stated against the star's mean over the calibration
    band, which is a fact of the sky. So the level, the dust over a disk of level one,
    is the same through a filter with the calibration band's own edges, through no
    filter, and in a band that ends elsewhere. The star is a sloped table: through the
    filter its mean, and with it the level, is off by a tenth.
    """
    sky, at = rough_scene("table"), jnp.array([0.04, -0.02])
    edges = sky.star.wavelengths_nm
    lines = sky.star.flux_density_jy * np.linspace(0.5, 2.0, 240)[:, None]
    star = Star(
        wavelengths_nm=edges, times_d=jnp.zeros(1), flux_density_jy=lines, held="bins"
    )
    sky = eqx.tree_at(lambda s: s.star, sky, star)
    amount = SurfaceBrightnessDust(level=3, luminosity_rule="bolometric")
    dust = profile("augereau", amount, calibration_band=BAND)
    one = DensityDust(level=1.0, profile_id="parametric-disk", calibration_id="x")
    ideal = BandRule.from_band(BAND, order=3)
    levels = []
    for seen in (passband(3), ideal, BandRule.from_band(Band(500.0, 598.0), order=3)):
        lit, unit = (
            disk_radiance(replace(sky, disk=d), seen, 0.0, at)
            for d in (dust, replace(dust, amplitude=one))
        )
        levels.append(lit / unit)
    np.testing.assert_allclose(levels[0], levels[1], rtol=1e-12)
    np.testing.assert_allclose(levels[2], levels[1], rtol=1e-12)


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
    np.testing.assert_allclose(
        sources(base, bare, 0.0, 0.0).flux, smooth, rtol=float(ulps(64, 1.0))
    )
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


@vv.case("field-source-astrometry", "code-verification")
def test_a_star_behind_the_target_has_a_row_of_its_own():
    """Fails if a background star has the wrong place, or changes another source.

    By hand, with vectors in AU: a target at 10 pc and a star at 400 pc fly straight on,
    and a telescope 1 AU from the barycenter sees the angle between them. The offset of
    a tangent plane leaves out second orders, 1e-7 arcsec here. A dark slot stays dark.
    """
    ra, dec, where_AU = 0.7, -0.3, np.array([0.6, -0.7, 0.4])
    mas, parsec_AU = np.pi / 180 / 3.6e6, 180 / np.pi * 3600
    north = np.array(
        [-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)]
    )
    east = np.array([-np.sin(ra), np.cos(ra), 0.0])
    ahead = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])

    alone = orbit([True, False], 0.5)
    frame = replace(
        alone.sky_frame,
        ra_deg=np.degrees(ra),
        dec_deg=np.degrees(dec),
        pm_east_mas_per_yr=300.0,
        pm_north_mas_per_yr=-200.0,
    )
    alone = eqx.tree_at(lambda s: s.dynamics.frame, alone, frame)
    field = FieldSources.from_sources(
        east_arcsec=[0.05],
        north_arcsec=[-0.02],
        pm_east_mas_per_yr=[7.0],
        pm_north_mas_per_yr=[-4.0],
        parallax_mas=[2.5],
        spectra=[FlatStar(3.0, flux_scale=2.0)],
        capacity=2,
    )
    scene = eqx.tree_at(
        lambda s: s.field_sources, alone, field, is_leaf=lambda x: x is None
    )
    observer = FixedObserver(jnp.asarray(where_AU))
    start_s, stop_s = 0.8 * 365.25 * d2s, 0.8 * 365.25 * d2s + 3000.0
    seen = sources(scene, RULE, start_s, stop_s, observer)
    assert seen.names == ("star", "planet[0]", "planet[1]", "field[0]", "field[1]")

    def direction(offset_arcsec, pm, distance_pc, time_s):
        years = time_s / d2s / 365.25
        angle = 1e3 * np.asarray(offset_arcsec) + np.asarray(pm) * years
        far = ahead + mas * (angle[0] * east + angle[1] * north)
        far = far * distance_pc * parsec_AU - where_AU
        return far / (far @ ahead)

    for time_s, found in (
        ((start_s + stop_s) / 2, seen.offset_arcsec[3]),
        (start_s, seen.ends_arcsec[3, 0]),
        (stop_s, seen.ends_arcsec[3, 1]),
    ):
        star = direction([0.05, -0.02], [7.0, -4.0], 400.0, time_s)
        host = direction([0.0, 0.0], [300.0, -200.0], 10.0, time_s)
        by_hand = [(star - host) @ axis / mas / 1e3 for axis in (east, north)]
        np.testing.assert_allclose(found, by_hand, rtol=0, atol=2e-7)
    motion = dict(pm_mas_per_yr=(7.0, -4.0), parallax_mas=2.5)
    middle_d = (start_s + stop_s) / 2 / d2s
    track = scene.background_track(middle_d, observer, **motion)[0]
    np.testing.assert_allclose(
        track + jnp.array([0.05, -0.02]), seen.offset_arcsec[3], rtol=0, atol=1e-12
    )

    np.testing.assert_allclose(seen.flux[3], 6.0, rtol=float(ulps(8, 1.0)))
    dark = seen.flux[4], seen.offset_arcsec[4], seen.ends_arcsec[4], seen.present[4]
    assert not any(np.any(x) for x in dark)
    before = sources(alone, RULE, start_s, stop_s)
    for name in ("present", "offset_arcsec", "diameter_arcsec", "ends_arcsec", "flux"):
        got = getattr(seen, name)[:3]
        np.testing.assert_allclose(got, getattr(before, name), rtol=1e-14)
    with pytest.raises(TypeError, match="observer"):
        sources(scene, RULE, start_s, stop_s)
    days, there = jnp.arange(5.0), jnp.ones((5, 3))
    short = PrecomputedObserver(days, there, epoch=scene.epoch)
    scene.background_track(jnp.array([1.0, 3.0]), short)
    with pytest.raises(ValueError, match="outside the observer's trajectory"):
        scene.background_track(jnp.array([1.0, 9.0]), short)


def test_each_star_behind_the_target_has_values_of_its_own():
    """Fails if a value of one star reaches another one, or if an empty slot shines.

    The derivative of every row with each value of the three slots: the place of a star
    follows its own offset one to one, and its light its own scale. No star follows a
    value of another one, and the empty third slot follows nothing: those are exact
    zeros.
    """
    alone = orbit([True], 0.5)
    names = ("ra_deg", "dec_deg", "pm_east_mas_per_yr", "pm_north_mas_per_yr")
    frame = replace(alone.sky_frame, **dict.fromkeys(names, 0.0))
    field = FieldSources.from_sources(
        east_arcsec=[0.05, -0.1],
        north_arcsec=[-0.02, 0.03],
        spectra=[FlatStar(3.0), FlatStar(5.0)],
        capacity=3,
    )

    def rows(east, north, scale):
        stars = eqx.tree_at(
            lambda f: (f.east_arcsec, f.north_arcsec, f.spectrum.flux_scale),
            field,
            (east, north, scale),
        )
        scene = eqx.tree_at(
            lambda s: (s.dynamics.frame, s.field_sources),
            alone,
            (frame, stars),
            is_leaf=lambda x: x is None,
        )
        seen = sources(scene, RULE, 0.0, 100.0, SUN)
        return seen.offset_arcsec[2:], seen.flux[2:, 0]

    values = field.east_arcsec, field.north_arcsec, field.spectrum.flux_scale
    place, light = jax.jacfwd(rows, argnums=(0, 1, 2))(*values)
    real = np.diag([1.0, 1.0, 0.0])
    np.testing.assert_allclose(place[0][:, 0], real, rtol=1e-14)
    np.testing.assert_allclose(place[1][:, 1], real, rtol=1e-14)
    np.testing.assert_allclose(light[2], np.diag([3.0, 5.0, 0.0]), rtol=1e-14)
    for slope in (*place, *light):
        slope = np.asarray(slope).reshape(3, -1, 3)
        for row in range(3):
            others = [value for value in range(3) if value != row]
            assert not slope[row][:, others].any() and not slope[2].any()


@vv.case("galaxy-surface-brightness", "code-verification")
@pytest.mark.parametrize(
    ("index", "radius_lod", "ratio", "size"),
    [(1.0, 0.25, 0.6, 1.0), (4.0, 1.0, 0.6, 1.3), (4.0, 0.02, 1.0, 1.0)],
)
def test_a_galaxy_on_a_lattice_gives_the_image_of_its_profile(
    index, radius_lod, ratio, size
):
    """Fails if a galaxy is turned, moved or lit wrong, or its core is missed.

    The point image is a square of a sinc along each axis, with no wave finer than the
    lattice holds. By hand the image is an integral over ellipses in the light that they
    enclose, so its nodes follow the cusp. The bound is 2e-4 of the peak of the image: a
    read of the cells alone misses 5e-2 for an index of 4.
    """
    lod = 0.02
    grid = PixelGrid.regular((101, 101), lod / 4, "arcsec")
    lattice = Lattice(grid, 1 / lod)
    galaxies = FieldGalaxies.from_galaxies(
        east_arcsec=[0.04],
        north_arcsec=[-0.03],
        half_light_radius_arcsec=radius_lod * lod,
        sersic_index=index,
        axis_ratio=ratio,
        position_angle_deg=35.0,
        spectra=[FlatStar(2.0, flux_scale=1.5)],
        capacity=2,
    )
    frame = replace(
        place(orbit([True], 0.5), 40.0, 10.0, None, None).sky_frame,
        pm_east_mas_per_yr=0.0,
        pm_north_mas_per_yr=0.0,
    )
    scene = eqx.tree_at(
        lambda s: (s.dynamics.frame, s.field_galaxies),
        orbit([True], 0.5),
        (frame, galaxies),
        is_leaf=lambda x: x is None,
    )
    pointing = Pointing(25.0, offset_mas=(4.0, -3.0))
    light = galaxy_flux(scene, RULE, 0.0, lattice, pointing, size, SUN)
    np.testing.assert_allclose(light[0], light[1], rtol=1e-12)

    def spot(x, y):
        wide = lod * np.sqrt(2)
        return (np.sinc(x / wide) * np.sinc(y / wide)) ** 2

    shares, w = np.polynomial.legendre.leggauss(400)
    shares, w = (shares + 1) / 2, w / 2
    b = 1.6783469900166605 if index == 1 else 7.669249442500804
    radii = np.geomspace(1e-9, 1e3, 40001)
    inside = gammainc(2 * index, b * radii ** (1 / index))
    radii = radius_lod * lod * np.interp(shares, inside, radii)[:, None]
    turn = np.arange(200) * 2 * np.pi / 200
    along, across = radii * np.cos(turn), ratio * radii * np.sin(turn)
    angle, roll = np.radians(35.0), np.radians(25.0)
    # The zero parallax of the galaxy and an observer at the barycenter move nothing.
    east = 0.04 + along * np.sin(angle) - across * np.cos(angle)
    north = -0.03 + along * np.cos(angle) + across * np.sin(angle)
    x = size * (-east * np.cos(roll) + north * np.sin(roll) + 0.004)
    y = size * (east * np.sin(roll) + north * np.cos(roll) - 0.003)

    px, py = grid.coordinates()
    middle = size * np.array(
        [
            -0.04 * np.cos(roll) - 0.03 * np.sin(roll) + 0.004,
            0.04 * np.sin(roll) - 0.03 * np.cos(roll) - 0.003,
        ]
    )
    got, want = [], []
    for step in np.array([[0, 0], [0.4, 0], [0, 0.4], [-0.8, 0.8], [1.5, 1], [3, -1]]):
        qx, qy = middle + lod * step
        got.append(np.sum(np.asarray(light[0]) * spot(px - qx, py - qy)))
        want.append(3.0 * w @ spot(x - qx, y - qy).mean(axis=1))
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-4 * max(want))

    # Away from the core the brightness at a point is what the lattice holds there.
    far = np.hypot(px - middle[0], py - middle[1]) > 4 * lod
    x, y = px[far][::97], py[far][::97]
    bright = galaxy_brightness(scene, RULE, 0.0, (x, y), pointing, size, SUN)
    east, north = -x / size + 0.004, y / size + 0.003
    east, north = (
        east * np.cos(roll) + north * np.sin(roll),
        -east * np.sin(roll) + north * np.cos(roll),
    )
    along = (east - 0.04) * np.sin(angle) + (north + 0.03) * np.cos(angle)
    across = (north + 0.03) * np.sin(angle) - (east - 0.04) * np.cos(angle)
    r = np.hypot(along, across / ratio) / (radius_lod * lod)
    norm = 2 * np.pi * index * np.exp(gammaln(2 * index)) / b ** (2 * index)
    norm = norm * ratio * (radius_lod * lod * arcsec2rad) ** 2 * size**2
    hand = 3.0 * np.exp(-b * r ** (1 / index)) / norm
    # The library's b is that of a series. Its error counts once per radius.
    np.testing.assert_allclose(bright[0], hand, rtol=0.01)
