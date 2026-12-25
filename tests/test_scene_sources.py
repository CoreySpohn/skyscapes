"""Scene.sources: node-effective star, planet and zodi values on one band rule.

Every truth here is a band integral of a source times a cubic response R,
computed independently of the operator: Gauss-Legendre points on every cell
between the merged table knots, which is exact for a piecewise polynomial of
the degrees involved, or ``scipy.integrate.quad`` for a Planck spectrum. A
cubic response is the highest degree a four-node piece integrates exactly, so
a wrong distribution of the source over the nodes shows; a flat response would
check only the total. The PHOENIX 5800 K table is the offline test fixture
(native 1427-knot sampling is block-averaged there to 57 knots in 500 to
555 nm and 36 in 735 to 785 nm), which still puts many knots inside every
piece.
"""

from itertools import pairwise
from pathlib import Path

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import Rearth2m, c, h, k_B, pc2m
from hwoutils.leaves import is_param
from hwoutils.model_paths import assign
from hwoutils.numerics import roundoff
from numpy.polynomial.legendre import leggauss
from optixstuff.grids import PixelGrid, SkyOrientation
from optixstuff.spectral import Band, Knots, Quadrature, Resolution
from scipy.integrate import quad
from zodi import DensityDust

from skyscapes.disk import from_augereau
from skyscapes.io import from_phoenix
from skyscapes.physical_model import (
    BlackbodyPhysicalModel,
    GridPhysicalModel,
    LambertianPhysicalModel,
    PrecomputedPhysicalModel,
    SumPhysicalModel,
    TimeSeriesPhysicalModel,
)
from skyscapes.scene import (
    BlackbodyStar,
    FlatStar,
    Planet,
    PrecomputedZodi,
    Scene,
    Star,
)
from tests.conftest import stack_scenes
from tests.test_physical_model_exojax import make_physical_model

DATA = Path(__file__).parent / "data"
BANDS = ((500.0, 555.0), (735.0, 785.0))
DIST_PC = 10.0
TIMES = jnp.zeros(1)
# A 1 nm albedo table with a 50 nm absorption band at 760 nm.
ALBEDO_NM = np.arange(450.0, 851.0, 1.0)
ALBEDO = 0.3 - 0.2 * np.clip(1 - np.abs(ALBEDO_NM - 760.0) / 25.0, 0, None)
# A second, coarser table whose knots fall between the first's.
RAMP_NM = np.arange(452.5, 850.0, 5.0)
RAMP = 0.05 + 0.02 * np.sin(RAMP_NM / 7.0)


def _fetch(teff_K):
    return str(DATA / f"phoenixm00_{teff_K}_test.fits")


def _phoenix(flux_scale=1.0):
    star = from_phoenix(
        5800.0,
        4.5,
        dist_pc=DIST_PC,
        radius_m=6.957e8,
        wavelength_range_nm=(400.0, 900.0),
        fetch=_fetch,
    )
    return Star(
        wavelengths_nm=star.wavelengths_nm,
        times_d=jnp.zeros(1),
        flux_density_jy=star.flux_density_jy,
        luminosity_Lsun=star.luminosity_Lsun,
        held=star.held,
        flux_scale=flux_scale,
    )


def _table_planet(knots, values):
    return TimeSeriesPhysicalModel(
        knots, np.zeros(1), values[None, :, None], held="linear"
    )


def _scene(star, models, **kwargs):
    count = len(models)
    return Scene.from_classical(
        star,
        tuple(Planet(jnp.ones(1), model) for model in models),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=DIST_PC,
        a_AU=jnp.arange(1.0, count + 1.0),
        e=0.0,
        i_rad=0.5,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.3,
        **kwargs,
    )


@pytest.fixture(scope="module")
def rule():
    """Both E8 bands; the break at 520 nm gives the second band padded nodes."""
    return Quadrature.build([Band(*band) for band in BANDS], breaks_nm=(520.0,))


def _response(x, band):
    """A positive cubic across the band: degree Q - 1 of a four-node piece."""
    low, high = BANDS[band]
    u = (np.asarray(x) - (low + high) / 2) / ((high - low) / 2)
    return 1 + 0.3 * u - 0.2 * u**2 + 0.1 * u**3


def _cells(band, *knots, n=8):
    """Gauss points and weights, n per cell between the knots inside the band."""
    low, high = BANDS[band]
    inner = [
        np.asarray(k)[(np.asarray(k) > low) & (np.asarray(k) < high)] for k in knots
    ]
    edges = np.union1d(np.concatenate([[low, high], *inner]), [])
    x, w = leggauss(n)
    length = np.diff(edges)[:, None]
    return (edges[:-1, None] + length * (x + 1) / 2).ravel(), (length * w / 2).ravel()


def _band_sum(rule, values, band):
    """Weighted node sum of values times the cubic response in one band."""
    nodes = np.asarray(rule.nodes_nm)[band]
    weights = np.asarray(rule.weights_nm)[band]
    return np.sum(weights * np.asarray(values)[band] * _response(nodes, band))


def _responses(nodes):
    """The cubic response of each band on its row of nodes, shape (W, Q)."""
    return jnp.stack([jnp.asarray(_response(nodes[b], b)) for b in range(len(BANDS))])


def _star_at(star, x):
    return np.asarray(
        star.photon_flux_density(jnp.asarray(x), jnp.zeros(()), dist_pc=DIST_PC)
    )


@vv.case("stellar-photometry", "code-verification")
def test_star_node_values_integrate_a_phoenix_table_exactly(rule):
    """Fails if the star's node values are point samples or misplaced on the nodes.

    Truth: the PHOENIX photon table times a cubic response, integrated with
    eight Gauss points on every cell between knots, exact for the degree-4
    integrand on each cell (the table read as points); the star
    is evaluated through its own point interpolant, independently of the
    operator. Tolerance 1e-12 relative, basis floating-point (measured 2e-16).
    The scale (1.7) must be applied once. Mutation controls on the same
    values, each measured on this fixture: point samples (1e-2), the band
    mean at every node (5e-3) and node rows reversed within each piece (3e-4)
    all miss by more than 1e-4.
    """
    star = _phoenix(flux_scale=1.7)
    scene = _scene(star, ())
    resolution = scene.resolution(rule)
    sources = scene.sources(rule, resolution, TIMES)
    knots = np.asarray(star.wavelengths_nm)
    star_nodes = np.asarray(sources.star)[..., 0]
    nodes = np.asarray(rule.nodes_nm)
    for band in range(len(BANDS)):
        x, wx = _cells(band, knots)
        truth = np.sum(wx * _star_at(star, x) * _response(x, band))
        np.testing.assert_allclose(_band_sum(rule, star_nodes, band), truth, rtol=1e-12)
        point = _star_at(star, nodes)
        mean = np.full_like(
            star_nodes, np.sum(wx * _star_at(star, x)) / np.ptp(BANDS[band])
        )
        rows = star_nodes.copy()
        for start in range(0, 8 if band == 0 else 4, 4):
            rows[band, start : start + 4] = star_nodes[band, start : start + 4][::-1]
        for wrong in (point, mean, rows):
            assert abs(_band_sum(rule, wrong, band) / truth - 1) > 1e-4
    np.testing.assert_allclose(sources.unscaled_star * 1.7, sources.star, rtol=1e-15)
    # A padded node copies the first real node of its band.
    assert star_nodes[1, 4] == star_nodes[1, 0]


@vv.case("planet-phase", "code-verification")
def test_tabulated_planet_flux_is_reduced_with_the_star(rule):
    """Fails if a tabulated planet is its node albedo times the reduced star.

    Two planets on a 1 nm albedo table with an absorption band (the second
    twice as bright) and a composite of that table with a 5 nm table whose
    knots interleave, under the PHOENIX star, at two times. Truth: star times
    albedo times a cubic response, eight Gauss points on every cell between
    the merged star and albedo knots, exact for the degree-5 integrand. Rate
    and band contrast to 1e-10 relative, basis floating-point (measured
    4e-16). The node-albedo shortcut (the albedo sampled at the nodes times
    the reduced star) misses the absorbing band by 2.4e-2 on this fixture.
    """
    star = _phoenix()
    absorber = _table_planet(ALBEDO_NM, ALBEDO * 1e-9)
    pair = TimeSeriesPhysicalModel(
        ALBEDO_NM,
        np.zeros(1),
        np.stack([ALBEDO, 2 * ALBEDO])[:, :, None] * 1e-9,
        held="linear",
    )
    composite = SumPhysicalModel((absorber, _table_planet(RAMP_NM, RAMP * 1e-9)))
    scene = Scene.from_classical(
        star,
        (Planet(jnp.ones(2), pair), Planet(jnp.ones(1), composite)),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=DIST_PC,
        a_AU=jnp.array([1.0, 2.0, 3.0]),
        e=0.0,
        i_rad=0.5,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.3,
    )
    times = jnp.array([0.0, 30.0])
    resolution = scene.resolution(rule)
    sources = scene.sources(rule, resolution, times)
    contrasts = scene.band_contrasts(
        rule, times, transmission=_responses, resolution=resolution
    )
    knots = np.asarray(star.wavelengths_nm)
    planets = np.asarray(sources.planets)
    for band in range(len(BANDS)):
        x, wx = _cells(band, knots, ALBEDO_NM, RAMP_NM)
        weighted = wx * _star_at(star, x) * _response(x, band)
        albedo = np.interp(x, ALBEDO_NM, ALBEDO) * 1e-9
        ramp = np.interp(x, RAMP_NM, RAMP) * 1e-9
        truths = [np.sum(weighted * albedo), 2 * np.sum(weighted * albedo)]
        truths.append(np.sum(weighted * (albedo + ramp)))
        for k, truth in enumerate(truths):
            for t in range(times.size):
                np.testing.assert_allclose(
                    _band_sum(rule, planets[:, :, k, t], band), truth, rtol=1e-10
                )
                np.testing.assert_allclose(
                    contrasts[band, k, t], truth / np.sum(weighted), rtol=1e-10
                )
    nodes = np.asarray(rule.nodes_nm)
    shortcut = (
        np.asarray(sources.star)[..., 0] * np.interp(nodes, ALBEDO_NM, ALBEDO) * 1e-9
    )
    x, wx = _cells(1, knots, ALBEDO_NM)
    albedo = np.interp(x, ALBEDO_NM, ALBEDO) * 1e-9
    truth = np.sum(wx * _star_at(star, x) * albedo * _response(x, 1))
    assert abs(_band_sum(rule, shortcut, 1) / truth - 1) > 1e-2


H_PHOTON_JY = h / 1e-26  # F_nu [Jy] = photons [ph/s/m^2/nm] x h x lambda [nm] x this
BIN_EDGES = 761.0 * np.exp(np.arange(-9, 9) / 140)


def _bin_tables(source, edges, means, held="bins"):
    """One source whose spectrum is ``means``, photons per bin or per point."""
    edges = np.asarray(edges)
    at = (edges[1:] + edges[:-1]) / 2 if held == "bins" else edges
    wave = edges
    if source == "star":
        jy = means * H_PHOTON_JY * at
        star = Star(
            wavelengths_nm=wave,
            times_d=jnp.zeros(1),
            flux_density_jy=jy[:, None],
            held=held,
        )
        return _scene(star, ()), lambda sources: sources.star
    if source == "planet":
        model = GridPhysicalModel(
            wave,
            jnp.array([0.0, 180.0]),
            jnp.repeat(jnp.asarray(means)[None, :, None], 2, axis=2),
            held=held,
        )
        return _scene(FlatStar(1.0), (model,)), lambda s: s.planets[:, :, 0]
    zodi = PrecomputedZodi(wave, means, held=held)
    return _scene(FlatStar(1.0), (), local_zodi=zodi), None


def _channel_means(source, edges, means, channels, order, held="bins"):
    """The mean over each channel of a table, from its node values."""
    rule = Quadrature.build(
        [Band(float(a), float(b)) for a, b in channels], order=order
    )
    scene, pick = _bin_tables(source, edges, means, held)
    if source == "zodi":
        zodi = scene.local_zodi
        values = zodi.node_radiance(rule, Resolution.build(rule, zodi), None, 0.0)
    else:
        values = pick(scene.sources(rule, scene.resolution(rule), TIMES))[..., 0]
    widths = np.array([b - a for a, b in channels])
    return np.sum(np.asarray(rule.weights_nm) * np.asarray(values), axis=1) / widths


def _means_of(total_at, edges):
    """Means between the edges of a function given by its running integral."""
    return np.diff(total_at(edges)) / np.diff(edges)


@pytest.mark.parametrize("source", ["star", "planet", "zodi"])
def test_a_table_of_bins_is_read_as_means(source):
    """Fails if a bin mean is read as a point, or a bin ends in the wrong place.

    Known answer from outside the code: three bins of one width with means 1,
    0.4 and 1. A channel on the middle one reads 0.4; the same numbers as
    points at the middles of the bins read 0.4 plus a quarter of the step of
    0.6, 0.55. Then sixteen random means: channels that are the bins, channels
    half a bin off (the parts of two bins) and one band over thirteen bins.
    Truth is the running sum of means times widths, piecewise linear, so every
    value is exact; rtol 1e-14 covers the Gauss sums in float64.
    """
    three = np.array([700.0, 710.0, 720.0, 730.0])
    means = np.array([1.0, 0.4, 1.0])
    middle = [(710.0, 720.0)]
    got = _channel_means(source, three, means, middle, 1)
    np.testing.assert_allclose(got, 0.4, rtol=1e-14)
    points = (three[1:] + three[:-1]) / 2
    got = _channel_means(source, points, means, middle, 4, held="linear")
    np.testing.assert_allclose(got, 0.55, rtol=1e-14)

    values = 1 - 0.7 * np.random.default_rng(5).uniform(0, 1, BIN_EDGES.size - 1) ** 3
    total = np.concatenate(([0.0], np.cumsum(values * np.diff(BIN_EDGES))))
    inner = BIN_EDGES[2:-2]
    moved = inner[:-1] + np.diff(inner) / 2
    for edges, order in ((inner, 1), (inner, 4), (moved, 4), (inner[[0, -1]], 4)):
        got = _channel_means(source, BIN_EDGES, values, list(pairwise(edges)), order)
        truth = _means_of(lambda x: np.interp(x, BIN_EDGES, total), edges)
        np.testing.assert_allclose(got, truth, rtol=1e-14)


@pytest.mark.parametrize("resolving_power", [140, 280])
def test_channels_read_the_depth_of_a_line_band_from_its_bin_means(resolving_power):
    """Fails if means of a line spectrum lose depth between table and channel.

    Sixty Lorentzian lines of 24 pm between 759.5 and 770 nm on a grid of
    2 pm, averaged over bins of resolving power 140 or 280 and read by channels
    of 140. Channels on the bin edges, and at 280 also channels moved by half
    a channel, are whole bins: their depth is the true one to rounding (1e-12).
    The same means taken as points lose more than 3 percent of the deepest
    depth, and channels that halve the bins of a table of 140 lose a fifth.
    """
    rng = np.random.default_rng(5)
    fine = np.arange(710.0, 815.0, 0.002)
    centers = np.concatenate(
        (rng.uniform(759.5, 762.5, 30), np.linspace(762.8, 770.0, 30))
    )
    depths = np.concatenate((rng.uniform(1, 30, 30), np.linspace(25, 1, 30)))
    tau = sum(
        d / (1 + ((fine - c) / 0.012) ** 2)
        for c, d in zip(centers, depths, strict=True)
    )
    truth = np.exp(-tau)
    steps = (truth[1:] + truth[:-1]) / 2 * np.diff(fine)
    area = np.concatenate(([0.0], np.cumsum(steps)))

    def mean(edges):
        return _means_of(lambda x: np.interp(x, fine, area), edges)

    per_channel = resolving_power // 140
    bins = 761.0 * np.exp(
        np.arange(-8 * per_channel, 9 * per_channel) / resolving_power
    )
    table = mean(bins)
    for shift in (0.0, 0.5):
        channels = 761.0 * np.exp((np.arange(-6, 7) + shift) / 140)
        pairs = list(pairwise(channels))
        deepest = (1 - mean(channels)).max()
        got = (1 - _channel_means("star", bins, table, pairs, 4)).max() / deepest
        if shift and per_channel == 1:
            np.testing.assert_allclose(got, 0.80, atol=0.01)
            continue
        np.testing.assert_allclose(got, 1.0, rtol=1e-12)
        middle = (bins[1:] + bins[:-1]) / 2
        as_points = _channel_means("star", middle, table, pairs, 4, held="linear")
        if resolving_power == 140:
            assert (1 - as_points).max() / deepest < 0.97


def test_a_jansky_mean_is_a_mean_over_wavelength(rule):
    """Fails if a bin's number is taken as another mean, or converted at an edge.

    One bin from 500 to 1000 nm holds 6.2 Jy, the mean over wavelength of
    ``(wavelength / 500 nm)**4``. The curve the star reads in the bin has that
    mean over wavelength in Jy, and the photon density of 6.2 Jy at 750 nm.
    The photons of the steep spectrum itself are 15 / (4 h) against
    6.2 x 500 / (750 h): a wide bin of a steep spectrum in Jy reads 10 percent
    high, which no reader of the one number can know.
    """
    star = Star(
        wavelengths_nm=[500.0, 1000.0],
        times_d=jnp.zeros(1),
        flux_density_jy=jnp.full((1, 1), 6.2),
        held="bins",
    )
    x, w = leggauss(16)
    x, w = 750.0 + 250.0 * x, 250.0 * w
    photons = _star_at(star, x)
    np.testing.assert_allclose(np.sum(w * photons * x * H_PHOTON_JY) / 500, 6.2)
    np.testing.assert_allclose(photons, 6.2 / (H_PHOTON_JY * 750.0), rtol=1e-14)
    np.testing.assert_allclose(star.flux_density_jy, 6.2, rtol=1e-15)
    steep = 15 / (4 * H_PHOTON_JY)
    np.testing.assert_allclose(np.sum(w * photons) / steep, 1.10222, rtol=1e-5)
    assert np.isnan(_star_at(star, np.array([499.9, 1000.1]))).all()


@pytest.mark.parametrize(
    "words", [("bins", "linear"), ("linear", "bins"), ("bins",) * 2]
)
def test_a_planet_and_a_star_each_keep_their_word(rule, words):
    """Fails if the planet is read with the star's word, or the other way round.

    A 5 nm contrast table times a 3 nm stellar table, one read as bins and one
    as points, or both as bins. Truth: the two curves written here (a step or
    a straight line) times a cubic response, eight Gauss points on every cell
    between the knots of both, exact; rtol 1e-12.
    """
    held_planet, held_star = words
    rng = np.random.default_rng(11)

    def table(start, step, held):
        knots = np.arange(start, 850.0, step)
        return knots, 1 + rng.uniform(0, 1, knots.size - (held == "bins"))

    def curve(knots, values, held, x):
        if held == "linear":
            return np.interp(x, knots, values)
        return values[np.searchsorted(knots, x, side="right") - 1]

    planet_nm, contrast = table(452.0, 5.0, held_planet)
    star_nm, photons = table(450.0, 3.0, held_star)
    at = (star_nm[1:] + star_nm[:-1]) / 2 if held_star == "bins" else star_nm
    star = Star(
        wavelengths_nm=star_nm,
        times_d=jnp.zeros(1),
        flux_density_jy=(photons * H_PHOTON_JY * at)[:, None],
        held=held_star,
    )
    model = GridPhysicalModel(
        planet_nm,
        jnp.array([0.0, 180.0]),
        jnp.repeat(jnp.asarray(contrast)[None, :, None], 2, axis=2),
        held=held_planet,
    )
    scene = _scene(star, (model,))
    planets = scene.sources(rule, scene.resolution(rule), TIMES).planets[:, :, 0, 0]
    for band in range(len(BANDS)):
        x, wx = _cells(band, planet_nm, star_nm)
        truth = np.sum(
            wx
            * curve(planet_nm, contrast, held_planet, x)
            * curve(star_nm, photons, held_star, x)
            * _response(x, band)
        )
        np.testing.assert_allclose(_band_sum(rule, planets, band), truth, rtol=1e-12)


@pytest.mark.parametrize("kind", ["star", "grid", "series", "zodi"])
def test_a_table_says_what_its_numbers_are_and_has_the_rows_for_it(kind):
    """Fails if a table guesses what it holds, or takes rows that do not fit."""
    wave = np.array([500.0, 600.0, 700.0])

    def build(rows, **word):
        if kind == "star":
            return Star(
                wavelengths_nm=wave,
                times_d=jnp.zeros(1),
                flux_density_jy=jnp.ones((rows, 1)),
                **word,
            )
        if kind == "grid":
            return GridPhysicalModel(wave, [0.0, 180.0], jnp.ones((1, rows, 2)), **word)
        if kind == "series":
            return TimeSeriesPhysicalModel(
                wave, np.zeros(1), np.ones((1, rows, 1)), **word
            )
        return PrecomputedZodi(wave, jnp.ones(rows), **word)

    one_sentence = 'held="linear" says the numbers are points.*held="bins" says'
    with pytest.raises(TypeError, match=one_sentence):
        build(3)
    with pytest.raises(ValueError, match=one_sentence):
        build(3, held="cubic")
    with pytest.raises(ValueError, match="edges of its bins, so it needs 2 rows"):
        build(3, held="bins")
    with pytest.raises(ValueError, match="points of its curve, so it needs 3 rows"):
        build(2, held="linear")
    assert build(2, held="bins").spectral_degree == 0
    assert build(3, held="linear").spectral_degree == 1


@vv.case("planet-thermal-emission", "code-verification")
def test_thermal_planet_node_flux_ignores_the_star(rule):
    """Fails if a thermal planet's node flux is scaled by the star's reduction.

    A 3000 K blackbody planet of one Earth radius at 10 pc under the PHOENIX
    star. Truth: ``scipy.integrate.quad`` of pi times the Planck photon
    radiance times (Rp / d)^2 times a cubic response, at 1e-13 relative.
    Tolerance 1e-9, basis spike: order-4 Gauss on the smooth thermal flux
    (measured 5e-11). Doubling the star's table and scale leaves the thermal
    flux bitwise unchanged.
    """
    temperature = 3000.0
    scene = _scene(_phoenix(), (BlackbodyPhysicalModel(jnp.array([temperature])),))
    brighter = _scene(
        _phoenix(flux_scale=2.0), (BlackbodyPhysicalModel(jnp.array([temperature])),)
    )
    brighter = eqx.tree_at(
        lambda s: s.star._flux_density_phot,
        brighter,
        2 * brighter.star._flux_density_phot,
    )
    resolution = scene.resolution(rule)
    flux = np.asarray(scene.sources(rule, resolution, TIMES).planets)[:, :, 0, 0]
    again = np.asarray(brighter.sources(rule, resolution, TIMES).planets)[:, :, 0, 0]
    np.testing.assert_array_equal(flux, again)
    dilution = np.pi * (Rearth2m / (DIST_PC * pc2m)) ** 2
    for band, (low, high) in enumerate(BANDS):

        def integrand(wave_nm, band=band):
            lam = wave_nm * 1e-9
            radiance = 2 * c / lam**4 / np.expm1(h * c / (lam * k_B * temperature))
            return radiance * 1e-9 * dilution * _response(wave_nm, band)

        truth = quad(integrand, low, high, epsrel=1e-13, limit=200)[0]
        np.testing.assert_allclose(_band_sum(rule, flux, band), truth, rtol=1e-9)


def test_tabulated_source_without_a_rule_is_refused(rule):
    """Fails if a table without an operator falls back to a point read.

    A PHOENIX scene on a resolution built for its local-zodi table only, and
    a composite planet on one built for the star only, raise a LookupError at
    trace time, eagerly and under ``jax.jit``. With every rule the zodi node
    radiance integrates its linear table against a cubic response within 32
    relative roundings for interpolation,
    cubic response and tree reductions over 100 cells and eight Gauss nodes.
    """
    star = _phoenix()
    zodi_nm = np.linspace(400.0, 900.0, 101)
    zodi = PrecomputedZodi(
        zodi_nm, 1e-6 * (1 + 0.5 * np.cos(zodi_nm / 13.0)), held="linear"
    )
    composite = SumPhysicalModel(
        (
            _table_planet(ALBEDO_NM, ALBEDO * 1e-9),
            LambertianPhysicalModel(jnp.array([0.3])),
        )
    )
    scene = _scene(star, (composite,), local_zodi=zodi)
    for partial, missing in (
        (Resolution.build(rule, zodi), "Star"),
        (Resolution.build(rule, star), "SumPhysicalModel"),
    ):
        with pytest.raises(LookupError, match=f"no rule for {missing}"):
            scene.sources(rule, partial, TIMES)
        with pytest.raises(LookupError, match=f"no rule for {missing}"):
            jax.jit(lambda s, r=partial: s.sources(rule, r, TIMES).star)(scene)
    resolution = scene.resolution(rule)
    assert tuple(r.path for r in scene.spectral_reads()) == (
        "star",
        "planets[0].physical_model",
        "local_zodi",
    )
    radiance = np.asarray(scene.sources(rule, resolution, TIMES).local_zodi)[..., 0]
    for band in range(len(BANDS)):
        x, wx = _cells(band, zodi_nm)
        truth = np.sum(
            wx
            * np.interp(x, zodi_nm, zodi.radiance_phot_per_s_m2_nm_sr)
            * _response(x, band)
        )
        np.testing.assert_allclose(
            _band_sum(rule, radiance, band),
            truth,
            rtol=float(roundoff(1.0, n_ops=32, dtype=radiance.dtype)),
        )


def test_knots_are_static_and_a_new_grid_has_no_rule(rule):
    """Fails if traced knots are accepted, a knot is a leaf, or an old rule is reused.

    Exact. A star built inside ``jax.jit`` from traced knots is refused (the
    knots must be concrete). The knots are static, so a fit request that
    names them (``hwoutils.model_paths.assign``, which a fit uses) is refused
    as not a leaf, the former knot path no longer exists, and no knot grid is
    among the scene's leaves. A star rebuilt on a
    grid moved by 0.01 nm has another digest, so the ``Resolution`` built for
    the old grid has no rule for it and ``sources`` refuses (truth: the
    lookup by static digest).
    """
    star = _phoenix()
    scene = _scene(star, (_table_planet(ALBEDO_NM, ALBEDO * 1e-9),))
    resolution = scene.resolution(rule)

    def traced_star(wavelengths_nm, flux_density_jy):
        return Star(
            wavelengths_nm=wavelengths_nm,
            times_d=jnp.zeros(1),
            flux_density_jy=flux_density_jy,
            held=star.held,
        ).flux_density_jy

    with pytest.raises(TypeError, match="concrete"):
        jax.jit(traced_star)(jnp.asarray(star.wavelengths_nm), star.flux_density_jy)
    with pytest.raises(TypeError, match="not a leaf"):
        assign(scene, "star.knots", Knots(star.wavelengths_nm + 0.01))
    with pytest.raises(AttributeError):
        assign(scene, "star._wavelengths_nm", star.wavelengths_nm + 0.01)
    for knots in (star.knots.nm, ALBEDO_NM):
        assert not any(
            np.array_equal(np.asarray(leaf), knots) for leaf in jax.tree.leaves(scene)
        )
    moved = Star(
        wavelengths_nm=star.wavelengths_nm + 0.01,
        times_d=jnp.zeros(1),
        flux_density_jy=star.flux_density_jy,
        held=star.held,
    )
    with pytest.raises(LookupError, match="no rule"):
        eqx.tree_at(lambda s: s.star, scene, moved).sources(rule, resolution, TIMES)


@vv.case("stellar-photometry", "code-verification")
def test_sources_are_one_program_with_table_gradients(rule):
    """Fails if a new table value retraces or a table gradient is lost.

    A two-epoch PHOENIX star (the second epoch brighter in the red) with the
    absorbing planet. One jitted program serves a scaled table without a
    retrace, and its band rate (star plus planet, cubic response) has
    gradients with respect to ``flux_scale``, one table value inside the
    second band and the observation time equal to central differences to 1e-6
    relative (basis floating-point: the rate is linear in the first two and,
    with a linear table, in time between epochs). A batched pair of scenes
    returns the stacked single-scene values.
    """
    base = _phoenix()
    table = base.flux_density_jy[:, 0]
    edges = np.asarray(base.wavelengths_nm)
    knots = (edges[1:] + edges[:-1]) / 2
    red = 1 + 0.2 * (knots - 400.0) / 500.0
    star = Star(
        wavelengths_nm=base.wavelengths_nm,
        times_d=jnp.array([0.0, 20.0]),
        flux_density_jy=jnp.stack([table, table * red], axis=1),
        held=base.held,
    )
    scene = _scene(star, (_table_planet(ALBEDO_NM, ALBEDO * 1e-9),))
    resolution = scene.resolution(rule)
    response = _responses(rule.nodes_nm)
    traces = []

    @jax.jit
    def rate(system, time_d):
        traces.append(None)
        sources = system.sources(rule, resolution, time_d[None])
        light = sources.star[..., 0] + sources.planets[..., 0, 0]
        return rule.integrate(light * response).sum()

    time = jnp.asarray(7.0)
    value = rate(scene, time)
    scaled = eqx.tree_at(
        lambda s: s.star._flux_density_phot, scene, 3 * scene.star._flux_density_phot
    )
    np.testing.assert_allclose(rate(scaled, time), 3 * value, rtol=1e-13)
    assert len(traces) == 1

    inside = int(np.flatnonzero((knots > 750.0) & (knots < 760.0))[0])
    leaves = (
        lambda s: s.star.flux_scale,
        lambda s: s.star._flux_density_phot,
    )
    for where in leaves:
        leaf = where(scene)
        grad = where(eqx.filter_grad(rate)(scene, time))
        step = 1e-4 * (jnp.abs(leaf).max())
        bump = jnp.zeros_like(leaf).at[(inside, 0) if leaf.ndim else ()].set(step)
        plus = rate(eqx.tree_at(where, scene, leaf + bump), time)
        minus = rate(eqx.tree_at(where, scene, leaf - bump), time)
        picked = grad[(inside, 0)] if leaf.ndim else grad
        np.testing.assert_allclose(picked, (plus - minus) / (2 * step), rtol=1e-6)
    fd = (rate(scene, time + 0.5) - rate(scene, time - 0.5)) / 1.0
    np.testing.assert_allclose(jax.grad(rate, argnums=1)(scene, time), fd, rtol=1e-6)
    # The table says nothing about the day after its last one.
    after = star.node_flux_density(rule, resolution, [20.0, 21.0], dist_pc=10.0)
    np.testing.assert_array_equal(np.isnan(after).all((0, 1)), [False, True])

    single = _scene(base, (_table_planet(ALBEDO_NM, ALBEDO * 1e-9),))
    pair = stack_scenes([single, eqx.tree_at(lambda s: s.star.flux_scale, single, 2.0)])
    batched = pair.sources(rule, resolution, TIMES)
    alone = single.sources(rule, resolution, TIMES)
    np.testing.assert_allclose(batched.star[1], 2 * alone.star, rtol=1e-14)
    np.testing.assert_allclose(batched.planets[0], alone.planets, rtol=1e-14)


def test_smooth_sources_keep_the_point_read(rule):
    """Fails if a smooth scene moves or the node star is indexed wrongly.

    A blackbody star of scale 1.3 with a gray and a thermal planet:
    ``band_contrasts`` with an empty resolution equals the band ratio of the
    point reads at the nodes to 32 relative roundings (Planck factors, scales, the
    eight-term node and line-of-sight sums and division), so the reflected
    planet carries the star's scale once, and the star's node values are its
    point samples. A disk rendered against the node star reproduces the disk
    at each node: all nodes at once, and band 1 node 2 alone (a transposed
    index reads another node).
    """
    star = BlackbodyStar(5772.0, 6.957e8, flux_scale=1.3)
    disk = from_augereau(
        sma_AU=3.0,
        alpha_in=5.0,
        alpha_out=-3.0,
        ksi0_AU=0.1,
        gamma=2.0,
        beta=1.0,
        rmin_AU=1.5,
        rmax_AU=5.0,
        taper_width_AU=0.1,
        wavelengths_nm=jnp.array([400.0, 1000.0]),
        g_HG_grid=jnp.array([0.4, 0.4]),
        Ag_grid=jnp.array([0.3, 0.3]),
        reference_wavelength_nm=550.0,
        n_los_nodes=8,
        amplitude=DensityDust(
            level=1.0, profile_id="parametric-disk", calibration_id="unit-profile"
        ),
    )
    scene = _scene(
        star,
        (
            LambertianPhysicalModel(jnp.array([0.3])),
            BlackbodyPhysicalModel(jnp.array([900.0])),
        ),
        disk=disk,
    )
    empty = Resolution()
    nodes = rule.nodes_nm
    planet_points = jax.vmap(jax.vmap(lambda w: scene.planet_flux_densities(w, TIMES)))(
        nodes
    )
    star_points = scene.star.photon_flux_density(
        nodes[..., None], TIMES, dist_pc=scene.dist_pc
    )
    point_path = rule.integrate(planet_points) / rule.integrate(star_points)[:, None, :]
    tol = float(roundoff(1.0, n_ops=32, dtype=nodes.dtype))
    np.testing.assert_allclose(
        scene.band_contrasts(rule, TIMES, resolution=empty),
        point_path,
        rtol=tol,
    )
    sources = scene.sources(rule, empty, TIMES)
    np.testing.assert_allclose(
        sources.star[..., 0],
        _star_at(star, nodes),
        rtol=tol,
    )
    grid = PixelGrid.regular((4, 4), 0.1, "arcsec", orientation=SkyOrientation(0.0))
    east, north = grid.coordinates()
    every = scene.photon_radiance_at(nodes, 0.0, east, north, star=sources.node_star())
    np.testing.assert_allclose(
        every,
        scene.photon_radiance_at(nodes, 0.0, east, north),
        rtol=tol,
    )
    one = scene.photon_radiance_at(
        nodes[1, 2], 0.0, east, north, star=sources.node_star(1, 2)
    )
    np.testing.assert_allclose(one, every[1, 2], rtol=tol)


def test_the_node_star_builds_under_jit_and_a_concrete_nonfinite_scale_still_raises(
    rule,
):
    """Fails if a concrete scale inside jit trips the finite check, or nan passes.

    A concrete scale met while tracing is checked with NumPy, so building the
    node star in a jitted function works; a nonfinite concrete scale is still
    refused, inside jit as outside it.
    """
    from skyscapes._flux_scale import check_flux_scale

    star = BlackbodyStar(5772.0, 6.957e8, flux_scale=1.3)
    scene = _scene(star, (LambertianPhysicalModel(jnp.array([0.3])),))
    sources = scene.sources(rule, Resolution(), TIMES)
    eager = sources.node_star().photon_flux_density(rule.nodes_nm, 0.0, dist_pc=10.0)
    jitted = jax.jit(
        lambda: sources.node_star().photon_flux_density(
            rule.nodes_nm, 0.0, dist_pc=10.0
        )
    )()
    np.testing.assert_allclose(jitted, eager, rtol=1e-14)
    jax.jit(lambda: check_flux_scale(2.0))()
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            jax.jit(lambda bad=bad: check_flux_scale(bad))()


def _tabulated_sources():
    """One of each tabulated source and break declarer, built from NumPy input."""
    exojax = make_physical_model(K=1, n_nu=40, n_layers=6)
    knots = np.array([450.0, 600.0, 650.0])
    grid = GridPhysicalModel(
        knots, np.array([0.0, 90.0, 180.0]), np.full((1, 3, 3), 1e-10), held="linear"
    )
    disk = from_augereau(
        sma_AU=3.0,
        alpha_in=5.0,
        alpha_out=-3.0,
        ksi0_AU=0.1,
        gamma=2.0,
        beta=1.0,
        rmin_AU=1.5,
        rmax_AU=5.0,
        taper_width_AU=0.1,
        wavelengths_nm=np.array([400.0, 700.0, 1000.0]),
        g_HG_grid=jnp.array([0.4, 0.4, 0.4]),
        Ag_grid=jnp.array([0.3, 0.3, 0.3]),
        reference_wavelength_nm=550.0,
        n_los_nodes=8,
        amplitude=DensityDust(
            level=1.0, profile_id="parametric-disk", calibration_id="unit-profile"
        ),
    )
    return {
        "star": _phoenix(),
        "time series": _table_planet(knots, np.array([0.1, 0.2, 0.3])),
        "grid": grid,
        "sum": SumPhysicalModel((grid, LambertianPhysicalModel(jnp.array([0.3])))),
        "zodi": PrecomputedZodi(
            np.array([450.0, 550.0, 650.0]), np.full(3, 1e12), held="linear"
        ),
        "exojax": exojax,
        "cached": PrecomputedPhysicalModel.from_physical_model(exojax),
        "parametric disk": disk,
    }


def test_no_parameter_leaf_moves_the_knots():
    """Fails if any parameter leaf of a tabulated source sets its breaks.

    Exact (bitwise). For each tabulated source and break declarer (star, time
    series, grid, a sum over a grid, the tabulated zodi, the ExoJAX model, the
    cached model and the parametric disk), every inexact leaf is scaled by
    1.07 and offset by 0.013 in turn, and ``spectral_breaks_nm()`` must be
    bitwise unchanged: the knots are static, never a leaf a fit can free.
    The ExoJAX knots are the native wavenumber grid converted once in
    float64 (truth: ``1e7 / nu`` sorted, computed here with NumPy), and the
    grid the opacity engine reads is the input grid bit for bit.
    """
    for name, source in _tabulated_sources().items():
        base = np.array(source.spectral_breaks_nm())
        assert base.size >= 2, name
        flat, treedef = jax.tree_util.tree_flatten(source)
        moved_any = False
        for i, leaf in enumerate(flat):
            if not is_param(leaf):
                continue
            moved_any = True
            leaves = list(flat)
            leaves[i] = leaf * 1.07 + 0.013
            moved = jax.tree_util.tree_unflatten(treedef, leaves)
            np.testing.assert_array_equal(
                moved.spectral_breaks_nm(), base, err_msg=name
            )
        assert moved_any, name
    nu = np.asarray(jnp.linspace(1.0e4, 2.5e4, 40))
    exojax = make_physical_model(K=1, n_nu=40, n_layers=6)
    np.testing.assert_array_equal(exojax.nu_grid.values, nu)
    np.testing.assert_array_equal(
        exojax.knots.nm, np.sort(1.0e7 / nu.astype(np.float64))
    )


def test_a_composite_derives_its_knots_from_its_components():
    """Fails if a sum stores its own copy of the knots.

    Exact. Replacing the gridded component of a sum with a model on another
    grid (``eqx.tree_at`` on the component) changes the sum's knots and digest
    to the new grid's; a stored copy would keep the old grid.
    """
    total = _tabulated_sources()["sum"]
    other = GridPhysicalModel(
        np.array([455.0, 610.0, 660.0]),
        np.array([0.0, 90.0, 180.0]),
        np.full((1, 3, 3), 1e-10),
        held="linear",
    )
    swapped = eqx.tree_at(lambda m: m.components[0], total, other)
    np.testing.assert_array_equal(swapped.knots.nm, [455.0, 610.0, 660.0])
    assert swapped.knot_digest != total.knot_digest

    # A wider component must not authorize extrapolation of the narrower one.
    second = GridPhysicalModel(
        [500.0, 600.0, 750.0], other.phase_angle_deg, other.contrast_grid, held="linear"
    )
    combined = SumPhysicalModel((other, second))
    np.testing.assert_array_equal(combined.knots.nm, [500.0, 600.0, 610.0, 660.0])
    # A smooth part between knots needs the points of a cubic.
    smooth = SumPhysicalModel((other, LambertianPhysicalModel(jnp.array([0.3]))))
    assert (combined.spectral_degree, smooth.spectral_degree) == (1, 3)
    with pytest.raises(ValueError, match="leaves the table"):
        _scene(FlatStar(1.0), (combined,)).resolution(
            Quadrature.build([Band(650.0, 700.0)])
        )

    # A float32 copy of a grid shares its knots, whichever table is longer.
    # Unit contrasts under a unit star integrate to twice the band width.
    grid = np.array([500.1, 550.1, 600.1, 700.1])
    single = grid.astype(np.float32).astype(np.float64)
    bands = Quadrature.build([Band(500.1, 600.1)])
    phases = other.phase_angle_deg
    for knots in ((grid[:3], single), (single[:3], grid), (single, grid[:3])):
        total = SumPhysicalModel(
            tuple(
                GridPhysicalModel(k, phases, np.ones((1, k.size, 3)), held="linear")
                for k in knots
            )
        )
        assert len(total.knots) == 3
        scene = _scene(FlatStar(1.0), (total,))
        planets = eqx.filter_jit(scene.sources)(
            bands, scene.resolution(bands), TIMES
        ).planets
        area = planets[0, :, 0, 0] @ bands.weights_nm[0]
        assert jnp.abs(area - 200.0) <= roundoff(200.0, n_ops=64)
    touching = tuple(
        GridPhysicalModel(k, phases, np.ones((1, 2, 3)), held="linear")
        for k in ([500.0, 600.00001], [600.0, 700.0])
    )
    with pytest.raises(ValueError, match="overlapping"):
        _ = SumPhysicalModel(touching).knots


@pytest.mark.parametrize("summed", [False, True], ids=["grid", "sum"])
def test_an_empty_slot_reads_inside_a_narrow_phase_table(rule, summed):
    """Fails if a padded slot makes a batch of valid planets raise.

    The planets sit near 82 or 98 degrees and the table spans 6 degrees on
    either side, so it leaves out the 90 degrees of a padded orbit. Every row
    must equal its unbatched read to eight roundings, the empty slots must be
    dark, and their gradient zero. A real planet outside the table must still raise.
    """
    probe = _scene(FlatStar(1.0), (LambertianPhysicalModel(jnp.array([0.3])),))
    phase = float(np.rad2deg(probe.ephemeris(TIMES).phase_angle_rad(1, 0))[0])
    knots = np.array([450.0, 850.0])

    def row(count, capacity, centre=phase):
        axis = np.array([centre - 6.0, centre + 6.0])
        assert not axis[0] <= 90.0 <= axis[1]
        table = np.array([[[5.0, 3.0], [3.0, 1.0]]])
        model = GridPhysicalModel(
            knots, axis, np.repeat(table, capacity, axis=0), held="linear"
        )
        if summed:
            gray = LambertianPhysicalModel(jnp.full(capacity, 0.3))
            model = SumPhysicalModel((model, gray))
        valid = np.arange(capacity) < count
        return Scene.from_classical(
            FlatStar(1.0),
            Planet(jnp.ones(capacity), model),
            star_mass_Msun=1.0,
            planet_mass_Msun=0.0,
            dist_pc=DIST_PC,
            a_AU=np.arange(1.0, capacity + 1.0),
            e=0.0,
            i_rad=0.5 * valid,
            W_rad=0.0,
            w_rad=0.0,
            M0_rad=0.3,
            valid=valid,
        )

    singles = [row(1, 1), row(2, 2)]
    batch = stack_scenes([row(1, 3), row(2, 3)])
    dark = eqx.tree_at(lambda s: s.valid, batch, jnp.zeros_like(batch.valid))
    resolution = batch.resolution(rule)

    @eqx.filter_jit
    def read(scene, resolution):
        return scene.sources(rule, resolution, TIMES).planets

    planets = read(batch, resolution)
    for i, single in enumerate(singles):
        alone = read(single, single.resolution(rule))
        assert jnp.all(
            jnp.abs(planets[i, :, :, : i + 1] - alone) <= roundoff(alone, n_ops=8)
        )
        assert not np.any(planets[i, :, :, i + 1 :])
    assert not np.any(read(dark, resolution))

    slope = eqx.filter_grad(lambda s: read(s, resolution).sum())(batch)
    for leaf in jax.tree.leaves(slope.planets[0].physical_model):
        assert np.all(np.isfinite(leaf))
        if leaf.ndim == 4:
            assert np.any(leaf[0, 0]) and not np.any(leaf[0, 1:])

    away = 2 * phase - 90.0
    outside = stack_scenes([row(1, 2, away), row(2, 2, away)])
    with pytest.raises(eqx.EquinoxRuntimeError, match="Use phases"):
        read(outside, outside.resolution(rule))


@pytest.mark.parametrize("scalar_time", [False, True], ids=["array", "scalar"])
def test_numpy_and_jax_input_build_one_scene(rule, precision, scalar_time):
    """Fails if array types change the scene or a scalar date loses its time axis.

    The same star, tabulated planet and tabulated zodi built from NumPy or JAX
    arrays have equal knots, the same tree, and bitwise equal eager ``sources``.
    Both time inputs keep the same size-one time axis, including under JIT.
    """
    base = _phoenix()
    wavelengths_nm = np.asarray(base.wavelengths_nm, dtype=precision)

    def build(array):
        star = Star(
            wavelengths_nm=array(wavelengths_nm),
            times_d=array([0.0]),
            flux_density_jy=array(np.asarray(base.flux_density_jy)),
            held=base.held,
        )
        planet = _table_planet(array(ALBEDO_NM), array(ALBEDO * 1e-9))
        zodi = PrecomputedZodi(
            array([450.0, 650.0, 850.0]), array(np.full(3, 1e12)), held="linear"
        )
        return _scene(star, (planet,), local_zodi=zodi)

    host, device = build(np.array), build(jnp.array)
    assert jax.tree.structure(host) == jax.tree.structure(device)
    resolution = Resolution.build(rule, *host.spectral_tables())
    time_d = 0.0 if scalar_time else TIMES
    eager = host.sources(rule, resolution, time_d)
    expected = device.sources(rule, resolution, TIMES)
    compiled = eqx.filter_jit(Scene.sources)(
        host, rule, resolution, jnp.asarray(time_d)
    )
    # The digest block is uint32, not a float leaf: compare it apart. Host and device
    # input digest alike; the compiled read saw traced leaves, so its rows are unknown.
    np.testing.assert_array_equal(eager.scene_digests, expected.scene_digests)
    assert np.asarray(eager.scene_digests).any(axis=-1).tolist() == [True, True, True]
    assert not np.asarray(compiled.scene_digests).any()

    def floats(record):
        return eqx.tree_at(lambda r: r.scene_digests, record, None)

    for eager_leaf, expected_leaf, compiled_leaf in zip(
        jax.tree.leaves(floats(eager)),
        jax.tree.leaves(floats(expected)),
        jax.tree.leaves(floats(compiled)),
        strict=True,
    ):
        assert (
            eager_leaf.dtype == expected_leaf.dtype == compiled_leaf.dtype == precision
        )
        assert eager_leaf.shape == expected_leaf.shape == compiled_leaf.shape
        np.testing.assert_array_equal(eager_leaf, expected_leaf)
        # JIT can fuse the interpolation and reduction's floating-point operations.
        np.testing.assert_array_max_ulp(compiled_leaf, expected_leaf, maxulp=8)


def test_a_one_wavelength_table_names_itself_when_integrated():
    """Fails if the refusal of a one-wavelength time series omits the table.

    Exact. The time series is valid as a point read; as a table of a scene it
    is refused by ``spectral_tables`` and by its ``knots``, naming the class
    and the wavelength count.
    """
    star = Star(
        wavelengths_nm=[400.0, 700.0],
        times_d=np.zeros(1),
        flux_density_jy=np.ones((2, 1)),
        held="linear",
    )
    model = TimeSeriesPhysicalModel(
        [500.0], np.zeros(1), np.full((1, 1, 1), 0.1), held="linear"
    )
    scene = _scene(star, (model,))
    for build in (lambda: model.knots, scene.spectral_tables):
        with pytest.raises(
            ValueError, match=r"TimeSeriesPhysicalModel with 1 wavelength\(s\)"
        ):
            build()


def _product_scene(offsets_tol):
    """A line-by-line planet over a coarse star with nearby or aligned knots.

    The planet is a time-series table at R = 1.5e5 over 498 to 552 nm with
    random ordinates; the star is a linear table of 13 knots, each moved off a
    planet knot by ``offsets_tol`` wavelength tolerances. Truth is computed
    from the raw arrays: the ratio of the exact integrals over 500 to 550 nm
    of (contrast times star) and of the star, taken cell by cell on the union
    of both raw grids and the band edges with Simpson's rule, which is exact
    for the quadratic product of two linear interpolants.
    """
    from optixstuff.spectral import merge_tolerance_nm

    rng = np.random.default_rng(7)
    ratio = 1.0 + 1.0 / 1.5e5
    planet = 498.0 * ratio ** np.arange(int(np.log(552 / 498) / np.log(ratio)) + 1)
    first, last = np.searchsorted(planet, [499.0, 551.0])
    pick = planet[np.linspace(first, last, 13).astype(int)]
    sign = np.where(np.arange(13) % 2, 1.0, -1.0)
    star_grid = pick + sign * np.asarray(offsets_tol) * merge_tolerance_nm(pick)
    contrast = rng.uniform(0.05, 1.0, planet.size)
    flux = rng.uniform(0.5, 2.0, 13)
    star = Star(
        wavelengths_nm=star_grid,
        times_d=np.zeros(1),
        flux_density_jy=flux[:, None],
        held="linear",
    )
    model = TimeSeriesPhysicalModel(
        planet, np.zeros(1), contrast[None, :, None], held="linear"
    )
    system = _scene(star, (model,))
    return system, planet, star_grid, contrast


@pytest.mark.parametrize("aligned", [False, True], ids=["near", "aligned"])
def test_product_knots_keep_distinct_host_wavelengths(aligned):
    """Inside the common band, every distinct host wavelength stays an edge."""
    offsets = np.zeros(13) if aligned else np.linspace(0.1, 0.9, 13)
    system, planet, star, _ = _product_scene(offsets)
    union = np.union1d(planet, star)
    edges = system.spectral_tables()[-1].knots.values
    np.testing.assert_array_equal(
        edges[(edges >= 500.0) & (edges <= 550.0)],
        union[(union >= 500.0) & (union <= 550.0)],
    )


@pytest.mark.parametrize("aligned", [False, True], ids=["near", "aligned"])
def test_product_integrates_near_but_distinct_knots_exactly(aligned):
    """The independent Simpson integral is exact for each quadratic product.

    Merging distinct knots biases the integral by about 1e-6 on this fixture.
    The 1e-12 relative float64 reference resolves that signal above rounding
    across 15,000 cells. The raw knot union is tested exactly.
    """
    offsets = np.zeros(13) if aligned else np.linspace(0.1, 0.9, 13)
    system, planet, star_grid, contrast = _product_scene(offsets)
    rule = Quadrature.build([Band(500.0, 550.0)], order=4)
    resolution = Resolution.build(rule, *system.spectral_tables())
    value = system.band_contrasts(rule, jnp.zeros(1), resolution=resolution)[0, 0, 0]
    photons = np.asarray(
        system.star.photon_flux_density(
            jnp.asarray(star_grid), jnp.zeros(1), dist_pc=DIST_PC
        )
    ).reshape(-1)
    edges = np.union1d(planet, star_grid)
    edges = np.union1d(edges[(edges > 500.0) & (edges < 550.0)], [500.0, 550.0])
    lo, hi = edges[:-1], edges[1:]
    mid = 0.5 * (lo + hi)

    def read(x):
        return np.interp(x, planet, contrast), np.interp(x, star_grid, photons)

    def simpson(f):
        return np.sum((hi - lo) / 6 * (f(lo) + 4 * f(mid) + f(hi)))

    num = simpson(lambda x: np.prod(read(x), axis=0))
    den = simpson(lambda x: read(x)[1])
    np.testing.assert_allclose(value, num / den, rtol=1e-12, atol=0)


def test_knot_caches_hold_at_most_32_grids():
    """Fails if the grid caches are unbounded: after 40 distinct grids each
    holds at most 32 entries (exact count; a float64 grid at R = 1e6 is 14 MB)."""
    from hwoutils.leaves import HostGrid

    from skyscapes._tables import knots_of, wavenumber_knots

    knots_of.cache_clear()
    wavenumber_knots.cache_clear()
    for i in range(40):
        knots_of(HostGrid([400.0 + i, 500.0 + i]))
        wavenumber_knots(HostGrid([1.0e4 + i, 2.0e4 + i]))
    assert knots_of.cache_info().currsize <= 32
    assert wavenumber_knots.cache_info().currsize <= 32
