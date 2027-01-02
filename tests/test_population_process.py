"""Draw and reference-measure density of the per-star occurrence process."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import priorities
import pytest
from hwoutils.constants import GM_SUN_AU3_PER_D2, Rearth2AU
from hwoutils.epoch import Epoch
from hwoutils.numerics import roundoff
from hwoutils.precision import PrecisionError
from hwoutils.testing import ulps
from optixstuff.spectral import Band, Quadrature
from orbix.system import FrameOrbit

from skyscapes.disk import AYOExozodi
from skyscapes.geometry import Geometry
from skyscapes.population import (
    HostStars,
    OccurrencePopulation,
    OccurrenceTable,
    PlanetTypes,
    PopulationConfig,
    load_planet_types,
)
from skyscapes.scene import FlatStar, Scene


def _star_relative_a(s):
    from skyscapes.population._process import _relative_orbits

    r, v, mass = _relative_orbits(s)

    mu = GM_SUN_AU3_PER_D2 * (s.star_mass_Msun + mass)
    return 1 / (2 / jnp.linalg.norm(r, axis=-1) - jnp.sum(v * v, axis=-1) / mu)


_read_a = jax.jit(jax.vmap(jax.vmap(_star_relative_a)))


def _hosts():
    return HostStars(
        jnp.array([11, 27, 39], jnp.int32),
        jnp.array([1.0, 0.8, 1.2]),
        jnp.array([1.0, 0.5, 2.0]),
        jnp.array([10.0, 12.0, 15.0]),
        FlatStar(jnp.ones(3), jnp.zeros(3)),
    )


@pytest.fixture(scope="module")
def process():
    table = OccurrenceTable([[0.8, 0.2], [0.4, 0.6]], [0.5, 2.0, 8.0], [0.5, 2.0, 8.0])
    types = PlanetTypes(
        names=("Mars", "bright", "candidate"),
        radius_min_Rearth=jnp.array([0.0, 0.0, 0.8]),
        radius_max_Rearth=jnp.array([100.0, 100.0, 1.4]),
        a_min_AU=jnp.array([0.0, 0.0, 0.95]),
        a_max_AU=jnp.array([100.0, 100.0, 1.67]),
        weight=jnp.array([1.0, 3.0, 2.0]),
        earth_candidate=jnp.array([False, False, True]),
        wavelength_nm=jnp.array([400.0, 600.0, 800.0]),
        albedo=jnp.array([[0.1, 0.2, 0.3], [0.4, 0.3, 0.2], [0.2, 0.25, 0.3]]),
    )
    return OccurrencePopulation(
        table,
        types,
        PopulationConfig(
            eccentricity=priorities.Uniform(0.1, 0.4),
            max_planets=12,
            mutual_hill_min=0.0,
            earth_candidate_probability=0.4,
        ),
        Epoch(),
    )


def test_mark_density_gradient(process):
    """Fails if density is disconnected from orbit leaves or uses the wrong measure.

    A central difference at h=1e-5 permits 1e-7 relative roundoff/truncation.
    """
    host = jax.tree.map(lambda x: x[:1], _hosts())
    scene = eqx.filter_jit(process.mark_sample)(
        jax.random.key(0), 8, host, dust_free=True
    )

    def loss(ex):
        changed = eqx.tree_at(lambda s: s.dynamics.orbits.ex, scene, ex)
        return process.log_intensity(changed, host).sum()

    x = scene.dynamics.orbits.ex
    derivative = jax.jit(jax.grad(loss))(x)
    step = jnp.full_like(x, 1e-5)
    difference = (loss(x + step) - loss(x - step)) / 2e-5
    assert np.isfinite(derivative).all()
    np.testing.assert_allclose(derivative.sum(), difference, rtol=1e-7)


@pytest.fixture(scope="module")
def marks(process):
    host = jax.tree.map(lambda x: x[:1], _hosts())
    scene = eqx.filter_jit(process.mark_sample)(
        jax.random.key(0), 1536, host, dust_free=True
    )
    return host, scene


@pytest.mark.parametrize("method", ["mark_log_density", "log_intensity", "log_prob"])
def test_density_requires_float64_inputs(process, marks, method):
    """Fails if a narrow density input silently participates in x64 inference."""
    host, scenes = marks
    scene = jax.tree.map(lambda x: x[0], scenes)

    def narrow(x):
        return x.astype(jnp.float32)

    for population, system, stars in (
        (
            process,
            eqx.tree_at(lambda s: s.dynamics.orbits.a_AU, scene, replace_fn=narrow),
            host,
        ),
        (
            process,
            scene,
            eqx.tree_at(lambda h: h.luminosity_Lsun, host, replace_fn=narrow),
        ),
        (
            eqx.tree_at(lambda p: p.occurrence.rate, process, replace_fn=narrow),
            scene,
            host,
        ),
    ):
        evaluate = getattr(population, method)
        for run in (evaluate, eqx.filter_jit(evaluate)):
            with pytest.raises(
                PrecisionError, match=rf"{method} requires float64.*canonical"
            ):
                run(system, stars)


def test_mark_marginals(process, marks, monkeypatch):
    """Fails if the cell weights, isotropy or type probabilities drift.

    These planets are small, so the radius names the cell and the mass scatters
    about the mean mass at that radius by a factor of 10**(0.0403/0.279) below
    2.04 Earth masses and 10**(0.146/0.589) above. The cut at 71.6 Earth masses is
    3.8 widths above the heaviest.

    In the candidate box a planet is a candidate type with the stated probability of
    0.4, whatever the weights of the types there, from the inner edge on; the other
    0.6 is shared as 1 to 3. A draw of exactly zero takes the first type that can be.

    Five 8-bin chi-square tests use false-rejection probability 1e-4 each.
    N=1536 resolves order 4/sqrt(N)=0.102 marginal errors. Type counts
    allow four standard deviations for independent draws.
    """
    from hwoutils.constants import Mearth2kg, Msun2kg
    from scipy.stats import chi2, norm

    from skyscapes.population import radius_to_mass

    _, scene = marks
    elem = scene.dynamics.orbits.to_classical()
    mass = np.asarray(scene.dynamics.planets.mass_Msun[:, 0]) * Msun2kg / Mearth2kg
    radius = scene.planets[0].Rp_Rearth[:, 0]
    mean_mass = np.asarray(radius_to_mass(radius))
    width = np.where(mean_mass <= 2.04, 0.0403 / 0.279, 0.146 / 0.589)
    scatter = np.log10(mass / mean_mass) / width
    values = [
        (np.log(np.asarray(elem["a_AU"][:, 0])), np.log([0.5, 8.0])),
        (np.log(mean_mass), np.log([0.5, 8.0])),
        (np.cos(np.asarray(elem["i_rad"][:, 0])), [-1.0, 1.0]),
        (np.asarray(elem["e"][:, 0]), [0.1, 0.4]),
        (norm.cdf(scatter), [0.0, 1.0]),
    ]
    for k, (value, bounds) in enumerate(values):
        observed = np.histogram(value, np.linspace(*bounds, 9))[0]
        probabilities = np.full(8, 1 / 8)
        if k == 1:
            probabilities = np.repeat([0.6 / 4, 0.4 / 4], 4)
        expected = len(value) * probabilities
        assert np.sum((observed - expected) ** 2 / expected) < chi2.ppf(1 - 1e-4, 7)
    from skyscapes.population import _draw
    from skyscapes.population._draw import _type_weights

    probabilities = _type_weights(
        process.types, process.config, elem["a_AU"][:, 0], radius
    )
    probabilities = np.asarray(
        probabilities / probabilities.sum(axis=-1, keepdims=True)
    )
    labels = np.asarray(scene.planets[0].physical_model.type_index[:, 0])
    for index in range(3):
        expected = probabilities[:, index].sum()
        sigma = np.sqrt(np.sum(probabilities[:, index] * (1 - probabilities[:, index])))
        assert abs(np.sum(labels == index) - expected) < 4 * sigma
    for a_scaled in (0.95, 1.2):
        place = process.types, process.config, jnp.asarray(a_scaled), jnp.asarray(1.0)
        np.testing.assert_allclose(_type_weights(*place), [0.15, 0.45, 0.4], rtol=1e-12)
    monkeypatch.setattr(_draw, "_unit_uniform", lambda key, shape, _: jnp.zeros(shape))
    types = eqx.tree_at(lambda t: t.weight, process.types, jnp.array([0.0, 3.0, 2.0]))
    assert _draw._sample_types(None, types, *place[1:]) == 1


def test_mark_density_normalization(process, marks):
    """Fails if a Jacobian of the mark density or its normalization drifts.

    An importance estimate over a box in separation, eccentricity, angles and
    radius, and all masses, allows four measured standard errors on 1536 draws
    from an independent proposal. The proposal is uniform, and log-normal in
    mass with a width of 0.45 about the mean mass, where the draws have 0.33.
    """
    from hwoutils.constants import Mearth2kg, Msun2kg
    from orbix.system.charts import ClassicalChart
    from scipy.stats import lognorm

    from skyscapes.population import radius_to_mass

    host, scene = marks
    # A proper sub-box of the first occurrence cell, with uniform proposal in
    # a,e,i,W,w,M,R, not log-scaled or isotropic coordinates.
    rng = np.random.default_rng(0)
    low = np.array([0.7, 0.15, 0.3, 0.2, 0.1, 0.4, 0.9])
    high = np.array([1.7, 0.35, 2.5, 5.5, 5.8, 5.9, 1.2])
    proposal = rng.uniform(low, high, (1536, 7))
    a, e, inc, node, peri, mean, radius = proposal.T
    mean_mass = np.asarray(radius_to_mass(radius))
    m = mean_mass * np.exp(0.45 * rng.standard_normal(1536))
    orbit = FrameOrbit.from_classical(
        a[:, None],
        e[:, None],
        inc[:, None],
        node[:, None],
        peri[:, None],
        mean[:, None],
        mu_AU3_per_d2=GM_SUN_AU3_PER_D2 * (1 + m[:, None] * Mearth2kg / Msun2kg),
    )
    box = eqx.tree_at(
        lambda s: (
            s.dynamics.orbits,
            s.dynamics.planets.mass_Msun,
            s.planets[0].Rp_Rearth,
        ),
        scene,
        (
            orbit,
            jnp.asarray(m[:, None] * Mearth2kg / Msun2kg),
            jnp.asarray(radius[:, None]),
        ),
    )

    # Sum counting measure over all type labels; low-probability types cannot
    # be silently omitted from the normalization check.
    def total_density(box):
        def at_type(index):
            typed = eqx.tree_at(
                lambda s: s.planets[0].physical_model.type_index,
                box,
                jnp.full_like(box.valid, index, dtype=jnp.int32),
            )
            return jnp.exp(process.mark_log_density(typed, host))

        return jax.vmap(at_type)(jnp.arange(len(process.types.names))).sum(axis=0)

    density = jax.jit(total_density)(box)[:, 0]
    x = ClassicalChart().from_orbit(orbit)
    # Pull dnu back to ordinary a,e,i,W,w,M: exp(logV)/(a*e*(1-e))
    # times sin(i)/(1-cos(i)^2), with the coordinate Jacobians explicit.
    measure = (
        jnp.exp(ClassicalChart().log_volume(x))[:, 0]
        / (a * e * (1 - e))
        * np.sin(inc)
        / (1 - np.cos(inc) ** 2)
    )
    weights = np.asarray(density * measure) * np.prod(high - low)
    weights /= lognorm.pdf(m, 0.45, scale=mean_mass)
    known = (
        0.8
        / 2
        * np.log(1.7 / 0.7)
        / np.log(4)
        * np.log(1.2 / 0.9)
        / 0.279
        / np.log(4)
        * (0.35 - 0.15)
        / 0.3
        * (np.cos(0.3) - np.cos(2.5))
        / 2
        * np.prod(high[3:6] - low[3:6])
        / (2 * np.pi) ** 3
    )
    assert abs(weights.mean() - known) < 4 * weights.std(ddof=1) / np.sqrt(len(weights))
    assert np.isfinite(eqx.filter_jit(process.mark_log_density)(scene, host)).all()


def test_chart_change_of_variables(process, marks):
    """Fails if a chart Jacobian changes the reference density.

    The independent six-dimensional Jacobian permits 2e-12 absolute error
    from float64 rotations/inverse angles and determinant evaluation.
    """
    from orbix.system.charts import ClassicalChart, EccentricityVectorChart

    host, scenes = marks
    scene = jax.tree.map(lambda x: x[:8], scenes)
    classical, vector = ClassicalChart(), EccentricityVectorChart()
    orbit = scene.dynamics.orbits
    x, y = classical.from_orbit(orbit), vector.from_orbit(orbit)

    def change(z):
        return classical.from_orbit(vector.to_orbit(z, mu_AU3_per_d2=1.0))

    jacobian = jax.jit(jax.vmap(jax.jacfwd(change)))(y[:, 0])
    determinant = jnp.linalg.slogdet(jacobian)[1][:, None]
    density = eqx.filter_jit(process.mark_log_density)(scene, host)
    q_classical = density + classical.log_volume(x)
    q_vector = q_classical + determinant
    np.testing.assert_allclose(
        q_vector - vector.log_volume(y), density, atol=2e-12, rtol=0
    )

    # Non-negligible planet masses make direct-Jacobi evaluation visibly wrong.
    table = eqx.tree_at(
        lambda t: t.mass_edges_Mearth,
        process.occurrence,
        process.occurrence.mass_edges_Mearth * 100,
    )
    massive = eqx.tree_at(lambda p: p.occurrence, process, table)
    rows = dict(
        a_AU=jnp.array([1.0, 4.0]),
        mass=jnp.array([100.0, 400.0]),
        radius=jnp.array([12.0, 13.0]),
        e=jnp.array([0.2, 0.3]),
        i_rad=jnp.array([0.6, 0.8]),
        W_rad=jnp.array([0.2, 0.4]),
        w_rad=jnp.array([0.7, 0.9]),
        M0_rad=jnp.array([0.3, 0.5]),
        type_index=jnp.array([0, 1]),
    )
    star = jax.tree.map(lambda x: x[0], host.star)

    def build(rows):
        joint = massive._system(rows, jnp.ones(2, bool), star, 1.0, 10.0)
        separate = jax.vmap(
            lambda row: massive._system(
                jax.tree.map(lambda x: x[None], row), jnp.ones(1, bool), star, 1.0, 10.0
            )
        )(rows)
        return massive.mark_log_density(joint, host), massive.mark_log_density(
            separate, host
        )

    joint, separate = jax.jit(build)(rows)
    np.testing.assert_allclose(joint, separate[:, 0], rtol=0, atol=2e-12)


def test_mark_density_support(process, marks):
    """Fails if support, padding or degeneracy is ignored.

    Support and masks are exact.
    A narrow tilt is tested because isotropic mixing removes its singularity.
    """
    host, scenes = marks
    scene = jax.tree.map(lambda x: x[:8], scenes)
    outside = eqx.tree_at(
        lambda s: s.dynamics.orbits.a_AU,
        scene,
        jnp.full_like(scene.dynamics.orbits.a_AU, 100.0),
    )
    density = eqx.filter_jit(process.mark_log_density)
    assert np.isneginf(density(outside, host)).all()
    assert np.isfinite(density(scene, host)).all()
    unknown = eqx.tree_at(
        lambda s: s.planets[0].physical_model.type_index,
        scene,
        replace_fn=lambda x: jnp.full_like(x, len(process.types.names)),
    )
    assert np.isneginf(density(unknown, host)).all()
    padded = eqx.tree_at(lambda s: s.valid, outside, jnp.zeros_like(outside.valid))
    np.testing.assert_array_equal(density(padded, host), 0.0)
    np.testing.assert_array_equal(process.log_intensity(padded, host), 0.0)
    degenerate = eqx.tree_at(lambda p: p.config, process, PopulationConfig())
    with pytest.raises(ValueError, match=r"eccentricity is None"):
        degenerate.mark_log_density(scene, host)
    with pytest.raises(ValueError, match=r"eccentricity is None"):
        eqx.filter_jit(degenerate.mark_log_density)(scene, host)
    coplanar = eqx.tree_at(lambda p: p.config.inclination_rad, process, None)
    np.testing.assert_array_equal(
        coplanar.mark_log_density(scene, host), process.mark_log_density(scene, host)
    )
    single = jax.tree.map(lambda x: x[0], scene)
    assert process.log_intensity(single, host).shape == (1,)
    np.testing.assert_allclose(
        process.log_intensity(single, host),
        process.mark_log_density(single, host) + process.log_rate(host)[0],
    )


@pytest.mark.parametrize(
    "band", [(1500.0, 1800.0), (300.99995, 350.0), (1900.0, 1999.0001)]
)
def test_jupiter_band_integral(process, band):
    """Fails if the four quadrature nodes miss the tabulated planetary spectrum.

    For a unit flat star and a circular face-on orbit at 1 AU, the Lambert
    phase is 1/pi. Trapezoids integrate every linear cell exactly. A band edge
    within the wavelength tolerance of the table end holds the end value over
    the sliver. Allow 64 roundings for geometry, interpolation and the two
    reduction trees.
    """
    types = load_planet_types()
    population = replace(process, types=types)
    host = jax.tree.map(lambda x: x[:1], _hosts())
    orbit = FrameOrbit.from_classical(
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, mu_AU3_per_d2=GM_SUN_AU3_PER_D2
    )
    index = types.names.index("Jupiter")
    scene = population.mark_build(host, orbit, 318.0, 11.2, index, dust_free=True)
    rule = Quadrature.build([Band(*band)], order=4)
    resolution = scene.resolution(rule)
    sources = eqx.filter_jit(scene.sources)(rule, resolution, jnp.zeros(1))
    integral = sources.planets[0, :, 0, 0] @ rule.weights_nm[0]
    wave = types.wavelength_nm.nm
    inside = wave[(wave > band[0]) & (wave < band[1])]
    points = np.concatenate([band[:1], inside, band[1:]])
    albedo = np.interp(points, wave, np.asarray(types.albedo[index]))
    area = np.trapezoid(albedo, points)
    radius_AU = float(scene.planets[0].Rp_Rearth[0]) * Rearth2AU
    expected = area * radius_AU**2 / np.pi
    np.testing.assert_allclose(
        integral, expected, rtol=0, atol=float(ulps(64, integral))
    )
    with pytest.raises(ValueError, match="leaves the table"):
        scene.resolution(Quadrature.build([Band(1990.0, 2010.0)]))


def test_type_photometry(process, marks):
    """Fails if the type spectrum does not set the planet contrast.

    Albedo and photometry use the same interpolation and permit 16
    working-precision roundings for fused phase and radius arithmetic.
    """
    from skyscapes.physical_model import LambertianPhysicalModel

    _, scenes = marks
    scene = jax.tree.map(lambda x: x[:8], scenes)
    single = jax.tree.map(lambda x: x[0], scene)
    albedo = process.type_albedo(scene, 600.0)
    actual = jax.jit(lambda s: s.contrasts(jnp.asarray(600.0), jnp.array([0.0])))(scene)
    # Verify the physical-model hook independently of the population accessor.
    geom = single.ephemeris(jnp.array([0.0]))
    expected = LambertianPhysicalModel(albedo[0]).contrast(
        600.0,
        Geometry.at_phase(
            geom.phase_angle_rad(jnp.array([1]), 0),
            geom.distance_AU(jnp.array([1]), 0),
            single.planets[0].Rp_Rearth,
        ),
    )
    np.testing.assert_allclose(
        actual[0], expected, rtol=float(roundoff(1.0, n_ops=16, dtype=expected.dtype))
    )
    assert np.isfinite(actual).all()


@pytest.fixture(scope="module")
def worlds(process):
    return eqx.filter_jit(process.sample)(
        jax.random.key(0), _hosts(), 1024, stable=False, dust_free=True
    )


def test_poisson_counts(process, worlds):
    """Fails if counts are fixed totals, tied across hosts, or rate is scaled by L.

    N=1024 worlds gives standard error sqrt(rate/N); the acceptance band is
    four Poisson sigma per star/cell. Off-diagonal covariances permit four
    standard errors sqrt(rate_i*rate_j/N). The variance of all 3072 counts is
    their mean within four standard errors, sqrt(2/N + 1/(rate*N)) relative:
    planets that are removed after the draw lower it.
    """
    scene = worlds
    counts = np.asarray(scene.valid.sum(axis=-1))
    expected = np.asarray(process.rate(_hosts()))
    assert np.all(abs(counts.mean(axis=0) - expected) < 4 * np.sqrt(expected / 1024))
    np.testing.assert_allclose(
        np.exp(process.log_rate(_hosts())), expected, rtol=2 * np.finfo(float).eps
    )
    scatter = np.sqrt(2 / counts.size + 1 / counts.sum())
    assert abs(counts.var() / counts.mean() - 1) < 4 * scatter

    covariance = np.cov(counts, rowvar=False)
    off_diagonal = ~np.eye(3, dtype=bool)
    assert np.all(abs(covariance[off_diagonal]) < 4 * 2 / np.sqrt(1024))
    from skyscapes.population import mass_to_radius

    a = (
        np.asarray(_read_a(scene))
        / np.sqrt(np.asarray(_hosts().luminosity_Lsun))[None, :, None]
    )
    # Small planets are in a cell by their radius, and its name is the mean mass.
    large = np.asarray(scene.planets[0].Rp_Rearth) >= float(mass_to_radius(2.0))
    cell = 2 * (a >= 2).astype(int) + large.astype(int)
    per_cell = np.stack(
        [np.sum((cell == i) & np.asarray(scene.valid), axis=-1) for i in range(4)],
        axis=-1,
    )
    rates = np.asarray(process.occurrence.rate).ravel()
    assert np.all(abs(per_cell.mean(axis=0) - rates) < 4 * np.sqrt(rates / 1024))
    covariance = np.cov(per_cell.reshape(-1, 4), rowvar=False)
    tolerance = 4 * np.sqrt(rates[:, None] * rates[None, :] / 3072)
    assert np.all(
        abs(covariance[~np.eye(4, dtype=bool)]) < tolerance[~np.eye(4, dtype=bool)]
    )


def _equal(a, b, *, bits=False):
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        if bits:
            x, y = np.asarray(x), np.asarray(y)
            assert x.dtype == y.dtype
            np.testing.assert_array_equal(
                np.ascontiguousarray(x).view(np.uint8),
                np.ascontiguousarray(y).view(np.uint8),
            )
        else:
            np.testing.assert_array_equal(x, y)


def test_star_and_world_identity(process):
    """Fails if a draw leaves dust or stability unsaid, or a reordered star changes.

    These are identical random draws: comparisons require bitwise equality.
    """
    run = eqx.filter_jit(process.sample)
    stars = _hosts()
    with pytest.raises(TypeError, match="dust_free"):
        process.sample(jax.random.key(0), stars, 3, stable=False)
    with pytest.raises(TypeError, match="stable"):
        process.sample(jax.random.key(0), stars, 3, dust_free=True)
    with pytest.raises(ValueError, match="dust_free=True"):
        run(jax.random.key(0), stars, 3, stable=False, dust_free=False)
    jax.eval_shape(
        lambda: process.sample(
            jax.random.key(0), stars, 3, stable=False, dust_free=np.True_
        )
    )
    three = run(jax.random.key(0), stars, 3, stable=False, dust_free=True)
    assert three.disk is None and three.local_zodi is None and three.dust_free
    assert three.ra_deg is None and three.dec_deg is None
    assert three.photon_radiance_at(550.0, 0.0, 0.1, 0.0) == 0
    with pytest.raises(ValueError, match="no disk"):
        Scene(three.star, three.planets, three.dynamics, disk=AYOExozodi(3.0))
    five = run(jax.random.key(0), stars, 5, stable=False, dust_free=True)
    _equal(three, jax.tree.map(lambda x: x[:3], five), bits=True)
    selected = jnp.array([2, 0])
    subset = run(
        jax.random.key(0),
        jax.tree.map(lambda x: x[selected], stars),
        3,
        stable=False,
        dust_free=True,
    )
    _equal(subset, jax.tree.map(lambda x: x[:, selected], three), bits=True)
    reverse = run(
        jax.random.key(0),
        jax.tree.map(lambda x: x[::-1], stars),
        3,
        stable=False,
        dust_free=True,
    )
    _equal(reverse, jax.tree.map(lambda x: x[:, ::-1], three), bits=True)


@pytest.fixture(scope="module")
def packed_mark(marks):
    """One drawn planet, alone and in a batch of one with two empty slots."""
    from skyscapes.scene._system_batch import _PAD_ORBIT, _map_planets

    host, singles = marks
    single = jax.tree.map(lambda x: x[0], singles)

    def grow(x, fill=0.0):
        idle = jnp.broadcast_to(jnp.asarray(fill, x.dtype), (2, *x.shape[1:]))
        return jnp.concatenate((x, idle))

    dynamics = eqx.tree_at(
        lambda d: (d.planets, d.orbits),
        single.dynamics,
        (
            jax.tree.map(grow, single.dynamics.planets),
            jax.tree_util.tree_map_with_path(
                lambda path, x: grow(x, _PAD_ORBIT[path[-1].name]),
                single.dynamics.orbits,
            ),
        ),
    )
    packed = Scene(
        single.star,
        _map_planets(grow, single.planets[0], 1),
        dynamics,
        valid=jnp.array([True, False, False]),
    )
    return host, single, jax.tree.map(lambda x: jnp.asarray(x)[None], packed)


def test_structure_padding_and_compile(process, packed_mark):
    """Fails if mass is photometric only, padding is active, or values recompile.

    One fixed (S,K) program is reused exactly. Recovered two-body radii allow
    64 eps for orbital state conversions; padding values must match exactly.

    Sixty-four unit roundings also cover the two quaternion rotations and
    dot product, and enclosed-mass addition and unit conversion. Sixteen
    cover interpolation and Lambert phase/flux products in the packed read.
    """
    from hwoutils.constants import Mearth2kg, Msun2kg

    from skyscapes.scene._system_batch import _PAD_ORBIT

    run = jax.jit(
        lambda p, key, stars: p.sample(key, stars, 4, stable=False, dust_free=True)
    )
    stars = _hosts()
    scene = run(process, jax.random.key(0), stars)
    run(process, jax.random.fold_in(jax.random.key(0), 1), stars)
    # Without any rate there are no planets and no distribution of their marks.
    empty = eqx.tree_at(
        lambda p: p.occurrence.rate, process, jnp.zeros_like(process.occurrence.rate)
    )
    assert not run(empty, jax.random.key(0), stars).valid.any()
    host = jax.tree.map(lambda x: x[:1], stars)
    with pytest.raises(eqx.EquinoxRuntimeError, match="positive total rate"):
        empty.mark_sample(jax.random.key(0), 1, host, dust_free=True)
    assert run._cache_size() == 1
    assert scene.batch_shape == (4, 3) and scene.capacity == 12
    valid = np.asarray(scene.valid)
    assert np.all(np.diff(valid.astype(int), axis=-1) <= 0)
    a = np.asarray(scene.dynamics.orbits.a_AU)
    assert np.all(np.diff(a, axis=-1)[valid[..., 1:]] > 0)
    from orbix.system import rotate

    normal = np.asarray(rotate(scene.dynamics.orbits.quat, jnp.array([0.0, 0.0, 1.0])))
    dots = np.einsum("...ik,...jk->...ij", normal, normal)
    pairs = valid[..., :, None] & valid[..., None, :]
    # Every pair is at most twice the largest tilt from their shared midplane.
    assert np.all(
        dots[pairs]
        >= np.cos(np.deg2rad(10.0)) - float(roundoff(1.0, n_ops=64, dtype=normal.dtype))
    )
    mass = scene.dynamics.planets.mass_Msun * Msun2kg / Mearth2kg
    tol = float(roundoff(1.0, n_ops=64, dtype=mass.dtype))
    np.testing.assert_array_equal(np.asarray(mass)[~valid], 0.0)
    np.testing.assert_array_equal(np.asarray(scene.planets[0].Rp_Rearth)[~valid], 0.0)
    for path, value in jax.tree_util.tree_flatten_with_path(scene.dynamics.orbits)[0]:
        np.testing.assert_array_equal(
            np.asarray(value)[~valid],
            np.broadcast_to(
                _PAD_ORBIT[path[-1].name].astype(value.dtype),
                np.asarray(value)[~valid].shape,
            ),
        )
    # Kinematic rates must include each enclosed planet, not just the host.
    enclosed = scene.star_mass_Msun[..., None] + jnp.cumsum(
        scene.dynamics.planets.mass_Msun, axis=-1
    )

    np.testing.assert_allclose(
        np.asarray(scene.dynamics.orbits.mu_AU3_per_d2)[valid],
        np.asarray(enclosed * GM_SUN_AU3_PER_D2)[valid],
        rtol=tol,
    )

    _, single, packed = packed_mark
    read = jax.jit(lambda s: s.contrasts(jnp.asarray(600.0), jnp.array([0.0])))
    np.testing.assert_allclose(
        read(packed)[0, :1],
        read(single),
        rtol=float(roundoff(1.0, n_ops=16, dtype=mass.dtype)),
    )


def test_packed_mark_density(process, packed_mark):
    """Fails if padding or packing changes a live planet's log density.

    Orbital rotation, eccentricity vector recovery and its norm allow 32
    float64 roundings, amplified by the derivative 1/e of log(e).
    """
    host, single, packed = packed_mark
    density = eqx.filter_jit(process.mark_log_density)
    orbit = single.dynamics.orbits
    ecc = jnp.hypot(orbit.ex, orbit.ey)[0]
    np.testing.assert_allclose(
        density(packed, host)[0, :1],
        density(single, host),
        rtol=0,
        atol=float(roundoff(1 / ecc, n_ops=32)),
    )


def test_too_few_slots_are_refused(process, worlds):
    """Fails if planets beyond the slots are cut, or the wrong star is named.

    The number of planets does not depend on the slots, so the most that each
    star has in the first worlds is known, for as many worlds as it takes for the
    stars to differ. The star with the fewest goes first in the list and gets as
    many slots as it needs. The message names the first star that has more.
    """
    most = np.maximum.accumulate(np.asarray(worlds.valid.sum(axis=-1)), axis=0)
    differ = most.min(axis=1) < most.max(axis=1)
    n_worlds = int(np.argmax(differ & (most.min(axis=1) > 0))) + 1
    most = most[n_worlds - 1]
    fewest_first = np.argsort(most)
    slots = int(most.min())
    place = int(np.argmax(most[fewest_first] > slots))
    assert slots > 0 and place > 0
    small = eqx.tree_at(
        lambda p: p.config, process, replace(process.config, max_planets=slots)
    )
    stars = jax.tree.map(lambda x: x[fewest_first], _hosts())
    message = rf"Star {place} \(counted from 0\) has more planets .* = {slots} slots"
    with pytest.raises(eqx.EquinoxRuntimeError, match=message):
        eqx.filter_jit(small.sample)(
            jax.random.key(0), stars, n_worlds, stable=False, dust_free=True
        )


def test_scale_of_the_rates_from_log_prob(process, worlds):
    """Fails if log_prob counts planets that were not drawn, or leaves out the rate.

    With a factor s on all rates, log_prob is N log(s) - s E and a constant, for
    N planets drawn and E expected. Its slope is zero at s = N/E and its
    curvature there is -N/s**2, so the error of s is one over the root of E
    where N = E. The slope is a difference of two sums of size E: allow a
    rounding for each of the 6,000 planets and 3,072 systems. For systems without
    a planet the slope is -E, also where all rates are zero.
    """
    from hwoutils.testing import ulps

    planets = int(worlds.valid.sum())
    expected = float(process.rate(_hosts()).sum()) * worlds.valid.shape[0]

    def log_prob(scale, systems):
        rate = scale * process.occurrence.rate
        scaled = eqx.tree_at(lambda p: p.occurrence.rate, process, rate)
        return scaled.log_prob(systems, _hosts()).sum()

    slope = jax.jit(jax.grad(log_prob))
    best = jnp.asarray(planets / expected)
    assert abs(slope(best, worlds)) < ulps(planets, expected)
    curvature = jax.jit(jax.grad(jax.grad(log_prob)))(best, worlds)
    np.testing.assert_allclose(-curvature, planets / best**2, rtol=1e-12)
    none = eqx.tree_at(lambda s: s.valid, worlds, jnp.zeros_like(worlds.valid))
    assert abs(slope(jnp.asarray(0.0), none) + expected) < ulps(3072, expected)


def test_log_prob_sums_to_one(process):
    """Fails if log_prob leaves out a factor of its density or states another measure.

    The density per ln(a), eccentricity, mass and radius of each planet, integrated
    over n planets without an order and summed over n, is one. The points come from a
    law q that SciPy knows: ln(a) and e even in their cell and range, the radius even
    in its logarithm, and the mass log-normal about the mean mass at that radius, cut
    at 71.59 Earth masses. The orbits lie in any direction. Then exp(log_prob) is q
    times r**n exp(-r) at every point, for a rate r = 1.5, and the sum up to 12
    planets misses 1e-8. The points are read back from positions and velocities:
    allow 1e-9 for each.
    """
    from math import lgamma

    from scipy.stats import lognorm

    from skyscapes.population import mass_to_radius, radius_to_mass

    one_type = jax.tree.map(lambda x: x[:1], process.types)
    types = replace(one_type, names=("Mars",))
    table = OccurrenceTable([[1.5]], [0.5, 2.0], [0.5, 1.9])
    one = replace(process, occurrence=table, types=types)
    rng = np.random.default_rng(0)
    shape = (13, 12)
    low, high = (float(mass_to_radius(x)) for x in (0.5, 1.9))
    radius = low * (high / low) ** rng.random(shape)
    mean = np.asarray(radius_to_mass(radius))
    width, top = 0.0403 / 0.279 * np.log(10), float(radius_to_mass(10.0))
    mass = lognorm.ppf(
        rng.random(shape) * lognorm.cdf(top, width, scale=mean), width, scale=mean
    )
    log_q = (
        -np.log(np.log(4.0) * 0.3 * np.log(high / low) * radius)
        + lognorm.logpdf(mass, width, scale=mean)
        - lognorm.logcdf(top, width, scale=mean)
    )
    marks = dict(
        a_AU=0.5 * 4.0 ** rng.random(shape),
        mass=mass,
        radius=radius,
        e=rng.uniform(0.1, 0.4, shape),
        i_rad=np.arccos(rng.uniform(-1, 1, shape)),
        W_rad=rng.uniform(0, 6, shape),
        w_rad=rng.uniform(0, 6, shape),
        M0_rad=rng.uniform(0, 6, shape),
        type_index=np.zeros(shape, np.int32),
    )
    valid = np.arange(12) < np.arange(13)[:, None]
    host = HostStars([0], [1.0], [1.0], [10.0], FlatStar(jnp.ones(1), jnp.zeros(1)))
    star = jax.tree.map(lambda x: x[0], host.star)
    systems = jax.vmap(lambda m, v: one._system(m, v, star, 1.0, 10.0))(
        jax.tree.map(jnp.asarray, marks), jnp.asarray(valid)
    )
    log_ratio = np.asarray(one.log_prob(systems, host)) - (log_q * valid).sum(axis=1)
    terms = [np.exp(x - lgamma(n + 1)) for n, x in enumerate(log_ratio)]
    assert sum(terms) == pytest.approx(1, abs=1e-7)


@pytest.mark.parametrize("side", [1, -1], ids=["as written", "mirrored"])
def test_hill_stable_goes_from_heavy_to_light(process, side):
    """Fails if the rule goes by separation, or a fallen planet still counts.

    Around the Sun, 6 mutual Hill radii are 0.06 cbrt(m1 + m2) in ln(a), in Earth
    masses. The first five planets are too close to their neighbors and to no
    other. From heavy to light: 20 stands and 15 and 10 beside it fall. 5 stands,
    because 15 has fallen, and 1 falls beside 5. In a mirror the same planets
    stand; a rule that goes from the inside out loses 5 on one side only. The
    eccentricity changes nothing, an empty slot is nobody's neighbor, and around
    a star of 64 solar masses the distances are a quarter as long.
    """
    from hwoutils.constants import Mearth2kg, Msun2kg

    from skyscapes.physical_model import LambertianPhysicalModel
    from skyscapes.scene import Planet

    ln_a = side * jnp.array([0.0, 0.09, 0.22, 0.36, 0.50, 1.5, 1.5])
    mass = np.array([1.0, 5.0, 15.0, 20.0, 10.0, 2.0, 9.0])
    process = eqx.tree_at(lambda p: p.config.mutual_hill_min, process, jnp.array(6.0))

    def stands(star_mass):
        scene = Scene.from_classical(
            FlatStar(1.0, 0.0),
            Planet(jnp.ones(7), LambertianPhysicalModel(jnp.full(7, 0.3))),
            star_mass_Msun=star_mass,
            planet_mass_Msun=mass * Mearth2kg / Msun2kg,
            dist_pc=10.0,
            a_AU=jnp.exp(ln_a),
            e=0.3,
            i_rad=0.5,
            W_rad=0.0,
            w_rad=0.0,
            M0_rad=jnp.arange(7.0),
            valid=np.arange(7) < 6,
        )
        return process.hill_stable(scene)

    expected = [False, True, False, True, False, True, False]
    np.testing.assert_array_equal(stands(1.0), expected)
    np.testing.assert_array_equal(stands(64.0), np.arange(7) < 6)


@pytest.fixture(scope="module", params=[(), (8,), (2, 4)])
def mark_round_trip(process, marks, request):
    host, scenes = marks
    small = jax.tree.map(lambda x: x[:8], scenes)
    shape = request.param
    scene = (
        jax.tree.map(lambda x: x.reshape((*shape, *x.shape[1:])), small)
        if shape
        else jax.tree.map(lambda x: x[0], small)
    )

    @eqx.filter_jit
    def rebuild(scene):
        return process.mark_build(host, *process.mark_read(scene), dust_free=True)

    return host, scene, rebuild(scene)


def test_mark_coordinate_round_trip(process, mark_round_trip):
    """Fails if rebuilding loses mass, type, epoch state, or batch axes.

    State allows 256 roundings at unit and coordinate scale for Cartesian
    and frame transformations. Integer labels and masks are exact.
    """
    _, scene, rebuilt = mark_round_trip
    tol = float(roundoff(1.0, n_ops=256, dtype=scene.dynamics.orbits.a_AU.dtype))
    assert rebuilt.batch_shape == scene.batch_shape
    for before, after in zip(
        jax.tree.leaves(scene), jax.tree.leaves(rebuilt), strict=True
    ):
        if jnp.issubdtype(jnp.asarray(before).dtype, jnp.inexact):
            np.testing.assert_allclose(before, after, rtol=tol, atol=tol)
        else:
            np.testing.assert_array_equal(before, after)
    padded = eqx.tree_at(lambda s: s.valid, scene, jnp.zeros_like(scene.valid))
    read = eqx.filter_jit(process.mark_read)(padded)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(read))
    assert read[3].dtype == jnp.int32


def test_mark_coordinate_density_round_trip(process, mark_round_trip):
    """Fails if rebuilding a mark changes its log density.

    The Cartesian and frame round trip allows 256 float64 roundings at
    unit scale in the log density for scalar, vector and two-axis batches.
    """
    host, scene, rebuilt = mark_round_trip
    if scene.batch_shape:
        orbit, mass, radius, label = process.mark_read(scene)
        with pytest.raises(ValueError, match="share batch shape"):
            process.mark_build(host, orbit, mass, radius, label[:1], dust_free=True)
    np.testing.assert_allclose(
        process.mark_log_density(scene, host),
        process.mark_log_density(rebuilt, host),
        rtol=0,
        atol=float(roundoff(1.0, n_ops=256, dtype=np.float64)),
    )


def test_earth_like_flags(process, worlds):
    """Fails if the flag departs from the candidate box, or reads the mass.

    The flag is compared exactly with the box function applied to the
    star-relative semi-major axis, the planet radius and the host luminosity
    read independently from the same scenes. Some planets of this draw are in
    the box by their radius and not by the mean radius at their mass.
    """
    from hwoutils.constants import Mearth2kg, Msun2kg

    from skyscapes.population import earth_like, mass_to_radius

    hosts, scenes = _hosts(), worlds
    flag = np.asarray(eqx.filter_jit(process.earth_like)(scenes, hosts))
    valid = np.asarray(scenes.valid)
    a = np.where(valid, _read_a(scenes), 1.0)
    lum = np.asarray(hosts.luminosity_Lsun)[None, :, None]
    radius = np.asarray(scenes.planets[0].Rp_Rearth)
    expected = valid & np.asarray(earth_like(a, radius, lum))
    np.testing.assert_array_equal(flag, expected)
    assert flag.shape == valid.shape and flag.any() and not flag[~valid].any()
    assert (valid & ~flag).any()
    mass = np.asarray(scenes.dynamics.planets.mass_Msun) * Msun2kg / Mearth2kg
    by_mass = np.asarray(earth_like(a, mass_to_radius(np.where(valid, mass, 1)), lum))
    assert (flag != valid & by_mass).any()


def test_type_is_independent_of_orbit_size(process):
    """Fails if type and semimajor axis consume the same random key.

    A log-uniform orbit on [1, 4] AU is equally likely on either side of
    2 AU. Both types are eligible everywhere. Each joint cell has probability
    1/4, so allow five binomial standard deviations in 256 planets.
    """
    types = PlanetTypes(
        names=("Mars", "other"),
        radius_min_Rearth=jnp.zeros(2),
        radius_max_Rearth=jnp.array([10.0, 10.0]),
        a_min_AU=jnp.zeros(2),
        a_max_AU=jnp.array([10.0, 10.0]),
        weight=jnp.ones(2),
        earth_candidate=jnp.zeros(2, bool),
        wavelength_nm=jnp.array([500.0, 600.0]),
        albedo=jnp.ones((2, 2)),
    )
    table = OccurrenceTable([[1.0]], [1.0, 4.0], [1.0, 2.0])
    host = jax.tree.map(lambda x: x[:1], _hosts())
    planets = replace(process, occurrence=table, types=types).mark_sample(
        jax.random.key(0), 256, host, dust_free=True
    )
    far = np.asarray(planets.dynamics.orbits.a_AU[:, 0] >= 2)
    label = np.asarray(planets.planets[0].physical_model.type_index[:, 0])
    counts = np.bincount(2 * far + label, minlength=4)
    np.testing.assert_allclose(counts, 64, atol=5 * np.sqrt(64 * 0.75), rtol=0)


def test_planets_lie_in_the_midplane_of_their_scene(process):
    """Fails if the planets of a star and its disk would lie in different planes.

    Without tilts every orbit has the inclination and the line of nodes that the
    scene states for its midplane, in degrees and north through east. The turn to
    the sky and back to elements allows 256 roundings of an angle in degrees,
    more where the plane is nearly face-on and its line of nodes ill defined.
    """
    flat = eqx.tree_at(lambda p: p.config.inclination_rad, process, None)
    systems = eqx.filter_jit(flat.sample)(
        jax.random.key(0), _hosts(), 8, stable=False, dust_free=True
    )
    elements = systems.dynamics.orbits.to_classical()
    valid = np.asarray(systems.valid)
    inclined = np.degrees(np.asarray(elements["i_rad"]))
    node = np.degrees(np.asarray(elements["W_rad"]))
    plane = np.asarray(systems.midplane_inc_deg)[..., None]
    axis = np.asarray(systems.midplane_position_angle_deg)[..., None]
    allowed = float(roundoff(360.0, n_ops=256)) / np.sin(np.radians(plane))
    assert np.all((np.abs(inclined - plane) < allowed)[valid])
    apart = (node - axis + 90) % 180 - 90
    assert np.all((np.abs(apart) < allowed)[valid])


def test_mark_density_equals_orbit_law(process):
    """Fails if the orientation measure or the scatter of the density drifts.

    On a table of one cell and one type the density over all masses and radii
    integrates to the orbix orbit law, for any orbit. The cell reaches from
    rocky planets over Neptunes to giants, 0.7 to 788 Earth masses. It is named
    by the radius below 10 Earth radii and by the mass above. A planet of 10 radii
    lighter than 71.6 Earth masses, or a smaller one that is heavier, has no density.
    The midpoint rule has a step h of 0.05 in both logarithms, and the density jumps
    only halfway between midpoints: at the ends of the cell, at 10 Earth radii, and at
    2.04 Earth masses, where the relation bends. The slope that ends there leaves an
    error of h**2/24 over the width of the scatter, 0.17 or more: below 6e-4.
    """
    from skyscapes.population import OrbitLaw, mass_to_radius, radius_to_mass

    step = np.log(10 / float(mass_to_radius(2.04))) / 42
    radius = 10 * np.exp(step * (np.arange(-60, 50) + 0.5))
    split = float(radius_to_mass(10.0))
    mass = split * np.exp(step * (np.arange(-140, 60) + 0.5))
    ends = float(radius_to_mass(10 * np.exp(-48 * step))), split * np.exp(48 * step)
    table = OccurrenceTable([[0.7]], [0.5, 2.0], ends)
    types = PlanetTypes(
        names=("only",),
        radius_min_Rearth=jnp.array([0.0]),
        radius_max_Rearth=jnp.array([1000.0]),
        a_min_AU=jnp.array([0.0]),
        a_max_AU=jnp.array([100.0]),
        weight=jnp.array([1.0]),
        earth_candidate=jnp.array([False]),
        wavelength_nm=jnp.array([400.0, 800.0]),
        albedo=jnp.array([[0.2, 0.3]]),
    )
    one = OccurrencePopulation(table, types, process.config, Epoch())
    host = jax.tree.map(lambda x: x[:1], _hosts())
    scene = eqx.filter_jit(one.mark_sample)(jax.random.key(3), 4, host, dust_free=True)
    law = OrbitLaw(
        eccentricity=priorities.Uniform(0.1, 0.4),
        a_AU=priorities.LogUniform(0.5, 2.0),
    )

    def density(orbit, m, r):
        planet = one.mark_build(host, orbit, m, r, 0, dust_free=True)
        return jnp.exp(one.mark_log_density(planet, host)[0])

    grid = jax.vmap(jax.vmap(density, (None, None, 0)), (None, 0, None))
    orbits = one.mark_read(scene)[0]
    found = jax.jit(jax.vmap(grid, (0, None, None)))(orbits, mass, radius)
    total = (found * mass[:, None] * radius * step**2).sum(axis=(1, 2))
    np.testing.assert_allclose(total, jnp.exp(law.log_prob(orbits)), rtol=6e-4)
    assert not found[:, (mass < split)[:, None] != (radius < 10)].any()


def test_a_draw_speaks_up(process):
    """Fails if a draw goes on with a star or a rate that is none.

    The values are only known when the compiled function runs, and only the radii of
    the planets are read. A list without stars gives a batch without systems.
    """

    def radii(process, luminosity, dist_pc):
        n = dist_pc.shape[0]
        star = FlatStar(jnp.ones(n), jnp.zeros(n))
        stars = HostStars(jnp.arange(n), jnp.ones(n), luminosity, dist_pc, star)
        systems = process.sample(
            jax.random.key(0), stars, 32, stable=False, dust_free=True
        )
        return systems.planets[0].Rp_Rearth

    draw = eqx.filter_jit(radii)
    good = jnp.array([1.0, 2.0, 3.0])
    rate, edges = process.occurrence.rate, process.occurrence.a_edges_AU
    unknown, endless = (
        eqx.tree_at(lambda p: p.occurrence.rate, process, rate.at[0, 1].set(x))
        for x in (jnp.nan, jnp.inf)
    )
    nowhere = eqx.tree_at(
        lambda p: p.occurrence.a_edges_AU, process, edges.at[0].set(0.0)
    )
    crowded = eqx.tree_at(
        lambda p: p.config, process, replace(process.config, max_planets=2)
    )
    for args, message in (
        (
            (process, good.at[1].set(-1.0), good),
            r"Star 1 \(counted from 0\) has a mass, a",
        ),
        (
            (process, good, good.at[2].set(jnp.nan)),
            r"Star 2 \(counted from 0\) has a mass",
        ),
        ((unknown, good, good), "rates that are negative or not a number"),
        ((endless, good, good), "rates that are negative or not a number"),
        ((nowhere, good, good), "cell edges that do not increase"),
        ((crowded, good, good), "more planets than max_planets = 2 slots"),
    ):
        with pytest.raises(eqx.EquinoxRuntimeError, match=message):
            draw(*args)
    assert draw(process, jnp.zeros(0), jnp.zeros(0)).shape == (32, 0, 12)


def test_stars_that_are_none_are_refused(process, worlds):
    """Fails if two stars share an ID, a mass is negative, or a system has two stars.

    The same for an ID that int32 would wrap into another, a law of eccentricities
    that reaches open orbits, and a table with its axes exchanged.
    """
    one = jnp.ones(2)
    star = FlatStar(one, 0 * one)
    with pytest.raises(ValueError, match="star_id must be unique, and 4 is not"):
        HostStars([4, 4], one, one, one, star)
    for column in range(3):
        columns = [one[:1] if i == column else one for i in range(3)]
        with pytest.raises(ValueError, match="scalar fields must have shape"):
            HostStars([4, 5], *columns, star)
    with pytest.raises(ValueError, match="leading shape"):
        HostStars([4, 5], one, one, one, FlatStar(one, jnp.zeros(3)))
    for bad in (jnp.array([1.0, 0.0]), jnp.array([jnp.inf, 1.0])):
        with pytest.raises(ValueError, match="mass_Msun must be finite and in"):
            HostStars([4, 5], bad, one, one, star)
    system = jax.tree.map(lambda x: x[0, 0], worlds)
    with pytest.raises(
        ValueError, match="One system has one star, and HostStars holds 3"
    ):
        process.earth_like(system, _hosts())
    with pytest.raises(ValueError, match="max_planets"):
        PopulationConfig(max_planets=0)
    with pytest.raises(ValueError, match="star_id must be finite and in"):
        HostStars(np.array([4, 4472832130942575872]), one, one, one, star)
    with pytest.raises(ValueError, match=r"eccentricity must .* within \[0, 1\]"):
        PopulationConfig(eccentricity=priorities.Rayleigh(0.4))
    with pytest.raises(ValueError, match="rate must be finite and in"):
        OccurrenceTable([[0.8, -0.1]], [0.5, 2.0], [0.5, 2.0, 8.0])
    with pytest.raises(ValueError, match=r"the edges make \(1, 2\) cells"):
        OccurrenceTable([[0.8], [0.4]], [0.5, 2.0], [0.5, 2.0, 8.0])


def test_draws_follow_the_orbit_law(process):
    """Fails if a draw and the law a fit uses disagree about an orbit.

    The mean of the law's log density over draws from the population is, per
    dex dey dln(a), the sum over separation cells of w ln(w / width), less the
    entropy of the uniform eccentricity on [0.1, 0.4] (ln 0.3 with its sign),
    less the mean of ln(e) and ln(2 pi). The cells are given unequal rates, 1.5
    and 0.5. Four standard errors of 4096 draws.
    """
    rate = jnp.array([[0.9, 0.6], [0.2, 0.3]])
    process = eqx.tree_at(lambda p: p.occurrence.rate, process, rate)
    # A star of luminosity 2, so that a law that forgot sqrt(L) misses the draws.
    host = jax.tree.map(lambda x: x[2:], _hosts())
    scenes = eqx.filter_jit(process.mark_sample)(
        jax.random.key(3), 4096, host, dust_free=True
    )
    law = process.orbit_law(host)
    orbit, *_ = eqx.filter_jit(process.mark_read)(scenes)
    values = np.asarray(law.log_prob(orbit))
    assert law.unit_size is None

    weight = np.array([1.5, 0.5]) / 2.0
    width = np.log(np.array([2.0, 8.0]) / np.array([0.5, 2.0]))
    mean_log_e = (0.4 * np.log(0.4) - 0.1 * np.log(0.1) - 0.3) / 0.3
    known = (
        np.sum(weight * np.log(weight / width))
        - np.log(0.3)
        - mean_log_e
        - np.log(2 * np.pi)
    )
    error = values.std(ddof=1) / np.sqrt(values.size)
    assert abs(values.mean() - known) < 4 * error


def test_mark_density_less_orbit_law_ignores_the_orbit(process, marks):
    """Fails if the mark density and the orbit law state an orbit differently.

    At fixed separation, mass, radius and type the difference is the density of
    mass, radius and type, whatever the eccentricity and the angles are.
    Float64 rotations permit 2e-12.
    """
    host, scenes = marks
    scenes = jax.tree.map(lambda x: x[:64], scenes)
    law = process.orbit_law(host)
    orbit, mass, radius, label = eqx.filter_jit(process.mark_read)(scenes)
    other = law.sample(jax.random.key(7), mu_AU3_per_d2=jnp.full(64, 3e-4))
    other = eqx.tree_at(
        lambda o: (o.a_AU, o.n_rad_per_d), other, (orbit.a_AU, orbit.n_rad_per_d)
    )
    build = eqx.filter_jit(process.mark_build)
    moved = build(host, other, mass, radius, label, dust_free=True)
    read = eqx.filter_jit(process.mark_read)(moved)[0]
    density = eqx.filter_jit(process.mark_log_density)
    np.testing.assert_allclose(
        density(scenes, host)[:, 0] - law.log_prob(orbit),
        density(moved, host)[:, 0] - law.log_prob(read),
        atol=2e-12,
        rtol=0,
    )
