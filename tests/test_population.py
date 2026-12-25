"""Populations at the published rates: the draws, the tables and their files."""

import gzip
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import priorities
import pytest
from hwoutils.epoch import Epoch
from hwoutils.numerics import roundoff
from optixstuff.light import BandRule
from optixstuff.spectral import Band
from scipy import stats

import skyscapes
from skyscapes.light import place, sources
from skyscapes.population import (
    HostStars,
    OccurrencePopulation,
    OccurrenceTable,
    PopulationConfig,
    _stability,
    _tables,
    earth_like,
    load_occurrence_table,
    load_planet_types,
    mass_to_radius,
    radius_to_mass,
)
from skyscapes.scene import FlatStar
from tools import build_albedo_table, build_free_places


@pytest.fixture(scope="module")
def tables():
    return load_occurrence_table(), load_planet_types()


@pytest.fixture(scope="module")
def population(tables):
    """The published rates with the default settings."""
    return OccurrencePopulation(*tables, PopulationConfig(), Epoch())


def _stars(mass_Msun, luminosity_Lsun):
    n = len(mass_Msun)
    star = FlatStar(jnp.ones(n), jnp.zeros(n))
    return HostStars(jnp.arange(n), mass_Msun, luminosity_Lsun, 10 * jnp.ones(n), star)


def _published(name):
    """Planets per star and cell of a published file, and the edges of its cells."""
    data = Path(skyscapes.__file__).parent / "population/data"
    with gzip.open(data / name, "rt") as file:
        return np.loadtxt(
            file, delimiter=",", skiprows=1, usecols=(0, 1, 3, 4, 6), unpack=True
        )


@pytest.fixture(scope="module")
def published_by_radius():
    """Planets per star from the published file and nothing else.

    The file gives planets per star of one solar mass in cells of period and
    radius. Inside a cell they are even in both logarithms, so each cell is cut
    into 40 by 40 equal parts. The function counts those in a box, in AU and
    Earth radii; its lower radius may depend on the separation.
    """
    occ, p_low, p_high, r_low, r_high = _published("NominalOcc_Radius.csv.gz")
    part = (np.arange(40) + 0.5) / 40
    a = ((p_low * (p_high / p_low) ** part[:, None]) / 365.25) ** (2 / 3)
    r = r_low * (r_high / r_low) ** part[:, None]

    def planets(a_range, r_range):
        low, high = r_range
        low = low(a)[:, None] if callable(low) else low
        in_zone = (a >= a_range[0]) & (a < a_range[1])
        in_size = (r[None] >= low) & (r[None] < high)
        return (occ * (in_zone[:, None] & in_size).mean(axis=(0, 1))).sum()

    return planets


@pytest.fixture(scope="module")
def published_earth_like(published_by_radius):
    """The box of 0.95 to 1.67 AU, and 0.8/sqrt(a) to 1.4 Earth radii."""
    return published_by_radius((0.95, 1.67), (lambda a: 0.8 / np.sqrt(a), 1.4))


def test_grid_holds_the_published_planets(tables, published_earth_like):
    """Fails if a published planet is lost, moved to another cell or counted twice.

    Up to every edge of the two files the grid holds as many planets as they do: by
    radius below 10 Earth radii, by mass from the mean mass there. Summing 10,000
    cells allows 1e-12. In the Earth-like box both hold 0.2449 planets per star; the
    parts of a cell that the bend of the relation cuts differ, which allows 1e-3.
    """
    occurrence, _ = tables
    rate = np.asarray(occurrence.rate)
    ln_mass = np.log(np.asarray(occurrence.mass_edges_Mearth))
    below = np.append(0, np.cumsum(rate.sum(axis=0)))
    occ, _, _, r_low, _ = _published("NominalOcc_Radius.csv.gz")
    edges = np.unique(r_low)[np.unique(r_low) < 10]
    filed = np.array([occ[r_low < edge].sum() for edge in edges])
    held = np.interp(np.log(np.asarray(radius_to_mass(edges))), ln_mass, below)
    np.testing.assert_allclose(held, filed, rtol=1e-12)
    occ, _, _, m_low, _ = _published("NominalOcc_Mass.csv.gz")
    edges = np.unique(m_low)[np.unique(m_low) > float(radius_to_mass(10.0))]
    filed = np.array([occ[m_low >= edge].sum() for edge in edges])
    held = below[-1] - np.interp(np.log(edges), ln_mass, below)
    np.testing.assert_allclose(held, filed, rtol=1e-12)
    assert below[-1] == pytest.approx(10.9262, abs=1e-4)

    assert published_earth_like == pytest.approx(0.2449, abs=5e-5)
    part = (np.arange(40) + 0.5) / 40
    a, mass = (
        np.asarray(e[:-1] * (e[1:] / e[:-1]) ** part[:, None])
        for e in (occurrence.a_edges_AU, occurrence.mass_edges_Mearth)
    )
    inside = earth_like(a[:, None, :, None], mass_to_radius(mass)[None, :, None], 1.0)
    got = (rate * np.asarray(inside).mean(axis=(0, 1))).sum()
    assert got == pytest.approx(published_earth_like, rel=1e-3)


DRAWN = 40_000
STAR_MASS = np.array([0.5, 1.0, 1.4])


@pytest.fixture(scope="module", params=[False, True], ids=["on their own", "stable"])
def drawn(population, request):
    """Planets of 40,000 stars of each of 0.5, 1.0 and 1.4 solar masses.

    The way they were drawn; then scaled separations [AU], masses, radii and
    which slots hold a planet, with shape (stellar mass, star, slot).
    """
    mass = jnp.repeat(jnp.asarray(STAR_MASS), DRAWN)
    stars = _stars(mass, mass**4)

    @eqx.filter_jit
    def draw(population, key):
        cumulative = population._cumulative_rates()

        def one(star):
            marks, valid, planets, too_many = population._draw_star(
                jax.random.fold_in(key, star.star_id), star, cumulative, request.param
            )
            a_scaled = marks["a_AU"] / jnp.sqrt(star.luminosity_Lsun)
            refused = too_many | (planets > valid.size)
            return (a_scaled, marks["mass"], marks["radius"], valid), refused

        return jax.lax.map(one, stars)

    planets, refused = draw(population, jax.random.key(0))
    assert not refused.any()
    return request.param, *(np.asarray(x).reshape(3, DRAWN, -1) for x in planets)


@pytest.mark.medium(reason="120,000 stars each way, to tell 0.225 from 0.245")
def test_draws_have_the_published_rates(population, drawn, published_earth_like):
    """Fails if a draw loses planets: a removal of close pairs leaves 0.187.

    The counts of each stellar mass allow four standard errors: 0.010 for the
    0.245 Earth-like planets of a star, and 0.066 or less for all 10.926, with
    another 0.5 percent for the table that stable systems are drawn with. Planets
    on their own are Poisson: their variance is their mean. In stable systems no
    two planets are too close, and their number varies less.
    """
    stable, a, mass, radius, valid = drawn
    planets = valid.sum(axis=-1)
    earths = (valid & np.asarray(earth_like(a, radius, 1.0))).sum(axis=-1)
    total = float(population.occurrence.rate.sum())
    for i in range(3):
        noise = np.sqrt(published_earth_like / DRAWN)
        assert abs(earths[i].mean() - published_earth_like) < 4 * noise
        allowed = 4 * planets[i].std() / np.sqrt(DRAWN) + 0.005 * total * stable
        assert abs(planets[i].mean() - total) < allowed
        spread = np.sqrt(2 / DRAWN + 1 / (total * DRAWN))
        if stable:
            assert planets[i].var() < 0.7 * total
        else:
            assert abs(planets[i].var() / total - 1) < 4 * spread
    too_close = 0
    for step in range(1, planets.max()):
        a_in, a_out = a[..., :-step], a[..., step:]
        pair_mass = (mass[..., :-step] + mass[..., step:]) / 332946.0
        hill = np.cbrt(pair_mass / (3 * STAR_MASS[:, None, None])) * (a_in + a_out) / 2
        both = valid[..., :-step] & valid[..., step:]
        too_close += (both & (np.abs(a_out - a_in) < 6 * hill)).sum()
    assert too_close == 0 if stable else too_close > 0


@pytest.mark.medium(reason="reads the 120,000 stars of the test above")
def test_scatter_leaves_what_was_published(drawn, published_by_radius):
    """Fails if radii of small planets scatter, masses of large ones, or some twice.

    The rates are published in radius below 10 Earth radii and in mass above. A
    planet that leaves its side would be counted twice, so none does: 10 Earth
    radii go with 71.59 Earth masses. No planet is smaller than the smallest in the
    file. Counts of the 120,000 stars allow four standard errors, and another 1
    percent for the table that stable systems are drawn with. Above 150 Earth masses
    the radius is log-normal about the mean with a width of 0.0737 in log10, cut at
    10: its distribution function is then uniform.
    """
    stable, *planets, valid = drawn
    a, mass, radius = (x[valid] for x in planets)
    stars = 3 * DRAWN

    def allowed(expected):
        return 4 * np.sqrt(expected) + 0.01 * stable * expected

    assert radius.min() > 0.4982
    np.testing.assert_array_equal(radius < 10, mass < float(radius_to_mass(10.0)))
    for a_range in ((0.06, 0.3), (0.3, 3.0), (3.0, 28.0)):
        for r_range in ((0.5, 1.4), (1.4, 3.0), (3.5, 4.5), (4.5, 7.5), (7.5, 10.0)):
            inside = (a >= a_range[0]) & (a < a_range[1])
            inside &= (radius >= r_range[0]) & (radius < r_range[1])
            expected = published_by_radius(a_range, r_range) * stars
            off = abs(inside.sum() - expected)
            assert off < allowed(expected), (a_range, r_range)
    occ, _, _, m_low, m_high = _published("NominalOcc_Mass.csv.gz")
    for low, high in ((71.595, 150.0), (150.0, 700.0), (700.0, 5000.0)):
        in_box = np.log(np.minimum(m_high, high) / np.maximum(m_low, low))
        expected = (occ * np.clip(in_box / np.log(m_high / m_low), 0, 1)).sum() * stars
        off = abs(((mass >= low) & (mass < high)).sum() - expected)
        assert off < allowed(expected), (low, high)
    giant = mass > 150
    law = stats.norm(
        np.log10(np.asarray(mass_to_radius(mass[giant]))),
        0.0737,
    )
    unit = 1 - law.sf(np.log10(radius[giant])) / law.sf(1.0)
    assert stats.kstest(unit, "uniform").pvalue > 1e-4


@pytest.mark.medium(reason="compile both ways to draw and the light of a scene")
def test_a_drawn_system_can_be_placed(population):
    """Fails if a system drawn either way keeps planets too close or has no light.

    The reads go through the scene: a stable system has only planets that
    stand, and each planet drawn on its own is there with its light, standing or
    not. Eight stars of 0.5 to 2 solar masses hold about 88 planets.
    """
    mass = jnp.linspace(0.5, 2.0, 8)
    stars = _stars(mass, mass**3.5)
    rule = BandRule.from_band(Band(500.0, 600.0), order=2)

    @eqx.filter_jit
    def draw(population, stable):
        systems = population.sample(
            jax.random.key(0), stars, 1, stable=stable, dust_free=True
        )
        systems = jax.tree.map(lambda x: x[0], systems)

        def read(system):
            placed = place(system, 120.0, -20.0, None, None)
            return placed.ra_deg, sources(placed, rule, 0.0, 0.0)

        ra_deg, light = jax.vmap(read)(systems)
        return systems.valid, population.hill_stable(systems), ra_deg, light

    for stable in (False, True):
        valid, stands, ra_deg, light = draw(population, stable)
        assert valid.sum() > 50
        assert (valid & ~stands).any() != stable
        np.testing.assert_array_equal(ra_deg, 120.0)
        np.testing.assert_array_equal(light.present[:, 1:], valid)
        np.testing.assert_array_equal((light.flux[:, 1:] > 0).all(axis=-1), valid)


@pytest.mark.medium(reason="compile both ways to draw, once for each of two tables")
def test_stable_systems_that_cannot_be_drawn_are_refused(population, monkeypatch):
    """Fails if the table is used for a star, rates or a distance it does not hold.

    Around a star of 0.3 solar masses no place is free for the lightest planets.
    The refusals come out of a compiled function, and the star is named by its
    place in the list. Planets on their own can be drawn for all of these.
    """

    def valid(population, stars, stable):
        return population.sample(
            jax.random.key(0), stars, 1, stable=stable, dust_free=True
        ).valid

    draw = eqx.filter_jit(valid)
    stars = _stars(jnp.array([1.0, 1.4, 0.3, 0.1]), jnp.ones(4))
    good = _stars(jnp.ones(4), jnp.ones(4))
    fewer = eqx.tree_at(
        lambda p: p.occurrence.rate, population, 0.99 * population.occurrence.rate
    )
    closer = eqx.tree_at(
        lambda p: p.config.mutual_hill_min, population, jnp.asarray(5.0)
    )
    unknown = eqx.tree_at(
        lambda p: p.config.mutual_hill_min, population, jnp.asarray(jnp.nan)
    )
    heavy = _stars(jnp.array([1.0, 5.0, 1.0, 1.0]), jnp.ones(4))
    for process, hosts, message in (
        (population, stars, r"Star 2 \(counted from 0\) has a mass outside 0.5 to 2"),
        (population, heavy, r"Star 1 \(counted from 0\) has a mass outside 0.5 to 2"),
        (fewer, good, "for the rates of load_occurrence_table"),
        (closer, good, "mutual_hill_min = 6 only"),
        (unknown, good, "mutual_hill_min = 6 only"),
    ):
        with pytest.raises(eqx.EquinoxRuntimeError, match=message):
            draw(process, hosts, True)
        assert draw(process, hosts, False).any()
    # A draw with more slots than candidates keeps the slots that were asked for.
    many = eqx.tree_at(
        lambda p: p.config, population, PopulationConfig(max_planets=400)
    )
    for stable in (False, True):
        shape = eqx.filter_eval_shape(valid, many, good, stable).shape
        assert shape == (1, 4, 400)
    one_cell = OccurrenceTable([[1.0]], [1.0, 2.0], [1.0, 2.0])
    small = eqx.tree_at(lambda p: p.occurrence, population, one_cell)
    with pytest.raises(ValueError, match="for the rates of load_occurrence_table"):
        draw(small, good, True)
    monkeypatch.setattr(_tables, "_CK_SCATTER_TERRAN", 0.05)
    with pytest.raises(ValueError, match="made with another scatter"):
        _stability._free_places.__wrapped__()


def test_a_short_sweep_gives_the_table():
    """Fails if the table was made by another rule than the one in use.

    2,000 stars give each chance F with an error of sqrt(F (1 - F) / 2000). Five
    of these and 0.01, for the steps of the interpolation, cover all 4,141
    values, whose neighbors are read off the same stars.
    """
    a_scaled, mass, chance = build_free_places.sweep(
        0.85, np.random.default_rng(1), stars=2000
    )
    table = _stability._free_places()
    np.testing.assert_allclose(a_scaled, table.a_scaled_AU, rtol=1e-12)
    np.testing.assert_allclose(mass, table.mass_Mearth, rtol=1e-12)
    row = int(np.argmin(np.abs(table.star_mass_Msun - 0.85)))
    known = table.chance[row].astype(float)
    error = np.sqrt(known * (1 - known) / 2000)
    assert np.all(np.abs(chance - known) < 5 * error + 0.01)


@pytest.mark.slow(reason="one row of the table takes 100,000 stars, half a minute")
def test_the_tool_gives_the_table_back():
    """Fails if a row of the table cannot be made again, bit for bit, from its seed."""
    table = _stability._free_places()
    rng = np.random.default_rng([build_free_places.SEED, 7])
    _, _, chance = build_free_places.sweep(build_free_places.STAR_MASS_MSUN[7], rng)
    np.testing.assert_array_equal(chance.astype(np.float16), table.chance[7])


def test_inclination_support_beyond_pi_is_refused():
    """A distribution that reaches past pi cannot be an inclination in radians.

    Fails if degrees are passed where radians are required.
    """
    with pytest.raises(ValueError, match="support within"):
        PopulationConfig(inclination_rad=priorities.Uniform(0.0, 5.0))


@pytest.mark.parametrize(
    ("a_AU", "radius_Rearth", "luminosity", "expected"),
    [
        (0.95, 1.0, 1.0, True),  # inner edge is inclusive
        (1.67, 1.0, 1.0, False),  # outer edge is exclusive
        (1.2, 1.4, 1.0, False),  # upper radius edge is exclusive
        (1.0, 0.79, 1.0, False),  # below 0.8 / sqrt(a) at a = 1
        (0.5, 1.0, 0.25, True),  # scaled by sqrt(L): a / sqrt(L) = 1
    ],
)
def test_earth_like_box_edges(a_AU, radius_Rearth, luminosity, expected):
    """The exoEarth-candidate box has the edges of get_earth_like_planet_indices.

    Fails if an edge flips inclusivity or the luminosity scaling is dropped.
    """
    assert bool(earth_like(a_AU, radius_Rearth, luminosity)) is expected


def test_planet_types_carry_their_albedo(tables):
    """The albedo table carries the named spectra.

    Fails if the albedo table and the type list are misaligned (Jupiter's albedo
    at 1000 nm is 0.108).
    """
    _, types = tables
    with np.load(build_albedo_table.OUT) as table:
        np.testing.assert_array_equal(table["wavelength_nm"], np.arange(301, 2000))
        assert np.all((table["albedo"] >= 0) & (table["albedo"] <= 1))
    compiled = eqx.filter_jit(types.geometric_albedo)
    for edge, beyond, end in ((301.0, 300.99995, 0), (1999.0, 1999.0001, -1)):
        assert types.geometric_albedo(3, edge) == types.albedo[3, end]
        assert compiled(3, jnp.asarray(beyond)) == types.albedo[3, end]
    for read, wave in ((types.geometric_albedo, 2500.0), (compiled, 300.0)):
        with pytest.raises(eqx.EquinoxRuntimeError, match="from 301 to 1999 nm"):
            read(3, jnp.asarray(wave))
    jupiter = types.names.index("Jupiter")
    assert float(types.geometric_albedo(jupiter, 1000.0)) == pytest.approx(
        0.1077, rel=1e-3
    )
    with pytest.raises(IndexError, match="type_index"):  # it read the last type
        types.geometric_albedo(len(types.names), 1000.0)
    with pytest.raises(ValueError, match="a single wavelength"):
        types.geometric_albedo(jnp.arange(2), jnp.array([1000.0]))
    with pytest.raises(ValueError, match=r"a_edges_AU .* increasing"):
        OccurrenceTable([[1.0]], [2.0, 1.0], [1.0, 2.0])


def test_albedo_build_refuses_short_source(tmp_path, monkeypatch):
    """Fails if a shorter source is silently extrapolated into the shipped grid."""
    (tmp_path / "albedo_list.csv").write_text("Files\nshort\n")
    spectra = tmp_path / "geometric_albedo_files"
    spectra.mkdir()
    (spectra / "short.txt").write_text("0.3 0.1\n0.5 0.2\n1.0 0.1\n1.9 0.2\n")
    monkeypatch.setattr(build_albedo_table, "OUT", tmp_path / "table.npz")
    with pytest.raises(ValueError, match="above the interpolation range"):
        build_albedo_table.main(tmp_path)


def test_mean_relation_and_its_scatter():
    """Fails if the relation of Chen and Kipping (2017) or its widths are misread.

    Table 1 of the paper: 1.008 Earth radii at one Earth mass; exponents 0.279, 0.589
    and -0.044 up to 2.04 and 131.6 Earth masses and above; intrinsic scatter 0.0403,
    0.146 and 0.0737 in log10(R). The radii here follow by hand to 5 digits. At a
    fixed radius the scatter is a factor of 1.39 in the mass of a rocky planet,
    10**(0.0403/0.279), and of 1.77 in that of a Neptune, 10**(0.146/0.589).
    """
    mass = jnp.array([0.1, 1.0, 2.04, 10.0, 131.6, 1000.0])
    radius = [0.53023, 1.00800, 1.22984, 3.13672, 14.3125, 13.0907]
    np.testing.assert_allclose(mass_to_radius(mass), radius, rtol=1e-5)
    np.testing.assert_allclose(
        radius_to_mass(jnp.array(radius[:5])), mass[:5], rtol=4e-5
    )
    widths = _tables._radius_scatter_width(np, np.array([1.0, 10.0, 300.0]))
    np.testing.assert_allclose(
        10 ** (widths / np.log(10)), [1.0972, 1.3996, 1.1850], rtol=1e-4
    )
    widths = _tables._mass_scatter_width(np, np.array([1.0, 10.0]))
    np.testing.assert_allclose(np.exp(widths), [1.3946, 1.7696], rtol=1e-4)


def test_mass_radius_inverse():
    """Fails if the two directions of the mean relation do not undo each other.

    Twelve relative roundings cover the two power-law evaluations, their
    scale factors and the inverse exponent (at most 1/0.279).
    """
    radius = np.linspace(0.5, 9.0, 30)
    radius_jax = jnp.asarray(radius)
    tol = float(roundoff(1.0, n_ops=12, dtype=radius_jax.dtype))
    np.testing.assert_allclose(
        mass_to_radius(radius_to_mass(radius)),
        radius,
        rtol=tol,
    )
    mass_jax = jax.jit(jax.vmap(radius_to_mass))(radius_jax)
    assert isinstance(radius_to_mass(radius_jax), jax.Array)
    np.testing.assert_allclose(
        mass_jax,
        radius_to_mass(radius),
        rtol=tol,
    )
    np.testing.assert_allclose(
        jax.jit(mass_to_radius)(mass_jax),
        radius,
        rtol=tol,
    )


def test_mass_radius_traces_and_branch_derivatives():
    """Fails if tracing enters NumPy or an inactive Jovian power poisons AD.

    Round trips allow 16 float64 eps (power-law rounding); central differences
    use h=1e-5*x away from kinks and allow 1e-8 relative truncation error.
    At the two genuine slope discontinuities only finite one-sided AD is
    defined.
    """
    mass = jnp.geomspace(0.01, 131.6, 100)
    np.testing.assert_allclose(
        radius_to_mass(mass_to_radius(mass)), mass, rtol=16 * np.finfo(float).eps
    )
    for fn, breaks in (
        (mass_to_radius, [2.04, 131.6]),
        (radius_to_mass, [float(mass_to_radius(2.04))]),
    ):
        points = jnp.asarray([b * factor for b in breaks for factor in (0.99, 1, 1.01)])
        derivative = jax.jit(jax.vmap(jax.grad(fn)))(points)
        assert np.isfinite(derivative).all()
        smooth = np.asarray(points)[np.arange(points.size) % 3 != 1]
        step = smooth * 1e-5
        difference = (fn(smooth + step) - fn(smooth - step)) / (2 * step)
        np.testing.assert_allclose(
            np.asarray(derivative)[np.arange(points.size) % 3 != 1],
            difference,
            rtol=1e-8,
        )


def test_compiled_mass_radius_round_trip_at_breaks():
    """Fails if the compiled round trip at regime breaks loses bits or gradients."""
    values = jnp.array([0.1, 2.04, 10.0, 131.6], dtype=jnp.float64)
    result = jax.jit(jax.vmap(lambda x: radius_to_mass(mass_to_radius(x))))(values)
    assert result.dtype == jnp.float64
    assert np.isfinite(jax.jit(jax.vmap(jax.grad(radius_to_mass)))(values)).all()
    np.testing.assert_allclose(result, values, rtol=16 * np.finfo(np.float64).eps)
