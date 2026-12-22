"""Planet population draw: stability, fixed total, determinism, sky elements, tables."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import priorities
import pytest
from hwoutils.numerics import roundoff

from skyscapes.population import (
    PopulationConfig,
    draw_population,
    earth_like,
    load_occurrence_table,
    load_planet_types,
    mass_to_radius,
    radius_to_mass,
    sky_elements,
)
from skyscapes.population._tables import _read_gz_csv

N_STARS = 8
LUMINOSITY = jnp.linspace(0.3, 1.4, N_STARS)
MASS = 0.6 + 0.4 * LUMINOSITY**0.25


@pytest.fixture(scope="module")
def tables():
    return load_occurrence_table(), load_planet_types()


@pytest.fixture(scope="module")
def draw(tables):
    """Compiled draw for the module's one program: eight stars, default config."""
    occurrence, types = tables
    run = eqx.filter_jit(draw_population)
    return lambda seed, config=None: run(
        jax.random.key(seed), occurrence, types, LUMINOSITY, MASS, config
    )


@pytest.fixture(scope="module")
def world(draw):
    return draw(0)


def test_planets_are_hill_stable_sorted_and_zero_when_absent(world):
    """Every neighboring pair is at least 6 mutual Hill radii apart and sorted by a.

    Fails if the stability pass is skipped or compares the wrong neighbors, if the
    slots are not sorted by semi-major axis, or if an absent slot keeps values.
    """
    present = np.asarray(world.present)
    a, m = np.asarray(world.a_AU), np.asarray(world.mass_Mearth)
    for s in range(N_STARS):
        n = present[s].sum()
        assert present[s, :n].all() and not present[s, n:].any()
        assert np.all(np.diff(a[s, :n]) > 0.0)
        three_ms = 3.0 * float(MASS[s]) * 333000.0
        hill = (
            2.0
            * (a[s, 1:n] - a[s, : n - 1])
            / (a[s, 1:n] + a[s, : n - 1])
            * (three_ms / (m[s, 1:n] + m[s, : n - 1])) ** (1.0 / 3.0)
        )
        assert np.all(hill >= 6.0)
    for name in ("a_AU", "mass_Mearth", "radius_Rearth", "inc_deg"):
        assert np.all(np.asarray(getattr(world, name))[~present] == 0.0)


def test_sample_total_is_the_binned_expectation(tables, world):
    """The stable planets of the sample match sum of round(rate * n_stars) per bin.

    The count lands within 5 percent: the bin adjustment can switch on an entry that
    is already a hit. Fails if the refill pass stops short (the count then falls to
    the first-pass survivors, 30 percent or more below) or a bin's count is not forced.
    """
    occurrence, _ = tables
    rate, bins = (
        np.asarray(occurrence.rate).ravel(),
        np.asarray(occurrence.bin_id).ravel(),
    )
    per_bin = np.bincount(bins[bins >= 0], weights=rate[bins >= 0])
    target = np.round(per_bin * N_STARS).sum()
    assert abs(int(world.present.sum()) - target) <= 0.05 * target


def test_draw_is_deterministic_in_the_key(draw, world):
    """The same key gives the same world and another key a different one.

    Fails if the draw reads global random state or ignores the key.
    """
    again, other = draw(0), draw(1)
    assert np.array_equal(np.asarray(again.a_AU), np.asarray(world.a_AU))
    assert not np.array_equal(np.asarray(other.a_AU), np.asarray(world.a_AU))


def test_inclination_support_beyond_pi_is_refused():
    """A distribution that reaches past pi cannot be an inclination in radians.

    Fails if degrees are passed where radians are required.
    """
    with pytest.raises(ValueError, match="support within"):
        PopulationConfig(inclination_rad=priorities.Uniform(0.0, 5.0))


def test_orbit_ranges_follow_the_config(draw):
    """Eccentricity and inclination fall inside the configured uniform ranges.

    Fails if the config bounds are swapped, ignored or applied in the wrong units.
    """
    config = PopulationConfig(
        eccentricity=priorities.Uniform(0.1, 0.2),
        inclination_rad=priorities.Uniform(np.deg2rad(1.0), np.deg2rad(3.0)),
    )
    p = draw(0, config)
    present = np.asarray(p.present)
    e, inc = np.asarray(p.e)[present], np.asarray(p.inc_deg)[present]
    assert e.min() >= 0.1 and e.max() <= 0.2
    assert inc.min() >= 1.0 and inc.max() <= 3.0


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


def test_sky_elements_match_orbit_geometry(world):
    """Sky elements obey Kepler's third law and the midplane and eccentricity limits.

    A massless 1 AU planet around a solar-mass star has a one-year period; a coplanar
    planet's sky inclination has the cosine of the midplane inclination; an input
    eccentricity is returned. Fails if a unit or rotation in the chain is wrong.

    Thirty-two unit-scale roundings cover the perifocal rotation, angular
    momentum and eccentricity vectors, their norms and direction cosine.
    """
    present = world.present
    base = eqx.tree_at(
        lambda p: (p.a_AU, p.mass_Mearth, p.inc_deg, p.e),
        world,
        (
            jnp.where(present, 1.0, 0.0),
            jnp.zeros_like(world.mass_Mearth),
            jnp.zeros_like(world.inc_deg),
            jnp.full_like(world.e, 0.25),
        ),
    )
    sky = sky_elements(base, jnp.ones(N_STARS))
    p = np.asarray(present)
    np.testing.assert_allclose(np.asarray(sky.period_d)[p], 365.2564, rtol=2e-5)
    atol = float(roundoff(1.0, n_ops=32, dtype=sky.e.dtype))
    np.testing.assert_allclose(
        np.asarray(sky.e)[p],
        0.25,
        rtol=0,
        atol=atol,
    )
    cos_i = np.abs(np.cos(np.asarray(sky.i_rad)))
    cos_mid = np.abs(np.cos(np.radians(np.asarray(world.midplane_inc_deg))))
    np.testing.assert_allclose(
        cos_i[p],
        np.broadcast_to(cos_mid[:, None], p.shape)[p],
        rtol=0,
        atol=atol,
    )


def test_planet_types_cover_every_drawn_planet_and_albedo_is_tabulated(tables, world):
    """Present planets get a type index and the albedo table carries the named spectra.

    Fails if the albedo table and the type list are misaligned (Jupiter's albedo
    at 1000 nm is 0.108) or a planet falls outside every type range.
    """
    _, types = tables
    assert np.all(np.asarray(types.albedo) >= 0.0)
    index = np.asarray(world.type_index)[np.asarray(world.present)]
    assert index.min() >= 0 and index.max() < len(types.names)
    jupiter = types.names.index("Jupiter")
    assert float(types.geometric_albedo(jupiter, 1000.0)) == pytest.approx(
        0.1077, rel=1e-3
    )


def _between(count, low, high, start, stop):
    """Planets per star between two sizes, each bin even in the logarithm."""
    low, high = np.log(low), np.log(high)
    shared = np.minimum(high, np.log(stop)) - np.maximum(low, np.log(start))
    return np.sum(count * np.clip(shared, 0.0, None) / (high - low))


def test_grid_holds_the_planets_of_the_published_tables(tables):
    """Small planets are as common as in the radius table, giants as in the mass table.

    Fails if planets near 10 Earth radii are counted from both tables: that makes 0.164
    per star from 75 to 150 Earth masses, where the mass table has 0.084.
    """
    occurrence, _ = tables
    edge = np.asarray(occurrence.mass_edges_Mearth, dtype=float)
    rate = np.asarray(occurrence.rate, dtype=float).sum(axis=0)
    radius, mass = (_read_gz_csv(f"NominalOcc_{k}.csv.gz") for k in ("Radius", "Mass"))
    small = radius["Occ"], radius["R_min"], radius["R_max"]
    giant = mass["Occ"], mass["M_min"], mass["M_max"]
    border = float(radius_to_mass(10.0))
    for start, stop in ((75.0, 150.0), (150.0, 1000.0), (1000.0, edge[-1])):
        grid = _between(rate, edge[:-1], edge[1:], start, stop)
        assert grid == pytest.approx(_between(*giant, start, stop), rel=2e-3)
    for start, stop in ((2.0, 4.0), (4.0, 8.0), (8.0, 9.8)):
        grid = _between(rate, edge[:-1], edge[1:], *radius_to_mass([start, stop]))
        assert grid == pytest.approx(_between(*small, start, stop), rel=2e-3)
    total = _between(*small, 0.1, 10.0) + _between(*giant, border, edge[-1])
    assert occurrence.total_rate == pytest.approx(total, rel=1e-3)


def test_occurrence_grid_bins_and_mass_radius_inverse(tables):
    """The grid has 25 planet bins; the radius law inverts.

    Fails if the table build loses a planet bin or the radius edges drift.

    Twelve relative roundings cover the two power-law evaluations, their
    scale factors and the inverse exponent (at most 1/0.279).
    """
    occurrence, _ = tables
    assert occurrence.n_bins == 25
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


@pytest.mark.float64_only(reason="finite-difference mass-radius derivatives")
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


@pytest.mark.float32_only(reason="float32 mass-radius trace and round-trip coverage")
def test_mass_radius_float32_round_trip():
    """Fails if float32 round trips widen, drift beyond 16 eps, or lose gradients."""
    values = jnp.array([0.1, 2.04, 10.0, 131.6], dtype=jnp.float32)
    result = jax.jit(jax.vmap(lambda x: radius_to_mass(mass_to_radius(x))))(values)
    assert result.dtype == jnp.float32
    assert np.isfinite(jax.jit(jax.vmap(jax.grad(radius_to_mass)))(values)).all()
    np.testing.assert_allclose(result, values, rtol=16 * np.finfo(np.float32).eps)
