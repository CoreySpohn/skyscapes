"""Forced-count selection in the population draw: the full sort's set and ties."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testbudget import compiles

import skyscapes.population._draw as draw_module
from skyscapes.population import (
    PlanetTypes,
    PopulationConfig,
    draw_population,
    load_occurrence_table,
    load_planet_types,
    occurrence_table_from_grid,
)
from skyscapes.population._draw import _first_in_bin

BIG = 99.0


def _reference(sort_key, per_bin_count, n_take, bin_entry):
    """The full stable sort: rank is the global position less the bin start."""
    first = jnp.cumsum(per_bin_count) - per_bin_count
    order = jnp.argsort(sort_key.ravel())
    position = (
        jnp.zeros(sort_key.size, dtype=sort_key.dtype)
        .at[order]
        .set(jnp.arange(sort_key.size, dtype=sort_key.dtype))
    )
    return (position.reshape(sort_key.shape) - first[bin_entry]) < n_take[bin_entry]


def _scene(seed, levels, n_cells=24, n_stars=40, cells_per_bin=6):
    """Keys of ``n_cells`` cells in bins of ``cells_per_bin``, on ``levels`` values."""
    rng = np.random.default_rng(seed)
    n_bins = n_cells // cells_per_bin
    bin_id = np.arange(n_cells) % n_bins
    frac = rng.integers(0, levels, (n_cells, n_stars)) / (2.0 * levels)
    real = rng.random((n_cells, n_stars)) < 0.7
    key = np.where(real, bin_id[:, None] + frac, BIG).astype(np.float32)
    bin_entry = np.broadcast_to(bin_id[:, None], key.shape)
    counts = np.bincount(bin_entry[real], minlength=n_bins).astype(np.float32)
    return jnp.asarray(key), jnp.asarray(counts), jnp.asarray(bin_entry), n_bins


@pytest.mark.parametrize("levels", [2, 5, 1000])
@pytest.mark.parametrize("n_max", [0, 3, 12, 40, 400])
def test_selection_matches_the_stable_full_sort_with_ties(levels, n_max):
    """Few key levels make most keys tie; the selected set must equal the full sort's.

    ``n_max`` walks the ladder: 3 stays at the first offer size, 12 and 40 need the
    larger ones (a cell then holds most of a bin's smallest keys), 400 reaches the
    full-sort fallback. A different tie order (for example highest star first) picks
    different entries here and fails.
    """
    for seed in range(4):
        key, counts, bin_entry, n_bins = _scene(seed, levels)
        n_take = jnp.asarray(
            np.random.default_rng(seed + 10).integers(0, n_max + 1, n_bins),
            dtype=jnp.float32,
        )
        got = jax.jit(_first_in_bin)(key, counts, n_take, bin_entry, BIG)
        want = _reference(key, counts, n_take, bin_entry)
        valid = key < BIG
        assert np.array_equal(np.asarray(got & valid), np.asarray(want & valid))


@pytest.mark.parametrize("rung", draw_module._OFFER_STEPS)
@pytest.mark.parametrize("held", ["below", "exactly"])
def test_one_cell_holding_a_rung_of_offers_moves_to_the_next_rung(
    rung, held, monkeypatch
):
    """A cell with all ``k`` offers selected may hide more entries: go to the next rung.

    One cell holds the ``n_take`` smallest keys of the bin. With ``n_take = k - 1``
    the ``k`` offers are exact and no further rung is tried; with ``n_take = k``
    the last offer is selected, so the next rung (or the full sort after the
    last) must run. Run eagerly so only the taken branch of each condition
    executes and the rungs tried can be recorded.
    """
    n_cells, n_stars = 3, 100
    n_take = rung - 1 if held == "below" else rung
    rng = np.random.default_rng(rung)
    frac = 0.25 + 0.25 * rng.random((n_cells, n_stars))
    frac[0, :] = 0.25 * np.arange(n_stars) / n_stars  # cell 0 holds the smallest keys
    key = jnp.asarray(frac, dtype=jnp.float32)
    bin_entry = jnp.zeros((n_cells, n_stars), dtype=jnp.int32)
    counts = jnp.asarray([float(n_cells * n_stars)], dtype=jnp.float32)
    take = jnp.asarray([float(n_take)], dtype=jnp.float32)

    tried, sorted_in_full = [], []
    real_top_k, real_full = jax.lax.top_k, draw_module._first_in_bin_full
    monkeypatch.setattr(
        jax.lax, "top_k", lambda x, k: (tried.append(k), real_top_k(x, k))[1]
    )
    monkeypatch.setattr(
        draw_module,
        "_first_in_bin_full",
        lambda *a: (sorted_in_full.append(True), real_full(*a))[1],
    )
    with jax.disable_jit():
        got = draw_module._first_in_bin_ladder(key, counts, take, bin_entry, BIG)

    steps = draw_module._OFFER_STEPS
    stop = next((k for k in steps if k > n_take), None)
    assert tried == [k for k in steps if stop is None or k <= stop]
    assert bool(sorted_in_full) == (stop is None)
    assert np.array_equal(
        np.asarray(got), np.asarray(_reference(key, counts, take, bin_entry))
    )
    assert int(np.asarray(got).sum()) == n_take


def test_selection_under_vmap_matches_the_full_sort_with_ties():
    """The batched selection (a plain full sort) equals the reference per world."""
    scenes = [_scene(seed, 5) for seed in range(3)]
    key = jnp.stack([s[0] for s in scenes])
    counts = jnp.stack([s[1] for s in scenes])
    bin_entry = scenes[0][2]
    n_take = jnp.asarray([[2.0, 5.0, 0.0, 9.0], [30.0, 1.0, 4.0, 4.0], [0.0] * 4])
    got = jax.jit(jax.vmap(_first_in_bin, in_axes=(0, 0, 0, None, None)))(
        key, counts, n_take, bin_entry, BIG
    )
    for i in range(3):
        want = _reference(key[i], counts[i], n_take[i], bin_entry)
        valid = key[i] < BIG
        assert np.array_equal(np.asarray(got[i] & valid), np.asarray(want & valid))


def test_ties_are_taken_in_flat_index_order():
    """Equal keys are taken lowest cell first, then lowest star, like a stable sort."""
    # one bin over two cells; the two smallest keys (0.0) are tied three ways
    key = jnp.asarray(
        [[0.25, 0.0, 0.25, 0.0, 0.5], [0.0, 0.5, 0.25, 0.25, 0.5]], dtype=jnp.float32
    )
    bin_entry = jnp.zeros((2, 5), dtype=jnp.int32)
    counts = jnp.asarray([10.0], dtype=jnp.float32)
    pick = lambda n: np.asarray(  # noqa: E731
        _first_in_bin(key, counts, jnp.asarray([n], dtype=jnp.float32), bin_entry, BIG)
    )
    two = pick(2.0)
    assert two.sum() == 2 and two[0, 1] and two[0, 3] and not two[1, 0]
    three = pick(3.0)
    assert three.sum() == 3 and three[1, 0]
    # n = 4 reaches the 0.25 ties: lowest flat index first (cell 0 star 0)
    four = pick(4.0)
    assert four.sum() == 4 and four[0, 0] and not four[0, 2]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_draw_matches_full_sort_reference_bitwise(seed, monkeypatch):
    """A drawn population is unchanged, field for field, by the faster selection."""
    occurrence, types = load_occurrence_table(), load_planet_types()
    luminosity = jnp.linspace(0.3, 1.4, 20)
    mass = 0.6 + 0.4 * luminosity**0.25
    args = (jax.random.key(seed), occurrence, types, luminosity, mass)
    fast = draw_population(*args)

    def full_only(sort_key, per_bin_count, n_take, bin_entry, big):
        return _reference(sort_key, per_bin_count, n_take, bin_entry)

    monkeypatch.setattr(draw_module, "_first_in_bin", full_only)
    # The module-level program is cached on its arguments, not on the patched global,
    # so trace the same body again under a fresh jit.
    slow = eqx.filter_jit(draw_module._draw_population.__wrapped__)(*args, None)
    for a, b in zip(
        jax.tree.leaves(eqx.filter(fast, eqx.is_array)),
        jax.tree.leaves(eqx.filter(slow, eqx.is_array)),
        strict=True,
    ):
        assert a.dtype == b.dtype and np.array_equal(np.asarray(a), np.asarray(b))


def test_second_eager_draw_compiles_nothing():
    """Fails if an eager draw rebuilds its jitted closures and recompiles per call.

    Called eagerly, the draw used to build fresh while-loop closures every call
    (0.3 to 0.5 s each). The first call warms the program; a second call with a
    new key and new star values of the same shape must compile and load nothing.
    """
    compiles.install()
    occurrence, types = load_occurrence_table(), load_planet_types()
    luminosity = jnp.linspace(0.3, 1.4, 12)
    mass = 0.6 + 0.4 * luminosity**0.25
    jax.block_until_ready(
        draw_population(jax.random.key(0), occurrence, types, luminosity, mass)
    )
    # Build the second call's inputs first: their own eager ops compile too.
    key, scaled = jax.random.key(1), jax.block_until_ready(luminosity * 1.1)
    before = compiles.compile_count() + compiles.cache_hit_count()
    jax.block_until_ready(draw_population(key, occurrence, types, scaled, mass))
    assert compiles.compile_count() + compiles.cache_hit_count() == before


def test_type_is_independent_of_orbit_size():
    """Fails if type and semimajor axis consume the same random key.

    A log-uniform orbit on [1, 4] AU is equally likely on either side of
    2 AU. Both types are eligible everywhere. Each joint cell has probability
    1/4, so allow five binomial standard deviations in 256 independent worlds.
    """
    table = occurrence_table_from_grid([[1.0]], [1.0, 4.0], [1.0, 2.0], [[0]])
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
    config = PopulationConfig(max_planets=1, inclination_rad=None)

    def draw(key):
        world = draw_population(key, table, types, jnp.ones(1), jnp.ones(1), config)
        return 2 * (world.a_AU[0, 0] >= 2) + world.type_index[0, 0]

    keys = jax.random.split(jax.random.key(0), 256)
    counts = np.bincount(jax.jit(jax.vmap(draw))(keys), minlength=4)
    np.testing.assert_allclose(counts, 64, atol=5 * np.sqrt(64 * 0.75), rtol=0)
