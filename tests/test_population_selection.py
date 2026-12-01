"""Forced-count selection in the population draw: the full sort's set and ties."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import skyscapes.population._draw as draw_module
from skyscapes.population import (
    draw_population,
    load_occurrence_table,
    load_planet_types,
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
    slow = draw_population(*args)
    for a, b in zip(
        jax.tree.leaves(eqx.filter(fast, eqx.is_array)),
        jax.tree.leaves(eqx.filter(slow, eqx.is_array)),
        strict=True,
    ):
        assert a.dtype == b.dtype and np.array_equal(np.asarray(a), np.asarray(b))
