"""Stable systems have the rates of the ExoVista planet generator.

Both draw the same star list: 50 ExoVista worlds against 200 worlds of the draw,
2000 and 8000 star-draws. Every comparison is a two-sample test at a fixed seed with
a failure threshold of p < 1e-3, so a pass means no difference is visible at that
sample size, not that the two are identical. The ExoVista generator needs the
`exovista` package, which is not on PyPI; the module is skipped where it is absent.

The generator draws planets again on other stars until the sample holds a fixed
number of them, so the number per star spreads less there than here, where one star
knows nothing of another. That is not compared. It has no scatter between mass and
radius either, so planets are compared by the one of the two that was published.
"""

import contextlib
import importlib.util
import io
import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from hwoutils.epoch import Epoch
from scipy import stats

from skyscapes.population import (
    HostStars,
    OccurrencePopulation,
    PopulationConfig,
    earth_like,
    load_occurrence_table,
    load_planet_types,
    radius_to_mass,
)
from skyscapes.scene import FlatStar

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        importlib.util.find_spec("exovista") is None,
        reason="the exovista package is not installed",
    ),
]

N_STARS, N_EXOVISTA, N_DRAW, P_MIN = 40, 50, 200, 1e-3
LUMINOSITY = np.linspace(0.25, 1.6, N_STARS)
MASS = 0.6 + 0.4 * LUMINOSITY**0.25


def _two_sample_chi2(a, b, min_count=20):
    """Two-sample chi-square p-value on counts, merging bins below `min_count`."""
    merged_a, merged_b, acc_a, acc_b = [], [], 0, 0
    for x, y in zip(a, b, strict=True):
        acc_a, acc_b = acc_a + x, acc_b + y
        if acc_a + acc_b >= min_count:
            merged_a.append(acc_a)
            merged_b.append(acc_b)
            acc_a = acc_b = 0
    merged_a[-1] += acc_a
    merged_b[-1] += acc_b
    a, b = np.array(merged_a, float), np.array(merged_b, float)
    k = np.sqrt(b.sum() / a.sum())
    chi2 = ((a * k - b / k) ** 2 / (a + b)).sum()
    return stats.chi2.sf(chi2, len(a) - 1)


@pytest.fixture(scope="module")
def exovista_worlds():
    from exovista import Settings, generate_planets
    from exovista.constants import pllabel

    names = list(load_planet_types().names)
    planets, types = [], []
    for w in range(N_EXOVISTA):
        stars = pd.DataFrame({"Lstar": LUMINOSITY, "mass": MASS})
        settings = Settings.Settings(seed=500 + w)
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            # the generator assigns through a chained pandas indexer
            warnings.simplefilter("ignore")
            pl, albedos = generate_planets(stars, settings, usebins=True)
        type_index = np.full(pl.shape[:2], -1)
        for i, row in enumerate(albedos):
            for j, name in enumerate(row):
                type_index[i, j] = names.index(name)
        planets.append(pl)
        types.append(type_index)
    cols = {name: pllabel.index(name) for name in pllabel}
    return np.array(planets), np.array(types), cols


@pytest.fixture(scope="module")
def drawn():
    """Stable systems of the same stars: marks and which slots hold a planet."""
    process = OccurrencePopulation(
        load_occurrence_table(), load_planet_types(), PopulationConfig(), Epoch()
    )
    ones = jnp.ones(N_STARS * N_DRAW)
    stars = HostStars(
        jnp.arange(ones.size),
        jnp.tile(MASS, N_DRAW),
        jnp.tile(LUMINOSITY, N_DRAW),
        10 * ones,
        FlatStar(ones, 0 * ones),
    )

    @eqx.filter_jit
    def draw(process, key):
        cumulative = process._cumulative_rates()

        def one(star):
            key_star = jax.random.fold_in(key, star.star_id)
            marks, valid, *_ = process._draw_star(key_star, star, cumulative, True)
            a_scaled = marks["a_AU"] / jnp.sqrt(star.luminosity_Lsun)
            return dict(marks, a_scaled=a_scaled), valid

        return jax.lax.map(one, stars)

    marks, valid = draw(process, jax.random.key(0))
    return jax.tree.map(np.asarray, marks), np.asarray(valid)


def _exovista_arrays(exovista_worlds):
    planets, types, cols = exovista_worlds
    present = planets[..., cols["R"]] > 0
    a_scaled = planets[..., cols["a"]] / np.sqrt(LUMINOSITY)[None, :, None]
    return {
        "present": present,
        "a_scaled": a_scaled[present],
        "mass": planets[..., cols["M"]][present],
        "radius": planets[..., cols["R"]][present],
        "type": types[present],
        "class1": np.asarray(
            earth_like(
                planets[..., cols["a"]],
                planets[..., cols["R"]],
                LUMINOSITY[None, :, None],
            )
        )
        & present,
    }


# Planets of these sizes are counted once in both codes. ExoVista fills its table in
# radius from the one in mass and the other way round, with a narrower scatter, also on
# the side that the table holds already. That counts planets near 10 Earth radii twice.
SMALLER_THAN, HEAVIER_THAN = 7.5, 150.0  # Earth radii, Earth masses


def test_grid_equals_the_exovista_occurrence_grid():
    """Fails if a published rate is read into another cell than in ExoVista.

    Planets per star in five ranges of separation, for four ranges of radius and three
    of mass, away from 10 Earth radii. ExoVista puts a spline through the tables, and
    the two agree to 1 percent, also beside the fall of the rates at 3.4 radii.
    """
    from exovista.generate_planets import load_occurrence_rates

    theirs, their_mass, _, their_a, *_ = load_occurrence_rates(usebins=True)
    table = load_occurrence_table()
    split = np.asarray(radius_to_mass(jnp.array([0.5, 1.0, 1.75, 3.0, SMALLER_THAN])))
    a_edges = np.array([0.0601, 0.2, 0.7, 2.0, 7.0, 29.9])

    def boxes(rate, a_cells, mass_cells, mass_edges):
        def share(cells, edges):
            cells, edges = np.log(np.asarray(cells)), np.log(edges)
            upper = np.minimum(cells[1:, None], edges[None, 1:])
            lower = np.maximum(cells[:-1, None], edges[None, :-1])
            return np.clip(upper - lower, 0, None) / np.diff(cells)[:, None]

        return (
            share(a_cells, a_edges).T @ np.asarray(rate) @ share(mass_cells, mass_edges)
        )

    for mass_edges in (split, np.array([HEAVIER_THAN, 400.0, 1200.0, 4000.0])):
        np.testing.assert_allclose(
            boxes(table.rate, table.a_edges_AU, table.mass_edges_Mearth, mass_edges),
            boxes(theirs, their_a, their_mass, mass_edges),
            rtol=0.01,
        )


def test_rates_match_the_exovista_generator(exovista_worlds, drawn):
    """Fails if stable systems lose or gain planets of some separation or size.

    Separations, sizes, planets per box, types and Earth-like planets per star of 2000
    ExoVista and 8000 star-draws of the generator, for planets that both codes count
    once; failure is p < 1e-3.
    """
    ev = _exovista_arrays(exovista_worlds)
    marks, valid = drawn
    mine = {name: x[valid] for name, x in marks.items()}
    for size, edges, there, here in (
        (
            "radius",
            [0.4, 1.0, 1.75, 3.5, 6.0, SMALLER_THAN],
            ev["radius"] < SMALLER_THAN,
            mine["radius"] < SMALLER_THAN,
        ),
        (
            "mass",
            [HEAVIER_THAN, 400.0, 1200.0, 5000.0],
            ev["mass"] > HEAVIER_THAN,
            mine["mass"] > HEAVIER_THAN,
        ),
    ):
        for name in ("a_scaled", size):
            test = stats.ks_2samp(np.log(ev[name][there]), np.log(mine[name][here]))
            assert test.pvalue > P_MIN, (size, name)
        boxes = [
            np.histogram2d(
                x["a_scaled"][k], x[size][k], [[0, 0.3, 1, 3, 10, 40], edges]
            )
            for x, k in ((ev, there), (mine, here))
        ]
        assert _two_sample_chi2(*(box[0].ravel() for box in boxes)) > P_MIN, size
        assert abs(there.sum() / N_EXOVISTA / N_STARS - here.sum() / valid.shape[0]) < (
            4 * np.sqrt(there.sum()) / N_EXOVISTA / N_STARS
        )
    small = ev["radius"] < SMALLER_THAN, mine["radius"] < SMALLER_THAN
    types = [
        np.bincount(t[k], minlength=15)
        for t, k in zip((ev["type"], mine["type_index"]), small, strict=True)
    ]
    assert _two_sample_chi2(*types) > P_MIN

    ev_class1 = ev["class1"].sum(2).ravel()
    my_class1 = np.asarray(earth_like(marks["a_scaled"], marks["radius"], 1.0)) & valid
    my_class1 = my_class1.sum(1)
    sigma = np.sqrt(ev_class1.var() / ev_class1.size + my_class1.var() / my_class1.size)
    assert abs(ev_class1.mean() - my_class1.mean()) < 4.0 * sigma
