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
    _tables,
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
            marks, valid, _ = process._draw_star(key_star, star, cumulative, True)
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


def _exovista_radius_scatter_width(np, m_vec_p):
    """ExoVista's radius scatter width: linear mass against log thresholds."""
    breaks = _tables._M_BREAK_1, _tables._M_BREAK_2
    return np.where(
        m_vec_p <= np.log(breaks[0]),
        np.log(_tables._CK_SCATTER_TERRAN),
        np.where(
            m_vec_p <= np.log(breaks[1]),
            np.log(_tables._CK_SCATTER_NEPTUNIAN),
            np.log(_tables._CK_SCATTER_JOVIAN),
        ),
    )


def test_grid_equals_the_exovista_occurrence_grid(monkeypatch):
    """The vendored tables rebuild ExoVista's occurrence grid cell for cell.

    The table build compares log masses to choose the radius scatter width, where
    ExoVista compares linear masses; the build is run with ExoVista's comparison
    to check that everything else matches, and the shipped grid is checked to
    differ from it for giant planets.

    Fails if the table build departs from the generator's convolution or bin edges.
    Basis: floating-point. The two builds convolve in a different order, which
    moves the float64 rate by up to 66 float64 epsilons (measured), so the rate
    allows 256 float64 epsilons relative and the same of the grid peak absolute
    (the near-empty tail cells). The bin edges differ by up to 8 float64 epsilons
    (measured) and allow 32. The tables are stored at the model precision, so each
    comparison also allows one epsilon of the stored dtype.
    """
    from exovista.generate_planets import load_occurrence_rates

    rate, m_edge, _, a_edge, *_ = load_occurrence_rates(usebins=True)
    monkeypatch.setattr(
        _tables, "_radius_scatter_width", _exovista_radius_scatter_width
    )
    stored, built_m_edge, built_a_edge = _tables._build_grid()
    monkeypatch.undo()
    build = 256 * float(np.finfo(np.float64).eps)
    np.testing.assert_allclose(
        stored,
        rate,
        rtol=float(np.finfo(stored.dtype).eps) + build,
        atol=build * float(np.abs(rate).max()),
    )
    for got, want in ((built_m_edge, m_edge), (built_a_edge, a_edge)):
        edge = float(np.finfo(got.dtype).eps) + 32 * float(np.finfo(np.float64).eps)
        np.testing.assert_allclose(got, want, rtol=edge)
    shipped = np.asarray(load_occurrence_table().rate)
    assert not np.allclose(shipped, rate, rtol=1e-3, atol=0.0)


def _planet_bins(a_scaled, radius):
    """Bin of each planet: a radius bin crossed with a separation bin of its own."""
    radius_edges, a_edges = _tables._read_planet_bins()
    i = np.clip(np.searchsorted(radius_edges, radius) - 1, 0, len(a_edges) - 1)
    j = (a_scaled[:, None] >= a_edges[i, 1:-1]).sum(axis=1)
    return np.bincount(i * a_edges.shape[1] + j, minlength=a_edges.size)


def test_rates_match_the_exovista_generator(exovista_worlds, drawn):
    """Fails if stable systems lose or gain planets of some separation or size.

    Separations, masses, planets per bin, types and Earth-like planets per star of
    2000 ExoVista and 8000 star-draws of the generator; failure is p < 1e-3.
    """
    ev = _exovista_arrays(exovista_worlds)
    marks, valid = drawn
    mine = {name: x[valid] for name, x in marks.items()}
    # The mean mass at the radius for small planets, the mass for large ones.
    by_radius = np.asarray(radius_to_mass(mine["radius"]))
    named = np.where(mine["mass"] > 150, mine["mass"], by_radius)
    for ev_x, my_x in ((ev["a_scaled"], mine["a_scaled"]), (ev["mass"], named)):
        assert stats.ks_2samp(np.log(ev_x), np.log(my_x)).pvalue > P_MIN
    assert (
        _two_sample_chi2(
            _planet_bins(ev["a_scaled"], ev["radius"]),
            _planet_bins(mine["a_scaled"], mine["radius"]),
        )
        > P_MIN
    )
    types = [np.bincount(t, minlength=15) for t in (ev["type"], mine["type_index"])]
    assert _two_sample_chi2(*types) > P_MIN

    ev_class1 = ev["class1"].sum(2).ravel()
    my_class1 = np.asarray(earth_like(marks["a_scaled"], marks["radius"], 1.0)) & valid
    my_class1 = my_class1.sum(1)
    sigma = np.sqrt(ev_class1.var() / ev_class1.size + my_class1.var() / my_class1.size)
    assert abs(ev_class1.mean() - my_class1.mean()) < 4.0 * sigma
