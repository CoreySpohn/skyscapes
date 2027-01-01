"""Air made of gases, and the optical depth of its layers, worked out by hand."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import atomic_mass, k

from skyscapes.physical_model import respond
from skyscapes.physical_model.atmosphere import (
    Atmosphere,
    ConstantProfile,
    FlatSurface,
    GasOpacity,
    GrayCloud,
    MieCloud,
    Opacities,
    PartialPressureProfile,
    PolynomialTPProfile,
    PowerLawTPProfile,
    RemainderProfile,
    StratosphericPeakProfile,
    TroposphericProfile,
)
from skyscapes.physical_model.atmosphere.cia import TabulatedCIA

pytestmark = pytest.mark.float64_only(reason="known answers to 1e-10")

NU = np.linspace(1e4, 1.2e4, 4)
EDGES = np.geomspace(1e-5, 10.0, 121)
GRAVITY = 981.0
# Molecules over a cm^2 under 1 bar of a gas of 1 u.
PER_BAR = 1e6 / (atomic_mass * 1e3 * GRAVITY)


class Growing:
    """Lines whose cross-section grows with pressure and falls with temperature."""

    def __init__(self, size, pressure=1.0, temperature=0.0):
        self.size, self.pressure, self.temperature = size, pressure, temperature

    def xsmatrix(self, temperature, pressure, share):
        """Cross-section [cm^2/molecule], ``(layers, waves)``."""
        state = pressure**self.pressure * (temperature / 300.0) ** self.temperature
        return state[:, None] * self.size * jnp.linspace(1.0, 3.0, len(NU))


def gas(mass, opa=None, scatters=0.0):
    """One invented gas."""
    return GasOpacity(mass, opa, scatters * (NU / 1e4) ** 4)


def opacities(edges=EDGES, pairs=None, **gases):
    """Opacities of invented gases."""
    return Opacities(NU, edges, gases, pairs or {})


def air(gases, **settings):
    """An atmosphere of 250 K over a ground."""
    settings.setdefault("surface", FlatSurface(-0.7))
    settings.setdefault("tp_profile", PolynomialTPProfile([250.0]))
    return Atmosphere(gases, log_gravity_cgs=np.log10(GRAVITY), **settings)


def test_one_gas_has_the_column_that_its_weight_makes():
    """``N = P / (M g)``, and a gas of heavier molecules has fewer of them.

    Fails if shares are read as parts of the mass.
    """
    both = opacities(
        N2=gas(28.0, Growing(1e-26, 0.0), 1e-27), O2=gas(32.0, Growing(1e-26, 0.0))
    )
    column = []
    for name in ("N2", "O2"):
        planet = air({name: PartialPressureProfile(np.log10(1.3))})
        absorbed, scattered = both.depths(both.air(planet))
        column.append(absorbed.dtau_total.sum(0))
    # The air above the first edge is not counted.
    n2 = PER_BAR * (1.3 - 1e-5) / 28.0 * 1e-26 * np.linspace(1, 3, 4)
    np.testing.assert_allclose(column[0], n2, rtol=1e-6)
    np.testing.assert_allclose(column[1] / column[0], 28.0 / 32.0, rtol=1e-12)
    assert np.all(scattered.dtau_total == 0)


def test_rayleigh_depth_goes_with_the_pressure_at_the_ground():
    """A hundredth to nine bar over one set of edges, to 1e-10."""
    clear = opacities(N2=gas(28.0, None, 1e-27))
    for bar in (0.0123, 0.9, 9.0):
        planet = air({"N2": PartialPressureProfile(np.log10(bar))})
        depth = clear.depths(clear.air(planet))[1].dtau_total.sum(0)
        want = PER_BAR * (bar - 1e-5) / 28.0 * 1e-27 * (NU / 1e4) ** 4
        # The mass unit of two tables of constants differs by 1e-9.
        np.testing.assert_allclose(depth, want, rtol=1e-8)
        np.testing.assert_allclose(depth / depth[0], (NU / NU[0]) ** 4, rtol=1e-10)


def test_partial_pressures_add_up_to_the_ground():
    """Two bulk gases and two by share: the ground bears all, and shares add to one.

    A third bulk gas makes the air heavier and takes nothing from the others.
    """
    gases = {
        "N2": PartialPressureProfile(np.log10(0.78)),
        "O2": PartialPressureProfile(np.log10(0.21)),
        "H2O": TroposphericProfile(np.log10(0.3), -5.0, -0.5, 0.2),
        "O3": StratosphericPeakProfile(-5.0, -2.0, 0.5),
    }
    planet = air(gases)
    ground = planet.ground_pressure_bar()
    shares = planet.number_shares(ground)
    np.testing.assert_allclose(sum(shares.values()), 1.0, rtol=1e-14)
    np.testing.assert_allclose(ground * shares["N2"], 0.78, rtol=1e-12)
    np.testing.assert_allclose(ground * shares["O2"], 0.21, rtol=1e-12)
    heavier = air(gases | {"CO2": PartialPressureProfile(0.0)})
    more = heavier.ground_pressure_bar()
    np.testing.assert_allclose(
        more * heavier.number_shares(more)["N2"], 0.78, rtol=1e-9
    )

    def at(log_n2):
        where = lambda a: a.gases["N2"].log_pressure_bar  # noqa: E731
        return eqx.tree_at(where, planet, log_n2).ground_pressure_bar()

    here, h = jnp.asarray(np.log10(0.78)), 1e-5
    difference = (at(here + h) - at(here - h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(at)(here), difference, rtol=1e-8)


def test_the_ground_bears_air_that_is_mostly_steam():
    """One bar of nitrogen under 89 and 95 percent of water.

    The share is flat below the step, so ``P = 1 / (1 - share)`` there. With a sharper
    step the dry air above it carries the nitrogen at a lower pressure too, and the
    lowest is taken. Air without a ground that bears it is refused.
    """
    clear = opacities(np.geomspace(1e-4, 100, 61), N2=gas(28.0), H2O=gas(18.0))
    for share in (0.89125, 0.95):
        steam = TroposphericProfile(np.log10(share), -5.0, -0.3, 0.1)
        planet = air({"N2": PartialPressureProfile(0.0), "H2O": steam})
        ground = planet.ground_pressure_bar()
        held = ground * planet.number_shares(ground)["N2"]
        np.testing.assert_allclose(held, 1.0, rtol=1e-12)
        np.testing.assert_allclose(ground, 1 / (1 - share), rtol=0.02)
    steam = TroposphericProfile(np.log10(0.9), -5.0, 0.5, 0.05)
    planet = air({"N2": PartialPressureProfile(0.0), "H2O": steam})
    np.testing.assert_allclose(planet.ground_pressure_bar(), 1.0, rtol=1e-3)
    never = {"N2": PartialPressureProfile(0.0), "H2O": ConstantProfile(0.0)}
    with pytest.raises(eqx.EquinoxRuntimeError, match="deeper than the last layer"):
        eqx.filter_jit(clear.air)(air(never))


def test_what_profiles_say_below_the_ground_does_not_count():
    """A temperature that falls below zero at 100 bar, with the ground at 1.

    The depths and their slope are finite and those over edges that end at 2 bar.
    """
    edges = np.geomspace(1e-4, 100, 121)
    planet = air(
        {"N2": PartialPressureProfile(0.0)},
        tp_profile=PolynomialTPProfile([288.0, 60.0, 0.0, -60.0]),
    )
    assert planet.tp_profile.temperature(edges[-1]) < 0
    few = np.searchsorted(edges, 2.0)
    for kept in (False, True):
        sums = []
        for some in (edges, edges[:few]):
            both = opacities(some, N2=gas(28.0, Growing(1e-26, 1.0, -1.5), 1e-27))
            both = both.at_state(planet) if kept else both

            def whole(planet, both=both):
                return both.depths(both.air(planet))[0].dtau_total.sum()

            sums.append(eqx.filter_value_and_grad(whole)(planet))
        (deep, slope), (shallow, want) = sums
        np.testing.assert_allclose(deep, shallow, rtol=1e-13)
        for a, b in zip(*map(jax.tree.leaves, (slope, want)), strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-12)


def test_air_is_stated_once():
    """Two ways to give one pressure, or none, are refused."""
    by_pressure = {"N2": PartialPressureProfile(0.0)}
    rest = {"H2": RemainderProfile(0.86), "He": RemainderProfile(0.14)}
    with pytest.raises(ValueError, match="one kind of gas"):
        air({"H2O": ConstantProfile(-3.0)})
    with pytest.raises(ValueError, match="one kind of gas"):
        air(by_pressure | rest)
    with pytest.raises(ValueError, match="follows from the partial"):
        air(by_pressure, log_ground_pressure_bar=0.0)
    with pytest.raises(ValueError, match="follows from the partial"):
        air(rest)
    with pytest.raises(ValueError, match="needs a ground"):
        air(by_pressure, surface=None)
    with pytest.raises(ValueError, match="one planet"):
        ConstantProfile([-3.0])
    with pytest.raises(ValueError, match="at most 0"):
        ConstantProfile(0.3)
    giant = air(rest | {"CH4": ConstantProfile(-1.0)}, surface=None)
    assert giant.ground_pressure_bar() is None
    np.testing.assert_allclose(giant.number_shares(1.0)["He"], 0.9 * 0.14, rtol=1e-12)


def test_what_cannot_be_is_told():
    """Shares over one, a gas without opacities, and air deeper than the layers."""
    clear = opacities(H2=gas(2.0), A=gas(20.0), B=gas(20.0))
    full = {"A": ConstantProfile(-0.1), "B": ConstantProfile(-0.1)}
    planet = air(full | {"H2": RemainderProfile(1.0)}, surface=None)
    with pytest.raises(eqx.EquinoxRuntimeError, match="more than one"):
        eqx.filter_jit(clear.air)(planet)
    with pytest.raises(ValueError, match="N2"):
        clear.check(air({"N2": PartialPressureProfile(0.0)}))
    deep = air({"A": PartialPressureProfile(1.5)})
    with pytest.raises(eqx.EquinoxRuntimeError, match="deeper than the last layer"):
        eqx.filter_jit(clear.air)(deep)


def test_a_pair_absorbs_by_both_densities():
    """``k n_a n_b dz`` of a constant coefficient, for air of one temperature.

    ``n_a n_b dz`` adds up to ``x_a x_b P^2 / (2 kT mu g)``. Fails if a pair of two
    kinds is counted twice, or if the coefficient is read at the wrong density.
    """
    size = 1e-46  # cm^5 / molecule^2
    table = np.full((2, 4), size * 1e35)
    temperatures = (jnp.array([200.0, 300.0]),)
    pairs = {"A-B": TabulatedCIA(("A", "B"), temperatures, (jnp.asarray(table),), 4)}
    gases = {"A": PartialPressureProfile(-0.3), "B": PartialPressureProfile(-0.6)}
    both = opacities(A=gas(28.0), B=gas(32.0), pairs=pairs)
    depth = both.depths(both.air(air(gases)))[0].dtau_total.sum(0)
    a, b = 10**-0.3, 10**-0.6
    weight = (28 * a + 32 * b) / (a + b) * atomic_mass
    want = (a * b * 1e10) / (2 * k * 250.0 * weight * GRAVITY / 100) * (size * 1e-10)
    np.testing.assert_allclose(depth, want, rtol=1e-8)


def warm_planet(log_n2, log_deck=-0.3):
    """Air whose light depends on the ground: lines that grow, a cloud, temperatures."""
    gases = {
        "N2": PartialPressureProfile(log_n2),
        "H2O": TroposphericProfile(-2.3, -5.3, -0.7, 0.2),
    }
    cloud = GrayCloud(log_deck, 0.3, ssa=0.95, g=0.6)
    return air(gases, tp_profile=PowerLawTPProfile(288.0, 0.15), clouds=cloud)


def light_of(planet, edges):
    """Reflected light at one radian and own heat, of a planet over given edges."""
    water = gas(18.0, Growing(3e-23, 1.0, -1.5), 1e-27)
    both = opacities(edges, N2=gas(28.0, None, 2e-26), H2O=water)
    state = both.air(planet)
    cloud = planet.clouds.compute(state.pressure_bar, state.ground_bar, len(NU))
    parts = (*both.depths(state), cloud)
    total = sum(p.dtau_total for p in parts)
    scatter = [p for p in parts if p.dtau_scatter is not None]
    safe = jnp.where(total > 0, total, 1.0)
    share = jnp.stack([p.dtau_scatter / safe for p in scatter])
    moments = [jnp.pad(p.moments, (0, 256 - p.moments.size)) for p in scatter]
    ground = jnp.full(len(NU), 0.2)
    ends = jnp.minimum(state.pressure_bar, state.ground_bar)
    planck = jnp.exp(-1500.0 / planet.tp_profile.temperature(ends))
    solved = respond(
        total[None],
        share[None],
        jnp.stack(moments, 1)[None],
        ground[None],
        jnp.broadcast_to(((planck[1:] + planck[:-1]) / 2)[:, None], total.shape)[None],
        jnp.full((1, len(NU)), planck[-1]),
        directions=3,
    )
    curve = solved.contrast_curve(1.0)[0]
    return jnp.concatenate([curve, solved.heat_flux()[0] * 30])


@pytest.mark.medium(reason="compiles a solve three times, 20 s")
def test_the_ground_moves_through_the_layers_without_a_jump():
    """Twenty layers for each factor of ten, and the ground between and at their edges.

    Inside a layer the slope is that of differences. Across an edge the light is the
    same and its slope changes by less than 0.5 percent. Fails if cross-sections are
    read in the middle of the layers, where the slope jumps by 12 percent.
    """
    edges = np.geomspace(1e-4, 10.0, 101)
    light = jax.jit(lambda x: light_of(warm_planet(x), edges))
    slope = jax.jit(jax.jacfwd(lambda x: light_of(warm_planet(x), edges)))
    here, h = -0.0123, 1e-4
    difference = (light(here + h) - light(here - h)) / (2 * h)
    largest = abs(difference).max()
    np.testing.assert_allclose(slope(here), difference, atol=1e-5 * largest)
    back = jax.jit(jax.grad(lambda x: light_of(warm_planet(x), edges).sum()))(here)
    np.testing.assert_allclose(back, slope(here).sum(), rtol=1e-9)
    for log_edge in np.log10(edges)[[75, 80, 85]]:
        before, after = (slope(log_edge + d) for d in (-1e-7, 1e-7))
        assert abs(after - before).max() < 5e-3 * largest
    fine = jax.jit(lambda x: light_of(warm_planet(x), np.geomspace(1e-4, 10.0, 401)))
    for log_n2 in (-0.9, 0.02):
        np.testing.assert_allclose(light(log_n2), fine(log_n2), rtol=2e-3)


def test_a_cloud_ends_at_the_ground():
    """Its whole depth stays in the air above the ground, wherever the deck is given.

    A deck far above all layers or far below the ground stays whole, in the nearest
    layer, and its slopes are finite.
    """
    edges = jnp.asarray(np.geomspace(1e-4, 10.0, 41))

    def depth(log_deck, log_ground):
        cloud = GrayCloud(log_deck, 1.0)
        return cloud.compute(edges, 10.0**log_ground, 2).dtau_total[:, 0]

    for deck in (-40.0, -0.5, 0.0, 40.0):
        parts = depth(deck, 0.01)
        np.testing.assert_allclose(parts.sum(), 10.0, rtol=1e-12)
        assert np.all(parts[np.asarray(edges[:-1]) >= 10**0.01] == 0)
        middle = lambda d, g: depth(d, g) @ jnp.arange(40.0)  # noqa: E731
        assert np.all(np.isfinite(jax.grad(middle, (0, 1))(deck, 0.01)))
    x, h = np.linspace(-4, 0.01, 20001), 4.01 / 20000
    bell = np.exp(-0.5 * ((x + 0.5) / 0.3) ** 2)
    mean = (x * bell).sum() * h / (bell.sum() * h)
    centers = (np.log10(edges[1:]) + np.log10(edges[:-1])) / 2
    np.testing.assert_allclose(depth(-0.5, 0.01) @ centers / 10, mean, atol=2e-3)
    drops = MieCloud(-0.5, 1.0, np.full(2, 0.9), np.array([0.8, 0.9]))
    part = drops.compute(edges, 1.0, 2)
    np.testing.assert_allclose(part.dtau_scatter, 0.9 * part.dtau_total, rtol=1e-14)
    assert part.moments.shape == (256, 2)


def test_kept_cross_sections_follow_the_amounts_and_not_the_temperature():
    """At the kept temperatures the depths are those of a full sum."""
    both = opacities(
        N2=gas(28.0, None, 1e-27), H2O=gas(18.0, Growing(1e-23, 1.0, -2.0))
    )
    planet = warm_planet(-0.1)
    kept = both.at_state(planet)
    for changed in (-2.3, -1.5):
        where = lambda a: a.gases["H2O"].log_vmr_below  # noqa: E731
        other = eqx.tree_at(where, planet, jnp.asarray(changed))
        full, few = (o.depths(o.air(other))[0].dtau_total for o in (both, kept))
        np.testing.assert_allclose(few, full, rtol=1e-12)
    warmer = eqx.tree_at(lambda a: a.tp_profile.T_eq_K, planet, jnp.asarray(350.0))
    full, few = (o.depths(o.air(warmer))[0].dtau_total for o in (both, kept))
    np.testing.assert_array_equal(few, kept.depths(kept.air(planet))[0].dtau_total)
    assert abs(full.sum() / few.sum() - 1) > 0.1
