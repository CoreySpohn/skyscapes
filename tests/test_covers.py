"""Columns in their own places on a turning planet, and planets of a few kinds."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from skyscapes.geometry import Geometry, Spin, planet_geometry
from skyscapes.physical_model import (
    LambertianPhysicalModel,
    LayeredPhysicalModel,
    PrecomputedPhysicalModel,
    TypedPhysicalModel,
    respond,
)
from skyscapes.physical_model._layers import respond_evenly
from skyscapes.physical_model.atmosphere import Column, EvenCover, MapCover, NoCloud
from skyscapes.scene import Planet

from .test_layered_model import WAVES, air, invented, layered, orbit, seen

pytestmark = pytest.mark.float64_only(reason="the solve with directions is in float64")

GRID = np.array([18000.0, 19000.0])
NM = 1e7 / GRID
DAY = 86164.0
# The north pole up, and the prime meridian toward the observer on day 0.
UPRIGHT = Spin([DAY], [np.pi / 2], [np.pi / 2], [0.0])


def grounds(directions, albedos, warmth=(1.0, 1.0)):
    """Two matte grounds without air, which send out what they do not send back."""
    shape = len(albedos), 1, len(NM)
    nothing = jnp.zeros(shape)
    args = nothing, nothing[:, None], jnp.ones((len(albedos), 1, 1))
    ground = jnp.broadcast_to(jnp.array(albedos)[:, None], (len(albedos), len(NM)))
    heat = jnp.array(warmth)[:, None] * jnp.ones(len(NM))
    if directions == "column":
        return respond_evenly(*args, ground, nothing, heat)
    return respond(*args, ground, nothing, heat, directions=directions)


def turned(angle, axis):
    """Matrix that turns by an angle about y or z."""
    c, s = np.cos(angle), np.sin(angle)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def summed(phase, turn, tilt, azimuth, albedo):
    """Light of a map over 400 x 400 points of the disk, as a contrast of ``Rp = a``.

    Returns the light of the star that comes back, and the mean of what does not.
    """
    x = (np.arange(400) + 0.5) / 200 - 1
    x, y = (a.ravel() for a in np.meshgrid(x, x))
    inside = x**2 + y**2 < 1
    x, y = x[inside], y[inside]
    place = np.stack([x, y, -np.sqrt(1 - x**2 - y**2)])
    body = turned(azimuth, "z") @ turned(tilt, "y") @ turned(turn, "z")
    meridian, east, _ = body.T @ place
    here = albedo(np.arctan2(east, meridian))
    mu0 = np.maximum(np.sin(phase) * place[0] - np.cos(phase) * place[2], 0)
    return np.sum(here * mu0) / len(x), np.mean(1 - here)


@pytest.mark.parametrize("directions", [4, "column"])
def test_light_of_a_map_is_the_sum_over_the_disk(directions):
    """A planet whose albedo goes as the cosine of the longitude, tilted and turning.

    The map has cells of 5 degrees. Both lights are within 0.3 percent of a sum over the
    disk in NumPy, which turns the globe by itself. Fails if the spin turns the wrong
    way, if the lit part is put on the wrong side, or if the two halves of the planet
    get one value.
    """
    longitude = np.deg2rad(np.arange(72) * 5 - 177.5)
    parts = np.broadcast_to(0.5 + 0.5 * np.cos(longitude), (1, 36, 72))
    tilt, azimuth, start = 0.7, 1.1, 0.4
    times = np.array([0.0, 0.2, 0.45, 0.8])
    view = Geometry.at_phase(
        np.tile([[0.3, 1.2, 2.0]], (4, 1)).T.reshape(1, -1),
        1.0,
        1.0,
        time_d=np.tile(times, 3),
        spin=Spin([DAY], [tilt], [azimuth], [start]),
    )
    planet = PrecomputedPhysicalModel(
        grounds(directions, (0.1, 0.9)), GRID, MapCover(parts)
    )
    even = PrecomputedPhysicalModel(grounds(directions, (0.0,), (1.0,)), GRID)
    white = LambertianPhysicalModel(jnp.array([2 / 3]))
    full = white.reflected_contrast(NM, seen((0.0,)))[0, 0] * 1.5
    back = planet.reflected_contrast(NM, view)[0] / full
    own = planet.own_flux_density(NM, view)[0] / even.own_flux_density(NM, view)[0]

    def albedo(lon):
        return 0.1 + 0.8 * (0.5 + 0.5 * np.cos(lon))

    for i in range(12):
        phase = float(view.phase_rad[0, i])
        turn = start + 2 * np.pi * float(view.time_d[i]) * 86400 / DAY
        want = summed(phase, turn, tilt, azimuth, albedo)
        np.testing.assert_allclose(back[i], want[0], rtol=3e-3)
        np.testing.assert_allclose(own[i], want[1], rtol=3e-3)


@pytest.mark.parametrize("directions", [4, "column"])
def test_half_a_black_planet_sends_half_the_light(directions):
    """With the edge of the black half through the middle of the disk, 1e-6."""
    parts = np.zeros((1, 6, 12))
    parts[..., 6:] = 1.0
    half = PrecomputedPhysicalModel(
        grounds(directions, (0.9, 0.0), (1.0, 0.0)), GRID, MapCover(parts)
    )
    whole = PrecomputedPhysicalModel(grounds(directions, (0.9,), (1.0,)), GRID)
    view = seen((0.0,), spin=UPRIGHT)
    for light in ("reflected_contrast", "own_flux_density"):
        got, want = (getattr(model, light)(NM, view) for model in (half, whole))
        np.testing.assert_allclose(got, want / 2, rtol=1e-6)


@pytest.mark.medium(reason="solves layers in every direction for several covers")
@pytest.mark.parametrize("directions", [3, "column"])
def test_an_even_map_is_an_even_cover(directions):
    """One part everywhere is a cover without places, and like columns are one column.

    Both within 1e-12 for the light of the star and 1e-6 for the heat.
    """
    rng = np.random.default_rng(0)
    clear, same = Column(clouds=NoCloud()), Column(clouds=air().clouds)
    view = seen((0.0, 1.0, 2.5), spin=UPRIGHT)

    def lights(column=None, cover=None):
        columns = () if column is None else (column,)
        model = layered(directions, air(columns=columns, cover=cover))
        nm = model.knots.nm
        return model.reflected_contrast(nm, view), model.own_flux_density(nm, view)

    even, rough = np.full((1, 4, 8), 0.3), rng.uniform(size=(1, 4, 8))
    pairs = (
        (lights(clear, MapCover(even)), lights(clear, EvenCover([0.3]))),
        (lights(same, MapCover(rough)), lights()),
    )
    for got, want in pairs:
        np.testing.assert_allclose(got[0], want[0], rtol=1e-12)
        np.testing.assert_allclose(got[1], want[1], rtol=1e-6)


def locked(model, **changes):
    """One planet that always shows its star the prime meridian, edge on."""
    template = orbit(model)
    period = 2 * np.pi / template.dynamics.orbits.n_rad_per_d * 86400
    spin = Spin(period, [0.0], [0.0], [np.pi])
    return eqx.tree_at(
        lambda s: s.planets, template, (Planet(jnp.ones(1), model, spin=spin),)
    )


def test_a_locked_planet_shows_its_warm_side_at_full_phase():
    """A side that is warm where the star stands is seen whole and then not at all.

    Fails if the spin of a Planet does not reach the map, or if the prime meridian
    starts elsewhere than the docstring of Spin says.
    """
    longitude = np.arange(72) * 5 - 177.5
    parts = np.broadcast_to(abs(longitude) < 90, (1, 36, 72)).astype(float)
    model = PrecomputedPhysicalModel(
        grounds(4, (0.0, 0.0), (0.0, 1.0)),
        GRID,
        MapCover(parts),
    )
    days = np.linspace(0, 365.25, 200)
    view = planet_geometry(locked(model), days * 86400)
    flux = model.own_flux_density(NM[0], view)[0]
    phase = np.asarray(view.phase_rad[0])
    full, new = (float(flux[i]) for i in (phase.argmin(), phase.argmax()))
    assert new < 0.02 * full
    np.testing.assert_allclose(full, np.max(flux), rtol=0.01)


def test_a_map_needs_a_spin():
    """Without one, and in a scene where one planet of two states one."""
    cover = MapCover(np.full((1, 4, 8), 0.3))
    model = PrecomputedPhysicalModel(grounds(3, (0.1, 0.9)), GRID, cover)
    with pytest.raises(ValueError, match="no spin is known here"):
        model.reflected_contrast(NM, seen())
    two = Geometry.at_phase(
        np.ones((2, 1)), 1.0, 1.0, spin=Spin(*(np.array([1.0, np.nan]),) * 4)
    )
    with pytest.raises(Exception, match="a planet here states no spin"):
        model.reflected_contrast(NM, two)
    with pytest.raises(ValueError, match="column, latitude and longitude"):
        MapCover(np.ones((4, 8)))


def test_slopes_of_a_map_and_of_a_spin():
    """Reverse slopes against central differences, 1e-5.

    The slope of a map jumps where a place of the disk passes the middle of a cell, so
    the steps are short.
    """
    rng = np.random.default_rng(1)
    solve = grounds(3, (0.1, 0.9))

    def light(numbers):
        parts, spin = numbers
        view = seen((0.7, 1.9), spin=Spin(spin[:1], *spin[1:, None]))
        model = PrecomputedPhysicalModel(solve, GRID, MapCover(parts))
        both = model.reflected_contrast(NM, view), model.own_flux_density(NM, view)
        return 1e9 * jnp.sum(both[0]) + jnp.sum(both[1]) / 1e-20

    at = rng.uniform(0.2, 0.8, (1, 4, 8)), np.array([DAY, 0.6, 1.0, 0.3])
    slope = jax.grad(light)(jax.tree.map(jnp.asarray, at))
    for leaf, place in ((0, (0, 2, 3)), (1, (1,)), (1, (2,)), (1, (3,))):
        ends = []
        for step in (1e-7, -1e-7):
            moved = [x.copy() for x in at]
            moved[leaf][place] += step
            ends.append(float(light(jax.tree.map(jnp.asarray, tuple(moved)))))
        want = (ends[0] - ends[1]) / 2e-7
        np.testing.assert_allclose(slope[leaf][place], want, rtol=1e-5)


@pytest.mark.medium(reason="solves layers in every direction on an orbit")
def test_kinds_of_planets_are_their_solves():
    """Two kinds, kept at every 3 degrees, against the live solves, 0.1 percent.

    The orbit is edge on with an eccentricity of 0.4, so that the phase, the distance
    and the radius all matter. Phase angles go to 150 degrees.
    """
    models = [
        LayeredPhysicalModel(place, invented(), 4, lights={"reflected"})
        for place in (air(), air(clouds=NoCloud()))
    ]
    table = TypedPhysicalModel.from_physical_models(
        [1, 0, 1], models, np.arange(0.0, 172.0, 3.0)
    )
    nm = np.linspace(510.0, 690.0, WAVES)
    phase = np.deg2rad(np.linspace(0, 150, 41))[None]
    distance = 0.84 / (1 + 0.4 * np.cos(phase + 0.5))
    radius = np.array([0.7, 1.0, 2.0])
    view = Geometry.at_phase(np.tile(phase, (3, 1)), np.tile(distance, (3, 1)), radius)
    got = table.reflected_contrast(nm, view)
    for k, kind in enumerate((1, 0, 1)):
        one = Geometry.at_phase(phase, distance, radius[k : k + 1])
        want = models[kind].reflected_contrast(nm, one)[0]
        np.testing.assert_allclose(got[k], want, rtol=1e-3)


def test_kinds_refuse_what_does_not_fit():
    """A table of the wrong shape, a kind that is not there, unlike wavelengths."""
    knots = np.array([500.0, 600.0, 700.0])
    with pytest.raises(ValueError, match="kinds, phases, wavelengths"):
        TypedPhysicalModel([0], knots, np.ones((2, 3)))
    with pytest.raises(ValueError, match="a kind beyond 2"):
        TypedPhysicalModel([2], knots, np.ones((2, 1, 3)))
    with pytest.raises(ValueError, match="whole numbers"):
        TypedPhysicalModel([0.5], knots, np.ones((2, 1, 3)))
    models = [layered(3), layered(3, low_nm=520.0)]
    with pytest.raises(ValueError, match="the same wavelengths"):
        TypedPhysicalModel.from_physical_models([0], models, [0.0])
