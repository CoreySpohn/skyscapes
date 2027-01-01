"""Fixed-capacity scene batches, including inert padding and traced readers."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import GM_SUN_AU3_PER_D2, Msun2kg, Rearth2AU, pc2AU, rad2arcsec
from hwoutils.numerics import roundoff
from optixstuff.spectral import Band, Quadrature, Resolution

from skyscapes import AYOZodi
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import FieldGalaxies, FieldSources, FlatStar, Planet, Scene

from .conftest import stack_scenes, two_body_reference


def _scene(count, capacity=None, model=None):
    """``count`` planets, followed by empty slots up to ``capacity``.

    The orbits come from one solve of a fixed length, whatever the capacity: a
    vectorized sine may round the same element differently at another length.
    """
    capacity = count if capacity is None else capacity
    valid = np.arange(11) < count
    solved = Scene.from_classical(
        FlatStar(1e9),
        (Planet(jnp.ones(11), LambertianPhysicalModel(jnp.full(11, 0.3))),),
        star_mass_Msun=1.0,
        planet_mass_Msun=np.where(valid, 0.001, 0.0),
        dist_pc=10.0,
        a_AU=np.where(valid, np.arange(11) + 1.0, 1e3),
        e=0.08 * valid,
        i_rad=0.4 * valid,
        W_rad=0.3 * valid,
        w_rad=0.2 * valid,
        M0_rad=0.7 * valid,
        valid=valid,
    )
    dynamics = eqx.tree_at(
        lambda d: (d.planets.mass_Msun, d.orbits),
        solved.dynamics,
        replace_fn=lambda node: jax.tree.map(lambda x: x[:capacity], node),
    )
    if model is None:
        model = LambertianPhysicalModel(jnp.full(capacity, 0.3))
    planets = (Planet(jnp.ones(capacity), model),)
    return Scene(solved.star, planets, dynamics, valid=valid[:capacity])


def _equal(a, b):
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(x, y)


def _read(system, times, ephemeris=None, resolution=None):
    options = dict(ephemeris=ephemeris)
    resolution = Resolution() if resolution is None else resolution
    return dict(
        positions=system.positions(times, **options),
        position_angles=system.position_angles(times, **options),
        contrasts=system.contrasts(jnp.asarray(600.0), times, **options),
        band_contrasts=system.band_contrasts(
            jax.tree.map(lambda x: x.astype(times.dtype), _RULE),
            times,
            resolution=resolution,
            **options,
        ),
        planet_flux_densities=system.planet_flux_densities(
            jnp.asarray(600.0), times, **options
        ),
        star_reflex=system.star_reflex(times, **options),
        star_radial_velocity=system.star_radial_velocity(times, **options),
    )


_RULE = Quadrature.build([Band(560.0, 640.0)], order=2)
_read_jit = jax.jit(_read)
_ephemeris_jit = jax.jit(Scene.ephemeris)


@pytest.mark.parametrize("count", [0, 1, 3, 6])
def test_parity_and_padding(count):
    """Fails if batch/padding changes any reader; identical algebra demands bits.

    All capacity comparisons are bitwise; scalar/batched results allow 2 ULP
    for vectorized transcendental operations.
    """
    scene = _scene(count)
    times = jnp.array([17.0, 230.0])
    small = stack_scenes([_scene(count, 6)])
    large = stack_scenes([_scene(count, 11)])
    truth = _read_jit(scene, times)
    a, b = _read_jit(small, times), _read_jit(large, times)
    for name, expected in truth.items():
        actual, extended = a[name][0], b[name][0]
        if not name.startswith("star_"):
            actual, extended = actual[..., :count, :], extended[..., :count, :]
        np.testing.assert_array_max_ulp(actual, expected, maxulp=2)
        np.testing.assert_array_equal(
            np.asarray(actual).view(np.uint8),
            np.asarray(extended).view(np.uint8),
            err_msg=name,
        )
    solve = Scene.ephemeris if count == 3 else _ephemeris_jit
    eph = solve(small, times)
    unpadded = solve(scene, times)
    extended_eph = solve(large, times)
    for field in ("position_AU", "velocity_AU_per_d"):
        actual = np.asarray(getattr(eph, field))[0, : count + 1]
        expected = np.asarray(getattr(unpadded, field))
        np.testing.assert_array_max_ulp(actual, expected, 2)
        extra = np.asarray(getattr(extended_eph, field))[0, : count + 1]
        np.testing.assert_array_equal(actual.view(np.uint8), extra.view(np.uint8))
    reused = _read_jit(small, times, eph)
    for name in a:
        # A supplied eager solve avoids fused orbital arithmetic (2 ULP floor).
        np.testing.assert_allclose(a[name], reused[name], rtol=1e-14, atol=1e-14)
    for name in ("contrasts", "band_contrasts", "planet_flux_densities"):
        np.testing.assert_array_equal(a[name][..., count:, :], 0.0)
    for x in jax.tree.leaves(a):
        assert np.all(np.isfinite(x))


def test_masked_gradients():
    """Fails if padded mass/orbit/model leaves influence a masked sum.

    Zero derivatives follow exact mask algebra; finite real derivatives must
    survive at circular, face-on padding, including geometry and contrast.
    """
    batch = stack_scenes([_scene(1, 3)])
    times = jnp.array([17.0, 230.0])

    def loss(s):
        values = _read(s, times)
        return sum(
            jnp.sum(x * (s.valid[..., None] if not name.startswith("star_") else 1.0))
            for name, x in values.items()
        )

    derivative = eqx.filter_jit(eqx.filter_grad(loss))(batch)
    for path, value in jax.tree_util.tree_flatten_with_path(derivative)[0]:
        assert np.all(np.isfinite(value)), jax.tree_util.keystr(path)
        if np.shape(value)[:2] == (1, 3):
            np.testing.assert_array_equal(np.asarray(value)[:, 1:], 0.0)
    # Mutating padded values must not perturb real bodies or stellar observables.
    mutated = eqx.tree_at(
        lambda s: s.dynamics.planets.mass_Msun, batch, jnp.array([[0.001, 20.0, 30.0]])
    )
    _equal(_read_jit(mutated, times), _read_jit(batch, times))


def test_a_batch_holds_stars_and_planets_only():
    """Fails if a batch takes light that has no place for its axes."""
    batch = stack_scenes([_scene(k, 3) for k in (1, 3)])
    source = dict(east_arcsec=[0.5], north_arcsec=[0.2], spectra=[FlatStar(1.0)])
    shape = dict(
        half_light_radius_arcsec=0.1,
        sersic_index=1.0,
        axis_ratio=1.0,
        position_angle_deg=0.0,
    )
    for part in (
        dict(disk=AYOExozodi(3.0)),
        dict(local_zodi=AYOZodi()),
        dict(field_sources=FieldSources.from_sources(**source)),
        dict(field_galaxies=FieldGalaxies.from_galaxies(**source, **shape)),
    ):
        with pytest.raises(ValueError, match="Batched scenes require"):
            Scene(batch.star, batch.planets, batch.dynamics, valid=batch.valid, **part)


def test_vmap_over_a_batch_axis():
    """Fails if a vmapped read of a batch differs from its rows one by one.

    Vmapped solves permit 2 ULP for CPU vector math at the float64 rounding
    floor.
    """
    scenes = [_scene(k, 6) for k in (0, 1, 3, 6, 1, 3)]
    batch = stack_scenes(scenes, (2, 3))
    times = jnp.array([17.0, 230.0])
    direct = Scene(FlatStar(1e9), batch.planets[0], batch.dynamics, valid=batch.valid)
    np.testing.assert_array_equal(
        jax.jit(Scene.positions)(direct, times), _read_jit(batch, times)["positions"]
    )
    np.testing.assert_array_max_ulp(
        jax.vmap(lambda s: s.positions(times))(batch),
        np.stack(
            [
                jax.tree.map(lambda x, i=i: x[i], batch).positions(times)
                for i in range(2)
            ]
        ),
        2,
    )


def test_shared_times_and_one_compile():
    """Fails if equal time rows differ or valid counts retrace; exact mask algebra."""
    scenes = [_scene(k, 6) for k in (0, 1, 3, 6, 1, 3)]
    batch = stack_scenes(scenes, (2, 3))
    times = jnp.array([17.0, 230.0])
    _equal(
        _read_jit(batch, times), _read_jit(batch, jnp.broadcast_to(times, (2, 3, 2)))
    )
    compiled = jax.jit(lambda s: s.positions(times))
    compiled(batch).block_until_ready()
    changed = stack_scenes(scenes[::-1], (2, 3))
    compiled(changed).block_until_ready()
    assert compiled._cache_size() == 1


def test_precision(precision):
    """Five-year positions and contrasts match independent float64 orbits.

    The fastest planet travels 32 radians. Allow two roundings of its phase
    (rate and elapsed-time product), plus 16 for rotation, enclosed-mass
    offsets and Lambert photometry. Scale sky error by each vector norm;
    padding has zero contrast and no physical sky position.
    """
    count = 3
    batch = stack_scenes([_scene(count, 6)])
    times = np.array([123.0, 777.0, 1500.0, 1826.25])
    actual = _read_jit(batch, jnp.asarray(times))
    assert all(x.dtype == precision for x in jax.tree.leaves(actual))

    enclosed = 1.0 + np.arange(1, count + 1) * 0.001
    jacobi = two_body_reference(
        times,
        a_AU=np.arange(1, count + 1),
        e=0.08,
        i_rad=0.4,
        W_rad=0.3,
        w_rad=0.2,
        M0_rad=0.7,
        star_mass_kg=enclosed * Msun2kg,
    ).position_AU
    # Each interior body shifts the origin of every following Jacobi orbit.
    relative = jacobi.copy()
    for inner in range(count - 1):
        relative[inner + 1 :] += 0.001 / enclosed[inner] * jacobi[inner]
    position = relative[:, :2].transpose(1, 0, 2) * (rad2arcsec / (10 * pc2AU))
    phase = np.arctan2(np.hypot(relative[:, 0], relative[:, 1]), relative[:, 2])
    lambert = (np.sin(phase) + (np.pi - phase) * np.cos(phase)) / np.pi
    contrast = 0.3 * lambert * (Rearth2AU / np.linalg.norm(relative, axis=1)) ** 2

    tol = float(roundoff(1.0, n_ops=2 * 32 + 16, dtype=precision))
    error = np.asarray(actual["positions"])[0, :, :count] - position
    np.testing.assert_array_less(
        np.linalg.norm(error, axis=0), tol * np.linalg.norm(position, axis=0)
    )
    np.testing.assert_allclose(
        actual["contrasts"][0, :count], contrast, rtol=tol, atol=0
    )
    np.testing.assert_array_equal(actual["contrasts"][0, count:], 0.0)


@pytest.mark.parametrize("kind", ["grid", "cached", "thermal", "time"])
def test_other_model_padding(kind):
    """Fails if radius-independent tables escape valid or grids become planets.

    Grids deliberately have the length of the slots: axis roles cannot be
    inferred from size alone. Zero outputs are exact masking algebra.
    """
    from skyscapes.physical_model import (
        BlackbodyPhysicalModel,
        EvenResponse,
        GridPhysicalModel,
        PrecomputedPhysicalModel,
        TimeSeriesPhysicalModel,
    )

    waves = jnp.linspace(500.0, 700.0, 6)
    if kind == "grid":
        model = GridPhysicalModel(
            waves, jnp.linspace(0.0, 180.0, 6), jnp.full((6, 6, 6), 1e-9), held="linear"
        )
    elif kind == "cached":
        model = PrecomputedPhysicalModel(
            EvenResponse(jnp.full((1, 6), 0.3, float), None),
            jnp.linspace(1e4, 3e4, 6),
            [1.0],
        )
    elif kind == "thermal":
        model = BlackbodyPhysicalModel(jnp.full(6, 300.0))
    else:
        model = TimeSeriesPhysicalModel(
            waves, jnp.array([0.0]), jnp.full((6, 6, 1), 1e-9), held="linear"
        )
    source = _scene(3, 6, model)
    batch = stack_scenes([source])
    times = jnp.array([17.0, 230.0])
    # The batch shares the source's tables, so their operators are the source's.
    resolution = Resolution.build(_RULE, *source.spectral_tables())
    values = _read_jit(batch, times, resolution=resolution)
    for name in ("contrasts", "band_contrasts", "planet_flux_densities"):
        np.testing.assert_array_equal(values[name][..., 3:, :], 0.0)

    derivative = eqx.filter_jit(
        eqx.filter_grad(lambda s: jnp.sum(s.contrasts(jnp.asarray(600.0), times)))
    )(batch)
    for path, value in jax.tree.leaves_with_path(derivative):
        assert np.all(np.isfinite(value))
        shared = path[-1].name == "phase_angle_deg"
        if np.shape(value)[:2] == (1, 6) and not shared:
            np.testing.assert_array_equal(np.asarray(value)[:, 3:], 0.0)


@pytest.mark.parametrize("inactive_mass", [0.0, 1.0])
def test_inactive_slot_mass_does_not_set_orbit_rates(inactive_mass):
    """Fails if an inactive planet's mass joins the enclosed mass of an outer planet.

    Truth: Kepler's third law, n^2 a^3 = GM_sun (M_star + m) with the star and
    the outer planet alone, from the Gaussian gravitational constant squared
    typed here (parity-checked against hwoutils), within six roundings for
    enclosed mass, multiplication, cubing the axis, division and square root. The
    inactive inner
    slot holds zero or one solar mass; the outer mean motion is bitwise the
    same for both, and a mask applied after the enclosed mass gives 0.02432744
    rad/day instead of 0.0172021.
    """
    gauss_k2 = 0.01720209895**2
    assert GM_SUN_AU3_PER_D2 == pytest.approx(gauss_k2, rel=1e-9)

    def outer_rate(mass):
        scene = Scene.from_classical(
            FlatStar(1.0),
            Planet(jnp.ones(2), LambertianPhysicalModel(jnp.array([0.3, 0.3]))),
            star_mass_Msun=1.0,
            planet_mass_Msun=jnp.array([mass, 3e-6]),
            dist_pc=10.0,
            a_AU=jnp.array([0.5, 1.0]),
            e=0.0,
            i_rad=0.0,
            W_rad=0.0,
            w_rad=0.0,
            M0_rad=0.0,
            valid=jnp.array([False, True]),
        )
        return scene.dynamics.orbits.n_rad_per_d[1]

    rate = outer_rate(inactive_mass)
    np.testing.assert_array_equal(rate, outer_rate(0.0))
    np.testing.assert_allclose(
        rate,
        np.sqrt(GM_SUN_AU3_PER_D2 * (1.0 + 3e-6)),
        rtol=float(roundoff(1.0, n_ops=6, dtype=rate.dtype)),
        atol=0,
    )


def test_sources_hold_their_time_through_padding_and_batching():
    """Fails if a padded or batched record loses the time it was read at.

    Exact. A scene padded to a capacity with ``valid`` and a batch of such
    scenes read at the same dates hold those dates in ``time_d``,
    one row per scene, equal bitwise to the dates of the unbatched read; a scalar
    date gives a length-one axis and the record agrees under jit.
    """
    times = jnp.array([0.0, 30.0, 400.0])
    scenes = [_scene(1), _scene(3)]
    expected = scenes[0].sources(_RULE, Resolution(), times)
    np.testing.assert_array_equal(expected.times_d, times)
    padded = _scene(1, 4)
    assert not bool(padded.valid.all())
    np.testing.assert_array_equal(
        padded.sources(_RULE, Resolution(), times).times_d, times
    )
    batch = stack_scenes([_scene(1, 4), _scene(3, 4)])
    held = batch.sources(_RULE, Resolution(), times)
    assert held.times_d.shape == (2, 3)
    np.testing.assert_array_equal(held.times_d, jnp.broadcast_to(times, (2, 3)))
    paired = jnp.stack([times, times + 1.0])
    np.testing.assert_array_equal(
        batch.sources(_RULE, Resolution(), paired).times_d, paired
    )
    scalar = scenes[1].sources(_RULE, Resolution(), 30.0)
    assert scalar.times_d.shape == (1,)
    assert float(scalar.times_d[0]) == 30.0
    compiled = jax.jit(lambda s, t: s.sources(_RULE, Resolution(), t).times_d)
    np.testing.assert_array_equal(compiled(scenes[1], times), times)


def test_a_sources_record_cannot_pair_values_with_another_time_axis():
    """Fails if a record is built whose values and ``times_d`` disagree.

    Exact. Replacing the time axis of a real record with a different length, or
    dropping it, raises when the record is rebuilt, naming the offending value.
    """
    record = _scene(2).sources(_RULE, Resolution(), jnp.array([0.0, 30.0]))
    fields = {f.name: getattr(record, f.name) for f in dataclasses.fields(record)}
    with pytest.raises(ValueError, match="unscaled_star holds 2 times but times_d"):
        type(record)(**{**fields, "times_d": jnp.zeros(3)})
    with pytest.raises(ValueError, match="trailing time axis"):
        type(record)(**{**fields, "times_d": jnp.zeros(())})


def test_a_sources_record_with_a_scalar_value_is_refused_by_name():
    """Fails if a value with no time axis raises anything but the named refusal.

    A positional call of the old field order lands a scalar ``star_scale`` in
    the ``unscaled_star`` slot; the check names the value instead of raising an
    ``IndexError`` from its shape.
    """
    record = _scene(2).sources(_RULE, Resolution(), jnp.array([0.0, 30.0]))
    fields = {f.name: getattr(record, f.name) for f in dataclasses.fields(record)}
    with pytest.raises(ValueError, match="unscaled_star must have a trailing time"):
        type(record)(**{**fields, "unscaled_star": jnp.asarray(1.0)})
