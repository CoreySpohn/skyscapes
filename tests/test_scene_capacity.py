"""Fixed-capacity scenes: one solve program for any real planet count.

A scene padded to a common capacity with ``valid`` solves through one compiled
program whatever its real planet count, so a loop over stars with different
planet counts compiles once instead of once per count.
"""

from __future__ import annotations

import logging
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.epoch import Epoch
from hwoutils.numerics import ulp

from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet, Scene

STAR = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)
TIMES = np.linspace(0.0, 730.0, 16)


def _elements(count, seed):
    """Host elements of ``count`` planets, in random semi-major axis order."""
    rng = np.random.default_rng(seed)
    return dict(
        a_AU=rng.uniform(0.3, 8.0, count),
        e=rng.uniform(0.0, 0.3, count),
        i_rad=rng.uniform(0.0, 3.0, count),
        W_rad=rng.uniform(0.0, 6.0, count),
        w_rad=rng.uniform(0.0, 6.0, count),
        M0_rad=rng.uniform(0.0, 6.0, count),
        mass=rng.uniform(1.0, 300.0, count) * 3.0e-6,
    )


def _scene(count, capacity, seed=0, **overrides):
    """A scene of ``count`` planets padded to ``capacity`` slots.

    Follows the ``Scene.from_classical`` docstring recipe literally: default
    ``order``, host-padded elements, ``valid`` marking the real slots.
    """
    elements = {**_elements(count, seed), **overrides}
    extra = capacity - count

    def pad(name, fill):
        x = elements[name]
        return jnp.concatenate(
            [jnp.asarray(x), jnp.full(extra, fill, jnp.asarray(x).dtype)]
        )

    planet = Planet(
        jnp.ones(capacity), LambertianPhysicalModel(Ag=jnp.full(capacity, 0.3))
    )
    return Scene.from_classical(
        STAR,
        (planet,),
        star_mass_Msun=1.0,
        planet_mass_Msun=pad("mass", 0.0),
        dist_pc=10.0,
        epoch=Epoch(2451545.0),
        a_AU=pad("a_AU", 1.0e3),
        e=pad("e", 0.0),
        i_rad=pad("i_rad", 0.0),
        W_rad=pad("W_rad", 0.0),
        w_rad=pad("w_rad", 0.0),
        M0_rad=pad("M0_rad", 0.0),
        epoch_d=jnp.zeros(capacity),
        valid=np.arange(capacity) < count,
    )


@pytest.mark.parametrize("count", [2, 6])
def test_padded_real_lanes_match_unpadded_bits(count):
    """Fails if a padded slot changes the arithmetic of a real planet.

    Orbix keeps the bits of preceding bodies when massless bodies are appended,
    so the real lanes of a padded scene equal the unpadded scene exactly. The
    comparison is eager: a compiled program may round differently per shape.
    """
    with jax.disable_jit():
        plain = np.asarray(_scene(count, count).positions(TIMES))
        padded = np.asarray(_scene(count, 8).positions(TIMES))
    np.testing.assert_array_equal(padded[:, :count], plain)


def test_from_scenes_pads_one_scene_to_capacity():
    """Fails if ``from_scenes([scene], capacity=K)`` stops padding one scene.

    The padded batch of one keeps the real positions of the unpadded scene
    bitwise (eagerly) and puts the padded slots last. The planets are listed
    inner to outer, the order ``from_scenes`` returns them in.
    """
    count, capacity = 4, 7
    a_AU = np.sort(_elements(count, 0)["a_AU"])
    with jax.disable_jit():
        scene = _scene(count, count, a_AU=a_AU)
        plain = np.asarray(scene.positions(TIMES))
        padded = Scene.from_scenes([scene], capacity=capacity)
        out = np.asarray(padded.positions(TIMES))
    assert out.shape == (1, 2, capacity, len(TIMES))
    np.testing.assert_array_equal(out[0, :, :count], plain)


def test_padded_real_lanes_match_unpadded_compiled():
    """Fails if compiled padded positions drift past rounding of the unpadded route."""
    count = 5
    plain = np.asarray(_scene(count, count).positions(TIMES))
    padded = np.asarray(_scene(count, 8).positions(TIMES))
    bound = 64 * float(ulp(np.abs(plain).max(), dtype=padded.dtype))
    np.testing.assert_allclose(padded[:, :count], plain, rtol=0.0, atol=bound)


def test_padded_lanes_have_finite_gradients():
    """Fails if a masked slot sends a NaN or infinity into the gradient.

    The loss reads every lane, padded ones included, and differentiates
    with respect to the padded elements, masses and the real lanes alike.
    """
    count, capacity = 3, 6
    base = _elements(count, 0)
    names = ("a_AU", "e", "i_rad", "W_rad", "w_rad", "M0_rad", "mass")
    free = {
        name: jnp.concatenate(
            [jnp.asarray(base[name]), jnp.full(capacity - count, 0.5)]
        )
        for name in names
    }

    def loss(free):
        scene = Scene.from_classical(
            STAR,
            (
                Planet(
                    jnp.ones(capacity),
                    LambertianPhysicalModel(Ag=jnp.full(capacity, 0.3)),
                ),
            ),
            star_mass_Msun=1.0,
            planet_mass_Msun=free["mass"],
            dist_pc=10.0,
            epoch=Epoch(2451545.0),
            epoch_d=jnp.zeros(capacity),
            order=tuple(range(capacity)),
            valid=np.arange(capacity) < count,
            **{k: v for k, v in free.items() if k != "mass"},
        )
        return jnp.sum(scene.positions(TIMES) ** 2)

    value, grads = jax.value_and_grad(loss)(free)
    assert np.isfinite(float(value))
    for name, g in grads.items():
        assert np.all(np.isfinite(np.asarray(g))), name
    # Real planets still respond; padded slots are inert for every input.
    assert np.any(np.asarray(grads["a_AU"])[:count] != 0.0)
    for name, g in grads.items():
        np.testing.assert_array_equal(np.asarray(g)[count:], 0.0, err_msg=name)


class _CompileLog(logging.Handler):
    """Collect the names of programs XLA compiles."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.names = []

    def emit(self, record):
        match = re.search(r"Finished XLA compilation of (\S+)", record.getMessage())
        if match:
            self.names.append(match.group(1))


def _solve_compiles(builds):
    """Count the orbit-solve programs compiled while positions are read."""
    handler = _CompileLog()
    logger = logging.getLogger("jax")
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        with jax.log_compiles():
            for scene in builds:
                jax.block_until_ready(scene.positions(TIMES))
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
    return sum("_masked_solve" in name for name in handler.names)


def test_one_solve_compile_across_planet_counts():
    """Fails if worlds of different planet counts each compile their own solve.

    Control: the same counts without padding compile one program per count.
    Counts and the capacity are unusual so no earlier test warmed them.
    """
    counts = (13, 14, 15)
    plain = _solve_compiles([_scene(k, k, seed=k) for k in counts])
    padded = _solve_compiles([_scene(k, 19, seed=k) for k in counts])
    assert plain == len(counts)
    assert padded == 1


def test_from_scenes_capacity_compiles_one_solve():
    """Fails if padding with ``from_scenes`` compiles per planet count."""
    counts = (7, 8, 9)
    builds = [Scene.from_scenes([_scene(k, k, seed=k)], capacity=23) for k in counts]
    assert _solve_compiles(builds) == 1
