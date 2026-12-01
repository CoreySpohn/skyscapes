"""The population vis-viva form agrees with the orbix state-vector conversion."""

import jax
import jax.numpy as jnp
import numpy as np
from orbix.equations import state_vector_to_keplerian

from skyscapes.scene.scene import _state_a_e

_MU = 2.959122082855911e-4  # G * 1 Msun [AU^3/day^2]
# (a [AU], e): bound, near-circular and highly eccentric orbits.
_ORBITS = [
    (1.0, 0.0167),
    (5.2, 0.048),
    (0.4, 0.2),
    (30.0, 0.9),
    (2.0, 1e-6),
    (1.0, 0.9),
]
_MEAN_ANOMALIES = (0.3, 2.0, 4.5)
# The scene path calls the orbix function itself. The population form differs
# from it only by formula-order round-off: observed within 6 ULP in a. The
# eccentricity difference is 2.3e-16 absolute (an ULP of a tiny eccentricity is
# not a useful scale).
_A_ULPS = 8
_E_ABS = 1e-15


def _states():
    rng = np.random.default_rng(7)
    states = []
    for a, e in _ORBITS:
        for mean_anomaly in _MEAN_ANOMALIES:
            anomaly = mean_anomaly
            for _ in range(50):
                anomaly -= (anomaly - e * np.sin(anomaly) - mean_anomaly) / (
                    1 - e * np.cos(anomaly)
                )
            x = a * (np.cos(anomaly) - e)
            y = a * np.sqrt(1 - e * e) * np.sin(anomaly)
            radius = a * (1 - e * np.cos(anomaly))
            rate = np.sqrt(_MU / a**3)
            vx = -a * a * rate * np.sin(anomaly) / radius
            vy = a * a * rate * np.sqrt(1 - e * e) * np.cos(anomaly) / radius
            rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            states.append((rotation @ [x, y, 0.0], rotation @ [vx, vy, 0.0]))
    return np.array([s[0] for s in states]), np.array([s[1] for s in states])


def _population_a(position, velocity, mu):
    """The vis-viva form used for bound slots in the population exoEarth flag."""
    energy = 2 / np.linalg.norm(position, axis=-1) - np.sum(velocity**2, axis=-1) / mu
    return 1 / energy


def test_scene_and_population_semimajor_axes_match_orbix():
    position, velocity = _states()
    mu = np.full(len(position), _MU)
    scene_a, scene_e = _state_a_e(position, velocity, mu)
    pop_a = _population_a(position, velocity, mu)
    with jax.enable_x64():
        read = jax.vmap(state_vector_to_keplerian)
        orbix_a, orbix_e, *_ = read(
            jnp.asarray(position), jnp.asarray(velocity), jnp.asarray(mu)
        )
    orbix_a, orbix_e = np.asarray(orbix_a), np.asarray(orbix_e)
    a_ulps = np.abs(orbix_a - scene_a) / np.spacing(np.abs(scene_a))
    pop_ulps = np.abs(orbix_a - pop_a) / np.spacing(np.abs(pop_a))
    e_diff = np.abs(orbix_e - scene_e)
    print(
        f"max |a| difference: scene {a_ulps.max():.1f} ULP, population "
        f"{pop_ulps.max():.1f} ULP; max |e| difference {e_diff.max():.2e}"
    )
    assert a_ulps.max() <= _A_ULPS
    assert pop_ulps.max() <= _A_ULPS
    assert e_diff.max() <= _E_ABS
