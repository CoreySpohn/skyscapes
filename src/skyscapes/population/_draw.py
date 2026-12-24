"""Settings of a planet draw, and the marks of single planets.

The defaults are those of the ExoVista planet generator: circular orbits,
inclinations of up to 5 degrees to the midplane of the system, and planet types by
the ranges of its albedo list.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import priorities
from hwoutils.constants import AU2m, G, G_si, Mearth2kg, Msun2kg, d2s, deg2rad
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from hwoutils.precision import like
from jaxtyping import Array
from orbix.equations.orbit import state_vector_to_keplerian
from orbix.system import FrameOrbit, from_axis_angle, rotate

from ..habitable_zone import HZ_INNER_EEID, HZ_OUTER_EEID
from .orientation import IsotropicInclination

_ISOTROPIC_INCLINATION = IsotropicInclination()  # radians, density sin(i)/2


class PopulationConfig(eqx.Module):
    """Settings of the draw; the defaults are the ExoVista generator's.

    Attributes:
        eccentricity: Eccentricity distribution of the planets on [0, 1], a
            `priorities.AbstractDistribution` such as `kipping_eccentricity()`, or
            ``None`` for circular orbits (the ExoVista default).
        inclination_rad: Distribution of the planet inclination to the system midplane
            in radians, a scalar `priorities.AbstractDistribution` such as
            ``priorities.TruncatedDistribution(IsotropicInclination(), high=0.1)``
            with `skyscapes.population.IsotropicInclination`, or ``None`` for coplanar
            orbits. The default is the ExoVista generator's, uniform on 0 to 5
            degrees.
        earth_candidate_probability: Probability that a planet inside the exoEarth
            candidate box is an exoEarth-candidate type.
        mutual_hill_min: Two planets are too close when they are less than this
            many mutual Hill radii apart, on circular orbits. Stable systems can
            be drawn for the default only.
        max_planets: Planet slots per star. At the published rates a star has
            more than the default with a chance of 3e-12.
    """

    eccentricity: priorities.AbstractDistribution | None = None
    inclination_rad: priorities.AbstractDistribution | None = eqx.field(
        default_factory=lambda: priorities.Uniform(0.0, 5.0 * deg2rad)
    )
    earth_candidate_probability: Array = eqx.field(default=1.0, converter=as_float_leaf)
    mutual_hill_min: Array = eqx.field(default=6.0, converter=as_float_leaf)
    max_planets: int = eqx.field(static=True, default=40)

    def __check_init__(self):
        """Refuse no slots, numbers out of range, and laws beyond a bound orbit."""
        if self.max_planets < 1:
            raise ValueError("max_planets must be at least 1")
        require_range("mutual_hill_min", self.mutual_hill_min, 0.0)
        require_range(
            "earth_candidate_probability", self.earth_candidate_probability, 0.0, 1.0
        )
        for name, top, end in (
            ("eccentricity", 1.0, "1"),
            ("inclination_rad", math.pi, "pi"),
        ):
            law = getattr(self, name)
            if law is None or not is_concrete(support := law.support()):
                continue
            low, high = support
            if bool(jnp.any(low < 0.0)) or bool(jnp.any(high > top)):
                raise ValueError(
                    f"{name} must have support within [0, {end}]: cut the law with "
                    f"priorities.TruncatedDistribution(law, high={end})"
                )


def _unit_uniform(key, shape, ref):
    """Draw on [0, 1) with bounds in the same precision as the output."""
    return jax.random.uniform(
        key, shape, dtype=ref.dtype, minval=like(0.0, ref), maxval=like(1.0, ref)
    )


def _draw_angle(key, shape, ref):
    """Draw an azimuth in radians at the working precision."""
    return priorities.Uniform(like(0.0, ref), like(math.tau, ref)).sample(key, shape)


def _draw_inclination(key, shape, ref):
    """Draw an isotropic inclination in radians at the working precision."""
    q = _unit_uniform(key, shape, ref)
    return _ISOTROPIC_INCLINATION.icdf(q)


def _draw_tilt(config, key, shape, ref):
    """Draw planet inclinations to the midplane [rad]; zero when coplanar."""
    if config.inclination_rad is None:
        return jnp.zeros(shape, dtype=ref.dtype)
    return config.inclination_rad.sample(key, shape)


def earth_like(a_AU, radius_Rearth, luminosity_Lsun):
    """Whether a planet is an exoEarth candidate (``get_earth_like_planet_indices``).

    The scaled semi-major axis ``a / sqrt(L)`` lies in
    ``[HZ_INNER_EEID, HZ_OUTER_EEID)``
    and the radius in ``[0.8 / sqrt(a_scaled), 1.4)`` Earth radii (Stark et al.
    2019, the same box the ExoVista planet-type table uses for exoEarth candidates).

    Args:
        a_AU: Semi-major axis [AU].
        radius_Rearth: Planet radius [Earth radii].
        luminosity_Lsun: Host luminosity [solar luminosities].

    Returns:
        Boolean flag, true for an exoEarth candidate, broadcast over the inputs.
    """
    return _earth_like(a_AU, radius_Rearth, luminosity_Lsun, xp=jnp)


def _earth_like(a_AU, radius_Rearth, luminosity_Lsun, *, xp):
    """Evaluate the candidate box on host FITS values or traced population arrays."""
    a_scaled = a_AU / xp.sqrt(luminosity_Lsun)
    lower_r = 0.8 / xp.sqrt(a_scaled)
    return (
        (a_scaled >= HZ_INNER_EEID)
        & (a_scaled < HZ_OUTER_EEID)
        & (radius_Rearth >= lower_r)
        & (radius_Rearth < 1.4)
    )


def _type_weights(types, config, a_scaled, radius):
    """Weights of the types whose ranges hold a planet, or of a Mars if none does."""
    r_lo = jnp.where(
        types.earth_candidate,
        types.radius_min_Rearth / jnp.sqrt(a_scaled)[..., None],
        types.radius_min_Rearth,
    )
    fits = (
        (r_lo <= radius[..., None])
        & (radius[..., None] < types.radius_max_Rearth)
        & (types.a_min_AU <= a_scaled[..., None])
        & (a_scaled[..., None] < types.a_max_AU)
    )
    weight = types.weight * fits
    in_box = jnp.any(fits & types.earth_candidate, axis=-1, keepdims=True)
    p_eec = like(config.earth_candidate_probability, types.weight)

    def shares(group):
        total = jnp.sum(weight * group, axis=-1, keepdims=True)
        return weight * group / jnp.where(total > 0, total, 1.0)

    candidate = types.earth_candidate
    split = p_eec * shares(candidate) + (1.0 - p_eec) * shares(~candidate)
    weight = jnp.where(in_box, split, weight)
    fallback = types.names.index("Mars") if "Mars" in types.names else 0
    is_fallback = jnp.arange(len(types.names)) == fallback
    held = jnp.any(weight > 0, axis=-1, keepdims=True)
    return jnp.where(held, weight, like(is_fallback, weight))


def _sample_types(key, types, config, a_scaled, radius):
    """Draw a type for each planet."""
    cum = jnp.cumsum(_type_weights(types, config, a_scaled, radius), axis=-1)
    draw = _unit_uniform(key, radius.shape, cum) * cum[..., -1]
    index = jnp.sum(cum <= draw[..., None], axis=-1)
    return jnp.minimum(index, len(types.names) - 1)


def _sky_elements(
    a_AU, e, inc, node, peri, anom, mass_Mearth, star_mass_Msun, mid_inc, mid_pa
):
    """Turn the elements of one planet from its midplane to the sky.

    Returns the eccentricity, the inclination, the position angle of the node, the
    argument of periapsis and the mean anomaly, all angles in radians.
    """
    total_mass = star_mass_Msun * Msun2kg + mass_Mearth * Mearth2kg
    orbit = FrameOrbit.from_classical(
        a_AU,
        e,
        inc,
        node,
        peri,
        anom,
        mu_AU3_per_d2=G * total_mass,
        epoch_d=like(0.0, a_AU),
    )
    r, v = orbit.to_cartesian()
    tilt = from_axis_angle(like([1.0, 0.0, 0.0], mid_inc), mid_inc)
    turn = from_axis_angle(like([0.0, 0.0, 1.0], mid_pa), mid_pa)

    def to_sky(vector):
        # The generator's midplane uses conventional Cartesian x/y ordering.
        vector = rotate(turn, rotate(tilt, vector[jnp.array([1, 0, 2])]))
        return vector * like([-1.0, 1.0, -1.0], vector)

    _, e_sky, i, big_w, w, m = state_vector_to_keplerian(
        to_sky(r) * AU2m, to_sky(v) * (AU2m / d2s), G_si * total_mass
    )
    return e_sky, i, big_w, w, m
