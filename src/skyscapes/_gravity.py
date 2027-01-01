"""Surface gravity of a planet from its mass and radius."""

import equinox as eqx
import jax.numpy as jnp
from hwoutils import constants as const
from hwoutils.constants import G_si, Mearth2kg, Msun2kg, Rearth2m
from jaxtyping import Array

from .geometry import Geometry

_DEX = 0.02  # tol: physical, a gravity that is written with three digits


def log_gravity_cgs_from_mass_radius(mass_Mearth: Array, radius_Rearth: Array) -> Array:
    """Log10 surface gravity [cm/s^2] from mass and radius in Earth units.

    Args:
        mass_Mearth: Planet mass [Earth masses].
        radius_Rearth: Planet radius [Earth radii].

    Returns:
        Log10 of the surface gravity in cm/s^2, same shape as the inputs.
    """
    g_si = G_si * mass_Mearth * Mearth2kg / (radius_Rearth * Rearth2m) ** 2
    return jnp.log10(g_si * (const.nm2cm / const.nm2m))


def log_gravity_cgs_at(geometry: Geometry, stated: Array | None) -> Array:
    """Gravity of the planets of a geometry record, which a stated one has to match.

    Args:
        geometry: The planets' geometry record from a ``Scene``. A planet of unknown
            mass has a gravity of NaN.
        stated: Log10 gravity [cm/s^2] that a model states, shape ``(K,)``, or None.

    Returns:
        Log10 gravity [cm/s^2], shape ``(K,)``: the stated one if there is one.

    Raises:
        EquinoxRuntimeError: If a stated gravity is not that of the planet's mass and
            radius. A planet of unknown mass, or of none, takes any.
    """
    # Idle slots have neither mass nor radius; keep their slopes finite.
    mass = jnp.where(geometry.present, geometry.mass_Msun, 1.0)
    radius = jnp.where(geometry.present, geometry.Rp_Rearth, 1.0)
    own = log_gravity_cgs_from_mass_radius(mass * (Msun2kg / Mearth2kg), radius)
    if stated is None:
        return own
    differs = geometry.present & (mass > 0) & (jnp.abs(stated - own) > _DEX)
    return eqx.error_if(
        stated,
        differs,
        "the atmosphere states another gravity than the mass and radius of "
        "its planet give: leave log_gravity_cgs out",
    )
