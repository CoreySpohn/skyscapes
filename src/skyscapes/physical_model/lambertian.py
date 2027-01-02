"""Gray Lambertian physical model -- analytic phase, no wavelength dependence."""

from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import Rearth2AU
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from jaxtyping import Array

from .._repr import fmt_scalar_or_array
from .base import AbstractPhysicalModel


def lambert_phase(phase_angle_rad: Array) -> Array:
    """Lambert phase on [0, pi], clipped at zero to suppress endpoint roundoff.

    Phi(b) = (sin(b) + (pi - b) cos(b)) / pi. Near new phase, a series in
    the distance from pi preserves the cubic crescent as the terms cancel.
    Clipping keeps reflected light nonnegative at new phase.

    Args:
        phase_angle_rad: Star-planet-observer phase angle [rad], in [0, pi].

    Returns:
        Dimensionless Lambert phase function, same shape as the input; one at
        zero phase angle.

    Raises:
        ValueError: If a known phase angle lies beyond pi, such as one in degrees.
    """
    if is_concrete(phase_angle_rad) and np.any(np.abs(phase_angle_rad) > 3.1416):
        raise ValueError("phase_angle_rad is in radians, at most pi")
    sin_b = jnp.sin(phase_angle_rad)
    cos_b = jnp.cos(phase_angle_rad)
    direct = sin_b + (jnp.pi - phase_angle_rad) * cos_b
    # Trigonometric argument reduction preserves the distance from pi even
    # when pi itself is not representable at the input dtype.
    delta = jnp.arctan2(sin_b, -cos_b)
    d2 = delta * delta
    # sin(delta) - delta*cos(delta), through degree 13. At delta <= 1/4
    # the first omitted term is smaller than one float64 epsilon of the sum.
    series = (
        delta
        * d2
        * (
            1 / 3
            + d2
            * (
                -1 / 30
                + d2
                * (1 / 840 + d2 * (-1 / 45360 + d2 * (1 / 3991680 - d2 / 518918400)))
            )
        )
    )
    near_new = (phase_angle_rad >= jnp.pi - 0.25) & (phase_angle_rad <= jnp.pi)
    numerator = jnp.where(near_new, series, direct)
    return jnp.where(
        phase_angle_rad == jnp.pi,
        jnp.zeros_like(numerator),
        jnp.maximum(numerator / jnp.pi, 0.0),
    )


def reflected_contrast(phase_angle_rad, star_planet_distance_AU, Ag, Rp_Rearth):
    """Return Ag Phi(beta) (Rp/r)^2 for broadcast-compatible input arrays.

    Geometry comes from orbix. Radius is in Earth radii, distance in AU,
    and Ag is geometric albedo (possibly wavelength dependent).

    Args:
        phase_angle_rad: Star-planet-observer phase angle [rad].
        star_planet_distance_AU: Star-planet distance [AU].
        Ag: Geometric albedo, dimensionless; may depend on wavelength.
        Rp_Rearth: Planet radius [Earth radii].

    Returns:
        Contrast (planet-to-star flux ratio), broadcast shape of the inputs.
    """
    return (
        Ag
        * lambert_phase(phase_angle_rad)
        * (Rp_Rearth * Rearth2AU / star_planet_distance_AU) ** 2
    )


_BRIGHTEST = 2.0  # tol: physical, geometric albedo that no known body reaches


class LambertianPhysicalModel(AbstractPhysicalModel):
    """Lambertian reflector.

    Attributes:
        Ag: Geometric albedo, a share and not percent, shape ``(K,)``, or one number for
            all planets.
        lights: Reflected light alone.
        planet_fields: Names of the fields that go by planet.
    """

    Ag: Array = eqx.field(converter=as_float_leaf)
    lights: ClassVar[tuple[str, ...]] = ("reflected",)
    planet_fields: ClassVar[tuple[str, ...]] = ("Ag",)

    def __check_init__(self):
        """Require an albedo that a planet can have."""
        # The brightest body known is Enceladus with 1.4. More is likely in percent.
        require_range("Ag, a share and not percent,", self.Ag, 0.0, _BRIGHTEST)

    def _read(self, wavelength_nm, geometry, lights):
        """``Ag Phi(beta) (Rp / r)^2``, the same at every wavelength."""
        contrast = reflected_contrast(
            geometry.phase_rad,
            geometry.star_planet_distance_AU,
            jnp.atleast_1d(self.Ag)[:, None],
            geometry.Rp_Rearth[:, None],
        )
        waves = jnp.asarray(wavelength_nm)
        dtype = jnp.result_type(contrast, waves)
        shape = (waves.size, *contrast.shape)
        return jnp.broadcast_to(contrast.astype(dtype), shape), None

    def __repr__(self) -> str:
        """One-line summary of geometric albedo.

        Returns:
            One-line summary string.
        """
        ag = fmt_scalar_or_array(self.Ag)
        return f"LambertianPhysicalModel(Ag={ag})"
