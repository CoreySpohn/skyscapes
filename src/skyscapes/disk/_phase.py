"""Scattering phase functions shared by the disk models."""

import jax.numpy as jnp
from jaxtyping import Array


def henyey_greenstein(cos_phi: Array, g: Array) -> Array:
    """Henyey-Greenstein single-scattering phase function.

    Args:
        cos_phi: Cosine of scattering angle, any broadcastable shape.
        g: Asymmetry parameter in (-1, 1). g > 0 is forward-peaked,
            g < 0 is backward-peaked, g = 0 is isotropic.

    Returns:
        Phase function value, same shape as ``cos_phi``.
    """
    one_minus_g2 = 1.0 - g * g
    # Explicit x * sqrt(x) is faster than pow(x, 1.5) on CPU.
    inner = 1.0 + g * g - 2.0 * g * cos_phi
    denom = inner * jnp.sqrt(inner)
    return one_minus_g2 / (4.0 * jnp.pi * denom)
