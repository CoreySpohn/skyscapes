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
    one_minus_g2 = (1.0 - g) * (1.0 + g)
    # 1 + g^2 - 2 g cos_phi as a sum of two positive parts: the plain form cancels in
    # the forward peak, and at g = 0.999 loses a tenth of it in float32.
    inner = jnp.where(
        g > 0,
        (1.0 - g) ** 2 + 2.0 * g * (1.0 - cos_phi),
        (1.0 + g) ** 2 - 2.0 * g * (1.0 + cos_phi),
    )
    # Keep the power. Compiled for a CPU by JAX 0.12, a division by x * sqrt(x) can
    # return wrong values without an error when a sum over an axis of length one
    # follows (https://github.com/openxla/xla/issues/49836).
    return one_minus_g2 / (4.0 * jnp.pi) * inner**-1.5
