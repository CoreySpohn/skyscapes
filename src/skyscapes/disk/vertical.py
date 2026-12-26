"""Vertical profiles of a parametric disk: unit-integral laws Z(z; r) in AU^-1.

The integral of Z over height is one at every radius, so the scale height does
not trade against flux. Each law also supplies a height bound, conservative
over a radial interval, that the line-of-sight integrator uses for coverage.
"""

import math
from abc import abstractmethod
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf, require_range
from jax.scipy.special import gammaln
from jaxtyping import Array


class AbstractVerticalProfile(eqx.Module):
    """A unit-integral vertical law ``Z(z; r)`` [AU^-1] with a flaring height.

    The height is ``h(r) = e_folding_height_AU (r / height_radius_AU)^flaring_index``.
    ``height_bounds`` is conservative over a radial interval for a monotone
    ``h``, which a power law with ``flaring_index >= 0`` is, convex flaring
    (``flaring_index > 1``) included.

    Attributes:
        e_folding_height_AU: Height at ``height_radius_AU`` at which the
            law falls to 1/e of its midplane value [AU].
        flaring_index: Power-law index of the height with radius.
        height_radius_AU: Static radius at which the height is quoted [AU].
        smooth: Whether the law has no kink in the midplane. The line of sight is
            integrated in two parts through a law that has one.
    """

    smooth: ClassVar[bool] = True
    e_folding_height_AU: eqx.AbstractVar[Array]
    flaring_index: eqx.AbstractVar[Array]
    height_radius_AU: eqx.AbstractVar[float]

    def __check_init__(self):
        """Refuse a height that is not positive and one that falls with radius."""
        require_range("e_folding_height_AU", self.e_folding_height_AU, 0, open_low=True)
        require_range("height_radius_AU", self.height_radius_AU, 0, open_low=True)
        require_range("flaring_index", self.flaring_index, 0)

    def height_AU(self, r_AU: Array) -> Array:
        """The e-folding height ``h(r)`` [AU], finite at ``r = 0``.

        Args:
            r_AU: In-plane radius [AU]; zero reads the height at
                ``height_radius_AU`` (every density vanishes at the origin).

        Returns:
            Height [AU], the shape of ``r_AU``.
        """
        ratio = jnp.where(r_AU > 0, r_AU / self.height_radius_AU, 1.0)
        # Faster than a power, which a CPU takes one by one.
        return self.e_folding_height_AU * jnp.exp(self.flaring_index * jnp.log(ratio))

    @abstractmethod
    def __call__(self, z_AU: Array, r_AU: Array) -> Array:
        """Vertical law at height ``z_AU`` and radius ``r_AU`` [AU^-1].

        Args:
            z_AU: Height above the midplane [AU].
            r_AU: In-plane radius [AU], broadcastable with z_AU.

        Returns:
            ``Z(z; r)``, the broadcast shape.
        """

    @abstractmethod
    def _tail_heights(self, tail_tolerance: float) -> Array:
        """Number of e-folding heights beyond which the law is below the tolerance."""

    def height_bounds(self, r_lo_AU, r_hi_AU, tail_tolerance: float) -> Array:
        """Height outside which the law is below ``tail_tolerance`` of its midplane.

        Conservative over every radius in ``[r_lo_AU, r_hi_AU]`` for a monotone
        height: the larger of the two end heights times the tail height count.

        Args:
            r_lo_AU: Smallest radius of the interval [AU]; zero reads ``r_hi_AU``.
            r_hi_AU: Largest radius of the interval [AU].
            tail_tolerance: Fraction of the midplane value that may be omitted.

        Returns:
            The bound [AU], the broadcast shape of the radii.
        """
        r_lo_AU = jnp.where(r_lo_AU > 0, r_lo_AU, r_hi_AU)
        largest = jnp.maximum(self.height_AU(r_lo_AU), self.height_AU(r_hi_AU))
        return self._tail_heights(tail_tolerance) * largest


class GaussianVerticalProfile(AbstractVerticalProfile):
    """Gaussian vertical law ``Z = exp(-(z / h)^2) / (sqrt(pi) h)``.

    ``h`` is the e-folding height, ``sqrt(2)`` times the Gaussian standard
    deviation. ExoVista's opening angle ``hor`` (the standard deviation over
    radius) maps to ``h = sqrt(2) hor r``: ``flaring_index = 1`` and
    ``e_folding_height_AU = sqrt(2) hor height_radius_AU``.

    Attributes:
        e_folding_height_AU: e-folding height at ``height_radius_AU`` [AU].
        flaring_index: Power-law index of the height with radius.
        height_radius_AU: Static radius at which the height is quoted [AU].
    """

    e_folding_height_AU: Array = eqx.field(converter=as_float_leaf)
    flaring_index: Array = eqx.field(converter=as_float_leaf)
    height_radius_AU: float = eqx.field(static=True, converter=float)

    def __call__(self, z_AU, r_AU):
        """Gaussian vertical law [AU^-1].

        Args:
            z_AU: Height above the midplane [AU].
            r_AU: Cylindrical radius [AU].

        Returns:
            Vertical density [AU^-1], the broadcast shape of the inputs.
        """
        h = self.height_AU(r_AU)
        return jnp.exp(-((z_AU / h) ** 2)) / (math.sqrt(math.pi) * h)

    def _tail_heights(self, tail_tolerance):
        return math.sqrt(-math.log(tail_tolerance))


class PowerExponentialVerticalProfile(AbstractVerticalProfile):
    """Power-exponential law ``Z = exp(-(|z| / h)^g) / (2 h Gamma(1 + 1/g))``.

    ``g = exponent``; two is the Gaussian (use :class:`GaussianVerticalProfile`
    to keep it fixed), one is the exponential. The power is guarded at the
    midplane, so the exponent has a finite derivative there.

    Below one the law has a sharp point in the midplane. For an exponent of 0.5 a disk
    seen from above is 0.6 percent too faint with 64 nodes along a line of sight, which
    is what a disk may choose by itself, and 0.01 percent with ``n_los_nodes=256``.

    Attributes:
        e_folding_height_AU: e-folding height at ``height_radius_AU`` [AU].
        flaring_index: Power-law index of the height with radius.
        height_radius_AU: Static radius at which the height is quoted [AU].
        exponent: Exponent ``g`` of the law, positive.
    """

    smooth: ClassVar[bool] = False
    e_folding_height_AU: Array = eqx.field(converter=as_float_leaf)
    flaring_index: Array = eqx.field(converter=as_float_leaf)
    height_radius_AU: float = eqx.field(static=True, converter=float)
    exponent: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse an exponent that is not positive."""
        require_range("exponent", self.exponent, 0, open_low=True)

    def __call__(self, z_AU, r_AU):
        """Power-exponential vertical law [AU^-1].

        Args:
            z_AU: Height above the midplane [AU].
            r_AU: Cylindrical radius [AU].

        Returns:
            Vertical density [AU^-1], the broadcast shape of the inputs.
        """
        h = self.height_AU(r_AU)
        scaled = jnp.abs(z_AU) / h
        above = scaled > 0
        safe = jnp.where(above, scaled, jnp.ones_like(scaled))
        power = jnp.where(above, safe**self.exponent, jnp.zeros_like(scaled))
        norm = 2.0 * h * jnp.exp(gammaln(1.0 + 1.0 / self.exponent))
        return jnp.exp(-power) / norm

    def _tail_heights(self, tail_tolerance):
        return (-math.log(tail_tolerance)) ** (1.0 / self.exponent)
