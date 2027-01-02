"""Temperature against pressure."""

from __future__ import annotations

from abc import abstractmethod

import equinox as eqx
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array

from ..._dtype import _working_dtype
from .gases import require_one_number


class AbstractTPProfile(eqx.Module, strict=True):
    """Temperature against pressure in one planet."""

    @abstractmethod
    def temperature(self, pressure_bar: Array) -> Array:
        """Temperature at pressures.

        Args:
            pressure_bar: Pressures [bar], any shape.

        Returns:
            Temperature [K], in the shape of the pressures.
        """


class PowerLawTPProfile(AbstractTPProfile):
    """Power law ``T(P) = T_eq * P^alpha``.

    Attributes:
        T_eq_K: Temperature at 1 bar [K].
        T_alpha: Exponent.
    """

    T_eq_K: Array = eqx.field(converter=as_float_leaf)
    T_alpha: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """One planet, one law."""
        require_one_number(self, "T_eq_K", "T_alpha")

    def temperature(self, pressure_bar: Array) -> Array:
        """The power law.

        Args:
            pressure_bar: Pressures [bar], any shape.

        Returns:
            Temperature [K], in the shape of the pressures.
        """
        return self.T_eq_K * jnp.asarray(pressure_bar) ** self.T_alpha


class PolynomialTPProfile(AbstractTPProfile):
    """Polynomial in the logarithm ``T(P) = sum_i a_i (log10 P[bar])**i``.

    Published thermal spectra of an Earth twin are given in this form.

    Attributes:
        coefficients: ``a_0 ... a_n`` [K], shape ``(n + 1,)``. One number is an
            atmosphere of one temperature.
    """

    coefficients: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """One planet, one polynomial."""
        if jnp.ndim(self.coefficients) != 1:
            raise ValueError(
                f"coefficients has the shape {jnp.shape(self.coefficients)}, and an "
                "Atmosphere describes one planet: give (a_0, ..., a_n)"
            )

    def temperature(self, pressure_bar: Array) -> Array:
        """The polynomial.

        Args:
            pressure_bar: Pressures [bar], any shape.

        Returns:
            Temperature [K], in the shape of the pressures.
        """
        dtype = _working_dtype(pressure_bar, self.coefficients)
        logp = jnp.log10(jnp.asarray(pressure_bar, dtype=dtype))
        powers = logp[..., None] ** jnp.arange(len(self.coefficients), dtype=jnp.int32)
        return powers @ self.coefficients
