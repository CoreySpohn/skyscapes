"""Temperature-pressure profile components."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array

from ...._dtype import _working_dtype
from .base import AbstractTPProfile


class PowerLawTPProfile(AbstractTPProfile):
    """Power-law T-P profile: ``T(P) = T_eq * P^alpha``.

    Attributes:
        T_eq_K: Reference temperature at 1 bar [K], shape ``(K,)``.
        T_alpha: Power-law exponent, shape ``(K,)``.
    """

    T_eq_K: Array = eqx.field(converter=as_float_leaf)
    T_alpha: Array = eqx.field(converter=as_float_leaf)

    def temperature(self, pressure_bar: Array, k: int = 0) -> Array:
        """Temperature [K] of planet ``k`` at ``pressure_bar``.

        Args:
            pressure_bar: Pressures [bar], any shape.
            k: Planet index along the ``K`` axis.

        Returns:
            Temperature [K], same shape as ``pressure_bar``.
        """
        return self.T_eq_K[k] * pressure_bar ** self.T_alpha[k]

    def compute_Tarr(self, rt_engine, k: int = 0) -> Array:
        """Temperatures of planet ``k`` on the engine's layer pressures.

        Args:
            rt_engine: ExoJAX radiative-transfer engine; supplies the layer
                pressures.
            k: Planet index along the ``K`` axis.

        Returns:
            Layer temperatures [K], shape ``(n_layers,)``.
        """
        return rt_engine.powerlaw_temperature(self.T_eq_K[k], self.T_alpha[k])


class PolynomialTPProfile(AbstractTPProfile):
    """Polynomial T-P profile: ``T(P) = sum_i a_i (log10 P[bar])**i``.

    The form used to describe an Earth-twin atmosphere in published
    thermal-emission studies. Coefficients are PyTree leaves; an
    isothermal atmosphere is ``a = (T, 0, ..., 0)``.

    Attributes:
        coefficients: Polynomial coefficients ``a_0 ... a_n`` in kelvin,
            shape ``(K, n + 1)``.
    """

    coefficients: Array = eqx.field(converter=as_float_leaf)

    def temperature(self, pressure_bar: Array, k: int = 0) -> Array:
        """Temperature [K] of planet ``k`` at ``pressure_bar``.

        Args:
            pressure_bar: Pressures [bar], any shape.
            k: Planet index along the ``K`` axis.

        Returns:
            Temperature [K], same shape as ``pressure_bar``.
        """
        dtype = _working_dtype(pressure_bar, self.coefficients)
        logp = jnp.log10(jnp.asarray(pressure_bar, dtype=dtype))
        powers = logp[..., None] ** jnp.arange(
            self.coefficients.shape[-1], dtype=jnp.int32
        )
        return powers @ self.coefficients[k]

    def compute_Tarr(self, rt_engine, k: int = 0) -> Array:
        """Temperatures of planet ``k`` on the engine's layer pressures.

        Args:
            rt_engine: ExoJAX radiative-transfer engine; supplies the layer
                pressures [bar].
            k: Planet index along the ``K`` axis.

        Returns:
            Layer temperatures [K], shape ``(n_layers,)``.
        """
        coefficients = self.coefficients[k]
        pressure = jnp.asarray(np.asarray(rt_engine.pressure), dtype=coefficients.dtype)
        logp = jnp.log10(pressure)
        powers = logp[:, None] ** jnp.arange(coefficients.shape[-1], dtype=jnp.int32)
        return powers @ coefficients
