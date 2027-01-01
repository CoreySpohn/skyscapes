"""The ground: its albedo and its temperature. It shines with one minus the albedo."""

from __future__ import annotations

from abc import abstractmethod

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostGrid, as_float_leaf, optional
from jaxtyping import Array
from optixstuff.spectral import same_wavelength

from .gases import require_log_share, require_one_number


class AbstractSurface(eqx.Module, strict=True):
    """A matte ground.

    Attributes:
        log_albedo: Log10 of the albedo, or of what scales it.
        temperature_K: Temperature of the ground [K], or None for that of the air
            above it.
    """

    log_albedo: eqx.AbstractVar[Array]
    temperature_K: eqx.AbstractVar[Array | None]

    @abstractmethod
    def albedo(self, wavelength_nm: np.ndarray) -> Array:
        """Albedo at wavelengths.

        Args:
            wavelength_nm: Host array of wavelengths [nm].

        Returns:
            Albedo at each of them.
        """


class FlatSurface(AbstractSurface):
    """A gray ground. ``log_albedo = -inf`` is a black one.

    Attributes:
        log_albedo: Log10 of the albedo.
        temperature_K: See :class:`AbstractSurface`.
    """

    log_albedo: Array = eqx.field(converter=as_float_leaf)
    temperature_K: Array | None = eqx.field(
        default=None, kw_only=True, converter=optional(as_float_leaf)
    )

    def __check_init__(self):
        """Refuse an albedo where its logarithm is asked for."""
        require_one_number(self, "log_albedo")
        require_log_share(self, "log_albedo")

    def albedo(self, wavelength_nm: np.ndarray) -> Array:
        """The same albedo at each wavelength.

        Args:
            wavelength_nm: Host array of wavelengths [nm]; only its shape is used.

        Returns:
            Albedo at each of them.
        """
        return 10.0**self.log_albedo * jnp.ones(np.shape(wavelength_nm))


class WavelengthDependentSurface(AbstractSurface):
    """A ground whose albedo changes with wavelength.

    The albedo is ``10**log_albedo * spectrum``, the shape read as a straight line in
    wavelength between its knots (the red edge of leaves, water, snow). Models of two
    spectral ranges read it each on its own grid, which its knots must cover.

    Attributes:
        log_albedo: Log10 of what the shape is multiplied by.
        wavelength_nm: Ascending knots [nm] of the shape, static.
        spectrum: Shape of the albedo at the knots.
        temperature_K: See :class:`AbstractSurface`.
    """

    log_albedo: Array = eqx.field(converter=as_float_leaf)
    wavelength_nm: HostGrid = eqx.field(static=True, converter=HostGrid)
    spectrum: Array = eqx.field(converter=as_float_leaf)
    temperature_K: Array | None = eqx.field(
        default=None, kw_only=True, converter=optional(as_float_leaf)
    )

    def __check_init__(self):
        """Refuse knots out of order or without a value each."""
        require_one_number(self, "log_albedo")
        knots = self.wavelength_nm.values
        if np.any(np.diff(knots) <= 0) or jnp.shape(self.spectrum) != knots.shape:
            raise ValueError("spectrum needs one value at each ascending wavelength_nm")

    def albedo(self, wavelength_nm: np.ndarray) -> Array:
        """The shape times its scale.

        Args:
            wavelength_nm: Host array of wavelengths [nm].

        Returns:
            Albedo at each of them.

        Raises:
            ValueError: If the knots do not cover the wavelengths.
        """
        knots = self.wavelength_nm.values
        low, high = knots[0], knots[-1]
        at = np.asarray(wavelength_nm, np.float64)
        below = (at < low) & ~same_wavelength(at, low)
        above = (at > high) & ~same_wavelength(at, high)
        if np.any(below | above):
            raise ValueError(
                f"the ground is given from {low:g} to {high:g} nm, but the model "
                f"reads it from {at.min():g} to {at.max():g} nm"
            )
        dtype = self.spectrum.dtype
        shape = jnp.interp(
            jnp.asarray(np.clip(at, low, high), dtype=dtype),
            jnp.asarray(knots, dtype=dtype),
            self.spectrum,
        )
        return 10.0**self.log_albedo * shape
