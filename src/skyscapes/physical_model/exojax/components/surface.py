"""Ground components: what reflects, and by one less than that what emits."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostGrid, as_float_leaf
from jaxtyping import Array
from optixstuff.spectral import same_wavelength

from .base import AbstractSurface, of_planet
from .mmr_profile import check_log_shares


class WavelengthDependentSurface(AbstractSurface):
    """A ground whose albedo changes with wavelength.

    The albedo is ``10**log_albedo * spectrum``: ``log_albedo`` is a
    fittable scaling per planet and ``spectrum`` a shape (vegetation red edge,
    water, snow, ...) shared across planets, read as a straight line in
    wavelength between its knots. Each model reads it on its own grid, so one
    ground serves reflected and thermal light; its knots must cover that grid.

    Attributes:
        log_albedo: Log10 surface albedo scaling per planet, shape ``(K,)``.
        wavelength_nm: Ascending knots [nm] of the shape, static.
        spectrum: Shape of the albedo at the knots.
    """

    log_albedo: Array = eqx.field(converter=as_float_leaf)
    wavelength_nm: HostGrid = eqx.field(static=True, converter=HostGrid)
    spectrum: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse knots out of order or without a value each."""
        knots = self.wavelength_nm.values
        if np.any(np.diff(knots) <= 0) or jnp.shape(self.spectrum) != knots.shape:
            raise ValueError("spectrum needs one value at each ascending wavelength_nm")

    def compute_refl(self, k: int, wavelength_nm: np.ndarray) -> Array:
        """Albedo of planet ``k``'s ground.

        Args:
            k: Planet index.
            wavelength_nm: Host array of wavelengths [nm].

        Returns:
            Albedo at each wavelength.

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
        return (10.0 ** of_planet(self.log_albedo, k)) * shape


class FlatSurface(AbstractSurface):
    """A gray ground. ``log_albedo = -inf`` is a black one.

    Attributes:
        log_albedo: Log10 surface albedo per planet, shape ``(K,)``.
    """

    log_albedo: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse an albedo where its logarithm is asked for."""
        check_log_shares(self, "log_albedo")

    def compute_refl(self, k: int, wavelength_nm: np.ndarray) -> Array:
        """Albedo of planet ``k``'s ground.

        Args:
            k: Planet index.
            wavelength_nm: Host array of wavelengths [nm]; only its shape
                is used.

        Returns:
            The same albedo at each wavelength.
        """
        return (10.0 ** of_planet(self.log_albedo, k)) * jnp.ones(
            np.shape(wavelength_nm)
        )
