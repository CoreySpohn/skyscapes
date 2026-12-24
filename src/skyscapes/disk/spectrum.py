"""Scattering spectra of a parametric disk: colour relative to a reference wavelength.

A spectrum is dimensionless and equals one at its declared reference
wavelength, so the disk's level carries the absolute scale there. Tabulated
spectra own their ``Knots``, are interpolated by local cubics, cover exactly their
knot range and are NaN outside it (no extrapolation). A local cubic takes as slope at
each knot the mean of the slopes of the straight lines on its two sides, and at the
two ends that of the one line, so a value moves the curve only near its own knot. The
curve and its slope are continuous, its curvature is not: this is not the spline that
SciPy's ``CubicSpline`` draws.
"""

from abc import abstractmethod

import equinox as eqx
import interpax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array
from optixstuff.spectral import Knots, as_knots

from ._phase import henyey_greenstein


def _interpolate(knots: Knots, values: Array, wavelength_nm: Array) -> Array:
    """Local cubics through tabulated values; NaN outside the knots."""
    wave = jnp.asarray(wavelength_nm)
    dtype = jnp.result_type(wave, values)
    grid = knots.array(dtype)
    out = interpax.interp1d(
        wave.reshape(-1).astype(dtype),
        grid,
        values,
        method="cubic",
        extrap=jnp.asarray(jnp.nan, dtype=dtype),
    )
    return out.reshape(wave.shape)


class AbstractScatteringSpectrum(eqx.Module):
    """Relative scattering spectrum, one at ``reference_wavelength_nm``.

    Attributes:
        knots_nm: Static wavelength knots [nm], a ``Knots``.
        reference_wavelength_nm: Static wavelength at which the spectrum is one
            [nm], inside the knots.
    """

    knots_nm: eqx.AbstractVar[Knots]
    reference_wavelength_nm: eqx.AbstractVar[float]

    def __check_init__(self):
        """Require the reference wavelength inside the knots."""
        knots = self.knots_nm.nm
        if not knots[0] <= self.reference_wavelength_nm <= knots[-1]:
            raise ValueError(
                f"reference_wavelength_nm {self.reference_wavelength_nm} lies "
                f"outside the knots [{knots[0]}, {knots[-1]}] nm"
            )

    @abstractmethod
    def _unnormalized(self, wavelength_nm: Array) -> Array:
        """The spectrum before division by its value at the reference."""

    def __call__(self, wavelength_nm: Array) -> Array:
        """Relative spectrum at wavelengths [nm]; NaN outside the knots.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.

        Returns:
            Dimensionless spectrum, the shape of ``wavelength_nm``.
        """
        wave = jnp.asarray(wavelength_nm)
        wave = wave.astype(jnp.result_type(wave, 1.0))
        reference = jnp.full((1,), self.reference_wavelength_nm, dtype=wave.dtype)
        return self._unnormalized(wave) / self._unnormalized(reference)[0]

    def spectral_breaks_nm(self) -> np.ndarray:
        """The wavelength knots [nm].

        Returns:
            1-D array of the knots [nm].
        """
        return self.knots_nm.nm


class TabulatedScatteringSpectrum(AbstractScatteringSpectrum):
    """Spectrum interpolated through tabulated values, one at the reference.

    Attributes:
        knots_nm: Static wavelength knots [nm], a ``Knots``.
        values: Spectrum at each knot, in any common scale, shape ``(n_knots,)``.
        reference_wavelength_nm: Static wavelength of unit spectrum [nm].
    """

    knots_nm: Knots = eqx.field(static=True, converter=as_knots)
    values: Array = eqx.field(converter=as_float_leaf)
    reference_wavelength_nm: float = eqx.field(static=True, converter=float)

    def __check_init__(self):
        """Require one value per knot."""
        if self.values.shape != self.knots_nm.nm.shape:
            raise ValueError("values must have one entry per wavelength knot")

    def _unnormalized(self, wavelength_nm):
        return _interpolate(self.knots_nm, self.values, wavelength_nm)


class HenyeyGreensteinAlbedoSpectrum(AbstractScatteringSpectrum):
    """90-degree colour of a grain model with albedo and a Henyey-Greenstein phase.

    ``s(lambda) = A(lambda) HG(0; g(lambda))``, divided by its value at the
    reference: the spectrum a sphere-normalized Henyey-Greenstein grain model
    has at 90 degrees once its phase is anchored there. ``A`` and ``g`` are
    each interpolated through their knots, so the product is kept between the
    knots, not only at them. It pairs with a
    :class:`~skyscapes.disk.ChromaticAnchoredHenyeyGreensteinPhase` on the
    same knots and ``g``: build it with :meth:`from_phase` so the two start
    equal.

    Warning:
        ``g`` here duplicates the phase's ``g``. The two are separate leaves,
        so a fit that frees either must tie them (one parameter mapped to
        both); a fit that moves one alone renders a grain model that does not
        exist.

    Attributes:
        knots_nm: Static wavelength knots [nm], a ``Knots``.
        albedo: Albedo-like scaling at each knot, shape ``(n_knots,)``.
        g: Henyey-Greenstein asymmetry at each knot, shape ``(n_knots,)``.
        reference_wavelength_nm: Static wavelength of unit spectrum [nm].
    """

    knots_nm: Knots = eqx.field(static=True, converter=as_knots)
    albedo: Array = eqx.field(converter=as_float_leaf)
    g: Array = eqx.field(converter=as_float_leaf)
    reference_wavelength_nm: float = eqx.field(static=True, converter=float)

    def __check_init__(self):
        """Require one albedo and one asymmetry per knot."""
        shape = self.knots_nm.nm.shape
        if self.albedo.shape != shape or self.g.shape != shape:
            raise ValueError("albedo and g must have one entry per wavelength knot")

    @classmethod
    def from_phase(cls, phase, albedo, reference_wavelength_nm):
        """The albedo spectrum on a chromatic phase's own knots and ``g``.

        Args:
            phase: A ``ChromaticAnchoredHenyeyGreensteinPhase``.
            albedo: Albedo-like scaling at each of the phase's knots.
            reference_wavelength_nm: Wavelength of unit spectrum [nm].

        Returns:
            The spectrum, with ``g`` equal to the phase's.
        """
        return cls(phase.knots_nm, albedo, phase.g, reference_wavelength_nm)

    def _unnormalized(self, wavelength_nm):
        albedo = _interpolate(self.knots_nm, self.albedo, wavelength_nm)
        g = _interpolate(self.knots_nm, self.g, wavelength_nm)
        return albedo * henyey_greenstein(jnp.zeros_like(g), g)
