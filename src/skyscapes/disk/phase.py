"""Scattering phase functions of a parametric disk, anchored at 90 degrees.

Every phase function is dimensionless with ``Phi(mu = 0) = 1``, ``mu`` the
cosine of the scattering angle (one for light scattered straight toward the
observer). The sr^-1 of the scattering lives in the disk's level, not here.
Every class takes ``(mu, sample, wavelength_nm)``: the line-of-sight sample
gives spatial context (a radius-dependent phase) and the wavelength gives
colour; gray, spatially uniform phases ignore both.
"""

from abc import abstractmethod

import equinox as eqx
import interpax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostGrid, as_float_leaf, is_concrete, require_range
from jaxtyping import Array
from optixstuff.spectral import Knots, as_knots

from ._bspline import (
    cardinal_cubic,
    cardinal_cubic_values,
    check_uniform_breakpoints,
    difference_matrix,
)
from ._los import DiskFrameSample
from ._phase import henyey_greenstein


class AbstractPhaseFunction(eqx.Module):
    """Dimensionless phase function ``Phi(mu; sample, wavelength)``, one at 90 deg."""

    @abstractmethod
    def __call__(
        self, mu: Array, sample: DiskFrameSample | None, wavelength_nm: Array
    ) -> Array:
        """Phase function at scattering cosines ``mu``.

        Args:
            mu: Cosine of the scattering angle, shape ``(n_nodes,) + sky_shape``.
            sample: The line-of-sight sample ``mu`` belongs to, for spatial
                context; None outside a line-of-sight integral.
            wavelength_nm: Wavelengths [nm], shape ``lead + (1,) * mu.ndim``.

        Returns:
            ``Phi``: the shape of ``mu`` for a gray phase, else
            ``lead + mu.shape``.
        """

    def spectral_breaks_nm(self) -> np.ndarray:
        """Wavelength breaks of a tabulated phase [nm]; empty for a gray one.

        Returns:
            1-D array of break wavelengths [nm].
        """
        return np.empty(0)


class LogPolynomialPhase(AbstractPhaseFunction):
    """``ln Phi = sum_k c_k mu^k`` for ``k = 1..K``; positive, one at 90 deg.

    Two terms are the default: at small inclination the sampled cosines stay
    near zero and this is the Taylor expansion of ``ln Phi`` about 90 deg. A
    Henyey-Greenstein curve has ``c_2 = c_1^2 / 3`` to that order.

    Attributes:
        coefficients: ``c_1 .. c_K``, shape ``(K,)``.
    """

    coefficients: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Require a 1-D coefficient array."""
        if self.coefficients.ndim != 1:
            raise ValueError("coefficients must be one-dimensional")

    def __call__(self, mu, sample, wavelength_nm):
        """Log-polynomial phase; gray and spatially uniform.

        Args:
            mu: Scattering cosines.
            sample: Disk-frame sample, unused.
            wavelength_nm: Wavelengths [nm], unused.

        Returns:
            Dimensionless phase function, the shape of ``mu``.
        """
        log_phase = jnp.zeros_like(mu)
        for k in range(self.coefficients.shape[0] - 1, -1, -1):
            log_phase = (log_phase + self.coefficients[k]) * mu
        return jnp.exp(log_phase)


class LogSplinePhase(AbstractPhaseFunction):
    """``ln Phi`` as a cubic B-spline in ``mu`` on static, evenly spaced knots.

    With ``M`` intervals there are ``M + 3`` cardinal basis functions, which
    sum to one on the knot range. Their coefficients minus the value at
    ``mu = 0`` would leave a null direction (a common shift changes nothing),
    so the leaves are ``M + 2`` independent contrasts: the coefficient of the
    basis function largest at ``mu = 0`` is fixed at zero and the others are
    contrasts against it. ``ln Phi(0) = 0`` exactly. Outside the knot range
    ``ln Phi`` is continued as a constant.

    Attributes:
        mu_knots: Static, evenly spaced breakpoints in ``mu``, a ``HostGrid``.
        contrasts: Coefficient contrasts, shape ``(len(mu_knots) + 1,)``.
    """

    mu_knots: HostGrid = eqx.field(static=True, converter=HostGrid)
    contrasts: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Require evenly spaced knots and a matching contrast count."""
        check_uniform_breakpoints(self.mu_knots.values, "mu_knots")
        expected = (self.mu_knots.values.size + 1,)
        if self.contrasts.shape != expected:
            raise ValueError(f"contrasts must have shape {expected}")

    def _coordinate(self, mu):
        knots = self.mu_knots.values
        spacing = float(knots[-1] - knots[0]) / (knots.size - 1)
        return (mu - float(knots[0])) / spacing

    @property
    def reference_index(self) -> int:
        """Index of the basis function fixed at zero: the largest at ``mu = 0``."""
        n_basis = self.mu_knots.values.size + 2
        at_zero = cardinal_cubic_values(self._coordinate(0.0), n_basis)
        return int(np.argmax(at_zero))

    def _coefficients(self):
        index = self.reference_index
        zero = jnp.zeros(1, dtype=self.contrasts.dtype)
        return jnp.concatenate([self.contrasts[:index], zero, self.contrasts[index:]])

    def __call__(self, mu, sample, wavelength_nm):
        """Log-spline phase; gray and spatially uniform.

        Args:
            mu: Scattering cosines.
            sample: Disk-frame sample, unused.
            wavelength_nm: Wavelengths [nm], unused.

        Returns:
            Dimensionless phase function, the shape of ``mu``.
        """
        coefficients = self._coefficients()
        at_zero = cardinal_cubic(
            self._coordinate(jnp.zeros_like(mu, shape=())), coefficients
        )
        return jnp.exp(cardinal_cubic(self._coordinate(mu), coefficients) - at_zero)

    def difference_matrix(self, order: int) -> Array:
        """Difference operator on the full coefficients, acting on the contrasts.

        With third differences the null space is the quadratics in ``mu``, so
        a strong penalty reduces the spline to a two-term log-polynomial.

        Args:
            order: Difference order, at least one.

        Returns:
            Array of shape ``(n_basis - order, n_basis - 1)``.
        """
        n_basis = self.mu_knots.values.size + 2
        full = difference_matrix(n_basis, order)
        return as_float_leaf(np.delete(full, self.reference_index, axis=1))


def _anchored_mixture(mu, g, weights):
    """Henyey-Greenstein mixture over its value at 90 degrees."""
    terms = henyey_greenstein(mu[..., None], g)
    at_zero = henyey_greenstein(jnp.zeros_like(g), g)
    return jnp.sum(weights * terms, axis=-1) / jnp.sum(weights * at_zero)


class AnchoredHenyeyGreensteinPhase(AbstractPhaseFunction):
    """Henyey-Greenstein mixture divided by its value at 90 degrees.

    Not normalized over the sphere: ``Phi(0) = 1``. The first term has weight
    one and ``weights`` are the others relative to it, so the ``K - 1`` free
    weights are identifiable (an overall scale would cancel in the anchor);
    one term has none.

    Attributes:
        g: Asymmetry parameters, shape ``(K,)``, each in (-1, 1).
        weights: Weights of terms 2..K relative to the first, shape ``(K - 1,)``.
    """

    g: Array = eqx.field(converter=as_float_leaf)
    weights: Array = eqx.field(
        default_factory=lambda: np.zeros(0), converter=as_float_leaf
    )

    def __check_init__(self):
        """Require ``K`` asymmetries and ``K - 1`` relative weights."""
        if self.g.ndim != 1 or self.g.shape[0] < 1:
            raise ValueError("g must be a 1-D array of at least one term")
        if self.weights.shape != (self.g.shape[0] - 1,):
            raise ValueError(f"weights must have shape ({self.g.shape[0] - 1},)")
        require_range("g", self.g, -1.0, 1.0, open_low=True, open_high=True)
        require_range("weights", self.weights, 0.0)

    def __call__(self, mu, sample, wavelength_nm):
        """Anchored mixture; gray and spatially uniform.

        Args:
            mu: Scattering cosines.
            sample: Disk-frame sample, unused.
            wavelength_nm: Wavelengths [nm], unused.

        Returns:
            Dimensionless phase function, the shape of ``mu``.
        """
        one = jnp.ones(1, dtype=self.g.dtype)
        return _anchored_mixture(mu, self.g, jnp.concatenate([one, self.weights]))


class ChromaticAnchoredHenyeyGreensteinPhase(AbstractPhaseFunction):
    """One Henyey-Greenstein term with a tabulated ``g(lambda)``, anchored at 90 deg.

    ``Phi = HG(mu; g(lambda)) / HG(0; g(lambda))``. ``g`` is interpolated by local
    cubics through its knots, as a disk's spectrum is (:mod:`skyscapes.disk.spectrum`),
    covers exactly the knot range, and is NaN outside it (no extrapolation).

    Attributes:
        knots_nm: Static wavelength knots [nm], a ``Knots``.
        g: Asymmetry parameter at each knot, shape ``(n_knots,)``.
    """

    knots_nm: Knots = eqx.field(static=True, converter=as_knots)
    g: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Require one asymmetry per knot."""
        knots = self.knots_nm.nm
        if self.g.shape != knots.shape:
            raise ValueError("g must have one value per wavelength knot")
        if is_concrete(self.g):
            # A cubic can leave (-1, 1) between knots that lie inside it.
            index = np.arange(knots.size)
            steps = np.linspace(0, index[-1], 8 * index[-1] + 1)
            g = self.asymmetry(np.interp(steps, index, knots))
            require_range("g(lambda)", g, -1.0, 1.0, open_low=True, open_high=True)

    def asymmetry(self, wavelength_nm: Array) -> Array:
        """Interpolated ``g`` at wavelengths [nm]; NaN outside the knots.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.

        Returns:
            ``g(lambda)``, the shape of ``wavelength_nm``.
        """
        wave = jnp.asarray(wavelength_nm)
        dtype = jnp.result_type(wave, self.g)
        knots = self.knots_nm.array(dtype)
        values = interpax.interp1d(
            wave.reshape(-1).astype(dtype),
            knots,
            self.g,
            method="cubic",
            extrap=jnp.asarray(jnp.nan, dtype=dtype),
        )
        return values.reshape(wave.shape)

    def __call__(self, mu, sample, wavelength_nm):
        """Chromatic anchored phase.

        Args:
            mu: Scattering cosines.
            sample: Disk-frame sample, unused.
            wavelength_nm: Wavelengths [nm], shape ``lead + (1,) * mu.ndim``.

        Returns:
            Dimensionless phase function, shape ``lead + mu.shape``.
        """
        g = self.asymmetry(wavelength_nm)
        return henyey_greenstein(mu, g) / henyey_greenstein(jnp.zeros_like(g), g)

    def spectral_breaks_nm(self) -> np.ndarray:
        """The wavelength knots [nm].

        Returns:
            1-D array of the knots [nm].
        """
        return self.knots_nm.nm
