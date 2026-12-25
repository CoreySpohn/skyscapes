"""Cloud opacity components."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array

from .base import AbstractClouds, Contribution, of_planet

# Typical liquid-water terrestrial cloud values: pure scattering
# (ssa = 1, no internal absorption at visible/NIR), strongly forward-
# scattering (g ~ 0.85).
DEFAULT_CLOUD_SSA = 1.0
DEFAULT_CLOUD_ASYMMETRY_G = 0.85
# Cloud vertical distribution width in log10(P) [dex]. 0.3 spreads the
# cloud over ~half a decade in pressure -- a reasonable single-deck width
# at the default 100-layer resolution.
DEFAULT_CLOUD_LOG_SIGMA = 0.3
# Moments of a cloud's Henyey-Greenstein function, g^l. The series of 256 terms
# gives the light straight back, which is hardest, to 1e-4 of itself at g = 0.93 and
# to 4 percent at g = 0.95.
N_CLOUD_MOMENTS = 256


def deck_depth(cloud, k: int, pressure: Array, n_nu: int) -> Array:
    """Spread the optical depth of a cloud deck over the layers.

    The weights are a Gaussian in log pressure. The softmax keeps them defined where
    the deck lies far from every layer (0/0 otherwise).

    Args:
        cloud: Cloud with ``log_pressure_bar``, ``log_opt_depth`` and ``log_sigma``.
        k: Planet index.
        pressure: Layer pressures [bar], shape ``(n_layers,)``.
        n_nu: Number of wavenumber grid points.

    Returns:
        Optical depths, shape ``(n_layers, n_nu)``, the same at every wavenumber.
    """
    offset = jnp.log10(pressure) - of_planet(cloud.log_pressure_bar, k)
    weights = jax.nn.softmax(-0.5 * (offset / cloud.log_sigma) ** 2)
    layers = 10.0 ** of_planet(cloud.log_opt_depth, k) * weights
    return jnp.broadcast_to(layers[:, None], (layers.size, n_nu))


class GrayCloud(AbstractClouds):
    """Single-layer gray-scattering cloud.

    The total cloud optical depth is distributed across
    layers via a Gaussian in log-pressure (softmax-normalised so the
    weights are well-defined even when the cloud pressure is far
    outside the layer grid -- useful for ablation runs with
    ``log_opt_depth = -inf``).

    Wavelength-grey: the cloud's cross-section is constant across the
    spectrum. A Mie cloud with composition-dependent scattering would
    be a separate component implementing the same contract.

    Cloud pressure and optical depth are fittable PyTree leaves. Scattering
    properties and the vertical-distribution width are static configuration.

    Attributes:
        log_pressure_bar: Log10 cloud-deck pressure [bar], shape ``(K,)``.
        log_opt_depth: Log10 of the vertically-integrated cloud optical
            depth, absorption and scattering together, shape ``(K,)``.
        ssa: Single-scattering albedo, the share of that depth which scatters
            (default 1.0, pure scattering).
        g: Asymmetry parameter (default 0.85, forward-peaked).
        log_sigma: Vertical-distribution width in log10(P) [dex].
    """

    log_pressure_bar: Array = eqx.field(converter=as_float_leaf)
    log_opt_depth: Array = eqx.field(converter=as_float_leaf)
    ssa: float = eqx.field(static=True, default=DEFAULT_CLOUD_SSA)
    g: float = eqx.field(static=True, default=DEFAULT_CLOUD_ASYMMETRY_G)
    log_sigma: float = eqx.field(static=True, default=DEFAULT_CLOUD_LOG_SIGMA)

    def compute(self, k: int, pressure: Array, n_nu: int) -> Contribution:
        """Gray cloud contribution at a single pressure level.

        Args:
            k: Planet index.
            pressure: Layer pressures [bar], shape ``(n_layers,)``.
            n_nu: Number of wavenumber grid points.

        Returns:
            :class:`Contribution` with wavelength-independent optical depth,
            fields of shape ``(n_layers, n_nu)``.
        """
        dtau = deck_depth(self, k, pressure, n_nu)
        g = jnp.asarray(self.g, dtype=dtau.dtype)
        return Contribution(
            dtau_total=dtau,
            dtau_scatter=self.ssa * dtau,
            moments=g ** jnp.arange(N_CLOUD_MOMENTS),
        )


class NoCloud(AbstractClouds):
    """Disable cloud opacity: zero contribution.

    Equivalent to a ``GrayCloud`` with ``log_opt_depth = -inf`` but
    structurally explicit, so that ``isinstance(atm.clouds, NoCloud)``
    documents intent in code that builds cloud-free atmospheres.
    """

    def compute(self, k: int, pressure: Array, n_nu: int) -> Contribution:
        """Return zero-everywhere cloud contribution.

        Args:
            k: Unused.
            pressure: Layer pressures [bar], shape ``(n_layers,)``; only its
                length is used.
            n_nu: Number of wavenumber grid points.

        Returns:
            :class:`Contribution` of zeros, fields of shape
            ``(n_layers, n_nu)``.
        """
        zeros = jnp.zeros((pressure.shape[0], n_nu))
        return Contribution(dtau_total=zeros, dtau_scatter=zeros, moments=jnp.ones(1))
