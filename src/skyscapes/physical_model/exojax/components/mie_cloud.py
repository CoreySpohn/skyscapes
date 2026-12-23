"""Mie-scattering cloud component.

A drop-in replacement for :class:`GrayCloud` whose single-scattering albedo and
asymmetry parameter are given as functions of wavelength, for example from a Mie
calculation for a chosen condensate and particle size distribution. The cloud's
vertical distribution and total optical depth remain fittable PyTree leaves; the
wavelength dependence of ssa(lambda) and g(lambda) is fixed at engine-build time.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from .base import AbstractClouds, Contribution
from .clouds import DEFAULT_CLOUD_LOG_SIGMA, N_CLOUD_MOMENTS


class MieCloud(AbstractClouds):
    """Single-layer cloud with Mie-scattering optical properties.

    The total cloud scattering optical depth is distributed vertically
    via a softmax-Gaussian in log-pressure (same as
    :class:`GrayCloud`). What's different is that the
    single-scattering albedo and asymmetry parameter come from
    pre-computed Mie cross-sections rather than being scalar
    constants -- they vary with wavelength according to the
    condensate's refractive index n(lambda) + k(lambda).

    Cloud pressure and optical depth are fittable PyTree leaves. The Mie
    grids are built at engine time and shared across planets. Condensate,
    particle-size parameters, and vertical width are static configuration.

    Attributes:
        log_pressure_bar: Log10 cloud-deck pressure [bar], shape ``(K,)``.
        log_opt_depth: Log10 of the vertically-integrated cloud
            extinction optical depth, shape ``(K,)``.

        ssa_grid: Single-scattering albedo on the wavenumber grid,
            shape ``(n_nu,)``. ``sigma_scattering / sigma_extinction``.
        g_grid: Asymmetry parameter on the wavenumber grid,
            shape ``(n_nu,)``.

        condensate: Condensate name (``"H2O"``, ``"H2O_ice"``,
            ``"MgSiO3"``, etc.). Matters for the repr; the actual
            Mie params are baked into ssa_grid and g_grid.
        rg_um: Geometric mean particle radius [um].
        sigmag: Geometric standard deviation of the lognormal size
            distribution.
        log_sigma: Cloud-deck vertical Gaussian half-width in
            log10(pressure) [dex].
    """

    log_pressure_bar: Array
    log_opt_depth: Array
    ssa_grid: Array
    g_grid: Array
    condensate: str = eqx.field(static=True, default="H2O")
    rg_um: float = eqx.field(static=True, default=10.0)
    sigmag: float = eqx.field(static=True, default=2.0)
    log_sigma: float = eqx.field(static=True, default=DEFAULT_CLOUD_LOG_SIGMA)

    def compute(
        self,
        log_pressure_bar_scalar: Array,
        log_opt_depth_scalar: Array,
        pressure: Array,
        n_nu: int,
    ) -> Contribution:
        """Mie-cloud contribution: gray-depth distribution, spectral ssa/g.

        Args:
            log_pressure_bar_scalar: Log10 cloud-deck pressure [bar] of one
                planet, scalar.
            log_opt_depth_scalar: Log10 vertically integrated cloud extinction
                optical depth of one planet, scalar.
            pressure: Layer pressures [bar], shape ``(n_layers,)``.
            n_nu: Number of wavenumber grid points.

        Returns:
            :class:`Contribution` with spectrally varying single-scattering
            albedo and asymmetry, fields of shape ``(n_layers, n_nu)``.
        """
        n_layers = pressure.shape[0]
        log_p_layers = jnp.log10(pressure)
        log_w = -0.5 * ((log_p_layers - log_pressure_bar_scalar) / self.log_sigma) ** 2
        cloud_weights = jax.nn.softmax(log_w)
        tau_total = 10.0**log_opt_depth_scalar
        dtau_layer = tau_total * cloud_weights  # (n_layers,)
        dtau = jnp.broadcast_to(dtau_layer[:, None], (n_layers, n_nu))

        # Wavelength-dependent ssa(lambda), g(lambda) broadcast across
        # layers. Unlike GrayCloud's scalar ssa/g, Mie clouds vary the
        # scattering properties across the spectrum.
        ssa_per_nu = jnp.broadcast_to(self.ssa_grid[None, :], dtau.shape)
        dtau_scatter = ssa_per_nu * dtau
        # Only g is known for each wavelength, so the moments are g^l.
        order = jnp.arange(N_CLOUD_MOMENTS)
        return Contribution(
            dtau_total=dtau,
            dtau_scatter=dtau_scatter,
            moments=self.g_grid[None, :] ** order[:, None],
        )
