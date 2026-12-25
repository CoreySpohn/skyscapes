"""Mie-scattering cloud component.

A drop-in replacement for :class:`GrayCloud` whose single-scattering albedo and
asymmetry parameter are given as functions of wavelength, for example from a Mie
calculation for a chosen condensate and particle size distribution. The cloud's
vertical distribution and total optical depth remain fittable PyTree leaves; the
wavelength dependence of ssa(lambda) and g(lambda) is fixed at engine-build time.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array

from .base import AbstractClouds, Contribution
from .clouds import DEFAULT_CLOUD_LOG_SIGMA, N_CLOUD_MOMENTS, deck_depth


class MieCloud(AbstractClouds):
    """Single-layer cloud with Mie-scattering optical properties.

    The total extinction optical depth is distributed vertically
    via a Gaussian in log-pressure (same as :class:`GrayCloud`) and is
    the same at every wavelength. The single-scattering albedo and the
    asymmetry parameter come from pre-computed Mie cross-sections and
    vary with wavelength, as the condensate's refractive index
    n(lambda) + i k(lambda) makes them. The phase function is the
    Henyey-Greenstein function of that asymmetry parameter.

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
        log_sigma: Standard deviation of the vertical Gaussian in
            log10(pressure) [dex].
    """

    log_pressure_bar: Array = eqx.field(converter=as_float_leaf)
    log_opt_depth: Array = eqx.field(converter=as_float_leaf)
    ssa_grid: Array = eqx.field(converter=as_float_leaf)
    g_grid: Array = eqx.field(converter=as_float_leaf)
    condensate: str = eqx.field(static=True, default="H2O")
    rg_um: float = eqx.field(static=True, default=10.0)
    sigmag: float = eqx.field(static=True, default=2.0)
    log_sigma: float = eqx.field(static=True, default=DEFAULT_CLOUD_LOG_SIGMA)

    def compute(self, k: int, pressure: Array, n_nu: int) -> Contribution:
        """Mie-cloud contribution: gray-depth distribution, spectral ssa/g.

        Args:
            k: Planet index.
            pressure: Layer pressures [bar], shape ``(n_layers,)``.
            n_nu: Number of wavenumber grid points.

        Returns:
            :class:`Contribution` with spectrally varying single-scattering
            albedo and asymmetry, fields of shape ``(n_layers, n_nu)``.
        """
        dtau = deck_depth(self, k, pressure, n_nu)
        # Only g is known for each wavelength, so the moments are g^l.
        order = jnp.arange(N_CLOUD_MOMENTS)
        return Contribution(
            dtau_total=dtau,
            dtau_scatter=self.ssa_grid * dtau,
            moments=self.g_grid[None, :] ** order[:, None],
        )
