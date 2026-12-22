"""Scattering opacity components."""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array

from .base import AbstractScattering, Contribution
from .species import BulkGasResidual, MolecularSpecies


class RayleighScattering(AbstractScattering):
    """Rayleigh scattering from tracked species + optional bulk residual.

    Iterates over the atmosphere's species tuple plus the bulk gas (if
    present), computing each gas's contribution from its own
    ``rayleigh_xs`` and ``molmass``. The bulk gas's mass-mixing ratio
    is computed dynamically as ``max(0, 1 - sum(tracked mmrs))``.

    To disable per-species Rayleigh while keeping the bulk: set the
    species' ``rayleigh_xs`` to zeros. To disable scattering entirely:
    use :class:`NullScattering`.
    """

    def compute(
        self,
        species: tuple[MolecularSpecies, ...],
        bulk: BulkGasResidual | None,
        gravity: Array,
        rt_engine,
        n_layers: int,
        n_nu: int,
    ) -> Contribution:
        """Sum tracked-species + bulk-gas Rayleigh contributions.

        Bulk gas mmr is computed per-layer as
        ``max(0, 1 - sum(species profiles at this pressure))``, so
        altitude variation of the tracked species translates into
        altitude variation of the bulk-gas residual.

        Args:
            species: Species of one planet, each with its Rayleigh cross-section
                and mass-mixing-ratio profile.
            bulk: Implicit residual gas, or ``None`` for no bulk gas.
            gravity: Surface gravity [cm/s^2], scalar.
            rt_engine: ExoJAX radiative-transfer engine; supplies the layer
                pressures and the opacity-to-column conversion.
            n_layers: Number of atmospheric layers.
            n_nu: Number of wavenumber grid points.

        Returns:
            :class:`Contribution` of this component, fields of shape
            ``(n_layers, n_nu)``.
        """
        pressure = rt_engine.pressure

        def _ray(sigma_nu, mmr_profile, molmass):
            return rt_engine.opacity_profile_xs(
                jnp.broadcast_to(sigma_nu[None, :], (n_layers, n_nu)),
                mmr_profile,
                molmass,
                gravity,
            )

        profiles = []
        dtau = None
        for gas in species:
            profile = gas.profile.evaluate(pressure)
            profiles.append(profile)
            term = _ray(gas.rayleigh_xs, profile, gas.molmass)
            dtau = term if dtau is None else dtau + term
        if dtau is None:
            raise ValueError(
                "Rayleigh scattering requires at least one tracked species"
            )

        if bulk is not None:
            # Keep the original reduction order in the small residual profiles.
            total_tracked = jnp.stack(profiles).sum(axis=0)
            mmr_bulk_profile = jnp.maximum(0.0, 1.0 - total_tracked)
            dtau = dtau + _ray(bulk.rayleigh_xs, mmr_bulk_profile, bulk.molmass)

        # Rayleigh: pure scattering (ssa=1) with (3/4)(1 + cos^2), so g = 0.
        moments = jnp.array([1.0, 0.0, 0.1], dtype=dtau.dtype)
        return Contribution(dtau_total=dtau, dtau_scatter=dtau, moments=moments)


class NullScattering(AbstractScattering):
    """Disable scattering entirely: contributes zero opacity.

    Useful for ablation studies (e.g. quantifying how much Rayleigh
    affects a retrieval) and for atmospheres where scattering is
    negligible.
    """

    def compute(
        self,
        species: tuple[MolecularSpecies, ...],
        bulk: BulkGasResidual | None,
        gravity: Array,
        rt_engine,
        n_layers: int,
        n_nu: int,
    ) -> Contribution:
        """Return zero-everywhere contribution.

        Args:
            species: Unused.
            bulk: Unused.
            gravity: Unused.
            rt_engine: Unused.
            n_layers: Number of atmospheric layers.
            n_nu: Number of wavenumber grid points.

        Returns:
            :class:`Contribution` of zeros, fields of shape
            ``(n_layers, n_nu)``.
        """
        zeros = jnp.zeros((n_layers, n_nu))
        return Contribution(dtau_total=zeros, dtau_scatter=zeros, moments=jnp.ones(1))
