"""Abstract base classes for atmosphere components.

Each abstract class declares the contract its concrete subclasses must
implement. Returning a structured :class:`Contribution` (rather than a
bare ``dtau``) lets the atmosphere combine absorption, Rayleigh, and
cloud contributions uniformly without each component caring whether the
others are present.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import NamedTuple

import equinox as eqx
import numpy as np
from jaxtyping import Array

from .species import BulkGasResidual, MolecularSpecies


def of_planet(values: Array, k: int) -> Array:
    """Return the entry of planet ``k``.

    JAX by itself reads beyond the end the values of the last planet.
    """
    if values.ndim == 0 or k >= values.shape[0]:
        raise IndexError(
            f"planet {k} of an atmosphere reads values of shape {values.shape}: "
            "give one for each planet, so [x] for one planet"
        )
    return values[k]


class Contribution(NamedTuple):
    """Per-layer optical-property contribution from one component.

    Attributes:
        dtau_total: Layer optical depth this component adds to the total
            opacity budget, shape ``(n_layers, n_nu)``.
        dtau_scatter: Subset of ``dtau_total`` that is *scattering*
            (non-absorbing), shape ``(n_layers, n_nu)``. For a pure
            absorber this is zero. For Rayleigh ``ssa=1`` so it equals
            ``dtau_total``. For a partly-absorbing cloud with single-
            scattering albedo ``ssa_c``, this is ``ssa_c * dtau_cloud``.
        moments: Legendre moments ``chi_l`` of the phase function
            ``sum_l (2 l + 1) chi_l P_l(cos)`` of that scattering, ``chi_0 = 1``,
            shape ``(order,)``, or ``(order, n_nu)`` if they change with
            wavelength. Moments past ``order`` are zero. ``chi_1`` is the
            asymmetry parameter ``g``. A component has one phase function;
            what does not scatter gives ``(1,)``.
    """

    dtau_total: Array
    dtau_scatter: Array
    moments: Array


class AbstractTPProfile(eqx.Module, strict=True):
    """Temperature-pressure profile."""

    @abstractmethod
    def temperature(self, pressure_bar: Array, k: int = 0) -> Array:
        """Temperature [K] of planet ``k`` at ``pressure_bar``.

        Args:
            pressure_bar: Pressures [bar], any shape.
            k: Planet index.

        Returns:
            Temperature [K], same shape as ``pressure_bar``.
        """

    @abstractmethod
    def compute_Tarr(self, rt_engine, k: int = 0) -> Array:
        """Layer temperatures of planet ``k``, shape ``(n_layers,)``.

        Args:
            rt_engine: ExoJAX radiative-transfer engine; supplies the layer
                pressures.
            k: Planet index.

        Returns:
            Layer temperatures [K], shape ``(n_layers,)``.
        """


class AbstractAbsorption(eqx.Module, strict=True):
    """Per-layer absorption opacity from line lists / cross-sections.

    Concrete implementations iterate over the atmosphere's
    :class:`MolecularSpecies` tuple, calling each species' ``opa``
    engine and summing the contributions.
    """

    @abstractmethod
    def compute(
        self,
        species: tuple[MolecularSpecies, ...],
        shares: tuple[Array, ...],
        Tarr: Array,
        pressure: Array,
        gravity: Array,
        rt_engine,
    ) -> Contribution:
        """Absorption contribution.

        ``dtau_scatter`` is zero for pure
        absorbers, but the return shape is the same as for scattering
        components so the atmosphere can combine them uniformly.

        Args:
            species: Species of one planet, each with its opacity engine and
                mass-mixing-ratio profile.
            shares: Part of the molecules in every layer that each species makes
                up, arrays of shape ``(n_layers,)``.
            Tarr: Layer temperatures [K], shape ``(n_layers,)``.
            pressure: Layer pressures [bar], shape ``(n_layers,)``.
            gravity: Surface gravity [cm/s^2], scalar.
            rt_engine: ExoJAX radiative-transfer engine; supplies the
                wavenumber grid and the opacity-to-column conversion.

        Returns:
            :class:`Contribution` of this component, fields of shape
            ``(n_layers, n_nu)``.
        """


class AbstractScattering(eqx.Module, strict=True):
    """Per-layer scattering opacity (e.g. Rayleigh)."""

    @abstractmethod
    def compute(
        self,
        species: tuple[MolecularSpecies, ...],
        bulk: BulkGasResidual | None,
        gravity: Array,
        rt_engine,
        n_layers: int,
        n_nu: int,
    ) -> Contribution:
        """Scattering contribution from tracked species + optional bulk gas.

        For a pure scatterer ``dtau_total == dtau_scatter``.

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


class AbstractClouds(eqx.Module, strict=True):
    """Per-layer cloud opacity (mixed scattering + absorption)."""

    @abstractmethod
    def compute(self, k: int, pressure: Array, n_nu: int) -> Contribution:
        """Cloud contribution of planet ``k``.

        For a single-scattering-albedo cloud the scattering and
        absorption parts are both nonzero; for a purely scattering
        cloud ``dtau_total == dtau_scatter``.

        Args:
            k: Planet index.
            pressure: Layer pressures [bar], shape ``(n_layers,)``.
            n_nu: Number of wavenumber grid points.

        Returns:
            :class:`Contribution` of this component, fields of shape
            ``(n_layers, n_nu)``.
        """


class AbstractSurface(eqx.Module, strict=True):
    """The ground: its albedo. Its emissivity is one minus that."""

    log_albedo: eqx.AbstractVar[Array]

    @abstractmethod
    def compute_refl(self, k: int, wavelength_nm: np.ndarray) -> Array:
        """Albedo of planet ``k``'s ground.

        Args:
            k: Planet index.
            wavelength_nm: Host array of wavelengths [nm].

        Returns:
            Albedo at each wavelength.
        """
