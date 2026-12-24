"""Absorption opacity components.

``Absorption`` iterates over the atmosphere's :class:`MolecularSpecies`
tuple and sums per-molecule line-list / cross-section contributions.
Each species owns its own opa engine and altitude-resolved mmr profile;
this component is a thin orchestrator with no per-molecule state of
its own.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array

from .base import AbstractAbsorption, Contribution
from .species import MolecularSpecies


def gas_depth(pairs, pressure, gravity, rt_engine):
    """Add up the optical depth of gases, without a stack of one matrix for each.

    Args:
        pairs: Each species with its cross-section, shape ``(n_layers, n_nu)``.
        pressure: Layer pressures [bar], shape ``(n_layers,)``.
        gravity: Surface gravity [cm/s^2], scalar.
        rt_engine: ExoJAX radiative-transfer engine.

    Returns:
        Optical depth, shape ``(n_layers, n_nu)``, or None for no gas.
    """
    total = None
    for species, xs in pairs:
        term = rt_engine.opacity_profile_xs(
            xs, species.profile.evaluate(pressure), species.molmass, gravity
        )
        total = term if total is None else total + term
    return total


def _absorption(pairs, temperature, pressure, gravity, rt_engine):
    """Return the contribution of gases that absorb and do not scatter."""
    total = gas_depth(pairs, pressure, gravity, rt_engine)
    if total is None:
        shape = (pressure.shape[0], rt_engine.nu_grid.shape[0])
        total = jnp.zeros(shape, dtype=temperature.dtype)
    zeros = jnp.zeros_like(total)
    return Contribution(dtau_total=total, dtau_scatter=zeros, moments=jnp.ones(1))


class Absorption(AbstractAbsorption):
    """Sum of per-species line-list / cross-section absorption.

    Iterates over the species tuple, skipping any with ``opa is None``
    (e.g. a species included purely for its Rayleigh contribution).
    """

    def compute(
        self,
        species: tuple[MolecularSpecies, ...],
        Tarr: Array,
        pressure: Array,
        gravity: Array,
        rt_engine,
    ) -> Contribution:
        """Sum per-species absorption optical depth.

        Args:
            species: Species of one planet; those with ``opa is None`` are
                skipped.
            Tarr: Layer temperatures [K], shape ``(n_layers,)``.
            pressure: Layer pressures [bar], shape ``(n_layers,)``.
            gravity: Surface gravity [cm/s^2], scalar.
            rt_engine: ExoJAX radiative-transfer engine; supplies the
                wavenumber grid and the opacity-to-column conversion.

        Returns:
            :class:`Contribution` whose ``dtau_total`` is the summed
            absorption optical depth, shape ``(n_layers, n_nu)``; the
            scattering fields are zero.
        """
        pairs = (
            (s, s.opa.xsmatrix(Tarr, pressure)) for s in species if s.opa is not None
        )
        return _absorption(pairs, Tarr, pressure, gravity, rt_engine)


def _leaf_tuple(matrices):
    """Convert each cross-section matrix to a working-precision leaf."""
    return tuple(as_float_leaf(m) for m in matrices)


class PrecomputedAbsorption(AbstractAbsorption):
    """Absorption with per-species ``xsmatrix`` precomputed at a fixed TP.

    Drop-in for :class:`Absorption` for retrievals: holds each absorbing species'
    cross-section matrix (computed once via ``opa.xsmatrix`` at the fixed
    temperature-pressure structure) and applies only the live mmr scaling. The
    spectrum is therefore differentiable in abundance but INERT IN TEMPERATURE --
    the stored ``xsmatrix`` bakes ``Tarr``, so ``tp_profile`` leaves no longer
    change the output. To fit temperature, use the full recompute path
    (``from_default_setup``) instead. Build via
    ``ExoJaxPhysicalModel.for_retrieval``.

    ``xsmatrix_per_species`` corresponds, in order, to the species with
    ``opa is not None`` (the same ones :class:`Absorption` would sum over).

    Attributes:
        xsmatrix_per_species: Cross-section matrices [cm^2/molecule], one per
            absorbing species, each of shape ``(n_layers, n_nu)``.
    """

    xsmatrix_per_species: tuple[Array, ...] = eqx.field(converter=_leaf_tuple)

    def compute(
        self,
        species: tuple[MolecularSpecies, ...],
        Tarr: Array,
        pressure: Array,
        gravity: Array,
        rt_engine,
    ) -> Contribution:
        """Sum per-species absorption from the stored cross-sections.

        Args:
            species: Species of one planet; only those with ``opa`` set are
                used, matched in order to ``xsmatrix_per_species``.
            Tarr: Layer temperatures [K]; unused, the stored cross-sections
                fix the temperature.
            pressure: Layer pressures [bar], shape ``(n_layers,)``.
            gravity: Surface gravity [cm/s^2], scalar.
            rt_engine: ExoJAX radiative-transfer engine; supplies the
                wavenumber grid and the opacity-to-column conversion.

        Returns:
            :class:`Contribution` whose ``dtau_total`` is the summed
            absorption optical depth, shape ``(n_layers, n_nu)``; the
            scattering fields are zero.
        """
        absorbing = (s for s in species if s.opa is not None)
        pairs = zip(absorbing, self.xsmatrix_per_species, strict=True)
        return _absorption(pairs, Tarr, pressure, gravity, rt_engine)
