"""Absorption opacity components.

``Absorption`` iterates over the atmosphere's :class:`MolecularSpecies`
tuple and sums per-molecule line-list / cross-section contributions.
Each species owns its own opa engine and altitude-resolved mmr profile;
this component is a thin orchestrator with no per-molecule state of
its own.
"""

from __future__ import annotations

import equinox as eqx
import jax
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
    return _only_absorbs(total)


def _only_absorbs(total):
    """Return the contribution of an optical depth that scatters nothing."""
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
        shares: tuple[Array, ...],
        Tarr: Array,
        pressure: Array,
        gravity: Array,
        rt_engine,
    ) -> Contribution:
        """Sum per-species absorption optical depth.

        Args:
            species: Species of one planet; those with ``opa is None`` are
                skipped.
            shares: Part of the molecules in every layer that each species makes up,
                arrays of shape ``(n_layers,)``. Lines are wider in a gas of their own.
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
        absorbing = [
            (s, x) for s, x in zip(species, shares, strict=True) if s.opa is not None
        ]
        if not absorbing:
            return _absorption((), Tarr, pressure, gravity, rt_engine)
        gases, shares = zip(*absorbing, strict=True)
        # Optical depth of each gas and layer for a cross-section of 1 cm^2.
        one = jnp.ones((len(Tarr), 1), dtype=Tarr.dtype)
        columns = tuple(
            gas_depth([(s, one)], pressure, gravity, rt_engine) for s in gases
        )

        # The gases of a layer are added up before the next layer, or each gas would
        # hold a matrix. The reverse slope sums a layer again and keeps nothing of it.
        @jax.checkpoint
        def of_layer(layer):
            temperature, at, parts, amounts = layer
            total = jnp.zeros((), dtype=Tarr.dtype)
            for s, part, amount in zip(gases, parts, amounts, strict=True):
                xs = s.opa.xsmatrix(temperature[None], at[None], part[None])
                total = total + amount * jnp.squeeze(xs, axis=0)
            return total

        layers = Tarr, jnp.asarray(pressure), shares, columns
        return _only_absorbs(jax.lax.map(of_layer, layers))


# Shares of a gas at which a fit keeps its cross-sections. Between them they are read on
# a straight line, so strength and strength times width are right at every share.
KEPT_SHARES = (0.0, 0.1, 1.0)


def _leaf_tuple(matrices):
    """Convert each cross-section matrix to a working-precision leaf."""
    return tuple(as_float_leaf(m) for m in matrices)


def _read_share(kept: Array, share: Array) -> Array:
    """Cross-section in every layer from those kept at :data:`KEPT_SHARES`."""
    # The weight of each kept matrix falls to zero at the shares beside its own.
    weights = jax.vmap(lambda w: jnp.interp(share, jnp.asarray(KEPT_SHARES), w))(
        jnp.eye(len(KEPT_SHARES))
    )
    return jnp.einsum("sl,sln->ln", weights, kept)


class PrecomputedAbsorption(AbstractAbsorption):
    """Absorption with per-species ``xsmatrix`` precomputed at a fixed TP.

    Drop-in for :class:`Absorption` for retrievals: holds each absorbing species'
    cross-section matrices (computed once via ``opa.xsmatrix`` at the fixed
    temperature-pressure structure) and reads them at the live mixing ratio. The
    spectrum is therefore differentiable in abundance but INERT IN TEMPERATURE --
    the stored ``xsmatrix`` bakes ``Tarr``, so ``tp_profile`` leaves no longer
    change the output. To fit temperature, use the full recompute path
    (``from_default_setup``) instead. Build via
    ``ExoJaxPhysicalModel.for_retrieval``.

    The lines of a gas are wider the more of it there is, so three matrices are kept, at
    :data:`KEPT_SHARES` of the molecules, and read on straight lines between them. In
    bands of water that is within 3 parts per thousand of the light up to a share of
    0.1, and within 27 at 0.3.

    ``xsmatrix_per_species`` corresponds, in order, to the species with
    ``opa is not None`` (the same ones :class:`Absorption` would sum over).

    Attributes:
        xsmatrix_per_species: Cross-section matrices [cm^2/molecule], one array per
            absorbing species, each of shape ``(len(KEPT_SHARES), n_layers, n_nu)``.
    """

    xsmatrix_per_species: tuple[Array, ...] = eqx.field(converter=_leaf_tuple)

    @classmethod
    def at_state(
        cls, species: tuple[MolecularSpecies, ...], Tarr: Array, pressure: Array
    ) -> PrecomputedAbsorption:
        """Compute what is kept, for one planet's temperatures.

        Args:
            species: Species whose ``opa`` is read; those with None are skipped.
            Tarr: Layer temperatures [K], shape ``(n_layers,)``.
            pressure: Layer pressures [bar], shape ``(n_layers,)``.

        Returns:
            The component.
        """
        return cls(
            tuple(
                jnp.stack(
                    [
                        s.opa.xsmatrix(Tarr, pressure, jnp.full_like(Tarr, share))
                        for share in KEPT_SHARES
                    ]
                )
                for s in species
                if s.opa is not None
            )
        )

    def compute(
        self,
        species: tuple[MolecularSpecies, ...],
        shares: tuple[Array, ...],
        Tarr: Array,
        pressure: Array,
        gravity: Array,
        rt_engine,
    ) -> Contribution:
        """Sum per-species absorption from the stored cross-sections.

        Args:
            species: Species of one planet; only those with ``opa`` set are
                used, matched in order to ``xsmatrix_per_species``.
            shares: Part of the molecules in every layer that each species makes up,
                arrays of shape ``(n_layers,)``.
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
        absorbing = [
            pair
            for pair in zip(species, shares, strict=True)
            if pair[0].opa is not None
        ]
        pairs = (
            (s, _read_share(kept, share))
            for (s, share), kept in zip(
                absorbing, self.xsmatrix_per_species, strict=True
            )
        )
        return _absorption(pairs, Tarr, pressure, gravity, rt_engine)
