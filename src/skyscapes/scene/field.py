"""Unbound point sources in the field of view: background stars and compact galaxies."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array

from .star import AbstractStar


class FieldSources(eqx.Module):
    """``F`` stacked point sources that are not bound to the host star.

    Every array leaf has a leading axis of the capacity ``F``; ``valid`` marks
    the real slots and a padded slot (False) contributes no light. The offsets
    are the barycentric, parallax-free sky offsets from the host system's
    barycentre at the scene epoch, east and north, as seen from the solar
    system barycentre. The proper motion and parallax are the source's own,
    absolute; the motion relative to the host is computed where it is read
    (``Scene.field_offsets``), never stored.

    The amplitude of a source is ``spectrum.flux_scale``. The spectrum is an
    apparent one (flux at the observer): a tabulated ``Star`` or a ``FlatStar``
    whose array leaves carry the leading ``F`` axis, all on one knot grid. A
    model that dilutes its spectrum by distance is refused.

    Attributes:
        east_arcsec: East offset at the scene epoch [arcsec], shape ``(F,)``.
        north_arcsec: North offset at the scene epoch [arcsec], shape ``(F,)``.
        pm_east_mas_per_yr: Absolute proper motion along east including the
            cos(dec) factor [mas/yr], shape ``(F,)``.
        pm_north_mas_per_yr: Absolute proper motion along north [mas/yr],
            shape ``(F,)``.
        parallax_mas: Absolute parallax [mas], shape ``(F,)``; zero is a source
            at infinity.
        spectrum: Stacked apparent spectra, leaves with a leading ``(F,)`` axis.
        valid: Boolean mask of real slots, shape ``(F,)``.
    """

    east_arcsec: Array = eqx.field(converter=as_float_leaf)
    north_arcsec: Array = eqx.field(converter=as_float_leaf)
    pm_east_mas_per_yr: Array = eqx.field(converter=as_float_leaf)
    pm_north_mas_per_yr: Array = eqx.field(converter=as_float_leaf)
    parallax_mas: Array = eqx.field(converter=as_float_leaf)
    spectrum: AbstractStar
    valid: Array = eqx.field(converter=jnp.asarray)

    def __check_init__(self):
        """Require ``(F,)`` leaves and an apparent spectrum."""
        shape = jnp.shape(self.valid)
        if len(shape) != 1:
            raise ValueError(f"valid must have shape (F,), got {shape}")
        for name in (
            "east_arcsec",
            "north_arcsec",
            "pm_east_mas_per_yr",
            "pm_north_mas_per_yr",
            "parallax_mas",
        ):
            if jnp.shape(getattr(self, name)) != shape:
                raise ValueError(
                    f"{name} must have shape {shape}, got "
                    f"{jnp.shape(getattr(self, name))}"
                )
        if jnp.shape(self.spectrum.flux_scale) != shape:
            raise ValueError(
                f"spectrum.flux_scale must have shape {shape}: stack the spectra "
                "with FieldSources.from_sources"
            )
        if not self.spectrum.apparent_spectrum:
            raise ValueError(
                f"{type(self.spectrum).__name__} dilutes its spectrum by the "
                "observer distance, which is the host's, not the source's; "
                "give the apparent spectrum as a Star or FlatStar"
            )

    @property
    def capacity(self) -> int:
        """Static number of slots ``F``, including the padded tail."""
        return int(self.valid.shape[0])

    @classmethod
    def from_sources(
        cls,
        *,
        east_arcsec,
        north_arcsec,
        spectra,
        pm_east_mas_per_yr=None,
        pm_north_mas_per_yr=None,
        parallax_mas=None,
        capacity=None,
    ):
        """Stack sources, padding to a capacity with masked slots.

        Args:
            east_arcsec: East offsets at the scene epoch [arcsec], length ``n``.
            north_arcsec: North offsets at the scene epoch [arcsec], length ``n``.
            spectra: ``n`` apparent spectra of one class on one knot grid.
            pm_east_mas_per_yr: Absolute proper motion east [mas/yr]; None is
                zero (a source at rest).
            pm_north_mas_per_yr: Absolute proper motion north [mas/yr]; None is
                zero.
            parallax_mas: Absolute parallax [mas]; None is zero (a source at
                infinity).
            capacity: Number of slots ``F`` at least ``n``; None uses ``n``.
                Padded slots are invalid and carry no light.

        Returns:
            The stacked sources.
        """
        spectra = tuple(spectra)
        n = len(spectra)
        if n == 0:
            raise ValueError("give at least one spectrum")
        size = n if capacity is None else int(capacity)
        if size < n:
            raise ValueError(f"capacity {size} is below the {n} sources given")

        def column(values):
            out = jnp.zeros(size)
            if values is None:
                return out
            return out.at[:n].set(jnp.broadcast_to(jnp.asarray(values), (n,)))

        padded = spectra + (spectra[0],) * (size - n)
        spectrum = jax.tree.map(
            lambda *leaves: jnp.stack([as_float_leaf(x) for x in leaves]), *padded
        )
        return cls(
            east_arcsec=column(east_arcsec),
            north_arcsec=column(north_arcsec),
            pm_east_mas_per_yr=column(pm_east_mas_per_yr),
            pm_north_mas_per_yr=column(pm_north_mas_per_yr),
            parallax_mas=column(parallax_mas),
            spectrum=spectrum,
            valid=jnp.arange(size) < n,
        )

    def node_flux_density(self, quadrature, resolution, time_d, *, dist_pc) -> Array:
        """Node-effective photon flux density of every source, zero where invalid.

        Args:
            quadrature: Band rule from ``optixstuff.spectral.Quadrature.build``.
            resolution: ``optixstuff.spectral.Resolution`` built with the
                scene's tables.
            time_d: Observation times, days from the scene epoch, shape ``(T,)``.
            dist_pc: Observer distance [pc], ignored by an apparent spectrum.

        Returns:
            Values with each source's ``flux_scale`` [ph s^-1 m^-2 nm^-1], shape
            ``(W, Q, F, T)``.
        """
        values = eqx.filter_vmap(
            lambda spectrum: spectrum.node_flux_density(
                quadrature, resolution, time_d, dist_pc=dist_pc
            )
        )(self.spectrum)
        values = jnp.moveaxis(values, 0, 2)
        valid = self.valid[:, None]
        return jnp.where(valid, values, jnp.zeros_like(values))
