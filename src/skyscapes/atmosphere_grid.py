"""Atmospheres from published grids of model spectra, with free parameters.

A family of models is a table of spectra against temperature, gravity and whatever else
the family varies: clouds, mixing, metallicity. :class:`SpectralGrid` holds such a table
in the bins of an instrument, with its axes by name, and :class:`GridAtmosphere` is one
atmosphere, or several, at places in it. Every parameter can be fitted.

:class:`~skyscapes.physical_model.GridEmissionModel` reads the record for a planet and
:class:`~skyscapes.scene.GridStar` for a star. ``skyscapes.io`` has a reader for each
family. None of the families needs a class of its own.
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import c, h, nm2m, sigma_SB
from hwoutils.leaves import as_bulk_leaf, as_float_leaf, is_concrete
from hwoutils.numerics import within
from hwoutils.precision import like
from jaxtyping import Array
from optixstuff.spectral import Knots, as_knots

from ._dtype import _working_dtype
from ._gravity import log_gravity_cgs_at
from ._tables import bin_middles, checked_wavelength
from .geometry import Geometry

TEFF = "teff_K"
GRAVITY = "log_gravity_cgs"


@dataclass(frozen=True)
class GridAxis:
    """One axis of a grid: what it is, and where the models are.

    Spectra are blended along the value, and along one over the value for a temperature
    and for ``f_sed``, the sedimentation efficiency of clouds. The light short of its
    peak goes as ``exp(-hc / (w k T))``, and an infinite ``f_sed`` is a sky without
    clouds.

    Attributes:
        name: Name of the parameter, with its unit.
        values: Increasing values of the models. The last may be infinite for
            ``f_sed``.
    """

    name: str
    values: tuple[float, ...]

    def __post_init__(self):
        """Take any list of numbers, and check that they increase."""
        values = tuple(float(v) for v in np.atleast_1d(self.values))
        object.__setattr__(self, "values", values)
        positive = values[0] > 0 or not self.reciprocal
        if not positive or not np.all(np.diff(self.places) > 0):
            raise ValueError(f"the values of {self.name} must increase: {values}")
        if not np.all(np.isfinite(self.places)):
            raise ValueError(f"{self.name} has a value that is no number: {values}")

    @property
    def reciprocal(self) -> bool:
        """Whether spectra are blended along one over the value."""
        return self.name in (TEFF, "f_sed")

    @property
    def places(self) -> np.ndarray:
        """Increasing coordinates along which spectra are blended."""
        values = np.asarray(self.values)
        return -1 / values if self.reciprocal else values

    def bracket(self, value):
        """Models on both sides of a value, and the share of the upper one.

        Args:
            value: A scalar.

        Returns:
            ``(low, high, share)``.

        Raises:
            EquinoxRuntimeError: If the value is outside the axis.
        """
        low, high = self.values[0], self.values[-1]
        value = eqx.error_if(
            value,
            ~within(value, low, high),
            f"{self.name} is outside the models, which run from {low:g} to {high:g}",
        )
        if len(self.values) == 1:
            first = jnp.zeros((), jnp.int32)
            return first, first, jnp.zeros_like(value)
        places = like(self.places, value)
        at = -1 / value if self.reciprocal else value
        i = jnp.searchsorted(places, at, side="right") - 1
        i = jnp.clip(i, 0, places.size - 2)
        return i, i + 1, (at - places[i]) / (places[i + 1] - places[i])


class SpectralGrid(eqx.Module):
    """Spectra that leave the surface of model atmospheres, in bins.

    Between models the logarithm of the flux is a straight line along each axis, and a
    model is returned as it is at its own place. Nothing is extrapolated.

    Attributes:
        axes: The axes in the order of the table, static.
        knots: Edges of the bins [nm], static.
        source: What to cite, static.
        log_flux: Natural logarithm of the mean photon flux density [ph/s/m^2/nm] that
            leaves the surface in each bin, shape ``(*axes, bins)``.
    """

    axes: tuple[GridAxis, ...] = eqx.field(static=True)
    knots: Knots = eqx.field(static=True, converter=as_knots)
    source: str = eqx.field(static=True)
    log_flux: Array = eqx.field(converter=as_bulk_leaf)

    def __init__(
        self, axes: Sequence[GridAxis], edges_nm, photon_flux, *, source: str = ""
    ):
        """Take the logarithm of a table of means over bins.

        Args:
            axes: The axes. None makes a grid of one spectrum.
            edges_nm: Increasing edges of the bins [nm].
            photon_flux: Mean photon flux density at the surface [ph/s/m^2/nm], shape
                ``(*axes, bins)``, as from
                :func:`~skyscapes.io.mean_photon_flux`.
            source: What to cite.
        """
        self.axes = tuple(axes)
        self.knots = edges_nm
        self.source = source
        flux = np.asarray(photon_flux)
        shape = (*(len(a.values) for a in self.axes), len(self.knots) - 1)
        if flux.shape != shape:
            raise ValueError(f"the table has the shape {flux.shape}, not {shape}")
        names = [a.name for a in self.axes]
        if len(set(names)) != len(names):
            raise ValueError(f"each axis is named once; got {names}")
        if not np.all(np.isfinite(flux) & (flux > 0)):
            raise ValueError(
                "a bin of a model has no light, or a model is missing: a logarithm "
                "needs positive numbers. Use bins or models where there is some"
            )
        self.log_flux = np.log(flux)

    def photon_flux_density(self, parameters: dict[str, Array], rows) -> Array:
        """Photon flux density that leaves the surface of one body, in some bins.

        Args:
            parameters: A scalar for each axis, by name.
            rows: Places of the bins, any shape.

        Returns:
            Mean photon flux density [ph/s/m^2/nm] over the bins, shaped like ``rows``.
        """
        sides = [axis.bracket(parameters[axis.name]) for axis in self.axes]
        dtype = _working_dtype(self.log_flux, *parameters.values())
        corners = [
            self.log_flux[(*(s[k] for s, k in zip(sides, corner, strict=True)), rows)]
            for corner in itertools.product((0, 1), repeat=len(sides))
        ]
        table = jnp.stack(corners).astype(dtype)
        for _, _, share in sides:
            low, high = jnp.split(table, 2)
            table = low * (1 - share) + high * share
        return jnp.exp(table[0])

    def light_share(self) -> np.ndarray:
        """Energy in the bins of each model over ``sigma T^4``.

        What lies beside the bins is missing, so the share of a sound model is below
        one. Published tables need not be sound: one that was computed for another
        temperature structure than its own gives off more or less than its name says.

        Returns:
            The shares, shape ``(*axes,)``.
        """
        names = [a.name for a in self.axes]
        place = names.index(TEFF)
        teff = np.asarray(self.axes[place].values)
        photons = np.exp(np.asarray(self.log_flux, dtype=np.float64))
        joule = h * c / (bin_middles(self.knots.nm) * nm2m)
        energy = photons @ (joule * np.diff(self.knots.nm))
        shape = [1] * len(names)
        shape[place] = teff.size
        return energy / (sigma_SB * teff.reshape(shape) ** 4)

    def __repr__(self) -> str:
        """One line for the axes and the bins.

        Returns:
            The summary.
        """
        axes = ", ".join(
            f"{a.name}={a.values[0]:g}-{a.values[-1]:g} ({len(a.values)})"
            for a in self.axes
        )
        low, high = self.knots.nm[[0, -1]]
        bins = f"{len(self.knots) - 1} bins {low:g}-{high:g} nm"
        return f"SpectralGrid({self.source or 'no source'}: {axes or 'one'}; {bins})"


class GridAtmosphere(eqx.Module):
    """Atmospheres at places in a grid: shape ``(K,)`` for planets, none for a star.

    Attributes:
        grid: The family of models.
        parameters: A value for each axis of the grid, by name. ``log_gravity_cgs`` may
            be left out for a planet in a ``Scene``, which takes it from its mass and
            radius. A stated one has to agree with a mass that the planet has. So may
            ``teff_K`` for a ``CoolingPlanet``, which takes it from its mass and age. A
            stated one is kept, as the temperature of the light and not of the tracks.
        planet_fields: Names of the fields that go by planet.
    """

    grid: SpectralGrid
    parameters: dict[str, Array]
    planet_fields: ClassVar[tuple[str, ...]] = ("parameters",)

    def __init__(self, grid: SpectralGrid, **parameters):
        """Check names and, where they are known, values against the axes.

        Args:
            grid: The family of models.
            **parameters: A value for each axis, by its name.
        """
        self.grid = grid
        self.parameters = {k: as_float_leaf(v) for k, v in parameters.items()}
        axes = {axis.name: axis for axis in grid.axes}
        unknown = set(parameters) - set(axes)
        missing = set(axes) - set(parameters) - {GRAVITY, TEFF}
        if unknown or missing:
            raise ValueError(
                f"the grid has the axes {sorted(axes)}: missing {sorted(missing)}, "
                f"unknown {sorted(unknown)}"
            )
        if len({jnp.shape(v) for v in self.parameters.values()}) > 1:
            raise ValueError("every parameter needs the same shape, one per planet")
        for name, value in self.parameters.items():
            low, high = axes[name].values[0], axes[name].values[-1]
            if is_concrete(value) and not bool(jnp.all(within(value, low, high))):
                raise ValueError(
                    f"{name} = {value} is outside the models, which run from {low:g} "
                    f"to {high:g}"
                )

    def at_geometry(self, geometry: Geometry) -> "GridAtmosphere":
        """Take gravity and temperature from the planets unless they are stated.

        Args:
            geometry: The planets' geometry record from a ``Scene``.

        Returns:
            The record with a value for every axis.

        Raises:
            EquinoxRuntimeError: If a stated gravity is not that of the planet's mass
                and radius, or if no temperature is known.
        """
        found = {}
        axes = {axis.name: axis for axis in self.grid.axes}
        if GRAVITY in axes:
            found[GRAVITY] = log_gravity_cgs_at(geometry, self.parameters.get(GRAVITY))
        if TEFF in axes and TEFF not in self.parameters:
            found[TEFF] = eqx.error_if(
                geometry.teff_K,
                jnp.any(geometry.present & jnp.isnan(geometry.teff_K)),
                "no temperature is known: state teff_K, or give a CoolingPlanet",
            )
        # An idle slot has no mass and must still stand inside the grid.
        found = {
            name: jnp.where(geometry.present, value, like(axes[name].values[0], value))
            for name, value in found.items()
        }
        return GridAtmosphere(self.grid, **(self.parameters | found))

    def photon_flux_density(self, wavelength_nm: Array) -> Array:
        """Photon flux density that leaves the surface [ph/s/m^2/nm].

        Args:
            wavelength_nm: Wavelengths [nm], any shape.

        Returns:
            The mean over the bin of each wavelength, with the shape of the parameters
            and then that of the wavelengths.

        Raises:
            EquinoxRuntimeError: For a wavelength beside the bins, and for a parameter
                that has left the grid.
        """
        wave = checked_wavelength(wavelength_nm, self.grid.knots, "SpectralGrid")
        edges = self.grid.knots.array(wave.dtype)
        rows = jnp.searchsorted(edges, wave, side="right") - 1
        # The last edge belongs to the last bin.
        return self.in_bins(jnp.clip(rows, 0, edges.size - 2))

    def in_bins(self, rows: Array | None = None) -> Array:
        """Mean photon flux density that leaves the surface in bins of the grid.

        Args:
            rows: Places of the bins, or None for all.

        Returns:
            Photon flux density [ph/s/m^2/nm], with the shape of the parameters and
            then that of the places.
        """
        missing = [a.name for a in self.grid.axes if a.name not in self.parameters]
        if missing:
            raise ValueError(
                f"state {' and '.join(missing)}, or read the planet through a Scene, "
                "which knows its mass and radius"
            )
        rows = jnp.arange(len(self.grid.knots) - 1) if rows is None else rows

        def one(parameters):
            return self.grid.photon_flux_density(parameters, rows)

        for _ in next(iter(self.parameters.values()), jnp.zeros(())).shape:
            one = jax.vmap(one)
        return one(self.parameters)
