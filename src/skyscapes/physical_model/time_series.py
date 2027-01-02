"""Bounded interpolation of planet contrast at physical observation epochs."""

from typing import ClassVar

import equinox as eqx
import interpax
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import (
    HostGrid,
    as_bulk_leaf,
    as_float_leaf,
    require_increasing,
)
from jaxtyping import Array
from optixstuff.spectral import Knots

from .._sample_time import SampleOrigin
from .._tables import check_contrasts, knots_of, read_table
from ..geometry import Geometry
from .base import LIGHTS, AbstractPhysicalModel, as_lights

_TOTAL = (
    "TimeSeriesPhysicalModel holds ratios to the star with own light in them, and "
    "cannot tell the lights apart: ask for the contrast or the photon flux of both"
)


def _wavelength_grid(values) -> HostGrid:
    """The static wavelength grid, refusals naming the field."""
    try:
        return HostGrid(values)
    except ValueError as error:
        raise ValueError(f"wavelengths_nm: {error}") from None


class TimeSeriesPhysicalModel(AbstractPhysicalModel):
    """Tabulated planet-to-star contrast over wavelength and days from the scene epoch.

    ``held`` says what the numbers are along wavelength. ``"linear"``: points of
    a curve, one at each wavelength, with a straight line between two of them.
    ``"bins"``: each is the mean over wavelength of the contrast over one bin,
    and the wavelengths are the edges of the bins, one more than the numbers.
    Neither read can make a nonnegative table negative. In time the table is
    always read with straight lines.
    Multiple epochs define bounded temporal support: queries before the
    first epoch or after the last return NaN. A single epoch explicitly
    represents a constant snapshot at any time. Wavelength support is
    always bounded; a single wavelength is valid only at that wavelength.

    Phase, distance, and radius are ignored because their effects are
    already included in the tabulated ratios. Equal orbital phases do not
    imply equal contrasts at different epochs.

    The wavelength grid is static host data (a ``HostGrid``, float64), and
    the table's ``knots`` are that grid; a table of one wavelength has no
    knots and cannot be integrated over a band.

    Attributes:
        wavelengths_nm: Finite, strictly increasing grid [nm], static: the
            points, or the edges of the bins.
        times_d: Increasing sample days, shape ``(T,)``. For a shared-epoch
            import, add ``sample_origin.days`` on the host to recover scene days.
        contrast_grid: Finite, nonnegative flux ratios, shape ``(K, W, T)``,
            with one row ``W`` per point or bin.
            A declared bulk field: ExoVista planet contrast cubes are float32
            on disk, and a float32 cube is retained under x64.
        sample_origin: First-sample offset of a shared-epoch import, or None.
        held: ``"linear"`` or ``"bins"``, static. It must be given.
        lights: Which lights the numbers hold, static: both unless told otherwise. The
            two lights of a sum cannot be asked for one by one.
        planet_fields: Names of the fields that go by planet.
    """

    wavelengths_nm: HostGrid = eqx.field(static=True, converter=_wavelength_grid)
    times_d: Array = eqx.field(converter=as_float_leaf)
    contrast_grid: Array = eqx.field(converter=as_bulk_leaf)

    sample_origin: SampleOrigin | None = None
    held: str = eqx.field(static=True, default=None, kw_only=True)
    lights: tuple[str, ...] = eqx.field(
        static=True, default=LIGHTS, kw_only=True, converter=as_lights
    )
    planet_fields: ClassVar[tuple[str, ...]] = ("contrast_grid",)

    @property
    def spectral_degree(self) -> int:
        """Polynomial degree between knots: 1 points, 0 bins."""
        return 1 if self.held == "linear" else 0

    @property
    def _knot_method(self) -> str:
        """The read between knots, named in the digest."""
        return self.held

    @property
    def knots(self) -> Knots:
        """The wavelength grid as ``Knots``; refused for a single wavelength."""
        try:
            return knots_of(self.wavelengths_nm)
        except ValueError as error:
            raise ValueError(
                f"{type(self).__name__} with {len(self.wavelengths_nm)} "
                f"wavelength(s): {error}"
            ) from None

    @property
    def _tabulated(self) -> bool:
        """A time series is always a table, even one it cannot integrate."""
        return True

    def __check_init__(self):
        """Reject invalid table coordinates and contrasts before evaluation."""
        for name in ("wavelengths_nm", "times_d"):
            require_increasing(name, getattr(self, name))
        check_contrasts(
            self.contrast_grid,
            self.held,
            len(self.wavelengths_nm),
            self.times_d.size,
            type(self).__name__,
        )

    def spectral_breaks_nm(self) -> np.ndarray:
        """Wavelength breaks of the time-dependent contrast table [nm].

        Returns:
            1-D array of the table wavelengths [nm], float64 host data.
        """
        return self.wavelengths_nm.values

    def reflected_contrast(self, wavelength_nm: Array, geometry: Geometry) -> Array:
        """The table, if it holds reflected light alone.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.
            geometry: Geometry of the ``K`` planets at ``T`` times.

        Returns:
            Contrast, shape ``(K, T) + wavelength_nm.shape``.

        Raises:
            ValueError: If the numbers hold own light too, alone or in one sum.
        """
        if len(self.lights) > 1:
            raise ValueError(_TOTAL)
        return super().reflected_contrast(wavelength_nm, geometry)

    def own_flux_density(self, wavelength_nm: Array, geometry: Geometry) -> Array:
        """Refused: the table is a ratio to a star that is not given here.

        Args:
            wavelength_nm: Unused.
            geometry: Unused.

        Returns:
            Nothing.

        Raises:
            ValueError: Always.
        """
        self._require("own")
        raise ValueError(_TOTAL)

    def _read(self, wavelength_nm, geometry, lights):
        """The table at each wavelength, all of it as a ratio to the star."""
        waves = jnp.asarray(wavelength_nm)
        return jax.vmap(lambda nm: self._at(nm, geometry.time_d))(waves), None

    def _at(self, wavelength_nm, time_d):
        """Contrast at one wavelength and the times ``(T,)``, shape ``(K, T)``."""
        if self.sample_origin is not None:
            time_d = self.sample_origin.relative(time_d)
        dtype = jnp.result_type(
            wavelength_nm,
            time_d,
            self.times_d,
            self.contrast_grid,
            jnp.float32,
        )
        times = jnp.atleast_1d(jnp.asarray(time_d, dtype=dtype))
        wavelengths = jnp.broadcast_to(
            jnp.asarray(wavelength_nm, dtype=dtype), times.shape
        )
        time_grid = self.times_d.astype(dtype)
        wavelength_grid = self.wavelengths_nm.array(dtype)
        contrast_grid = self.contrast_grid.astype(dtype)

        outside = jnp.asarray(jnp.nan, dtype=dtype)

        def per_planet(grid):
            if time_grid.size == 1:
                if wavelength_grid.size == 1:
                    values = jnp.broadcast_to(grid[0, 0], times.shape)
                else:
                    values = read_table(
                        self.held, wavelength_grid, grid[:, 0], wavelengths
                    )
            elif wavelength_grid.size == 1:
                values = interpax.interp1d(
                    times, time_grid, grid[0], method="linear", extrap=outside
                )
            else:
                values = read_table(
                    self.held,
                    wavelength_grid,
                    grid,
                    wavelengths,
                    at=times,
                    at_knots=time_grid,
                )
            in_spectrum = (wavelengths >= wavelength_grid[0]) & (
                wavelengths <= wavelength_grid[-1]
            )
            return jnp.where(
                in_spectrum & jnp.isfinite(times),
                values,
                jnp.full_like(values, jnp.nan),
            )

        return jax.vmap(per_planet)(contrast_grid)
