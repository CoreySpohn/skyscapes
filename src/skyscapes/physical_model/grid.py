"""Contrast tabulated over wavelength and phase angle, one table per planet."""

from __future__ import annotations

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_bulk_leaf, as_float_leaf, require_increasing
from hwoutils.numerics import within
from jaxtyping import Array
from optixstuff.spectral import Knots, as_knots

from .._dtype import _working_dtype
from .._tables import check_contrasts, checked_wavelength, read_table
from .base import AbstractPhysicalModel


class GridPhysicalModel(AbstractPhysicalModel):
    """Per-planet contrast tabulated over (wavelength, phase angle).

    ``held`` says what the numbers are along wavelength. ``"linear"``: points of
    a curve, one at each wavelength, with a straight line between two of them.
    ``"bins"``: each is the mean over wavelength of the contrast over one bin,
    and the wavelengths are the edges of the bins, one more than the numbers.
    Along phase the table is always read with straight lines. A contrast in bins
    times a star in bins is the product of two means, not the mean of the
    product: where both have lines inside one bin, tabulate the planet's light.

    Distance and planet radius are ignored -- the grid already encodes
    a flux ratio. The wavelength grid is a static ``Knots``, so the table's
    operator is built for it on the host and no fit can move it.

    Queries must lie inside both grid axes. Within the phase grid, optional
    phase bounds hold the endpoint spectra constant beyond the sampled angles.

    The contrast cube is a declared bulk field: ExoVista planet contrast
    cubes are float32 on disk, and a float32 cube stays float32 under x64;
    the interpolation promotes it at use.

    Attributes:
        knots: Wavelength grid [nm], static: the points, or the edges of the
            bins.
        phase_angle_deg: 1-D phase-angle grid [deg], shape ``(n_phase,)``.
        contrast_grid: Contrast cube, shape ``(K, n_rows, n_phase)``, one row
            per point or bin.
        phase_bounds_deg: Optional sampled phase limits [deg], shape ``(K, 2)``.
            The first knots outside these limits hold the endpoint spectra.
        held: ``"linear"`` or ``"bins"``, static. It must be given.
        lights: Reflected light alone.
        planet_fields: Names of the fields that go by planet.
    """

    knots: Knots = eqx.field(static=True, converter=as_knots)
    phase_angle_deg: Array = eqx.field(converter=as_float_leaf)
    contrast_grid: Array = eqx.field(converter=as_bulk_leaf)
    phase_bounds_deg: Array | None = eqx.field(
        default=None,
        kw_only=True,
        converter=lambda x: None if x is None else as_float_leaf(x),
    )
    held: str = eqx.field(static=True, default=None, kw_only=True)
    lights: ClassVar[tuple[str, ...]] = ("reflected",)
    planet_fields: ClassVar[tuple[str, ...]] = ("contrast_grid", "phase_bounds_deg")

    def __check_init__(self):
        """Require phases that increase, and a cube that fits both grids."""
        require_increasing("phase_angle_deg", self.phase_angle_deg)
        check_contrasts(
            self.contrast_grid,
            self.held,
            len(self.knots),
            self.phase_angle_deg.size,
            type(self).__name__,
        )

    @property
    def spectral_degree(self) -> int:
        """Polynomial degree between knots: 1 points, 0 bins."""
        return 1 if self.held == "linear" else 0

    @property
    def _knot_method(self) -> str:
        """The read between knots, named in the digest."""
        return self.held

    @property
    def wavelengths_nm(self) -> np.ndarray:
        """The points or bin edges [nm], float64 on the host."""
        return self.knots.nm

    @property
    def _phase_limits_rad(self):
        """Ends of the phase axis [rad]."""
        return jnp.deg2rad(self.phase_angle_deg[jnp.array([0, -1])])

    def _read(self, wavelength_nm, geometry, lights):
        """The table at each wavelength; the distance and the radius are in it."""
        waves = jnp.asarray(wavelength_nm)
        return jax.vmap(lambda nm: self._at(nm, geometry.phase_rad))(waves), None

    def _at(self, wavelength_nm, phase_angle_rad):
        """Contrast at one wavelength and at phases ``(K, T)``, of the same shape."""
        # Promote all interp inputs to a common dtype. Loaded ExoVista
        # contrast cubes are float32; when the orbit propagator runs at
        # float64 (a host build) it returns float64 phase angles, and
        # interpax raises ``TypeError: switch branches must have equal
        # output types`` on the mismatch. Casting here keeps the load
        # representation cheap (float32) and pays the promotion only at
        # query time when needed.
        bounds = self.phase_bounds_deg
        dtype = _working_dtype(
            wavelength_nm,
            phase_angle_rad,
            self.phase_angle_deg,
            self.contrast_grid,
            bounds,
        )
        wl_arr_scalar = jnp.asarray(wavelength_nm, dtype=dtype)
        phase_deg = jnp.rad2deg(jnp.asarray(phase_angle_rad, dtype=dtype))
        wl_arr_scalar = checked_wavelength(
            wl_arr_scalar, self.knots, "GridPhysicalModel"
        )
        wavelengths_nm = self.knots.array(dtype)
        phase_angle_deg = self.phase_angle_deg.astype(dtype)
        low, high = phase_angle_deg[0], phase_angle_deg[-1]
        # An end written in degrees can miss itself after a trip through radians.
        phase_deg = eqx.error_if(
            phase_deg,
            jnp.any(~within(phase_deg, low, high) & ~jnp.isnan(phase_deg)),
            "GridPhysicalModel cannot extrapolate. Use phases within phase_angle_deg.",
        )
        phase_deg = phase_deg + jax.lax.stop_gradient(
            jnp.clip(phase_deg, low, high) - phase_deg
        )
        contrast_grid = self.contrast_grid.astype(dtype)

        def per_planet(grid_k, phase_row, bounds):
            # grid_k: (n_rows, n_phase); phase_row: (T,)
            phase_axis = phase_angle_deg
            if bounds is not None:
                # Place the endpoint spectra at their measured angles. Otherwise
                # interpolation across a grid cell rounds off each end of the curve.
                lo, hi = bounds
                left = jnp.searchsorted(phase_axis, lo, side="right") - 1
                right = jnp.searchsorted(phase_axis, hi)
                phase_axis = phase_axis.at[left].set(lo).at[right].set(hi)
                phase_row = jnp.clip(phase_row, lo, hi)
            wl_arr = jnp.broadcast_to(wl_arr_scalar, phase_row.shape)
            if phase_axis.size == 1:
                values = read_table(self.held, wavelengths_nm, grid_k[:, 0], wl_arr)
                return jnp.where(jnp.isnan(phase_row), jnp.nan, values)
            return read_table(
                self.held,
                wavelengths_nm,
                grid_k,
                wl_arr,
                at=phase_row,
                at_knots=phase_axis,
            )

        return jax.vmap(per_planet)(
            contrast_grid, phase_deg, None if bounds is None else bounds.astype(dtype)
        )

    def __repr__(self) -> str:
        """One-line summary of grid shape (K, n_wl, n_phase) and wl range.

        Returns:
            One-line summary string.
        """
        K = int(self.contrast_grid.shape[0])
        n_wl = len(self.knots)
        n_phase = int(self.phase_angle_deg.shape[0])
        wl_min = float(self.knots.nm[0])
        wl_max = float(self.knots.nm[-1])
        return (
            f"GridPhysicalModel(K={K}, "
            f"wl={wl_min:.0f}-{wl_max:.0f} nm ({n_wl} pts), "
            f"phase={n_phase} pts)"
        )
