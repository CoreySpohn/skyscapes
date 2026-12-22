"""Grid-interpolated contrast (per-planet 2D interpax)."""

from __future__ import annotations

import equinox as eqx
import interpax
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_bulk_leaf, as_float_leaf
from hwoutils.numerics import within
from jaxtyping import Array
from optixstuff.spectral import Knots, as_knots

from .._dtype import _working_dtype
from .._tables import checked_wavelength
from .base import AbstractPhysicalModel


class GridPhysicalModel(AbstractPhysicalModel):
    """Per-planet 2D interpolated contrast over (wavelength, phase-angle).

    Distance and planet radius are ignored -- the grid already encodes
    a flux ratio. The wavelength grid is a static ``Knots``, so the table's
    operator is built for it on the host and no fit can move it.

    Queries must lie inside both grid axes. Within the phase grid, optional
    phase bounds hold the endpoint spectra constant beyond the sampled angles.

    The contrast cube is a declared bulk field: ExoVista planet contrast
    cubes are float32 on disk, and a float32 cube stays float32 under x64;
    the interpolation promotes it at use.

    Attributes:
        knots: Wavelength grid [nm], shape ``(n_wl,)``, static.
        phase_angle_deg: 1-D phase-angle grid [deg], shape ``(n_phase,)``.
        contrast_grid: Contrast cube, shape ``(K, n_wl, n_phase)``.
        phase_bounds_deg: Optional sampled phase limits [deg], shape ``(K, 2)``.
            The first knots outside these limits hold the endpoint spectra.
    """

    knots: Knots = eqx.field(static=True, converter=as_knots)
    phase_angle_deg: Array = eqx.field(converter=as_float_leaf)
    contrast_grid: Array = eqx.field(converter=as_bulk_leaf)
    phase_bounds_deg: Array | None = eqx.field(
        default=None,
        kw_only=True,
        converter=lambda x: None if x is None else as_float_leaf(x),
    )

    @property
    def wavelengths_nm(self) -> np.ndarray:
        """The wavelength grid [nm], float64 on the host."""
        return self.knots.nm

    @property
    def _phase_limits_rad(self):
        """Ends of the phase axis [rad]."""
        return jnp.deg2rad(self.phase_angle_deg[jnp.array([0, -1])])

    def contrast(
        self,
        phase_angle_rad: Array,
        star_planet_distance_AU: Array,
        wavelength_nm: Array,
        Rp_Rearth: Array,
    ) -> Array:
        """Per-planet contrast at (wavelength, phase).

        Args:
            phase_angle_rad: Phase angle per planet [rad], shape ``(K, T)``.
            star_planet_distance_AU: Shape ``(K, T)``; ignored (grid has the ratio).
            wavelength_nm: Scalar wavelength.
            Rp_Rearth: Shape ``(K,)``; ignored (grid encodes flux ratio).

        Returns:
            Contrast, shape ``(K, T)``.
        """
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
            # grid_k: (n_wl, n_phase); phase_row: (T,)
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
            return interpax.interp2d(
                wl_arr,
                phase_row,
                wavelengths_nm,
                phase_axis,
                grid_k,
                method="linear",
                extrap=False,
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
