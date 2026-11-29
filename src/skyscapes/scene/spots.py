"""Imported stellar spot histories, independent of an optical response."""

import equinox as eqx
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array


def _optional_leaf(x):
    """Keep None, make anything else a working-precision leaf."""
    return None if x is None else as_float_leaf(x)


class StarSpots(eqx.Module):
    """Recorded spot geometry and component temperatures.

    ``times_d`` stores days from the first stellar sample. When the
    imported star has a ``sample_origin``, its ``days`` give the first sample
    relative to the owning scene's epoch. Geometry arrays have shape
    ``(n_times, n_spots)``.
    ``area_m2`` is the total spot area, including the umbra; ``area_ratio`` is total
    spot area divided by umbra area, as used by ExoVista. Longitudes
    and latitudes retain the source's stellar coordinate convention.

    These are sampled source records, not an evolution or rendering
    model. In particular, loading them does not add asymmetric stellar
    leakage to a diameter-only coronagraph map. Temperatures may be
    unknown in files that omit the corresponding header cards.

    Attributes:
        times_d: Sample times, days from the first stellar sample, shape ``(n_times,)``.
        latitude_deg: Spot latitudes [deg], shape ``(n_times, n_spots)``.
        longitude_deg: Spot longitudes [deg], shape ``(n_times, n_spots)``.
        area_m2: Total spot area including the umbra [m^2], shape
            ``(n_times, n_spots)``.
        area_ratio: Total spot area divided by umbra area, dimensionless, shape
            ``(n_times, n_spots)``.
        umbra_temperature_K: Umbra temperature [K], or None when unknown.
        penumbra_temperature_K: Penumbra temperature [K], or None when unknown.
    """

    times_d: Array = eqx.field(converter=as_float_leaf)
    latitude_deg: Array = eqx.field(converter=as_float_leaf)
    longitude_deg: Array = eqx.field(converter=as_float_leaf)
    area_m2: Array = eqx.field(converter=as_float_leaf)
    area_ratio: Array = eqx.field(converter=as_float_leaf)
    umbra_temperature_K: Array | None = eqx.field(
        default=None, converter=_optional_leaf
    )
    penumbra_temperature_K: Array | None = eqx.field(
        default=None, converter=_optional_leaf
    )
