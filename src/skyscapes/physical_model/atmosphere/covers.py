"""How much of a planet's face lies under each kind of place.

A planet with two kinds of place, clear and clouded say, has a cover that gives the part
of the second. The first takes what is left. Parts are areas of the globe, not
logarithms.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import ClassVar

import equinox as eqx
import interpax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostGrid, as_float_leaf, require_increasing, require_range
from jaxtyping import Array

_ROUNDOFF = 64  # tol: roundoff, in steps of the type


class AbstractCover(eqx.Module, strict=True):
    """Parts of the face under every column of an atmosphere.

    Attributes:
        even: Whether every column is spread evenly over the globe. Then only
            :meth:`shares` is read, and otherwise only ``at``, which a map has.
    """

    even: eqx.AbstractClassVar[bool]

    @property
    @abstractmethod
    def columns(self) -> int:
        """Number of columns after the first."""


class AbstractEvenCover(AbstractCover):
    """Columns that are spread evenly over the globe, though their parts may change.

    Attributes:
        even: True.
    """

    even: ClassVar[bool] = True

    @abstractmethod
    def _others(self, time_d: Array) -> Array:
        """Parts of the columns after the first at the times, ``(columns, T)``."""

    def shares(self, time_d: Array) -> Array:
        """Part of the face under every column, the first included.

        Args:
            time_d: Times in days from the scene epoch, shape ``(T,)``.

        Returns:
            Parts that add up to one, shape ``(columns + 1, T)``.

        Raises:
            EquinoxRuntimeError: If a part is negative.
        """
        return _with_first(self._others(time_d))


def _with_first(others):
    """The part that the columns after the first leave, and theirs."""
    parts = jnp.concatenate([1.0 - others.sum(0, keepdims=True), others])
    # Roundoff may put a part that is zero a little below.
    lowest = -_ROUNDOFF * jnp.finfo(parts.dtype).eps
    return eqx.error_if(
        parts, jnp.any(parts < lowest), "the parts of a cover lie from 0 to 1"
    )


class EvenCover(AbstractEvenCover):
    """Columns that are mixed evenly over the globe at all times, as broken clouds are.

    Attributes:
        parts: Part of each column after the first, shape ``(columns,)``.
    """

    parts: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Require parts that a globe can have."""
        if self.parts.ndim != 1:
            raise ValueError("parts has one entry for each column after the first")
        require_range("parts", self.parts, 0.0, 1.0)

    @property
    def columns(self) -> int:
        """Number of columns after the first."""
        return self.parts.shape[0]

    def _others(self, time_d: Array) -> Array:
        """The same parts at every time."""
        times = jnp.shape(time_d)
        return jnp.broadcast_to(self.parts[:, None], (self.columns, *times))


class EpochCover(AbstractEvenCover):
    """Even covers that change from one span of time to the next.

    Attributes:
        parts: Part of each column after the first in every span, ``(spans, columns)``.
        start_d: Days from the scene epoch at which the spans start, rising. Each lasts
            until the next one, and the last one for good. Static.
    """

    parts: Array = eqx.field(converter=as_float_leaf)
    start_d: HostGrid = eqx.field(static=True, converter=HostGrid)

    def __check_init__(self):
        """Require one row of parts for every start."""
        if self.parts.ndim != 2 or len(self.parts) != len(self.start_d):
            raise ValueError("parts has one row for each start_d")
        if len(self.start_d) > 1:
            require_increasing("start_d", self.start_d.values)
        require_range("parts", self.parts, 0.0, 1.0)

    @property
    def columns(self) -> int:
        """Number of columns after the first."""
        return self.parts.shape[1]

    def _others(self, time_d: Array) -> Array:
        """The parts of the span that each time falls into."""
        time = jnp.asarray(time_d)
        starts = self.start_d.array(time.dtype)
        time = eqx.error_if(
            time,
            jnp.any(time < starts[0]),
            f"the first cover starts on day {np.min(self.start_d.values):g}",
        )
        span = jnp.searchsorted(starts, time, side="right") - 1
        return self.parts[span].T


class MapCover(AbstractCover):
    """Columns that lie in their own places on a globe that turns.

    The planet needs a ``spin``, which says how the globe stands at every time. Between
    the centers of the cells the map is read with straight lines, round the globe, and a
    pole is the mean of the cells about it.

    Attributes:
        parts: Part of each column after the first in every cell, shape ``(columns,
            latitudes, longitudes)``. The cells have equal steps in degrees. Latitudes
            go from south to north, longitudes from -180 to 180 deg, east of the prime
            meridian.
        places: Gauss points across the disk each way, static, for light scattered
            once, and twice as many for the rest. Sixteen give a map as smooth as one
            wave round the globe to 0.1 percent. Take more for continents.
        even: False.
    """

    parts: Array = eqx.field(converter=as_float_leaf)
    places: int = eqx.field(static=True, default=16)
    even: ClassVar[bool] = False

    def __check_init__(self):
        """Require a map of every column after the first."""
        if self.parts.ndim != 3:
            raise ValueError("parts has the axes column, latitude and longitude")
        if self.places < 2:
            raise ValueError("places counts the points across the disk, at least 2")
        require_range("parts", self.parts, 0.0, 1.0)

    @property
    def columns(self) -> int:
        """Number of columns after the first."""
        return self.parts.shape[0]

    def at(self, direction: Array) -> Array:
        """Part of every column in some places of the globe.

        Args:
            direction: Unit vectors from the middle of the planet, last axis as in
                ``Geometry.body_direction``.

        Returns:
            Parts that add up to one, ``(columns + 1,)`` and the shape of the places.
        """
        _, rows, cells = self.parts.shape
        x, y, z = jnp.moveaxis(direction, -1, 0)
        poles = self.parts[:, jnp.array([0, -1])].mean(-1, keepdims=True)
        poles = jnp.broadcast_to(poles, (self.columns, 2, cells))
        whole = jnp.concatenate([poles[:, :1], self.parts, poles[:, 1:]], 1)
        latitude = np.pi * ((np.arange(rows) + 0.5) / rows - 0.5)
        longitude = 2 * np.pi * ((np.arange(cells) + 0.5) / cells - 0.5)
        others = interpax.interp2d(
            jnp.arcsin(jnp.clip(z, -1.0, 1.0)).reshape(-1),
            jnp.arctan2(y, x).reshape(-1),
            jnp.asarray(np.concatenate([[-np.pi / 2], latitude, [np.pi / 2]])),
            jnp.asarray(longitude),
            jnp.moveaxis(whole, 0, -1),
            method="linear",
            period=(None, 2 * np.pi),
        )
        return _with_first(others.T.reshape(self.columns, *z.shape))
