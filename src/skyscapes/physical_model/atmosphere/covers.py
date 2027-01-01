"""How much of a planet's face lies under each kind of place.

A planet with two kinds of place, clear and clouded say, has a cover that gives the part
of the second. The first takes what is left. Parts are areas of the globe, not
logarithms.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostGrid, as_float_leaf, require_increasing, require_range
from jaxtyping import Array

_ROUNDOFF = 64  # tol: roundoff, in steps of the type


class AbstractCover(eqx.Module, strict=True):
    """Parts of the face under every column of an atmosphere.

    Attributes:
        steady: Whether the face looks the same at all times.
    """

    steady: eqx.AbstractClassVar[bool]

    @property
    @abstractmethod
    def columns(self) -> int:
        """Number of columns after the first."""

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
        others = self._others(time_d)
        parts = jnp.concatenate([1.0 - others.sum(0, keepdims=True), others])
        # Roundoff may put a part that is zero a little below.
        lowest = -_ROUNDOFF * jnp.finfo(parts.dtype).eps
        return eqx.error_if(
            parts, jnp.any(parts < lowest), "the parts of a cover lie from 0 to 1"
        )


class EvenCover(AbstractCover):
    """Columns that are mixed evenly over the globe at all times, as broken clouds are.

    Attributes:
        parts: Part of each column after the first, shape ``(columns,)``.
        steady: True.
    """

    parts: Array = eqx.field(converter=as_float_leaf)
    steady: ClassVar[bool] = True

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


class EpochCover(AbstractCover):
    """Even covers that change from one span of time to the next.

    Attributes:
        parts: Part of each column after the first in every span, ``(spans, columns)``.
        start_d: Days from the scene epoch at which the spans start, rising. Each lasts
            until the next one, and the last one for good. Static.
        steady: False.
    """

    parts: Array = eqx.field(converter=as_float_leaf)
    start_d: HostGrid = eqx.field(static=True, converter=HostGrid)
    steady: ClassVar[bool] = False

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
