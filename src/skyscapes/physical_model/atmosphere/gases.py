"""How much of the molecules each gas makes up, against pressure.

An :class:`~.record.Atmosphere` holds one profile for each gas. A share counts
molecules, as a mixing ratio by volume does, and not mass.

- Gases mixed evenly over all heights take :class:`ConstantProfile`.
- Ozone gathers in the stratosphere: :class:`StratosphericPeakProfile`.
- Water freezes out at the tropopause: :class:`TroposphericProfile`.

These say what part of the molecules is theirs. What they leave goes to the gases that
make the bulk of the air:

- On a planet with a ground, :class:`PartialPressureProfile` gives the pressure of a gas
  at the ground, and the sum of them is the weight of the air.
- On a giant, :class:`RemainderProfile` gives its part in the rest.
"""

from __future__ import annotations

from abc import abstractmethod

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from jaxtyping import Array


def require_one_number(part: eqx.Module, *names: str) -> None:
    """Refuse an array where one planet has one number.

    Args:
        part: The part of an atmosphere that holds the numbers.
        *names: Names of its fields.

    Raises:
        ValueError: If one of them is an array.
    """
    for name in names:
        shape = jnp.shape(getattr(part, name))
        if shape:
            raise ValueError(
                f"{name} of {type(part).__name__} has the shape {shape}, and an "
                "Atmosphere describes one planet: give one number"
            )


def require_log_share(part: eqx.Module, *names: str) -> None:
    """Refuse NaN and the log of a share above one, as of a share given itself.

    Args:
        part: The profile of a gas.
        *names: Names of its fields that are logarithms of shares.

    Raises:
        ValueError: If one of them is above zero or NaN.
    """
    for name in names:
        value = getattr(part, name)
        if is_concrete(value) and not np.all(np.asarray(value) <= 0):
            raise ValueError(
                f"{name} is the base-10 logarithm of a share, at most 0, got {value}"
            )


class AbstractGasProfile(eqx.Module, strict=True):
    """One gas of an atmosphere."""


class AbstractShareProfile(AbstractGasProfile, strict=True):
    """A gas whose part of the molecules is given at every pressure."""

    @abstractmethod
    def number_share(self, pressure_bar: Array) -> Array:
        """Part of the molecules that are this gas, 0 to 1.

        Args:
            pressure_bar: Pressures [bar], any shape.

        Returns:
            The share, in the shape of the pressures.
        """


class ConstantProfile(AbstractShareProfile):
    """A gas that is mixed evenly.

    Attributes:
        log_vmr: Log10 of the part of the molecules.
    """

    log_vmr: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse a share where its logarithm is asked for."""
        require_one_number(self, "log_vmr")
        require_log_share(self, "log_vmr")

    def number_share(self, pressure_bar: Array) -> Array:
        """The same share at every pressure.

        Args:
            pressure_bar: Pressures [bar], any shape.

        Returns:
            The share, in the shape of the pressures.
        """
        return 10.0**self.log_vmr * jnp.ones_like(pressure_bar)


class StratosphericPeakProfile(AbstractShareProfile):
    """A bell in the logarithm of the pressure, as of ozone.

    Attributes:
        log_peak_vmr: Log10 of the share at the peak.
        log_peak_pressure_bar: Log10 of the pressure of the peak [bar], -2 for ozone on
            the Earth.
        log_sigma_decades: Standard deviation in decades of pressure, 0.5 there.
    """

    log_peak_vmr: Array = eqx.field(converter=as_float_leaf)
    log_peak_pressure_bar: Array = eqx.field(converter=as_float_leaf)
    log_sigma_decades: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse a share where its logarithm is asked for."""
        require_one_number(
            self, "log_peak_vmr", "log_peak_pressure_bar", "log_sigma_decades"
        )
        require_log_share(self, "log_peak_vmr")

    def number_share(self, pressure_bar: Array) -> Array:
        """The bell.

        Args:
            pressure_bar: Pressures [bar], any shape.

        Returns:
            The share, in the shape of the pressures.
        """
        away = jnp.log10(pressure_bar) - self.log_peak_pressure_bar
        bell = jnp.exp(-0.5 * (away / self.log_sigma_decades) ** 2)
        return 10.0**self.log_peak_vmr * bell


class TroposphericProfile(AbstractShareProfile):
    """One share below a height and another above it, as of water.

    The step between them is smooth, so that its place has a slope.

    Attributes:
        log_vmr_below: Log10 of the share below the step, at high pressure.
        log_vmr_above: Log10 of the share above it.
        log_pressure_step_bar: Log10 of the pressure of the step [bar].
        log_transition_width_decades: Width of the step in decades of pressure.
    """

    log_vmr_below: Array = eqx.field(converter=as_float_leaf)
    log_vmr_above: Array = eqx.field(converter=as_float_leaf)
    log_pressure_step_bar: Array = eqx.field(converter=as_float_leaf)
    log_transition_width_decades: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse a share where its logarithm is asked for."""
        logs = "log_vmr_below", "log_vmr_above"
        require_one_number(
            self, *logs, "log_pressure_step_bar", "log_transition_width_decades"
        )
        require_log_share(self, *logs)

    def number_share(self, pressure_bar: Array) -> Array:
        """The smooth step.

        Args:
            pressure_bar: Pressures [bar], any shape.

        Returns:
            The share, in the shape of the pressures.
        """
        under = jnp.log10(pressure_bar) - self.log_pressure_step_bar
        below = jax.nn.sigmoid(under / self.log_transition_width_decades)
        return 10.0**self.log_vmr_below * below + 10.0**self.log_vmr_above * (1 - below)


class PartialPressureProfile(AbstractGasProfile):
    """A gas given by its pressure at the ground, mixed evenly with others like it.

    The pressure of the whole air at the ground follows from these gases and is not
    given. Add one and the air gets heavier, and nothing is taken from the others.

    Attributes:
        log_pressure_bar: Log10 of its part of the pressure at the ground [bar]: the
            pressure there times its part of the molecules.
    """

    log_pressure_bar: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """One planet, one pressure."""
        require_one_number(self, "log_pressure_bar")


class RemainderProfile(AbstractGasProfile):
    """A gas that fills what the others leave, as hydrogen does in a giant.

    Attributes:
        parts: Its part in the rest, next to those of the other gases of this kind. Only
            their ratios count: 0.86 and 0.14 for the hydrogen and helium of the Sun.
    """

    parts: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """A part is not negative."""
        require_one_number(self, "parts")
        require_range("parts", self.parts, 0.0)
