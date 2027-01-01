"""What one planet's air is made of, for reflected light and for its own heat."""

from __future__ import annotations

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf, optional
from jaxtyping import Array

from ..._gravity import log_gravity_cgs_at
from ...geometry import Geometry
from .clouds import AbstractClouds, NoCloud
from .covers import AbstractCover
from .gases import (
    AbstractGasProfile,
    AbstractShareProfile,
    PartialPressureProfile,
    RemainderProfile,
    require_one_number,
)
from .surface import AbstractSurface
from .temperature import AbstractTPProfile

# Steps toward the pressure at the ground: slow and safe ones, then fast ones to
# round-off.
_SAFE_STEPS, _NEWTON_STEPS = 200, 6  # tol: algorithm


class Column(eqx.Module):
    """A second kind of place on a planet, by what is different there.

    What is None, and every gas that is not named, is as on the planet: nothing is
    copied, so a fit holds each number once.

    Attributes:
        gases: Gases with another share of the molecules here. Not those that are given
            by their pressure at the ground, which one planet has once.
        tp_profile: Other temperatures.
        clouds: Other clouds. ``NoCloud()`` is a clear sky.
        surface: Another ground.
    """

    gases: dict[str, AbstractGasProfile] = eqx.field(default_factory=dict)
    tp_profile: AbstractTPProfile | None = None
    clouds: AbstractClouds | None = None
    surface: AbstractSurface | None = None

    def __check_init__(self):
        """Refuse a bulk gas."""
        bulk = [
            name
            for name, gas in self.gases.items()
            if not isinstance(gas, AbstractShareProfile)
        ]
        if bulk:
            raise ValueError(
                f"{bulk} fill the air of the whole planet and cannot change in a column"
            )


class Atmosphere(eqx.Module):
    """One planet's gases, temperatures, clouds and ground.

    The record knows no wavelength. Several models may read one record, each in its own
    spectral range, and a fit then moves one amount of each gas and one temperature.

    A gas with a share profile has a stated part of the molecules at every pressure.
    What these leave is filled by the gases of one of two kinds, and at least one gas of
    one of the kinds is needed:

    - Gases given by their pressure at the ground share it in the ratio of these
      pressures. They carry the weight of the air, so the pressure at the ground follows
      from them: their sum over the part that the other gases leave there.
    - Remainder gases share it by their parts. The pressure at the ground is then
      ``log_ground_pressure_bar``, or the planet has no ground.

    Attributes:
        gases: Profile of each gas by its name, such as ``"H2O"``.
        tp_profile: Temperature against pressure.
        surface: The ground. None for a planet without one: the last edge of the layers
            is then a black body of the temperature there.
        clouds: The clouds.
        columns: Further kinds of place, each by what differs there. The record itself
            is the first kind.
        cover: Part of the face under each column, beside ``columns`` only.
        log_ground_pressure_bar: Log10 of the pressure at the ground [bar], beside
            remainder gases only.
        log_gravity_cgs: Log10 of the gravity [cm/s^2], or None to take it from the
            mass and radius of the planet in a ``Scene``. A stated one has to agree with
            a mass that the planet has.
    """

    gases: dict[str, AbstractGasProfile]
    tp_profile: AbstractTPProfile
    surface: AbstractSurface | None = None
    clouds: AbstractClouds = NoCloud()
    columns: tuple[Column, ...] = eqx.field(default=(), converter=tuple)
    cover: AbstractCover | None = None
    log_ground_pressure_bar: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf)
    )
    log_gravity_cgs: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf)
    )

    def __check_init__(self):
        """Refuse air whose bulk or whose ground pressure is not stated once."""
        for name in ("log_ground_pressure_bar", "log_gravity_cgs"):
            if getattr(self, name) is not None:
                require_one_number(self, name)
        by_pressure = self._of_kind(PartialPressureProfile)
        by_parts = self._of_kind(RemainderProfile)
        if bool(by_pressure) == bool(by_parts):
            raise ValueError(
                "one kind of gas fills the air: give each bulk gas its pressure at the "
                "ground (PartialPressureProfile), or its part of the rest "
                f"(RemainderProfile). Got {sorted(by_pressure)} and {sorted(by_parts)}"
            )
        stated = self.log_ground_pressure_bar is not None
        if self.surface is None and (by_pressure or stated):
            raise ValueError("a pressure at the ground needs a ground: give a surface")
        if self.surface is not None and bool(by_pressure) == stated:
            raise ValueError(
                "the pressure at the ground follows from the partial pressures of the "
                "gases; beside RemainderProfile give log_ground_pressure_bar"
            )
        given = 0 if self.cover is None else self.cover.columns
        if given != len(self.columns):
            raise ValueError(
                f"the cover gives the parts of {given} columns after the first, and "
                f"there are {len(self.columns)}"
            )
        for column in self.columns:
            unknown = sorted(set(column.gases) - set(self.gases))
            if unknown:
                raise ValueError(f"a column has {unknown}, which the planet lacks")
            if column.surface is not None and self.surface is None:
                raise ValueError("a column has a ground, and the planet has none")

    def places(self) -> tuple[tuple[Atmosphere, bool], ...]:
        """Every kind of place, and whether its gases and temperatures are the planet's.

        Returns:
            Records without columns, the planet's own first.
        """
        own = replace(self, columns=(), cover=None)
        places = [(own, True)]
        for column in self.columns:
            changes = {
                name: getattr(column, name)
                for name in ("tp_profile", "clouds", "surface")
                if getattr(column, name) is not None
            }
            gases = self.gases | column.gases
            same = not column.gases and column.tp_profile is None
            places.append((replace(own, gases=gases, **changes), same))
        return tuple(places)

    def shares(self, time_d: Array) -> Array:
        """Part of the face under every kind of place.

        Args:
            time_d: Times in days from the scene epoch, shape ``(T,)``.

        Returns:
            Parts that add up to one, shape ``(columns + 1, T)``.
        """
        if self.cover is None:
            return jnp.ones((1, *jnp.shape(time_d)))
        return self.cover.shares(time_d)

    def _of_kind(self, kind) -> dict:
        """The gases whose profile is of one kind."""
        return {n: g for n, g in self.gases.items() if isinstance(g, kind)}

    def _stated(self, pressure_bar):
        """Share of each gas that has one, and what they leave."""
        shares = {
            name: gas.number_share(pressure_bar)
            for name, gas in self._of_kind(AbstractShareProfile).items()
        }
        return shares, 1.0 - sum(shares.values(), jnp.zeros_like(pressure_bar))

    def ground_pressure_bar(self) -> Array | None:
        """Pressure at the ground.

        Where more than one pressure carries the bulk gases, as it may with much steam
        below a sharp step, it is the lowest. Without one it is NaN.

        Returns:
            The pressure [bar], or None for a planet without a ground.
        """
        if self.surface is None:
            return None
        if self.log_ground_pressure_bar is not None:
            return 10.0**self.log_ground_pressure_bar
        gases = self._of_kind(PartialPressureProfile).values()
        bulk = sum(10.0**gas.log_pressure_bar for gas in gases)

        # P (1 - share of the others at P) = pressure of the bulk gases.
        def excess(record, pressure):
            return pressure * record._stated(pressure)[1] - bulk

        def slope(pressure):
            record = jax.lax.stop_gradient(self)
            return jax.grad(lambda p: excess(record, p))(pressure)

        # From the bulk alone each step adds the gases that are at the last pressure. It
        # climbs to the lowest root and never past it, where Newton may overshoot.
        fixed, start = jax.lax.stop_gradient((self, bulk))
        here = jax.lax.fori_loop(
            0, _SAFE_STEPS, lambda _, p: start / fixed._stated(p)[1], start
        )
        for _ in range(_NEWTON_STEPS):
            left = jax.lax.stop_gradient(excess(self, here))
            here = jax.lax.stop_gradient(here - left / slope(here))
        # The last step carries the slopes of the root.
        return here - excess(self, here) / jax.lax.stop_gradient(slope(here))

    def number_shares(self, pressure_bar: Array) -> dict[str, Array]:
        """Part of the molecules that each gas makes up.

        Args:
            pressure_bar: Pressures [bar], any shape.

        Returns:
            A share for each gas, in the shape of the pressures. They add up to one.

        Raises:
            EquinoxRuntimeError: If the shares that are given add up to more than one
                above the ground.
        """
        pressure = jnp.asarray(pressure_bar)
        shares, left = self._stated(pressure)
        ground = self.ground_pressure_bar()
        inside = True if ground is None else pressure <= ground
        left = eqx.error_if(
            left,
            jnp.any(inside & (left < 0)),
            "the shares of the gases add up to more than one",
        )
        if self._of_kind(RemainderProfile):
            fill = {n: g.parts for n, g in self._of_kind(RemainderProfile).items()}
        else:
            kind = self._of_kind(PartialPressureProfile)
            fill = {n: 10.0**g.log_pressure_bar for n, g in kind.items()}
        whole = sum(fill.values())
        return shares | {name: left * part / whole for name, part in fill.items()}

    def gravity_cgs(self) -> Array:
        """Gravity at the ground.

        Returns:
            Gravity [cm/s^2].

        Raises:
            ValueError: If it is neither stated nor taken from a planet yet.
        """
        if self.log_gravity_cgs is None:
            raise ValueError(
                "state log_gravity_cgs on the Atmosphere, or read the planet through a "
                "Scene, which knows its mass and radius"
            )
        return 10.0**self.log_gravity_cgs

    def at_geometry(self, geometry: Geometry) -> Atmosphere:
        """Take gravity from the planet's mass and radius unless it is stated.

        Args:
            geometry: Geometry of this one planet.

        Returns:
            The record with its gravity.

        Raises:
            EquinoxRuntimeError: If a stated gravity is not that of the planet's mass
                and radius. A planet of unknown mass, or of none, takes any.
        """
        stated = self.log_gravity_cgs
        own = log_gravity_cgs_at(geometry, None if stated is None else stated[None])
        return eqx.tree_at(
            lambda a: a.log_gravity_cgs, self, own[0], is_leaf=lambda x: x is None
        )
