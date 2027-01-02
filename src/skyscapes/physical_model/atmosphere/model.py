"""The light of a planet computed from what its air is made of."""

from __future__ import annotations

from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
from hwoutils.planck import planck_photon_radiance
from optixstuff.spectral import Knots

from ..._tables import covered_wavelength
from ...geometry import Geometry
from .._layers import (
    AbstractResponse,
    in_pieces,
    read_response,
    respond_evenly,
    respond_spectrum,
)
from ..base import LIGHTS, AbstractPhysicalModel, as_lights
from .cia import OTHER_PAIRS
from .opacities import AbstractOpacities
from .record import Atmosphere

# Share of the light that the tables of HITRAN take away, where it is largest. Clear air
# at 1 bar, and 3 times its depth: down and up at the places that give most light.
_PAIR_SIZES = {
    "O2-O2": "on an Earth 3 percent at 477 and 630 nm, 5 at 578 and 1066, 8 at 1266, "
    "24 at 6420; in pure oxygen 43 to 83 percent from 477 to 1266 nm",
    "O2-N2": "on an Earth 1 percent at 765 nm, 12 at 1267, 32 at 4290, 63 at 6420",
    "N2-N2": "on an Earth 13 to 80 percent from 3990 to 4590 nm",
    "N2-H2O": "on an Earth 6 percent at 4200 nm",
    "CO2-CO2": "in pure carbon dioxide 8 percent at 2460 nm, and 55 percent to all at "
    "3320 to 3740 and 6730 to 8360",
    "H2-H2": "above 1 bar of a Jupiter all at 2110 to 2390 nm and beyond 12 micron",
    "H2-He": "above 1 bar of a Jupiter 56 to 92 percent at 2210 to 2380 nm, and 55 to "
    "64 beyond 15 micron",
}
_OMISSIONS = {
    "polarization": "deep clear gas is 6 percent brighter with it",
    "round shape of the air": "do not trust phase angles beyond 150 deg",
    "glint of an ocean": "at crescent phases, no size known here",
    "continuum of water": "no size known here",
}


class LayeredPhysicalModel(AbstractPhysicalModel):
    """One planet whose light is computed from its gases, clouds, ground and heat.

    Light of the star and heat of the planet go through the same layers, clouds and
    ground, each solved once for all phase angles and times. A cloud that sends sunlight
    back also hides the warm air below it.

    ``directions`` says how the layers are solved, and has no default.

    A number (6 is a good one) lights each place of the disk from the direction of the
    star and reads it from that of the observer: a solve with that many Gauss directions
    per hemisphere, then an integral over the lit disk. Colors and band depths change
    with the phase angle. It needs float64, and its cost grows with the number of points
    of the grid: take no more of the spectrum than you need.

    ``"column"`` solves one column in light that comes evenly from all sides, with two
    streams, and multiplies what comes back by 2/3, Lambert's phase function and
    ``(Rp/a)^2``. A planet then has the same colors and band depths at every phase. It
    is hundreds of times faster, for searches and first fits. For an Earth under a water
    cloud over half the planet (ground albedo 0.15; synthetic absorption), ``"column"``
    over the solve with angles is:

    =========================  ====  ====  ====  ====  ====  ====
    Phase angle [deg]            30    60    90   105   120   135
    =========================  ====  ====  ====  ====  ====  ====
    Brightness at 550 nm       1.18  1.18  1.03  0.87  0.67  0.44
    Brightness at 850 nm       1.24  1.18  1.00  0.84  0.64  0.40
    =========================  ====  ====  ====  ====  ====  ====

    and the solve with angles gives, where ``"column"`` has one value for all:

    =========================  =====  =====  =====  =====  =====  =====
    Color 450 / 850 nm (1.18)   1.29   1.20   1.13   1.10   1.06   0.94
    Oxygen in 5.4 nm (0.700)   0.657  0.675  0.706  0.728  0.756  0.794
    Water at 940 nm (0.534)    0.622  0.601  0.545  0.501  0.447  0.389
    =========================  =====  =====  =====  =====  =====  =====

    The model describes one planet, because its gravity follows from one mass and one
    radius. Two planets are two ``Planet`` entries of a ``Scene``, and may share their
    opacities. :meth:`left_out` lists what the light lacks.

    Attributes:
        atmosphere: What the planet is made of, with every number that a fit may move.
        opacities: What light meets in the spectral range. Shared, never fitted.
        directions: Gauss directions per hemisphere (at least 2), or ``"column"``.
            Static.
        lights: Both lights, or the one that you need, which saves the other's time.
            Static.
        planet_fields: Names of the fields that go by planet: none.
    """

    atmosphere: Atmosphere
    opacities: AbstractOpacities
    directions: int | str = eqx.field(static=True)
    lights: tuple[str, ...] = eqx.field(
        static=True, default=LIGHTS, kw_only=True, converter=as_lights
    )

    # The spectrum is points on the grid, a straight line in wavenumber between two.
    _knot_method: ClassVar[str] = "linear-in-wavenumber"
    # It describes one planet, or planets that are alike.
    planet_fields: ClassVar[tuple[str, ...]] = ()

    def __check_init__(self):
        """Refuse a bad number of directions, unknown lights and gases without data."""
        if self.directions != "column" and (
            not isinstance(self.directions, int) or self.directions < 2
        ):
            raise ValueError(
                f'directions must be "column" or an int >= 2; got {self.directions!r}'
            )
        self.opacities.check(self.atmosphere)

    @property
    def knots(self) -> Knots:
        """Wavelengths of the grid [nm], ascending."""
        return self.opacities.knots

    def at_geometry(self, geometry: Geometry) -> LayeredPhysicalModel:
        """Take gravity from the planet's mass and radius, unless it is stated.

        Args:
            geometry: Geometry of this one planet.

        Returns:
            The model with its gravity.
        """
        _one_planet(geometry)
        ready = self.atmosphere.at_geometry(geometry)
        return eqx.tree_at(lambda m: m.atmosphere, self, ready)

    def respond(self, lights: tuple[str, ...] | None = None) -> AbstractResponse:
        """Solve the layers of every column, once for all phase angles and times.

        Args:
            lights: The lights to solve, by default those of the model.

        Returns:
            What the columns send out on ``opacities.nu_grid``. Its heat is in
            ph s^-1 m^-2 nm^-1 sr^-1.
        """
        lights = self.lights if lights is None else lights
        waves = len(self.opacities.nu_grid)
        columns, absorbed = [], []
        for place, same_gases in self.atmosphere.places():
            air = self.opacities.air(place)
            # A column with the gases of the first one takes what those absorb.
            if not columns or not same_gases:
                absorbed.append(self.opacities.absorbed(air))
            columns.append((place, air, len(absorbed) - 1 if not same_gases else 0))
        options = dict(starlight="reflected" in lights)

        def layers(at, absorbed):
            return self._layers_at(at, absorbed, columns, "own" in lights)

        if self.directions == "column":
            return in_pieces(
                lambda *piece: respond_evenly(*layers(*piece), **options),
                waves,
                absorbed,
            )
        whole = layers(jnp.arange(waves), absorbed)
        return respond_spectrum(*whole, directions=self.directions, **options)

    def _layers_at(self, at, absorbed, columns, warm):
        """The arguments of a solve at some points of the grid."""
        # On the host, as a ground checks its knots against them.
        wavelength_nm = self.knots.nm[::-1]
        depth, scattered, moments, ground, heat = [], [], [], [], []
        for place, air, which in columns:
            gases = self.opacities.depths(air, absorbed[which], at)
            cloud = place.clouds.part(at, len(wavelength_nm))
            cloud = cloud.compute(air.pressure_bar, air.ground_bar, len(at))
            whole, shares, orders = _mixture((*gases, cloud))
            depth.append(whole)
            scattered.append(shares)
            moments.append(orders)
            if place.surface is None:
                ground.append(jnp.zeros(len(at)))
            else:
                ground.append(place.surface.albedo(wavelength_nm)[at])
            if warm:
                heat.append(self._heat_of(place, air, jnp.asarray(wavelength_nm)[at]))
        arguments = (
            jnp.stack(depth),
            *_stacked_kinds(scattered, moments),
            jnp.stack(ground),
        )
        return arguments + tuple(jnp.stack(h) for h in zip(*heat, strict=True))

    def _heat_of(self, place, air, wave):
        """Black-body radiance of every layer and of the ground."""
        ends = jnp.minimum(air.pressure_bar, air.ground_bar)
        warm = planck_photon_radiance(wave, place.tp_profile.temperature(ends)[:, None])
        ground = None if place.surface is None else place.surface.temperature_K
        if ground is None:
            ground = place.tp_profile.temperature(air.ground_bar)
        return (warm[1:] + warm[:-1]) / 2, planck_photon_radiance(wave, ground)

    def _read(self, wavelength_nm, geometry, lights):
        """Solve once, and read the spectra at the phases and wavelengths."""
        _one_planet(geometry)
        wave = covered_wavelength(
            wavelength_nm, self.opacities.nu_grid, type(self).__name__
        )
        solved, grid = self.respond(lights), self.opacities.nu_grid
        cover = self.atmosphere.cover
        return read_response(solved, grid, wave, geometry, lights, cover)

    def left_out(self) -> dict[str, str]:
        """What the light of this model lacks, with its size where one is known.

        Returns:
            A line for each missing part of the physics, by name.
        """
        pairs = self.opacities.pairs_left_out()
        here = [p for p in pairs if set(p.split("-")) <= set(self.atmosphere.gases)]
        missing = {f"pair {pair}": _PAIR_SIZES[pair] for pair in here} | _OMISSIONS
        for pair in OTHER_PAIRS:
            if set(pair.split("-")) <= set(self.atmosphere.gases):
                missing[f"pair {pair}"] = "no size known here, if it absorbs here"
        if self.directions == "column":
            missing["angles"] = (
                "over the solve with directions, an Earth is 1.2 times as bright at "
                "phase angles of 30 and 60 deg and 0.4 at 135"
            )
        return missing

    def __repr__(self) -> str:
        """The planet and the opacities.

        Returns:
            Multi-line summary string.
        """
        air = self.atmosphere
        gases = ", ".join(f"{n} {type(g).__name__}" for n, g in air.gases.items())
        lines = [
            f"LayeredPhysicalModel(directions={self.directions}, "
            f"lights={' and '.join(sorted(self.lights))})",
            *(f"  {line}" for line in repr(self.opacities).splitlines()),
            f"  Air: {gases}",
            f"  Columns: {len(air.columns) + 1}, clouds "
            + ", ".join(type(place.clouds).__name__ for place, _ in air.places()),
        ]
        return "\n".join(lines)


def _one_planet(geometry: Geometry) -> None:
    """Refuse a model of one planet for several."""
    planets = geometry.phase_rad.shape[0]
    if planets != 1:
        raise ValueError(
            f"LayeredPhysicalModel describes one planet, not {planets}: give each its "
            "own Planet. They may share one Opacities"
        )


def _mixture(parts):
    """Whole depth, and the depth and moments of every kind that scatters."""
    parts = [part for part in parts if part is not None]
    total = sum(part.dtau_total for part in parts)
    kinds = [part for part in parts if part.dtau_scatter is not None]
    safe = jnp.where(total > 0, total, 1.0)
    shares = [part.dtau_scatter / safe for part in kinds]
    moments = [m[:, None] if m.ndim == 1 else m for m in (p.moments for p in kinds)]
    return total, shares, moments


def _stacked_kinds(shares, moments):
    """Give every column the same kinds of scatterers, orders and wavelengths."""
    kinds = max(len(column) for column in shares)
    every = [m for column in moments for m in column]
    order, waves = (max(m.shape[i] for m in every) for i in (0, 1))
    nothing = jnp.zeros_like(shares[0][0])

    def whole(m):
        padded = jnp.pad(m, ((0, order - m.shape[0]), (0, 0)))
        return jnp.broadcast_to(padded, (order, waves))

    even = whole(jnp.ones((1, 1), every[0].dtype))
    missing = [kinds - len(column) for column in shares]
    share = jnp.stack(
        [jnp.stack([*c, *[nothing] * n]) for c, n in zip(shares, missing, strict=True)]
    )
    moment = jnp.stack(
        [
            jnp.stack([*map(whole, c), *[even] * n], axis=1)
            for c, n in zip(moments, missing, strict=True)
        ]
    )
    return share, moment
