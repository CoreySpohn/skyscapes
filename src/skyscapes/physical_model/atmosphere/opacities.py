"""What light meets in one spectral range, for any air that is made of given gases.

:class:`Opacities` holds bulk data that no fit moves: the lines and tables of each gas
and of each pair of gases, on one wavenumber grid, and the pressures between the layers.
It knows no amounts, so one of them serves every planet whose gases it has.

**Layers.** The pressures between the layers are fixed, and the ground may lie anywhere
among them. Each cross-section is read at these pressures, and its product with the
share of the gas is a straight line in between, integrated down to the ground. So the
light and its slope change smoothly when a fit moves the ground from one layer to the
next.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from exojax.utils.constants import m_u
from hwoutils.constants import J2erg, bar2dyn_cm2, cm2nm, k_B, nm2cm
from hwoutils.leaves import HostGrid, as_bulk_leaf, as_float_leaf, require_increasing
from hwoutils.precision import require_float64
from jaxtyping import Array
from optixstuff.spectral import Knots

from ..._tables import wavenumber_knots
from .cia import CIA_FILES, TabulatedCIA, load_cia, prepare_pairs
from .clouds import Contribution
from .molecules import (
    DEFAULT_RESOLVING_POWER,
    MOLECULE_RECIPES,
    read_gas,
    spectral_grid,
)
from .record import Atmosphere

# Moments of (3/4)(1 + cos^2).
_RAYLEIGH = (1.0, 0.0, 0.1)
_BOLTZMANN = k_B * J2erg
_DEEPER = 1e-9  # tol: physical, how far the ground may pass the last edge
# Shares of a gas at which a fit at fixed temperatures keeps its cross-sections. Between
# them they are read on a straight line, so strength and strength times width are right
# at every share.
KEPT_SHARES = (0.0, 0.1, 1.0)


class GasOpacity(eqx.Module):
    """One gas on the wavenumber grid of an :class:`Opacities`.

    Attributes:
        molar_mass_g: Molar mass [g], the mean over the isotopologues of the gas.
        opa: Gives ``xsmatrix(temperature, pressure, share)`` [cm^2/molecule], or None
            for a gas that only scatters.
        rayleigh_xs: Cross-section of Rayleigh scattering [cm^2/molecule], ``(waves,)``.
    """

    molar_mass_g: float = eqx.field(static=True)
    opa: Any = eqx.field(static=True)
    rayleigh_xs: Array = eqx.field(converter=as_float_leaf)


class Air(eqx.Module):
    """The state of one column of air at the pressures between the layers.

    The first of these pressures below the ground is the last one that the light needs.
    All deeper ones have the temperature and the shares of that one, because a profile
    may have no meaning far below the ground.

    Attributes:
        pressure_bar: These pressures [bar], ``(layers + 1,)``.
        temperature_K: Temperature there [K].
        shares: Part of the molecules that each gas makes up there.
        ground_bar: Pressure at which the air ends [bar].
        gravity_cgs: Gravity [cm/s^2].
    """

    pressure_bar: Array
    temperature_K: Array
    shares: dict[str, Array]
    ground_bar: Array
    gravity_cgs: Array


def _needed(edges: Array, ground: Array) -> Array:
    """Which edges bound a layer with air in it."""
    return jnp.concatenate([jnp.ones(1, bool), edges[:-1] < ground])


class AbstractOpacities(eqx.Module):
    """Optical depth of every layer of any air made of its gases.

    Attributes:
        nu_grid: Wavenumbers [cm^-1], ascending: static float64 host data.
        edges_bar: Pressures between the layers [bar], the top first. Static.
        gases: The gases by name.
        pairs: Pairs of molecules that absorb while they collide, by name ``"O2-N2"``.
    """

    nu_grid: eqx.AbstractVar[HostGrid]
    edges_bar: eqx.AbstractVar[HostGrid]
    gases: eqx.AbstractVar[dict[str, GasOpacity]]
    pairs: eqx.AbstractVar[dict[str, TabulatedCIA]]

    def __check_init__(self):
        """Require grids that rise."""
        require_increasing("nu_grid", self.nu_grid.values)
        require_increasing("edges_bar", self.edges_bar.values)
        if len(self.edges_bar) < 2 or self.edges_bar.values[0] <= 0:
            raise ValueError("edges_bar are at least two pressures above zero")

    @property
    def knots(self) -> Knots:
        """Wavelengths of the grid [nm], ascending."""
        return wavenumber_knots(self.nu_grid)

    def check(self, atmosphere: Atmosphere) -> None:
        """Refuse an atmosphere with a gas that is missing here.

        Args:
            atmosphere: The air to be read.
        """
        missing = sorted(set(atmosphere.gases) - set(self.gases))
        if missing:
            raise ValueError(
                f"the atmosphere has {missing}, and the opacities are those of "
                f"{sorted(self.gases)}"
            )

    def air(self, atmosphere: Atmosphere) -> Air:
        """Read an atmosphere at the pressures between the layers.

        Args:
            atmosphere: The air, its gravity stated.

        Returns:
            Its state there.

        Raises:
            EquinoxRuntimeError: If the ground lies deeper than the last layer, or if
                no pressure at the ground carries the gases.
        """
        edges = self.edges_bar.array()
        ground = atmosphere.ground_pressure_bar()
        if ground is None:
            ground = edges[-1]
        deepest = self.edges_bar.values[-1]
        # Written so that NaN, for air that no ground bears, is refused too.
        ground = eqx.error_if(
            ground,
            ~(ground <= deepest * (1 + _DEEPER)),
            f"the air reaches deeper than the last layer, {deepest:g} bar: give the "
            "opacities more edges_bar",
        )
        read = jnp.max(jnp.where(_needed(edges, ground), edges, 0.0))
        read = jnp.minimum(edges, read)
        return Air(
            edges,
            atmosphere.tp_profile.temperature(read),
            atmosphere.number_shares(read),
            ground,
            atmosphere.gravity_cgs(),
        )

    def _gas_absorption(self, air: Air, weight: Array) -> Array:
        """``sum(cross-section * share) / weight`` at every edge, ``(edges, waves)``."""
        raise NotImplementedError

    def _mean_mass(self, air: Air) -> Array:
        """Mean mass of a molecule at every edge [u]."""
        return sum(x * self.gases[name].molar_mass_g for name, x in air.shares.items())

    def absorbed(self, air: Air) -> Array:
        """What the gases absorb at every edge, without the pairs of molecules.

        It is the slow part of :meth:`depths`, and needs the whole grid at once.

        Args:
            air: The state of the air, from :meth:`air`.

        Returns:
            Cross-section of a molecule over its mean mass [cm^2/u], ``(edges, waves)``.
        """
        return self._gas_absorption(air, self._mean_mass(air))

    def depths(
        self, air: Air, absorbed: Array | None = None, at: Array | None = None
    ) -> tuple[Contribution, ...]:
        """Optical depth of every layer by gases, by pairs and by Rayleigh scattering.

        Args:
            air: The state of the air, from :meth:`air`.
            absorbed: What :meth:`absorbed` gives, at the points ``at``.
            at: Points of the grid, whole numbers, or None for all.

        Returns:
            What absorbs and what scatters, each of shape ``(layers, waves)``.
        """
        weight = self._mean_mass(air)
        absorbed = self._gas_absorption(air, weight) if absorbed is None else absorbed
        per_bar = bar2dyn_cm2 / (m_u * air.gravity_cgs)  # molecules of 1 u
        thick = jnp.diff(air.pressure_bar)
        filled = jnp.clip(air.ground_bar - air.pressure_bar[:-1], 0.0, thick)
        below = filled**2 / (2 * thick)

        def layers(at_edges):
            above = (filled - below)[:, None] * at_edges[:-1]
            return per_bar * (above + below[:, None] * at_edges[1:])

        # Molecules in a nm^3. Lengths are in nm: in cm the coefficients of pairs are
        # below the range of float32.
        density = air.pressure_bar * (bar2dyn_cm2 * nm2cm**3 / _BOLTZMANN)
        density = density / air.temperature_K
        for table in self.pairs.values():
            a, b = table.partners
            table = table if at is None else table.part(at)
            if {a, b} <= set(air.shares):
                # Cross-section of a molecule a by the molecules b around it.
                amount = air.shares[a] * air.shares[b] * density / weight
                xs = table.coefficient_matrix_nm5(air.temperature_K) / cm2nm**2
                absorbed = absorbed + amount[:, None] * xs
        scattered = sum(
            (x / weight)[:, None]
            * self.gases[name].rayleigh_xs[slice(None) if at is None else at]
            for name, x in air.shares.items()
        )
        scattered = layers(scattered)
        return (
            Contribution(layers(absorbed), None, jnp.ones(1)),
            Contribution(scattered, scattered, jnp.asarray(_RAYLEIGH, scattered.dtype)),
        )

    def without_rayleigh(self):
        """The same without the scattering of the gases, to see what it does.

        Returns:
            Opacities whose gases only absorb.
        """
        return eqx.tree_at(
            lambda o: [gas.rayleigh_xs for gas in o.gases.values()],
            self,
            replace_fn=jnp.zeros_like,
        )

    def pairs_left_out(self) -> tuple[str, ...]:
        """Pairs of the gases that have a table in this range and are missing here.

        It knows the pairs of ``CIA_FILES``. HITRAN has more of them.

        Returns:
            Their names.
        """
        return tuple(
            pair
            for pair in _pairs_in_range(self.gases, self.nu_grid.values)
            if pair not in self.pairs
        )

    def __repr__(self) -> str:
        """Range, layers, gases, pairs and what is missing.

        Returns:
            Multi-line summary string.
        """
        nm, bar = self.knots.nm, self.edges_bar.values
        lines = [
            f"{type(self).__name__}({nm[0]:.0f} to {nm[-1]:.0f} nm, "
            f"{len(self.nu_grid)} points)",
            f"  Layers: {len(bar) - 1} from {bar[0]:g} to {bar[-1]:g} bar",
            f"  Gases: {', '.join(self.gases)}",
            f"  Pairs: {', '.join(self.pairs) or 'none'}",
        ]
        if self.pairs_left_out():
            lines.append(f"  Pairs left out: {', '.join(self.pairs_left_out())}")
        return "\n".join(lines)


def _pairs_in_range(gases, nu_grid) -> tuple[str, ...]:
    """Pairs of some gases that have a table in the range of a wavenumber grid."""
    return tuple(
        pair
        for pair, (_, low, high) in CIA_FILES.items()
        if set(pair.split("-")) <= set(gases)
        and nu_grid[0] < high
        and nu_grid[-1] > low
    )


class Opacities(AbstractOpacities):
    """Opacities that are summed anew at the temperatures of the air.

    Attributes:
        nu_grid: See :class:`AbstractOpacities`.
        edges_bar: See there.
        gases: See there.
        pairs: See there.
    """

    nu_grid: HostGrid = eqx.field(static=True, converter=HostGrid)
    edges_bar: HostGrid = eqx.field(static=True, converter=HostGrid)
    gases: dict[str, GasOpacity]
    pairs: dict[str, TabulatedCIA] = eqx.field(default_factory=dict)

    @classmethod
    def from_hitran(
        cls,
        gases: tuple[str, ...],
        *,
        low_nm: float,
        high_nm: float,
        edges_bar,
        resolving_power: float | None = DEFAULT_RESOLVING_POWER,
        n_wavenumbers: int | None = None,
        without_pairs: tuple[str, ...] = (),
        databases_dir: str | Path | None = None,
        cia_dir: str | Path | None = None,
        crit: float = 0.0,
    ) -> Opacities:
        """Read the gases and their pairs from the files of HITRAN.

        The list of lines of a gas is downloaded at its first use. Ozone and sulfur
        dioxide take measured cross-sections where the tables of the Planetary Spectrum
        Generator have them (ozone below 1100 nm, sulfur dioxide below 404), and lines
        elsewhere. Nitrogen, hydrogen and helium have no lines here.

        Args:
            gases: Names of the gases, keys of ``MOLECULE_RECIPES``.
            low_nm: Short-wavelength end of the range [nm].
            high_nm: Long-wavelength end of the range [nm].
            edges_bar: Pressures between the layers [bar], the top first. The ground of
                every planet has to lie among them. Twenty layers for each factor of ten
                are good to 0.1 percent of the light. Where the share of a gas changes
                tenfold in a tenth of a decade just above the ground, they make it 2
                percent too thick: take more there.
            resolving_power: Resolving power of the grid, 600000 by default. Bands of
                lines come out too dark on a coarse grid, and a warning says so. Time
                and memory grow with it and with the range.
            n_wavenumbers: Number of points, in place of ``resolving_power``.
            without_pairs: Pairs to leave out, such as ``"H2-He"``. All others of
                ``CIA_FILES`` that the gases form in the range are read.
            databases_dir: Folder of the line lists, default
                ``~/.cache/skyscapes/exojax``.
            cia_dir: Folder of the files of pairs, default ``~/.cache/skyscapes/cia``.
                They are not downloaded for you.
            crit: Weakest line that is read, by its strength at 296 K
                [cm^-1/(molecule cm^-2)].

        Returns:
            The opacities.

        Raises:
            FileNotFoundError: If the file of a pair is missing. The message says where
                it comes from and how to leave the pair out.
        """
        if isinstance(gases, str):
            raise TypeError("gases is a sequence of names, such as ('H2O', 'N2')")
        unknown = sorted(set(gases) - set(MOLECULE_RECIPES))
        if unknown:
            raise KeyError(f"no recipe for {unknown}; known: {list(MOLECULE_RECIPES)}")
        unused = sorted(set(without_pairs) - set(CIA_FILES))
        if unused:
            raise ValueError(f"no pairs {unused}; known: {list(CIA_FILES)}")
        lines = any(MOLECULE_RECIPES[name].has_lines_at(high_nm) for name in gases)
        if lines:
            require_float64("ExoJAX line opacity")
        nu_grid = spectral_grid(
            low_nm, high_nm, n_wavenumbers, resolving_power, lines=lines
        )
        # A missing file is told before the slow part.
        wanted = [p for p in _pairs_in_range(gases, nu_grid) if p not in without_pairs]
        prepare_pairs(tuple(wanted), cia_dir)
        if databases_dir is None:
            databases_dir = Path.home() / ".cache" / "skyscapes" / "exojax"
        Path(databases_dir).mkdir(parents=True, exist_ok=True)
        read = {
            name: GasOpacity(*read_gas(name, nu_grid, str(databases_dir), crit))
            for name in gases
        }
        pairs = {pair: load_cia(pair, cia_dir, nu_grid) for pair in wanted}
        return cls(nu_grid, np.asarray(edges_bar, float), read, pairs)

    def _gas_absorption(self, air: Air, weight: Array) -> Array:
        """Sum the gases of one edge before the next, or each would hold a matrix."""
        absorbing = [n for n in air.shares if self.gases[n].opa is not None]
        shape = len(self.edges_bar), len(self.nu_grid)
        if not absorbing:
            return jnp.zeros(shape, dtype=weight.dtype)

        # The reverse slope sums an edge again and keeps nothing of it.
        @jax.checkpoint
        def at_edge(state):
            temperature, pressure, shares, weight = state
            total = jnp.zeros((), dtype=weight.dtype)
            for name in absorbing:
                share = shares[name]
                xs = self.gases[name].opa.xsmatrix(
                    temperature[None], pressure[None], share[None]
                )
                total = total + share / weight * jnp.squeeze(xs, axis=0)
            return total

        shares = {name: air.shares[name] for name in absorbing}
        state = air.temperature_K, air.pressure_bar, shares, weight
        return jax.lax.map(at_edge, state)

    def at_state(self, atmosphere: Atmosphere) -> PrecomputedOpacities:
        """Sum the lines once, at the temperatures of one atmosphere, for fast fits.

        Args:
            atmosphere: The air whose temperatures are kept.

        Returns:
            Opacities that follow the amounts of the gases, the ground and the clouds,
            and no longer the temperature.
        """
        self.check(atmosphere)
        edges = self.edges_bar.array()
        temperature = atmosphere.tp_profile.temperature(edges)
        kept = {
            name: jnp.stack(
                [
                    gas.opa.xsmatrix(temperature, edges, jnp.full_like(edges, share))
                    for share in KEPT_SHARES
                ]
            )
            for name, gas in self.gases.items()
            if gas.opa is not None and name in atmosphere.gases
        }
        gases = {name: self.gases[name] for name in atmosphere.gases}
        return PrecomputedOpacities(
            self.nu_grid, self.edges_bar, gases, self.pairs, kept
        )


def _bulk_leaves(tables):
    """Keep each table in the precision it has."""
    return {name: as_bulk_leaf(table) for name, table in tables.items()}


class PrecomputedOpacities(AbstractOpacities):
    """Opacities whose lines were summed once, at fixed temperatures.

    Made by :meth:`Opacities.at_state`. The light follows the amounts of the gases,
    which also widen their lines, but **not the temperature**: a change of
    ``tp_profile`` no longer changes what the lines absorb. Pairs of molecules still
    follow it.

    Three cross-sections are kept of each gas, at :data:`KEPT_SHARES` of the molecules,
    and read on straight lines between them. In bands of water that is within 3 parts
    per thousand of the light up to a share of 0.1, and within 27 at 0.3.

    Attributes:
        nu_grid: See :class:`AbstractOpacities`.
        edges_bar: See there.
        gases: See there.
        pairs: See there.
        kept: Cross-sections [cm^2/molecule] of each gas with lines, at the kept shares,
            ``(shares, edges, waves)``.
    """

    nu_grid: HostGrid = eqx.field(static=True, converter=HostGrid)
    edges_bar: HostGrid = eqx.field(static=True, converter=HostGrid)
    gases: dict[str, GasOpacity]
    pairs: dict[str, TabulatedCIA]
    kept: dict[str, Array] = eqx.field(converter=_bulk_leaves)

    def _gas_absorption(self, air: Air, weight: Array) -> Array:
        """Read each gas at its share."""
        total = jnp.zeros((len(self.edges_bar), len(self.nu_grid)), dtype=weight.dtype)
        # A kept temperature may have no meaning below the ground.
        needed = _needed(air.pressure_bar, air.ground_bar)[:, None]
        for name in air.shares:
            if name in self.kept:
                share = air.shares[name]
                # The weight of each table falls to zero at the shares beside its own.
                parts = jax.vmap(
                    lambda row, share=share: jnp.interp(
                        share, jnp.asarray(KEPT_SHARES), row
                    )
                )(jnp.eye(len(KEPT_SHARES)))
                total = total + jnp.einsum(
                    "se,sew->ew",
                    parts * share / weight,
                    jnp.where(needed, self.kept[name], 0.0),
                )
        return total
