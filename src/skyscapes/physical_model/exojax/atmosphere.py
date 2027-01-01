"""One planet's atmosphere, and what the two ExoJAX models share in reading it.

:class:`Atmosphere` says what the planet is: gravity, gases, bulk gas,
temperatures, clouds and ground, each once. The reflected-light and the thermal
model read it and keep only what belongs to their spectral range: opacities,
the radiative-transfer engine and the wavenumber grid.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostGrid, as_float_leaf, optional, require_increasing
from jaxtyping import Array
from optixstuff.spectral import Knots

from ..._dtype import _working_dtype
from ..._gravity import log_gravity_cgs_at
from ..._tables import wavenumber_knots
from ...geometry import Geometry
from ..base import AbstractPhysicalModel
from .cia import CIA_FILES, TabulatedCIA, pair_optical_depth
from .components import (
    AbstractClouds,
    AbstractMmrProfile,
    AbstractSurface,
    AbstractTPProfile,
    ConstantMmr,
    MolecularSpecies,
    NoCloud,
)
from .components.base import of_planet
from .components.species import BULK_GAS_RECIPES, _check_species_planet_axis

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


class Gas(eqx.Module):
    """One gas of an atmosphere: its name and how much of it there is.

    Attributes:
        name: Molecule name, e.g. ``"H2O"``.
        profile: Mass-mixing-ratio profile; owns the fittable leaves.
    """

    name: str = eqx.field(static=True)
    profile: AbstractMmrProfile


def _gases(species):
    """Take a mapping of name to array or profile, or a tuple of gases."""
    if not isinstance(species, dict):
        return tuple(species)
    return tuple(
        Gas(
            name,
            value
            if isinstance(value, AbstractMmrProfile)
            else ConstantMmr(log_mmr=value),
        )
        for name, value in species.items()
    )


def _leaf_dict(values):
    """Convert each value of a mapping to a working-precision leaf."""
    return {key: as_float_leaf(value) for key, value in values.items()}


class Atmosphere(eqx.Module):
    """What ``K`` planets are made of, for reflected and for thermal light.

    Build one record and hand it to :class:`ExoJaxPhysicalModel` and to
    :class:`ExoJaxEmissionModel`. A ``SumPhysicalModel`` of the two holds it
    once, so a fit moves one gravity, one amount of each gas and one
    temperature profile.

    A planet with clouds over a part of it has ``cloud_cover``: that share of
    the disk lies under ``clouds`` and the rest under ``other_clouds``. Gases,
    temperatures, gravity and ground are the same on both, and the parts are
    taken to be mixed evenly over the disk.

    Attributes:
        species: Tuple of :class:`Gas`. A mapping from name to a ``(K,)`` array
            of log10 mass-mixing ratios, or to a profile, is accepted.
        tp_profile: Temperature against pressure.
        surface: The ground. Its emissivity is one minus its albedo.
        clouds: Clouds, read by reflected light.
        other_clouds: Clouds of the rest of the disk, when ``cloud_cover`` is
            given.
        cloud_cover: Share of the disk under ``clouds``, shape ``(K,)``, or
            None for all of it.
        bulk: Name of the gas that fills what ``species`` leaves (``"N2"``,
            ``"H2"``, ``"He"``), or None.
        log_gravity_cgs: Log10 surface gravity [cm/s^2], shape ``(K,)``, or
            None to take it from the planet's mass and radius in a ``Scene``.
            A stated one has to agree with a mass that the planet has: gravity is
            varied through the mass, or beside a planet of unknown mass (NaN).
        surface_temperature_K: Ground temperature [K], shape ``(K,)``, or None
            for the temperature profile at the surface pressure.
        cia_vmr: Volume fractions of collision partners that are neither in
            ``species`` nor the bulk gas.
        mean_molecular_weight: Mean molecular mass [u], read by the absorption of
            colliding pairs only, or None for that of the gases and the bulk gas.
    """

    species: tuple[Gas, ...] = eqx.field(converter=_gases)
    tp_profile: AbstractTPProfile
    surface: AbstractSurface
    clouds: AbstractClouds = NoCloud()
    other_clouds: AbstractClouds = NoCloud()
    cloud_cover: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf)
    )
    bulk: str | None = eqx.field(static=True, default="N2")
    log_gravity_cgs: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf)
    )
    surface_temperature_K: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf)
    )
    cia_vmr: dict[str, Array] = eqx.field(default_factory=dict, converter=_leaf_dict)
    mean_molecular_weight: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf)
    )

    def __check_init__(self):
        """Refuse a gas named twice, and a second cloud deck with no share."""
        names = [gas.name for gas in self.species]
        if len(set(names)) != len(names):
            raise ValueError(f"each gas is named once; got {names}")
        if self.cloud_cover is None and not isinstance(self.other_clouds, NoCloud):
            raise ValueError("other_clouds needs a cloud_cover")

    @property
    def planets(self) -> int:
        """Number of planets ``K``, the length of the ground's albedo."""
        return self.surface.log_albedo.shape[0]

    def at_geometry(self, geometry: Geometry) -> Atmosphere:
        """Take gravity from the planet's mass and radius unless it is stated.

        Args:
            geometry: The planets' geometry record from a ``Scene``. A planet
                of unknown mass has a gravity of NaN.

        Returns:
            The record with ``log_gravity_cgs`` filled.

        Raises:
            EquinoxRuntimeError: If a stated gravity is not that of the planet's
                mass and radius. A planet of unknown mass, or of none, takes any.
        """
        own = log_gravity_cgs_at(geometry, self.log_gravity_cgs)
        return eqx.tree_at(
            lambda a: a.log_gravity_cgs, self, own, is_leaf=lambda x: x is None
        )


def _names(atmosphere: Atmosphere) -> set[str]:
    """Names of everything that the air is said to hold."""
    bulk = () if atmosphere.bulk is None else (atmosphere.bulk,)
    return {g.name for g in atmosphere.species} | set(atmosphere.cia_vmr) | set(bulk)


def _opacities(atmosphere, species_prebuilt, *, builder):
    """Pick from the engines' opacity data what the atmosphere's gases need."""
    missing = [g.name for g in atmosphere.species if g.name not in species_prebuilt]
    if missing:
        raise KeyError(
            f"Species {missing} not in prebuilt set {sorted(species_prebuilt)}. "
            f"Pass molecules=(...) to {builder} to include them."
        )
    return tuple(
        MolecularSpecies(profile=None, name=g.name, **species_prebuilt[g.name])
        for g in atmosphere.species
    )


class AbstractExoJaxModel(AbstractPhysicalModel):
    """A model that reads an :class:`Atmosphere` on a wavenumber grid.

    ``atmosphere`` is None only inside a ``SumPhysicalModel``, which then holds
    the record for all its parts.
    """

    atmosphere: eqx.AbstractVar[Atmosphere | None]
    opacities: eqx.AbstractVar[tuple[MolecularSpecies, ...]]
    rt_engine: eqx.AbstractVar[Any]
    nu_grid: eqx.AbstractVar[HostGrid]
    cia: eqx.AbstractVar[tuple[TabulatedCIA, ...]]

    # The spectrum is points on the grid, a straight line in wavenumber between
    # two of them.
    held: ClassVar[str] = "linear"
    _knot_method: ClassVar[str] = "linear-in-wavenumber"

    def __check_init__(self):
        """Refuse an atmosphere that the engines cannot read, and a falling grid."""
        require_increasing("nu_grid", self.nu_grid.values)
        if self.atmosphere is not None:
            self._check_atmosphere(self.atmosphere)

    def _check_atmosphere(self, atmosphere: Atmosphere) -> None:
        """Refuse gases without opacities, pairs without partners, and short arrays."""
        missing = {p for c in self.cia for p in c.partners} - _names(atmosphere)
        if missing:
            raise ValueError(
                f"Supply cia_vmr for unmodeled CIA partners: {sorted(missing)}"
            )
        wanted = sorted(gas.name for gas in atmosphere.species)
        have = sorted(s.name for s in self.opacities)
        if wanted != have:
            raise ValueError(
                f"the atmosphere has the gases {wanted}, but the model has "
                f"opacities for {have}"
            )
        _check_species_planet_axis(
            atmosphere.species, atmosphere.planets, self.rt_engine
        )

    def at_geometry(self, geometry: Geometry) -> AbstractExoJaxModel:
        """Fill the atmosphere's gravity from the planet, unless it is stated."""
        if self.atmosphere is None:
            return self
        return eqx.tree_at(
            lambda m: m.atmosphere, self, self.atmosphere.at_geometry(geometry)
        )

    @property
    def knots(self) -> Knots:
        """Knots [nm]: the native wavenumber grid converted in float64, sorted."""
        return wavenumber_knots(self.nu_grid)

    def _atmosphere(self) -> Atmosphere:
        """The record, which a part of a sum does not carry itself."""
        if self.atmosphere is None:
            raise ValueError(
                "this model has no atmosphere; read it through the sum that "
                "holds it (SumPhysicalModel.parts)"
            )
        return self.atmosphere

    def _gravity(self, k: int) -> Array:
        """Surface gravity [cm/s^2] of planet ``k``."""
        log_gravity = self._atmosphere().log_gravity_cgs
        if log_gravity is None:
            raise ValueError(
                "state log_gravity_cgs on the Atmosphere, or read the planet "
                "through a Scene, which knows its mass and radius"
            )
        return 10.0 ** of_planet(log_gravity, k)

    def _gases_at(self, k: int) -> tuple[MolecularSpecies, ...]:
        """Each opacity with the atmosphere's mixing ratios of planet ``k``."""
        profiles = {gas.name: gas.profile for gas in self._atmosphere().species}
        return tuple(
            eqx.tree_at(
                lambda s: s.profile,
                s,
                jax.tree.map(
                    lambda x: x[k] if eqx.is_array(x) and x.ndim > 0 else x,
                    profiles[s.name],
                ),
                is_leaf=lambda x: x is None,
            )
            for s in self.opacities
        )

    def layer_temperature(self, k: int = 0) -> Array:
        """Layer temperatures [K] of planet ``k``, shape ``(n_layers,)``.

        Args:
            k: Planet index along the ``K`` axis.

        Returns:
            Layer temperatures [K], shape ``(n_layers,)``.
        """
        return self._atmosphere().tp_profile.compute_Tarr(self.rt_engine, k)

    def _pair_depth(self, k: int, tables: tuple[TabulatedCIA, ...]) -> Array:
        """Optical depth by colliding pairs in the layers of planet ``k``."""
        air, temperature = self._atmosphere(), self.layer_temperature(k)
        dtype = _working_dtype(temperature, air.log_gravity_cgs)
        pressure = jnp.asarray(np.asarray(self.rt_engine.pressure), dtype=dtype)
        gases = self._gases_at(k)
        mass = {s.name: s.profile.evaluate(pressure) for s in gases}
        molmass = {s.name: s.molmass for s in gases}
        if air.bulk is not None:
            mass[air.bulk] = jnp.maximum(1.0 - sum(mass.values()), 0.0) + mass.get(
                air.bulk, 0.0
            )
            molmass[air.bulk] = BULK_GAS_RECIPES[air.bulk].molmass
        moles = {name: m / molmass[name] for name, m in mass.items()}
        weight = air.mean_molecular_weight
        if weight is None:
            if not moles:
                raise ValueError("state mean_molecular_weight for air without gases")
            weight = sum(mass.values()) / sum(moles.values())
        shares = {n: m * weight for n, m in moles.items()}
        # A bulk gas is a rest, and gives way to a share that is stated.
        named = {s.name for s in gases}
        shares |= {n: v for n, v in air.cia_vmr.items() if n not in named}
        return pair_optical_depth(
            tables,
            shares,
            temperature_K=temperature,
            pressure_bar=pressure,
            pressure_width_bar=jnp.asarray(np.asarray(self.rt_engine.dParr), dtype),
            mean_molecular_weight=weight,
            gravity_cgs=self._gravity(k),
        )

    def pairs_left_out(self) -> tuple[str, ...]:
        """Pairs that the air holds and HITRAN has tables for, and the model lacks.

        Returns:
            Names for ``cia_pairs``.
        """
        have = {"-".join(table.partners) for table in self.cia}
        names = _names(self._atmosphere())
        return tuple(
            pair
            for pair in CIA_FILES
            if pair not in have and set(pair.split("-")) <= names
        )

    def left_out(self) -> dict[str, str]:
        """What the light of this model lacks, with its size where one is known.

        Returns:
            A line for each missing part of the physics, by name.
        """
        missing = {f"pair {pair}": _PAIR_SIZES[pair] for pair in self.pairs_left_out()}
        return missing | self._omissions()

    @abstractmethod
    def _omissions(self) -> dict[str, str]:
        """What no setting of the model adds, by name."""
