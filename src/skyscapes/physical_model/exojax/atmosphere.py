"""One planet's atmosphere, and what the two ExoJAX models share in reading it.

:class:`Atmosphere` says what the planet is: gravity, gases, bulk gas,
temperatures, clouds and ground, each once. The reflected-light and the thermal
model read it and keep only what belongs to their spectral range: opacities,
the radiative-transfer engine and the wavenumber grid.
"""

from __future__ import annotations

from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils import constants as const
from hwoutils.constants import G_si, Mearth2kg, Msun2kg, Rearth2m
from hwoutils.leaves import HostGrid, as_float_leaf, optional, require_increasing
from jaxtyping import Array
from optixstuff.spectral import Knots

from ..._tables import wavenumber_knots
from ...geometry import Geometry
from ..base import AbstractPhysicalModel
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
from .components.species import _check_species_planet_axis

_DEX = 0.02  # tol: physical, a gravity that is written with three digits


def log_gravity_cgs_from_mass_radius(mass_Mearth: Array, radius_Rearth: Array) -> Array:
    """Log10 surface gravity [cm/s^2] from mass and radius in Earth units.

    Args:
        mass_Mearth: Planet mass [Earth masses].
        radius_Rearth: Planet radius [Earth radii].

    Returns:
        Log10 of the surface gravity in cm/s^2, same shape as the inputs.
    """
    g_si = G_si * mass_Mearth * Mearth2kg / (radius_Rearth * Rearth2m) ** 2
    return jnp.log10(g_si * (const.nm2cm / const.nm2m))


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
        surface: The ground. Its albedo is what reflects, and one less its
            albedo is what it emits.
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
        cia_vmr: Volume fractions of collision partners absent from
            ``species``.
        mean_molecular_weight: Mean molecular mass [u], used for
            collision-induced absorption only.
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
    mean_molecular_weight: Array = eqx.field(default=28.97, converter=as_float_leaf)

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
        # Idle slots have neither mass nor radius; keep their slopes finite.
        mass = jnp.where(geometry.present, geometry.mass_Msun, 1.0)
        radius = jnp.where(geometry.present, geometry.Rp_Rearth, 1.0)
        own = log_gravity_cgs_from_mass_radius(mass * (Msun2kg / Mearth2kg), radius)
        stated = self.log_gravity_cgs
        if stated is not None:
            differs = geometry.present & (mass > 0) & (jnp.abs(stated - own) > _DEX)
            own = eqx.error_if(
                stated,
                differs,
                "the atmosphere states another gravity than the mass and radius of "
                "its planet give: leave log_gravity_cgs out",
            )
        return eqx.tree_at(
            lambda a: a.log_gravity_cgs, self, own, is_leaf=lambda x: x is None
        )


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
        """Refuse gases without opacities and arrays without the planet axis."""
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
