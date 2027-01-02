"""Atmospheres computed from what they are made of."""

from __future__ import annotations

from ..._gravity import log_gravity_cgs_from_mass_radius
from .clouds import AbstractClouds, Contribution, GrayCloud, MieCloud, NoCloud
from .covers import AbstractCover, AbstractEvenCover, EpochCover, EvenCover, MapCover
from .gases import (
    AbstractGasProfile,
    AbstractShareProfile,
    ConstantProfile,
    PartialPressureProfile,
    RemainderProfile,
    StratosphericPeakProfile,
    TroposphericProfile,
)
from .line_list import LineListOpacity
from .model import LayeredPhysicalModel
from .molecules import MOLECULE_RECIPES, MoleculeRecipe, grid_resolving_power
from .opacities import (
    AbstractOpacities,
    Air,
    GasOpacity,
    Opacities,
    PrecomputedOpacities,
)
from .presets import (
    EARTH_ARCHEAN_VMRS,
    EARTH_EARLY_PROTEROZOIC_VMRS,
    EARTH_LATE_PROTEROZOIC_VMRS,
    EARTH_MODERN_VMRS,
    vmr_dict_to_earth_profile_dict,
)
from .psg_xs import PsgCrossSectionOpacity
from .record import Atmosphere, Column
from .surface import AbstractSurface, FlatSurface, WavelengthDependentSurface
from .temperature import AbstractTPProfile, PolynomialTPProfile, PowerLawTPProfile

__all__ = [
    "EARTH_ARCHEAN_VMRS",
    "EARTH_EARLY_PROTEROZOIC_VMRS",
    "EARTH_LATE_PROTEROZOIC_VMRS",
    "EARTH_MODERN_VMRS",
    "MOLECULE_RECIPES",
    "AbstractClouds",
    "AbstractCover",
    "AbstractEvenCover",
    "AbstractGasProfile",
    "AbstractOpacities",
    "AbstractShareProfile",
    "AbstractSurface",
    "AbstractTPProfile",
    "Air",
    "Atmosphere",
    "Column",
    "ConstantProfile",
    "Contribution",
    "EpochCover",
    "EvenCover",
    "FlatSurface",
    "GasOpacity",
    "GrayCloud",
    "LayeredPhysicalModel",
    "LineListOpacity",
    "MapCover",
    "MieCloud",
    "MoleculeRecipe",
    "NoCloud",
    "Opacities",
    "PartialPressureProfile",
    "PolynomialTPProfile",
    "PowerLawTPProfile",
    "PrecomputedOpacities",
    "PsgCrossSectionOpacity",
    "RemainderProfile",
    "StratosphericPeakProfile",
    "TroposphericProfile",
    "WavelengthDependentSurface",
    "grid_resolving_power",
    "log_gravity_cgs_from_mass_radius",
    "vmr_dict_to_earth_profile_dict",
]
