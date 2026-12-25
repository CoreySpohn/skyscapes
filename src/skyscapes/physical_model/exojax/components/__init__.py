"""Composable physics components for :class:`ExoJaxPhysicalModel`.

Each component encapsulates one piece of atmospheric physics
(temperature-pressure profile, line absorption, Rayleigh scattering,
clouds, surface) and exposes a uniform contract:

  - ``compute(...) -> Contribution``

where :class:`Contribution` carries the per-layer optical depths
(``dtau_total``, ``dtau_scatter``) and the Legendre ``moments`` of the phase
function, which the model combines before it solves the transfer. Surface
and T-P components have the analogous methods ``compute_refl`` and
``compute_Tarr``.

To swap physics: replace one component instance with another that
implements the same contract (e.g. ``GrayCloud`` -> ``NoCloud``,
``RayleighScattering`` -> ``NullScattering``). Per-planet PyTree leaves
live on the components themselves.
"""

from .absorption import Absorption, PrecomputedAbsorption
from .base import (
    AbstractAbsorption,
    AbstractClouds,
    AbstractScattering,
    AbstractSurface,
    AbstractTPProfile,
    Contribution,
)
from .clouds import GrayCloud, NoCloud
from .mie_cloud import MieCloud
from .mmr_profile import (
    AbstractMmrProfile,
    ConstantMmr,
    StratosphericPeakMmr,
    TroposphericMmr,
)
from .scattering import NullScattering, RayleighScattering
from .species import (
    BULK_GAS_RECIPES,
    MOLECULE_RECIPES,
    BulkGasRecipe,
    BulkGasResidual,
    MolecularSpecies,
    MoleculeRecipe,
    build_bulk_prebuilt,
    build_species_prebuilt,
)
from .surface import FlatSurface, WavelengthDependentSurface
from .tp import PolynomialTPProfile, PowerLawTPProfile

__all__ = [
    "BULK_GAS_RECIPES",
    "MOLECULE_RECIPES",
    "Absorption",
    "AbstractAbsorption",
    "AbstractClouds",
    "AbstractMmrProfile",
    "AbstractScattering",
    "AbstractSurface",
    "AbstractTPProfile",
    "BulkGasRecipe",
    "BulkGasResidual",
    "ConstantMmr",
    "Contribution",
    "FlatSurface",
    "GrayCloud",
    "MieCloud",
    "MolecularSpecies",
    "MoleculeRecipe",
    "NoCloud",
    "NullScattering",
    "PolynomialTPProfile",
    "PowerLawTPProfile",
    "PrecomputedAbsorption",
    "RayleighScattering",
    "StratosphericPeakMmr",
    "TroposphericMmr",
    "WavelengthDependentSurface",
    "build_bulk_prebuilt",
    "build_species_prebuilt",
]
