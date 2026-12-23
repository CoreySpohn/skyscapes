"""Planet populations drawn from occurrence rates.

Public API:

- :class:`OccurrencePopulation`, :class:`HostStars` -- the planets that exist
  around a list of stars: drawn on their own or as stable systems, both at the
  published rates, with the density of the draws.
- :class:`PopulationConfig` -- eccentricities, inclinations, and how close two
  planets may be.
- :func:`load_occurrence_table`, :class:`OccurrenceTable` -- the Dulz et al. (2020)
  nominal occurrence grid in (scaled semi-major axis, mass) cells.
- :func:`load_planet_types`, :class:`PlanetTypes` -- planet types and their
  geometric albedo spectra.
- :func:`mass_to_radius`, :func:`radius_to_mass` -- the mean relation of Chen and
  Kipping (2017).
- :func:`kipping_eccentricity`, :func:`rayleigh_eccentricity` -- eccentricity
  distributions (`priorities` records) for ``PopulationConfig.eccentricity``.
- :class:`OrbitLaw`, :class:`AbstractOrbitLaw` -- the density of whole orbits, for a
  draw and a fit, with :class:`IsotropicInclination` for the orientation and
  :func:`size_term` for a size law in a volume of its own.
- :func:`earth_like` -- the exoEarth-candidate box of ``get_earth_like_planet_indices``.
"""

from ._draw import PopulationConfig, earth_like
from ._eccentricity import kipping_eccentricity, rayleigh_eccentricity
from ._process import HostStars, OccurrencePopulation
from ._tables import (
    OccurrenceTable,
    PlanetTypes,
    load_occurrence_table,
    load_planet_types,
    mass_to_radius,
    radius_to_mass,
)
from .orbit_law import AbstractOrbitLaw, OrbitLaw, size_term
from .orientation import IsotropicInclination

__all__ = [
    "AbstractOrbitLaw",
    "HostStars",
    "IsotropicInclination",
    "OccurrencePopulation",
    "OccurrenceTable",
    "OrbitLaw",
    "PlanetTypes",
    "PopulationConfig",
    "earth_like",
    "kipping_eccentricity",
    "load_occurrence_table",
    "load_planet_types",
    "mass_to_radius",
    "radius_to_mass",
    "rayleigh_eccentricity",
    "size_term",
]
