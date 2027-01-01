"""Data loaders for external simulation formats.

A loader brings astropy with it, so its module is imported at the first use.
"""

from __future__ import annotations

from hwoutils.lazy import lazy_names

_LAZY = {
    "atmosphere_surface_flux": "phoenix",
    "castelli_kurucz_surface_flux": "castelli_kurucz",
    "exovista_header": "exovista",
    "from_calspec": "calspec",
    "from_castelli_kurucz": "castelli_kurucz",
    "from_exovista": "exovista",
    "from_phoenix": "phoenix",
    "from_surface_flux": "phoenix",
    "get_earth_like_planet_indices": "exovista",
    "mean_photon_flux": "model_spectra",
    "phoenix_surface_flux": "phoenix",
    "read_atmo2020_tracks": "cooling_tracks",
    "read_diamondback_grid": "atmosphere_grids",
    "read_elf_owl_grid": "atmosphere_grids",
    "read_hpic": "hpic",
    "read_model_spectrum": "model_spectra",
    "read_phoenix_grid": "atmosphere_grids",
    "read_sonora_tracks": "cooling_tracks",
}
__all__ = sorted(_LAZY)
__getattr__, __dir__ = lazy_names(__name__, _LAZY)
