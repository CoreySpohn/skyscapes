"""Scene visualizations in east/north/away sky coordinates.

Disk major-axis position angles are astronomical, north through east.
Inclination is zero face-on. Photon radiance images carry their PixelGrid.
"""

from hwoutils.lazy import lazy_names

_LAZY = {
    "plot_disk_geometry": "disk",
    "plot_disk_radiance": "disk",
    "plot_local_zodi_geometry": "zodi",
    "plot_scattering_angle": "scattering",
    "plot_system": "system",
}

__all__ = sorted(_LAZY)
__getattr__, __dir__ = lazy_names(__name__, _LAZY, needs="eyepiece")
