"""Fixed padding of planet slots; NumPy is only a transient here."""

import numpy as np
from hwoutils.constants import GM_SUN_AU3_PER_D2

# One circular, face-on 1 AU orbit, with zero phase and a fixed solar rate.
_PAD_ORBIT = dict(
    a_AU=np.asarray(1.0),
    n_rad_per_d=np.asarray(np.sqrt(GM_SUN_AU3_PER_D2)),
    ex=np.asarray(0.0),
    ey=np.asarray(0.0),
    quat=np.asarray([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0]),
    epoch_d=np.asarray(0.0),
)
_SHARED_GRIDS = frozenset(
    (
        "wavelengths_nm",
        "phase_angle_deg",
        "times_d",
        "sample_origin",
        "spectrum",
        "rayleigh_xs",
        "xsmatrix_per_species",
        "ssa_grid",
        "g_grid",
        "cia",
        "log_flux",
    )
)


def _per_planet(path, value, count):
    """Distinguish spectral coordinates from leading planet parameter axes."""
    return (
        np.ndim(value) > 0
        and np.shape(value)[0] == count
        and not any(getattr(key, "name", None) in _SHARED_GRIDS for key in path)
    )
