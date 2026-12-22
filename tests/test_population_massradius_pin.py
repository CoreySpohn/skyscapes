"""Stored bits of the Chen and Kipping mass-radius relation and the occurrence grid.

The stored arrays are the CPU output of the host NumPy functions, the traced JAX
functions and the grid built by ``_build_grid``, all in float64.
The values were stored on one
platform and pass through libm, scipy and FITPACK code, whose last bit can differ
on another platform, so each key family has a bound of a few roundings (more
for the spline-built occurrence grid), set at four times the maximum seen on
Linux; integer keys compare exactly. The inputs span every
branch: below, at and above each regime break, the Jovian branch above the
host inverse's top radius, the clamp of the traced forward map at 131.6 Earth
masses and the 0.589 extrapolation of the traced inverse above its range. Set
SKYSCAPES_REGEN_GOLDEN=1 and run this file to rewrite the stored
entries after an intended numerical change.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
from hwoutils.testing import PeakUlps, stored_reference

from skyscapes.population import _tables
from skyscapes.population._tables import (
    _build_grid,
    _host_mass_to_radius,
    _host_radius_to_mass,
    mass_to_radius,
    radius_to_mass,
)

GOLDEN = Path(__file__).parent / "data" / "mass_radius_reference.npz"

# tol: algorithm, cross-platform libm round-off; 4x the Linux maximum (at most 2.7 ulps)
_ARITHMETIC_BOUND = PeakUlps(11)
# tol: algorithm, cross-platform spline round-off; 4x the Linux maximum (42.5 ulps)
_GRID_BOUND = PeakUlps(170)


def _bound(key):
    return _GRID_BOUND if key == "grid_occ" else _ARITHMETIC_BOUND


_BREAK_LOW, _BREAK_HIGH = 2.04, 131.6
_R_BREAK_LOW = 1.008 * _BREAK_LOW**0.279
_R_TOP = _R_BREAK_LOW * _BREAK_HIGH**0.589

MASSES = np.array(
    [
        1e-3,
        0.1,
        1.0,
        2.0,
        np.nextafter(_BREAK_LOW, 0),
        _BREAK_LOW,
        np.nextafter(_BREAK_LOW, 9),
        2.5,
        10.0,
        100.0,
        np.nextafter(_BREAK_HIGH, 0),
        _BREAK_HIGH,
        np.nextafter(_BREAK_HIGH, 1e3),
        132.0,
        300.0,
        1e3,
        1e4,
    ]
)
RADII = np.array(
    [
        0.05,
        0.5,
        1.0,
        np.nextafter(_R_BREAK_LOW, 0),
        _R_BREAK_LOW,
        np.nextafter(_R_BREAK_LOW, 9),
        2.0,
        5.0,
        10.0,
        14.0,
        14.3125,
        20.0,
        np.nextafter(_R_TOP, 0),
        _R_TOP,
        np.nextafter(_R_TOP, 99),
        25.0,
        40.0,
    ]
)


def _values():
    mass, radius = jnp.asarray(MASSES), jnp.asarray(RADII)
    occ, m_edge, a_edge, bin_id = _build_grid()
    return {
        "host_mass_to_radius": _host_mass_to_radius(MASSES),
        "host_radius_to_mass": _host_radius_to_mass(RADII),
        "mass_to_radius": np.asarray(mass_to_radius(mass)),
        "radius_to_mass": np.asarray(radius_to_mass(radius)),
        "grid_occ": occ,
        "grid_mass_edges": m_edge,
        "grid_a_edges": a_edge,
        "grid_bin_id": bin_id,
    }


def test_mass_radius_and_grid_match_stored_bits(precision):
    """Fails if any branch of either direction or any grid entry moves.

    The values are stored from the pre-restructure code in float64.
    """
    assert _tables._M_BREAK_2 == _BREAK_HIGH
    stored_reference(
        GOLDEN,
        precision,
        _values(),
        _bound,
        "SKYSCAPES_REGEN_GOLDEN",
    )


def test_scatter_widths_follow_the_mass_regimes():
    """Fails if a width switches away from the breaks, or misses the slope.

    One standard deviation of radius is a factor of 1.0403, 1.1460 or 1.0737 at
    masses up to 2.04, up to 131.6 and above. At a fixed radius the same scatter
    is a factor of 1.152 in the mass of a rocky planet, 1.0403**(1/0.279), and
    of 1.260 in that of a Neptune, 1.1460**(1/0.589).
    """
    masses = np.array([0.5, 2.0, 2.1, 5.0, 10.0, 100.0, 131.0, 140.0, 1e3])
    expected = np.log(np.repeat([1.0403, 1.1460, 1.0737], [2, 5, 2]))
    np.testing.assert_array_equal(_tables._radius_scatter_width(np, masses), expected)
    np.testing.assert_allclose(
        np.exp(_tables._mass_scatter_width(np, masses[:5])),
        np.repeat([1.1521, 1.2603], [2, 3]),
        rtol=1e-4,
    )
