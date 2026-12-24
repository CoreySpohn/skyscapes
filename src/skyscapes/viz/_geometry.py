"""Frame geometry shared by the views: pure NumPy, no plotting imports.

The sky frame is (east, north, away). Astronomical position angles are
north through east; the disk's near in-plane axis has negative away-z.
"""

from __future__ import annotations

import numpy as np

# The axes of a view from the side.
SIDE_LABELS = (
    r"$z$, away from the observer [AU]",
    "offset along the projected minor axis [AU]",
)


def disk_axes_sky(incl_deg, position_angle_deg):
    """Right-handed (east, north, away) unit vectors of the disk's axes.

    Args:
        incl_deg: Midplane inclination [deg]; 0 is face-on.
        position_angle_deg: Midplane position angle [deg].

    Returns:
        ``(nodes, near, normal)``, each shape ``(3,)``: the line of nodes
        (the projected major axis), the in-plane axis toward the near half,
        and the right-handed midplane normal ``nodes x near``. For
        inclinations in (0, 180), the near vector has negative z.
    """
    inc, pa = np.radians([incl_deg, position_angle_deg])
    nodes = np.array([np.sin(pa), np.cos(pa), 0.0])
    near = np.array([-np.cos(pa) * np.cos(inc), np.sin(pa) * np.cos(inc), -np.sin(inc)])
    return nodes, near, np.cross(nodes, near)


def minor_axis_direction(position_angle_deg):
    """Unit sky ``(x, y)`` direction of the projected minor axis.

    This is the line of nodes turned by +90 degrees in the sky plane, fixed
    for a given ``position_angle_deg`` whatever the inclination, so a side view built
    on it does not flip while an inclination is swept.

    Args:
        position_angle_deg: Midplane position angle [deg].

    Returns:
        Shape ``(2,)`` unit vector.
    """
    nodes, _, _ = disk_axes_sky(0.0, position_angle_deg)
    return np.array([-nodes[1], nodes[0]])


def to_side(points_xyz, minor_xy):
    """Project sky-frame points onto the side-view plane.

    The side-view plane holds the line of sight and the projected minor
    axis; the line of nodes is perpendicular to it.

    Args:
        points_xyz: Sky-frame points, shape ``(..., 3)``.
        minor_xy: Projected minor-axis direction from ``minor_axis_direction``.

    Returns:
        ``(z, u)``: distance away from the observer and offset along the
        projected minor axis, each shape ``(...)``.
    """
    p = np.asarray(points_xyz, dtype=float)
    return p[..., 2], p[..., 0] * minor_xy[0] + p[..., 1] * minor_xy[1]


def ring_sky(radius, incl_deg, position_angle_deg, n=361):
    """Sky-frame points of a circle of ``radius`` in the disk midplane.

    Args:
        radius: Ring radius, in any length unit (the output shares it).
        incl_deg: Midplane inclination [deg].
        position_angle_deg: Midplane position angle [deg].
        n: Number of points; the first and last coincide.

    Returns:
        Shape ``(n, 3)``.
    """
    nodes, near, _ = disk_axes_sky(incl_deg, position_angle_deg)
    t = np.linspace(0.0, 2.0 * np.pi, n)
    return radius * (np.cos(t)[:, None] * nodes + np.sin(t)[:, None] * near)


def disk_radii_AU(disk):
    """Inner and outer truncation radii of a disk, when it declares them.

    A ``ParametricDisk`` reports the support of its surface density (the union
    over a sum of terms; a spline spans its breakpoints). The legacy classes
    carry ``rmin_AU`` / ``rmax_AU``; a ``CompositeDisk`` spans its components. A
    pre-rendered disk (``ExovistaDisk``) has no radii, and gives None.

    Args:
        disk: An ``AbstractDisk`` or None.

    Returns:
        ``(r_in_AU, r_out_AU)`` floats, or None.
    """
    if disk is None:
        return None
    components = getattr(disk, "components", None)
    if components is not None:
        radii = [r for r in (disk_radii_AU(c) for c in components) if r is not None]
        if not radii:
            return None
        return min(r[0] for r in radii), max(r[1] for r in radii)
    if hasattr(disk, "surface_density"):
        return _support_AU(disk.surface_density)
    if hasattr(disk, "rmin_AU") and hasattr(disk, "rmax_AU"):
        return float(disk.rmin_AU), float(disk.rmax_AU)
    return None


def _support_AU(density):
    """Inner and outer support radii of a surface density [AU], or None."""
    terms = getattr(density, "terms", None)
    if terms is not None:
        radii = [r for r in (_support_AU(t) for t in terms) if r is not None]
        if not radii:
            return None
        return min(r[0] for r in radii), max(r[1] for r in radii)
    if hasattr(density, "profile"):
        return _support_AU(density.profile)
    if hasattr(density, "inner_radius_AU"):
        inner = float(density.inner_radius_AU)
    elif hasattr(density, "knots_AU"):
        inner = float(density.knots_AU.values[0])
    else:
        return None
    return inner, float(density.outer_radius_AU)


def zodi_sightline(ecliptic_latitude_deg, helioecliptic_longitude_deg):
    """Look direction for the two Leinert inputs, observer-centered.

    The frame is ecliptic with ``+x`` pointing from the Sun to the
    observer, so the Sun lies along ``-x`` from the observer, and ``+z`` is
    ecliptic north. The helio-ecliptic longitude difference is taken toward
    ``+y``; the Leinert table is symmetric in its sign.

    Args:
        ecliptic_latitude_deg: Ecliptic latitude of the look direction [deg].
        helioecliptic_longitude_deg: Helio-ecliptic longitude difference
            between the look direction and the Sun [deg], 0 toward the Sun.

    Returns:
        Unit look vector, shape ``(3,)``.
    """
    beta = np.radians(ecliptic_latitude_deg)
    dlon = np.radians(helioecliptic_longitude_deg)
    return np.array(
        [
            -np.cos(beta) * np.cos(dlon),
            np.cos(beta) * np.sin(dlon),
            np.sin(beta),
        ]
    )
