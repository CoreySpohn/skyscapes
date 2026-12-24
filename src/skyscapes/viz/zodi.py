"""The local zodiacal-light geometry: an observer inside the Solar-system cloud.

``skyscapes.LeinertZodi`` reads its brightness off two angles of the look direction,
its ecliptic latitude and its helio-ecliptic longitude difference from the
Sun. This view draws what those two inputs mean: the Sun, the observer
inside the cloud, the half-ray the brightness integrates along, and, for
one grain on that ray, the scattering angle between the sunlight it
receives and the light it sends to the observer. Computing the two angles
for a real target and epoch is the observatory model's job
(``orbix.observatory``); this view takes them as given.
"""

from __future__ import annotations

import numpy as np
from hwoutils.leaves import require_range
from hwoutils.numerics import COARSEST, eps, same

from skyscapes.viz import _geometry
from skyscapes.viz._draw import (
    DEGREE,
    AngleArc,
    Arrow,
    GrainInset,
    between,
    halo,
    hide,
    resolve_show,
    scattering_plane,
)
from skyscapes.viz._require import eyepiece

_VIEWS = ("top", "side")
PARTS = (
    "orbit",
    "sun",
    "observer_mark",
    "observer_label",
    "sightline",
    "grain",
    "incident",
    "scattered",
    "look_angle",
    "readout",
    "inset",
)
# Show names that stand for several parts: the observer's mark and its
# label, the single part they were before they could be shown apart.
GROUPS = {"observer": ("observer_mark", "observer_label")}
# The look-angle label of each view, formatted with the angle in degrees.
_LOOK_LABELS = {
    "top": r"$\Delta\lambda_\odot$ = {value:.0f}" + DEGREE,
    "side": r"$\beta$ = {value:.0f}" + DEGREE,
}


def _check(ecliptic_latitude_deg, helioecliptic_longitude_deg):
    """Reject angles outside the domain the Leinert inputs are defined on."""
    if not -90.0 <= float(ecliptic_latitude_deg) <= 90.0:
        raise ValueError(
            f"ecliptic_latitude_deg must lie in [-90, 90], got {ecliptic_latitude_deg}"
        )
    if not -180.0 <= float(helioecliptic_longitude_deg) <= 180.0:
        raise ValueError(
            "helioecliptic_longitude_deg must lie in [-180, 180], "
            f"got {helioecliptic_longitude_deg}"
        )


class _ZodiPanel:
    """The artists of a local-zodi geometry panel, placed for one look."""

    def __init__(
        self,
        ax,
        view,
        R,
        ray_length,
        grain_distances,
        labels,
        inset,
        *,
        observer_text="observer",
        look_label=None,
        look_radius=None,
        look_label_at=None,
    ):
        """Create the panel's artists; place them with ``place``.

        Args:
            ax: The axes to draw on.
            view: ``"top"`` (ecliptic plane seen from the north pole) or
                ``"side"`` (the plane holding the sightline).
            R: Observer's distance from the Sun [AU].
            ray_length: Drawn length of the sightline [AU].
            grain_distances: Distances of the marked grains along the
                sightline [AU].
            labels: Whether to draw the text labels.
            inset: ``(x0, y0, width, height)`` of the grain inset in axes
                coordinates, or None for no inset.
            observer_text: Text of the observer label.
            look_label: ``str.format`` template of the look-angle label, or
                None for the view's default.
            look_radius: Radius of the look-angle arc [AU]; None takes
                ``0.3 * R``.
            look_label_at: ``(angle_deg, distance_AU)`` polar position of
                the look-angle label about the arc vertex, or None for
                automatic placement.
        """
        self.ax = ax
        self.look_label = _LOOK_LABELS[view] if look_label is None else look_label
        self.look_radius = 0.3 * R if look_radius is None else float(look_radius)
        self.look_label_at = look_label_at
        self.view = view
        self.R = R
        self.ray_length = ray_length
        self.grain_distances = grain_distances
        n_grains = len(grain_distances)
        zodi = eyepiece().style.role("zodi")
        star = eyepiece().style.role("star")
        scenery = eyepiece().style.neutral(0.45)
        observer_color = eyepiece().style.neutral(0.8)

        self.lines, self.texts, self.scatters = [], [], []
        if view == "top":
            t = np.linspace(0.0, 2.0 * np.pi, 361)
            (orbit,) = ax.plot(R * np.cos(t), R * np.sin(t), color=scenery)
            orbit.set(lw=0.8, ls=":", gid="observer_orbit")
            self.lines.append(orbit)
            self.orbit = orbit
            self.sun_xy = np.zeros(2)
            self.observer_xy = np.array([R, 0.0])
        else:
            (ecliptic,) = ax.plot([], [], color=scenery, lw=0.8, ls=":")
            ecliptic.set_gid("ecliptic")
            self.lines.append(ecliptic)
            self.ecliptic = ecliptic
            self.orbit = ecliptic
            self.observer_xy = np.zeros(2)
        (self.to_sun,) = ax.plot([], [], color=scenery, lw=0.8, ls="--")
        self.to_sun.set_gid("to_sun")
        (self.ray,) = ax.plot([], [], color=zodi, lw=1.3)
        self.ray.set_gid("sightline")
        self.lines += [self.to_sun, self.ray]

        self.sun = ax.scatter([0.0], [0.0], s=190, marker="*", color=star, zorder=5)
        self.sun.set_gid("sun")
        if view == "side":
            self.sun.set_facecolors("none")
            self.sun.set_edgecolors(star)
        self.observer = ax.scatter(
            [self.observer_xy[0]],
            [self.observer_xy[1]],
            s=45,
            marker="s",
            color=observer_color,
            zorder=6,
        )
        self.observer.set_gid("observer")
        self.grain = ax.scatter(
            np.zeros(n_grains),
            np.zeros(n_grains),
            s=40,
            color=zodi,
            zorder=6,
            edgecolors="none",
        )
        self.grain.set_gid("grain")
        self.scatters += [self.sun, self.observer, self.grain]

        # One incident and one scattered ray per grain; the first grain's
        # keep the plain gids, the others add their index.
        self.incident, self.scattered = [], []
        if view == "top":
            for k in range(n_grains):
                tag = "" if k == 0 else f"/{k}"
                self.incident.append(
                    Arrow(ax, (0, 0), (0, 0), color=star, gid="incident" + tag)
                )
                self.scattered.append(
                    Arrow(ax, (0, 0), (0, 0), color=zodi, gid="scattered" + tag)
                )
        self.angle = AngleArc(ax, color=eyepiece().style.neutral(0.8), gid="look_angle")
        self.texts.append(self.angle.text)
        self.lines.append(self.angle.line)
        for incident, scattered in zip(self.incident, self.scattered, strict=True):
            self.texts += [incident.artist, scattered.artist]
        self.ray_label = None
        if labels:
            self.ray_label = halo(
                ax.text(0, 0, "sightline", color=zodi, fontsize="small", ha="left")
            )
            self.ray_label.set_gid("label/sightline")
            self.texts.append(self.ray_label)

        self.readout = ax.text(
            0.98,
            0.02,
            "",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            color=eyepiece().style.neutral(0.8),
            fontsize="small",
        )
        self.readout.set_gid("label/angles")
        self.texts.append(self.readout)
        self.sun_label = self.observer_label = None
        if labels:
            # Top view: below right, clear of the sightline (which leaves
            # toward +y). Side view: above left, clear of the latitude arc.
            side = view == "side"
            observer_label = ax.annotate(
                observer_text,
                tuple(self.observer_xy),
                xytext=(-6, 6) if side else (6, -12),
                ha="right" if side else "left",
                textcoords="offset points",
                color=observer_color,
                fontsize="small",
            )
            observer_label.set_gid("label/observer")
            halo(observer_label)
            self.observer_label = observer_label
            self.sun_label = ax.annotate(
                "Sun" if view == "top" else "Sun, projected",
                (0.0, 0.0),
                # Below the Sun: the incident ray leaves it toward +y.
                xytext=(4, -14),
                textcoords="offset points",
                color=star,
                fontsize="small",
            )
            self.sun_label.set_gid("label/sun")
            halo(self.sun_label)
            self.texts += [observer_label, self.sun_label]
        self.inset = None
        if inset is not None:
            self.inset = GrainInset(ax, inset, grain_color=zodi)

    def parts(self):
        """The panel's artists grouped by ``show`` part name.

        Returns:
            Dict from part name to a list of artists (entries may be None).
        """
        return {
            "orbit": [self.orbit],
            "sun": [self.sun, self.sun_label, self.to_sun],
            "observer_mark": [self.observer],
            "observer_label": [self.observer_label],
            "sightline": [self.ray, self.ray_label],
            "grain": [self.grain],
            "incident": [a.artist for a in self.incident],
            "scattered": [a.artist for a in self.scattered],
            "look_angle": [self.angle.line, self.angle.text],
            "readout": [self.readout],
            "inset": [None if self.inset is None else self.inset.ax],
        }

    def place(self, ecliptic_latitude_deg, helioecliptic_longitude_deg):
        """Put every look-dependent artist where the two angles put it.

        The figure is symmetric about the Sun line, so the longitude enters
        through its absolute value.

        Args:
            ecliptic_latitude_deg: Ecliptic latitude of the sightline
                [deg], in ``[-90, 90]``.
            helioecliptic_longitude_deg: Longitude of the sightline from
                the Sun's direction [deg], in ``[-180, 180]``.
        """
        R = self.R
        at_pole = same(abs(ecliptic_latitude_deg), 90.0)
        helioecliptic_longitude_deg = abs(helioecliptic_longitude_deg)
        look = _geometry.zodi_sightline(
            ecliptic_latitude_deg, helioecliptic_longitude_deg
        )
        observer3 = np.array([R, 0.0, 0.0])
        grains3 = observer3 + np.outer(self.grain_distances, look)
        if np.any(np.linalg.norm(grains3, axis=1) == 0):
            raise ValueError("A grain cannot coincide with the Sun")
        grain3 = grains3[0]
        sun_dir = np.array([-1.0, 0.0, 0.0])
        elongation = float(np.degrees(np.arccos(np.clip(look @ sun_dir, -1.0, 1.0))))

        if self.view == "top":
            proj = look[:2]
            obs = self.observer_xy
            end = obs + self.ray_length * proj
            self.ray.set_data([obs[0], end[0]], [obs[1], end[1]])
            self.to_sun.set_data([obs[0], 0.0], [obs[1], 0.0])
            self.grain.set_offsets(grains3[:, :2])
            for g3, incident, scattered in zip(
                grains3, self.incident, self.scattered, strict=True
            ):
                grain = g3[:2]
                incident.set(*between(np.zeros(2), grain, 0.1 * R, 0.04 * R))
                back = obs - grain
                back_len = np.linalg.norm(back)
                if back_len > 0.0:
                    scattered.set(
                        grain, grain + 0.45 * min(back_len, R) * back / back_len
                    )
                else:  # looking at the pole: the scattered ray is out of the page
                    scattered.set(grain, grain)
            grain = grain3[:2]
            k_in = grain / (np.linalg.norm(grain) or 1.0)
            back = obs - grain
            if not at_pole:
                self._set_angle(
                    obs,
                    sun_dir[:2],
                    proj,
                    float(helioecliptic_longitude_deg),
                    placement=_top_label_placement(
                        obs,
                        proj,
                        grain,
                        self.look_radius,
                        float(helioecliptic_longitude_deg),
                    ),
                )
            else:
                self.angle.clear()
            out_2d = back if np.linalg.norm(back[:2]) > 0.0 else np.array([1.0, 0.0])
            in_2d = k_in
        else:
            beta = np.radians(ecliptic_latitude_deg)
            dlon = np.radians(helioecliptic_longitude_deg)
            direction = np.array([np.cos(beta), np.sin(beta)])
            end = self.ray_length * direction
            self.ray.set_data([0.0, end[0]], [0.0, end[1]])
            sun_along = R * np.cos(dlon)
            self.sun.set_offsets([[sun_along, 0.0]])
            if self.sun_label is not None:
                self.sun_label.xy = (sun_along, 0.0)
            self.to_sun.set_data([0.0, sun_along], [0.0, 0.0])
            reach = max(abs(sun_along), self.ray_length) * 1.1
            self.ecliptic.set_data([-reach, reach], [0.0, 0.0])
            self.grain.set_offsets(np.outer(self.grain_distances, direction))
            self._set_angle(
                np.zeros(2),
                np.array([1.0, 0.0]),
                direction,
                float(ecliptic_latitude_deg),
                1.9,
            )
            out_2d = -direction
            # k_in in this plane: along the sightline's ecliptic projection
            # and ecliptic north.
            along = np.array([-np.cos(dlon), np.sin(dlon), 0.0])
            k_in3 = grain3 / np.linalg.norm(grain3)
            in_2d = np.array([k_in3 @ along, k_in3[2]])
        if self.ray_label is not None:
            self.ray_label.set_position((end[0], end[1]))
            flat = self.view == "top" and at_pole
            self.ray_label.set_text("sightline, to the pole" if flat else "sightline")
        self.readout.set_text(
            rf"$\beta$ = {float(ecliptic_latitude_deg):.0f}{DEGREE}, "
            rf"$\Delta\lambda_\odot$ = "
            f"{float(helioecliptic_longitude_deg):.0f}{DEGREE}, "
            f"solar elongation = {elongation:.0f}{DEGREE}"
        )
        if self.inset is not None:
            k_in3 = grain3 / np.linalg.norm(grain3)
            k_in_2d, k_out_2d = scattering_plane(k_in3, -look, out_2d, in_2d)
            self.inset.set(k_in_2d, k_out_2d)

    def _set_angle(
        self, vertex, v_from, v_to, value, label_scale=1.9, *, placement=None
    ):
        """Draw the look-angle arc and its label for an angle of ``value``.

        A caller's ``look_label_at`` pins the label at that polar position
        about the vertex, aligned to grow away from it. Otherwise the label
        takes ``placement``, a ``(direction, distance, ha, va)`` about the
        vertex, or sits centered ``label_scale`` arc radii out along the
        arc's middle.
        """
        text = self.look_label.format(value=value)
        if self.look_label_at is None and placement is None:
            self.angle.set(vertex, v_from, v_to, self.look_radius, text, label_scale)
            return
        if self.look_label_at is None:
            direction, distance, ha, va = placement
            self.angle.set(
                vertex,
                v_from,
                v_to,
                self.look_radius,
                text,
                label_dir=direction,
                label_distance=distance,
            )
            self.angle.text.set_ha(ha)
            self.angle.text.set_va(va)
            return
        angle_deg, distance = self.look_label_at
        at = np.radians(float(angle_deg))
        self.angle.set(
            vertex,
            v_from,
            v_to,
            self.look_radius,
            text,
            label_dir=np.array([np.cos(at), np.sin(at)]),
            label_distance=float(distance),
            outward=True,
        )

    def artists(self):
        """The panel's artists, grouped by artist-vocabulary key.

        Returns:
            Dict with keys ``"scatter"``, ``"lines"`` and ``"text"``, each a
            list of artists.
        """
        out = {
            "scatter": list(self.scatters),
            "lines": list(self.lines),
            "text": list(self.texts),
        }
        if self.inset is not None:
            for key, values in self.inset.artists().items():
                out[key] = out[key] + values
        return out


def _top_label_placement(observer, proj, grain, radius, helioecliptic_longitude_deg):
    """Where the top view's longitude label goes, clear of the rays.

    Everything the top view draws near the observer lies on the ``+y``
    side of the Sun line: the sightline, the arc, and the grain's sunlight
    ray, a chord from the Sun (on the arc's first side) to the grain (on
    its second). The label therefore sits above that line and grows
    upward. For a wide angle it sits in the wedge on the arc's middle,
    beyond both the arc and the sunlight chord, growing toward the Sun side
    and away from the sightline. A narrow wedge (``Delta lambda <= 60``)
    has no room for it, so it sits beyond the sightline instead, 30 degrees
    clockwise of it, growing away from it.

    Args:
        observer: The observer's position, the arc's vertex, shape ``(2,)``.
        proj: The sightline's projected direction, shape ``(2,)``.
        grain: The marked grain's projected position, shape ``(2,)``.
        radius: The arc's radius.
        helioecliptic_longitude_deg: The longitude difference [deg].

    Returns:
        ``(direction, distance, ha, va)``: the label's direction and
        distance from the vertex and its text alignment.
    """
    sun_side = np.array([-1.0, 0.0])
    if helioecliptic_longitude_deg <= 60.0:
        turn = np.radians(-30.0)
        c, s = np.cos(turn), np.sin(turn)
        direction = np.array([c * proj[0] - s * proj[1], s * proj[0] + c * proj[1]])
        return direction, 1.25 * radius, "left", "bottom"
    direction = sun_side + proj / np.linalg.norm(proj)
    direction = direction / np.linalg.norm(direction)
    # Distance along ``direction`` from the vertex to the Sun-grain chord:
    # observer + t * direction = u * grain for some u.
    system = np.column_stack([direction, -grain])
    distance = 0.0
    # The columns have lengths one and |grain|. Resolve the two products
    # and subtraction in the determinant at the coarsest coordinate precision.
    if abs(np.linalg.det(system)) > 3 * eps(COARSEST) * np.linalg.norm(grain):
        distance, _ = np.linalg.solve(system, -observer)
    return direction, max(1.25 * radius, distance + 0.3 * radius), "right", "bottom"


def _default_inset(view, ecliptic_latitude_deg, helioecliptic_longitude_deg):
    """An inset corner clear of the sightline and the Sun.

    The top view's sightline always leaves toward ``+y`` and the Sun sits at
    the center, so the lower left is clear. In the side view the sightline
    rises for ``beta >= 0`` and falls otherwise, and the projected Sun lies
    on the ecliptic at ``R cos(Delta lambda)``, so the inset takes the
    vertical half the sightline leaves empty and the horizontal half away
    from the Sun.
    """
    if view == "top":
        return (0.02, 0.1, 0.34, 0.34)
    x0 = 0.64 if np.cos(np.radians(float(helioecliptic_longitude_deg))) < 0.0 else 0.02
    y0 = 0.1 if float(ecliptic_latitude_deg) >= 0.0 else 0.56
    return (x0, y0, 0.34, 0.34)


def plot_local_zodi_geometry(
    ecliptic_latitude_deg,
    helioecliptic_longitude_deg,
    *,
    view="top",
    observer_distance_AU=1.0,
    grain_distance_AU=None,
    ray_length_AU=None,
    inset=True,
    inset_bounds=None,
    labels=True,
    observer_text="observer",
    look_angle_label=None,
    look_angle_radius_AU=None,
    look_angle_label_at=None,
    show=None,
    ax=None,
):
    """Draw the geometry behind a local zodiacal-light lookup.

    The two inputs are the angles ``LeinertZodi`` derives from its sky frame: the
    look direction's ecliptic latitude ``beta`` and its helio-ecliptic
    longitude difference from the Sun ``Delta lambda`` (0 toward the Sun,
    180 away from it). The observer sits inside the cloud at
    ``observer_distance_AU`` from the Sun; the sightline is the half-ray
    from the observer along the look direction, which is all the
    brightness integrates over.

    ``view="top"`` looks down on the ecliptic from its north pole, in AU:
    the Sun at the origin, the observer on ``+x``, the sightline's
    projection at ``Delta lambda`` from the Sun direction, and one grain on
    the sightline with the sunlight it receives and the light it scatters
    back to the observer. The scattering angle between the two is drawn
    only in the inset, in the grain's own scattering plane, because the
    top view foreshortens it whenever ``beta`` is not zero.
    ``view="side"`` stands in the vertical plane of the sightline, the
    observer at the origin and the ecliptic horizontal, so the sightline
    rises at ``beta``; the Sun is shown projected onto that plane. Both
    views print ``beta``, ``Delta lambda`` and the 3D solar elongation,
    which differ off the ecliptic.

    The sign of ``Delta lambda`` (east or west of the Sun) is drawn toward
    ``+y``; the table is symmetric in it. No density is drawn: the cloud
    is everywhere around the observer, and ``LeinertZodi`` is an empirical
    table of the integrated brightness, not a density model.

    Args:
        ecliptic_latitude_deg: Ecliptic latitude of the look direction [deg],
            in ``[-90, 90]``.
        helioecliptic_longitude_deg: Helio-ecliptic longitude difference [deg], in
            ``[-180, 180]`` (the range ``orbix.observatory.ecliptic_pointing``
            returns); the figure is symmetric about the Sun line, so only its
            absolute value matters.
        view: ``"top"`` or ``"side"``.
        observer_distance_AU: Observer's distance from the Sun [AU].
        grain_distance_AU: Distance of the marked grain along the
            sightline [AU], or a sequence of distances for several grains
            on it. Each grain gets its own incident and (top view)
            scattered ray, lit from the Sun at its own distance; the first
            is the marked grain whose angles the inset draws. None takes
            half the observer distance.
        ray_length_AU: Drawn length of the sightline [AU]. None takes
            1.6 times the observer distance.
        inset: Whether to draw the grain inset, in the grain's scattering
            plane.
        inset_bounds: The inset's ``[x0, y0, width, height]`` in axes
            fractions. None picks a corner clear of the sightline and the
            Sun for the angles of the first draw: lower left in the top
            view; in the side view, the half the sightline does not enter
            and the side away from the projected Sun. The corner stays put
            under ``update``.
        labels: Whether to add direct text labels.
        observer_text: Text of the observer's label, for a figure that
            names the observer (a telescope, say) otherwise.
        look_angle_label: Text of the look-angle arc's label, a
            ``str.format`` template given the angle in degrees as
            ``value`` (the longitude difference in the top view, the
            latitude in the side view), for example
            ``"lon. difference = {value:.0f} deg"``. Literal braces, as in
            TeX, are doubled. None takes the view's default.
        look_angle_radius_AU: Radius of the look-angle arc [AU]. None
            takes 0.3 times the observer distance.
        look_angle_label_at: ``(angle_deg, distance_AU)``, a fixed polar
            position of the look-angle label about the arc's vertex (the
            observer), the angle counterclockwise from the panel's ``+x``.
            The label is aligned to grow away from the vertex, and stays
            there under ``update``. None places it automatically: in the
            top view above the Sun line, clear of the sightline, the arc
            and the marked grain's sunlight ray; in the side view centered
            beyond the arc's middle.
        show: The parts to draw, for a figure that builds the view up
            part by part; None draws them all. Part names (each takes its
            own labels with it): ``"orbit"`` (the observer's orbit in the
            top view, the ecliptic in the side view), ``"sun"`` (with the
            observer-to-Sun line), ``"observer_mark"``,
            ``"observer_label"``, ``"sightline"``,
            ``"grain"``, ``"incident"`` and ``"scattered"`` (the rays, top
            view only), ``"look_angle"`` (the arc and its label),
            ``"readout"`` (the printed angles) and ``"inset"``;
            ``"observer"`` names the observer's mark and its label
            together. Showing the label without the mark keeps the name
            where a figure draws its own observer. A part left
            out is created hidden (``set_visible(False)``), still in the
            result and still moved by ``update``, so the view keeps one set
            of gids however it is shown.
        ax: Axes to draw into. None creates a new figure and axes.

    Returns:
        An ``eyepiece.PlotResult`` with ``"scatter"`` (``sun``,
        ``observer``, ``grain``), ``"lines"`` and ``"text"`` (arrows are
        annotations). The inset's artists are appended to the same lists
        but live on the inset, a child axes of ``result.ax`` whose gid is
        ``inset`` (``artist.axes`` reaches it); their gids start with
        ``inset/``. Every artist carries a ``gid``; with several grains,
        ``grain`` holds them all in order, and the rays of grain ``k > 0``
        are ``incident/k`` and ``scattered/k``.
        ``update(ecliptic_latitude_deg, helioecliptic_longitude_deg)`` moves
        the sightline, grain, rays, arcs and readout, leaving the observer, the
        observer's orbit and the fixed labels untouched, for a sweep over
        the year. At ``beta = +/-90`` the top view has no longitude
        difference to draw, and its arc is emptied.

    Raises:
        ValueError: If ``view`` is unknown, an angle is out of range, a
            ``show`` part is unknown, ``grain_distance_AU`` is an empty
            or nested sequence, a length is not positive, or
            ``look_angle_label_at`` is not an angle and a positive distance.
    """
    ep = eyepiece()
    import matplotlib.pyplot as plt

    if view not in _VIEWS:
        raise ValueError(f"view must be one of {_VIEWS}, got {view!r}")
    _check(ecliptic_latitude_deg, helioecliptic_longitude_deg)
    shown = resolve_show(show, PARTS, GROUPS)
    if look_angle_radius_AU is not None and not float(look_angle_radius_AU) > 0.0:
        raise ValueError(
            f"look_angle_radius_AU must be positive, got {look_angle_radius_AU}"
        )
    if look_angle_label_at is not None:
        at = np.asarray(look_angle_label_at, dtype=float)
        if at.shape != (2,) or not at[1] > 0.0:
            raise ValueError(
                "look_angle_label_at must be (angle_deg, distance_AU) with a "
                f"positive distance, got {look_angle_label_at!r}"
            )
    R = float(observer_distance_AU)
    grain_distance = 0.5 * R if grain_distance_AU is None else grain_distance_AU
    grain_distances = np.atleast_1d(np.asarray(grain_distance, dtype=float))
    if grain_distances.ndim != 1 or grain_distances.size == 0:
        raise ValueError(
            "grain_distance_AU must be a number or a flat, nonempty sequence, "
            f"got {grain_distance_AU!r}"
        )
    ray_length = 1.6 * R if ray_length_AU is None else ray_length_AU
    for name, length in (
        ("observer_distance_AU", R),
        ("grain_distance_AU", grain_distances),
        ("ray_length_AU", ray_length),
    ):
        require_range(name, length, 0.0, open_low=True)

    if inset_bounds is None:
        inset_bounds = _default_inset(
            view, ecliptic_latitude_deg, helioecliptic_longitude_deg
        )

    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    panel = _ZodiPanel(
        ax,
        view,
        R,
        float(ray_length),
        tuple(float(d) for d in grain_distances),
        labels,
        inset_bounds if inset else None,
        observer_text=observer_text,
        look_label=look_angle_label,
        look_radius=look_angle_radius_AU,
        look_label_at=look_angle_label_at,
    )
    panel.place(float(ecliptic_latitude_deg), float(helioecliptic_longitude_deg))
    hide(panel.parts(), shown)

    reach = R + ray_length
    if view == "top":
        # Room for the sightline whichever way it turns.
        tall = max(0.75 * reach, 1.05 * ray_length)
        ax.set_xlim(min(-1.25 * R, 1.05 * (R - ray_length)), 1.05 * reach)
        ax.set_ylim(-tall, tall)
        ax.set_xlabel(r"$x$, Sun to observer [AU]")
        ax.set_ylabel(r"$y$ [AU]")
    else:
        ax.set_xlim(-1.15 * max(R, ray_length), 1.15 * max(R, ray_length))
        ax.set_ylim(-1.05 * ray_length, 1.05 * ray_length)
        # Two short lines: at equal aspect the axes is narrow, and a longer
        # label runs past the figure edge in wider fallback fonts.
        ax.set_xlabel("along the sightline's\necliptic projection [AU]")
        ax.set_ylabel("height above the ecliptic [AU]")
    ax.set_aspect("equal")

    def update(ecliptic_latitude_deg, helioecliptic_longitude_deg):
        """Move the look-dependent artists to a new pair of angles.

        Args:
            ecliptic_latitude_deg: Ecliptic latitude of the sightline
                [deg], in ``[-90, 90]``.
            helioecliptic_longitude_deg: Longitude of the sightline from
                the Sun's direction [deg], in ``[-180, 180]``.
        """
        _check(ecliptic_latitude_deg, helioecliptic_longitude_deg)
        panel.place(float(ecliptic_latitude_deg), float(helioecliptic_longitude_deg))

    return ep.PlotResult(ax=ax, artists=panel.artists(), update=update)
