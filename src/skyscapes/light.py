"""Light at the telescope before throughput or band weights."""

import math
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import d2s
from hwoutils.precision import require_float64
from jax import Array
from numpy.polynomial.legendre import leggauss
from optixstuff.exposure import Pointing
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, Lattice
from optixstuff.spectral import Quadrature, Resolution

from ._tables import is_table
from .geometry import planet_geometry
from .scene import Scene
from .scene.star import _NodeStar

_CELLS_PER_WAVE = 8
"""Cells per shortest wave of the lattice, so 0.125 lambda/D: how finely a disk is
integrated before it is put on a lattice."""


class Sources(eqx.Module):
    """Window means for a star and its planet slots, star first.

    The axes are source S and wavelength Q. Offsets are (S, 2) east and
    north of the star. Diameters are (S,) in arcsec, zero for points.
    Flux is (S, Q) in photons/s/m^2/nm. Skip absent slots before combining
    optical status, even though their flux and coordinates are zero.

    How far each source moves is in the ends (S, 2, 2): its east, north
    offset at the start and at the stop of the window. A source drawn as a
    point at its mean place is too sharp by an amount that grows as the
    square of the distance between them.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    present: Array
    offset_arcsec: Array
    diameter_arcsec: Array
    flux: Array
    ends_arcsec: Array


def place(system: Scene, ra_deg, dec_deg, disk, local_zodi) -> Scene:
    """Place one drawn system on the sky with its dust and local foreground.

    Map over hosts and worlds with explicit axes for shared spectral tables.
    The key of the sky mapping identifies the host.
    """
    if system.batch_shape:
        raise ValueError("Map place over individual systems")
    frame = replace(system.sky_frame, ra_deg=ra_deg, dec_deg=dec_deg)
    return eqx.tree_at(
        lambda s: (s.dynamics.frame, s.disk, s.local_zodi),
        system,
        (frame, disk, local_zodi),
        is_leaf=lambda x: x is None,
    )


def _resolve(scene, rule, times_s, tables, calibration=()):
    """Build the one-band view and reuse cached knot operators on the host."""
    if not isinstance(rule, BandRule):
        raise TypeError("Supply a BandRule with nodes and weights in nm")
    require_float64("Scene light", scene, rule, times_s)
    if scene.requires_observer:
        raise ValueError("Field sources and galaxies need an observer")
    if scene.batch_shape or any(jnp.ndim(t) for t in times_s):
        raise ValueError("Map over systems or times")
    nodes, weights, band = rule.nodes_nm, rule.weights_nm, rule.band
    if not tables:
        return Quadrature((band,), nodes[None], weights[None]), Resolution()
    if rule.pieces is None:
        raise ValueError(
            "A tabulated spectrum needs a full rule with pieces from "
            "BandRule.from_band. Read the light on the full rule, then use "
            "coarse = rule.coarse(n) and coarse.condense on the full values."
        )
    with jax.ensure_compile_time_eval():
        quad = Quadrature((band,), nodes[None], weights[None], (rule.pieces,))
        rules = (quad, *(Quadrature.build((b,)) for b in calibration))
        return quad, Resolution.build(rules, *tables)


def sources(scene: Scene, rule: BandRule, start_s, stop_s) -> Sources:
    """Mean flux and band photon centroid over seconds from the scene epoch.

    Five Gauss times share one orbital solve. A dark planet gets the plain
    time mean. Zero duration gives an instantaneous read. Split the window
    to resolve motion blur, whose size follows from ends_arcsec, and keep
    rotation below one sidereal turn per window. Five samples can miss
    faster variations in brightness. The caller chooses shorter windows as
    needed. Tables need a BandRule.from_band, whose pieces let the host
    integrate each spectrum against the response polynomial.
    For a coarse rule, use ``coarse.condense(result.flux, axis=1)`` on the
    result of this read with the full rule.
    """
    tables = tuple(r.table for r in scene.spectral_reads() if r.path != "local_zodi")
    quad, resolution = _resolve(scene, rule, (start_s, stop_s), tables)
    duration = eqx.error_if(
        jnp.asarray(stop_s - start_s), stop_s < start_s, "Reversed source window"
    )
    points, weights = leggauss(5)
    times_s = start_s + duration * jnp.asarray((points + 1) / 2)
    mean = jnp.asarray(weights / 2)
    geometry = planet_geometry(scene, times_s)
    star, scale, planets = scene._node_star_and_planets(quad, resolution, geometry)
    flux = planets[0]
    light = jnp.einsum("q,qkt->kt", rule.weights_nm, flux) * mean
    total = light.sum(axis=-1, keepdims=True)
    fraction = jnp.where(total == 0, mean, light / jnp.where(total == 0, 1, total))
    center = jnp.einsum("kta,kt->ka", geometry.offset_arcsec, fraction)
    diameter = scene.star.angular_diameter_arcsec(scene.dist_pc)
    # The polynomial through the five samples, read at the edges of the window.
    to_ends = np.vander([-1.0, 1.0], 5) @ np.linalg.inv(np.vander(points, 5))
    ends = jnp.einsum("et,kta->kea", to_ends, geometry.offset_arcsec)
    return Sources(
        ("star", *(f"planet[{i}]" for i in range(scene.n_planets))),
        jnp.concatenate((jnp.ones(1, bool), scene.valid)),
        jnp.vstack((jnp.zeros(2), jnp.where(scene.valid[:, None], center, 0))),
        jnp.concatenate(
            (diameter[None], jnp.zeros_like(scene.valid, dtype=diameter.dtype))
        ),
        jnp.vstack((scale * (star[0] @ mean), (flux @ mean).T)),
        jnp.concatenate(
            (jnp.zeros((1, 2, 2)), jnp.where(scene.valid[:, None, None], ends, 0))
        ),
    )


def lattice_flux(
    scene: Scene,
    rule: BandRule,
    time_s,
    lattice: Lattice,
    pointing: Pointing,
    magnification=None,
) -> Array:
    """Return the disk's photons/s/m^2/nm on the points of a lattice, (Q, ny, nx).

    The lattice is that of an optic, ``optics.lattice(grid)``, and the result is what
    ``optics.apply`` takes, before the band weights. The light comes from the room of
    the lattice, the square that its optic images. A disk without a closed form is
    read once in the middle of each cell of 0.125 lambda/D. The pointing puts the
    star on the axes of the lattice: its roll is the angle of +y of the detector from
    north through east, with east to the left at zero roll, and its offset is where the
    star lands. ``magnification`` s is for points that are drawn for a telescope 1/s as
    wide: a point at an angle u holds the sky's light at u/s, and a cell of the lattice
    covers 1/s^2 of its solid angle. None is 1. For large surveys map with lax.map and
    reduce each cube in the body.
    """
    if pointing.roll_stop_deg is not None:
        raise ValueError("The roll changes: take the pointing at one instant")
    star = scene.star
    tables = (star,) if scene.disk is not None and is_table(star) else ()
    bands = scene.calibration_bands() if tables else ()
    times = (time_s, pointing.roll_deg)
    quad, resolution = _resolve(scene, rule, times, tables, bands)
    disk, time_d = scene.disk, time_s / d2s
    if disk is None:
        return jnp.zeros((rule.nodes_nm.size, *lattice.grid.shape))
    if tables:
        values = star._node_flux_density(
            quad, resolution, time_d, dist_pc=scene.dist_pc
        )
        star = _NodeStar(
            values[0, :, 0],
            star.angular_diameter_arcsec(scene.dist_pc),
            getattr(star, "luminosity_Lsun", None),
            star.flux_scale,
            scene._calibration(resolution, bands, scene.dist_pc),
            bands,
        )
        # A node star has no knots: calibrate once against the scene's full star.
        disk = disk.calibrated_against(
            star=star, weight_star=scene.star, dist_pc=scene.dist_pc
        )
    return disk.light_on_lattice(
        rule.nodes_nm,
        time_d,
        lattice,
        _cells_in_room(lattice),
        pointing,
        star=star,
        dist_pc=scene.dist_pc,
        inclination_deg=scene.midplane_inc_deg,
        position_angle_deg=scene.midplane_position_angle_deg,
        magnification=magnification,
    )


def _cells_in_room(lattice: Lattice) -> PixelGrid:
    """Return the square cells that tile the room of a lattice, on the same axes."""
    basis = np.asarray(lattice.grid.basis)
    steps = np.hypot(*basis)
    width = 2 * lattice.room_arcsec
    count = math.ceil(width * lattice.cutoff * _CELLS_PER_WAVE * (1 - 1e-12))
    pitch = width / count
    # The room is about the middle of the points, which may miss the optical axis.
    middle = (np.array(lattice.grid.shape[::-1]) - 1) / 2
    off = middle - [lattice.grid.center_x, lattice.grid.center_y]
    center_x, center_y = (count - 1) / 2 - off * steps / pitch
    basis = basis / steps * pitch
    return PixelGrid(
        (count, count),
        float(center_x),
        float(center_y),
        tuple(tuple(float(v) for v in row) for row in basis),
        "arcsec",
    )


def background(scene: Scene, rule: BandRule, time_s) -> Array:
    """Local zodiacal radiance (Q,) in photons/s/m^2/nm/sr at the given date."""
    zodi = scene.local_zodi
    tables = (zodi,) if is_table(zodi) else ()
    quad, resolution = _resolve(scene, rule, (time_s,), tables)
    if zodi is None:
        return jnp.zeros_like(rule.nodes_nm)
    return zodi.node_radiance(quad, resolution, scene.sky_frame, time_s / d2s)[0]
