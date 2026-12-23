"""Light at the telescope, as the images of one band need it.

Images are drawn at a few wavelengths, and spectra have lines. Every function here takes
a :class:`~optixstuff.light.Passband` and returns values at its nodes that stand for the
whole band: the sum over the nodes of value, response, weight and image is the integral
of spectrum, filter and image. The passband of an instrument is ``ready.passband`` of a
prepared exposure. A plain :class:`~optixstuff.light.BandRule` stands for an ideal
filter, and one that belongs to an instrument is refused.
"""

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
from optixstuff.light import BandRule, Lattice, Passband, as_passband
from optixstuff.spectral import Quadrature, Resolution

from ._tables import is_table
from .geometry import planet_geometry
from .scene import Scene
from .scene.star import _NodeStar, _times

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


def _resolve(scene, passband, times_s, tables=(), calibration=()):
    """Return a passband, its quadrature, and the operators that bring tables to it."""
    passband = as_passband(passband)
    require_float64("Scene light", scene, passband, times_s)
    if scene.requires_observer:
        raise ValueError("Field sources and galaxies need an observer")
    if scene.batch_shape or any(jnp.ndim(t) for t in times_s):
        raise ValueError("Map over systems or times")
    if not tables:
        rows = passband.nodes_nm[None], passband.weights_nm[None]
        return passband, Quadrature((passband.rule.band,), *rows), Resolution()
    with jax.ensure_compile_time_eval():
        quadrature = passband.quadrature()
        rules = (quadrature, *(Quadrature.build((b,)) for b in calibration))
        resolution = Resolution.build(rules, *tables)
    if passband.curve is not None:
        # A band that calibrates a disk is not seen through the instrument.
        operators = tuple(
            one.through(passband.curve)
            if one.layout_digest == quadrature.layout_digest
            else one
            for one in resolution.rules
        )
        resolution = eqx.tree_at(lambda r: r.rules, resolution, operators)
    return passband, quadrature, resolution


def _star_at_nodes(scene, passband, quadrature, resolution, times_d):
    """Return the unscaled light of the star at the nodes, shape (Q, T)."""
    star, dist_pc = scene.star, scene.dist_pc
    if is_table(star):
        return star._node_flux_density(
            quadrature, resolution, times_d, dist_pc=dist_pc
        )[0]

    def flux(wavelength_nm):
        light = star._photon_flux_density(
            wavelength_nm[..., None], times_d, dist_pc=dist_pc
        )
        return jnp.broadcast_to(light, (*wavelength_nm.shape, times_d.size))

    return passband.moments(flux)


def sources(scene: Scene, passband: Passband | BandRule, start_s, stop_s) -> Sources:
    """Mean flux and band photon centroid over seconds from the scene epoch.

    Five Gauss times share one orbital solve. A dark planet gets the plain
    time mean. Zero duration gives an instantaneous read. Split the window
    to resolve motion blur, whose size follows from ends_arcsec, and keep
    rotation below one sidereal turn per window. Five samples can miss
    faster variations in brightness. The caller chooses shorter windows as
    needed.

    The flux at a node is that of the whole spectrum behind the filter, brought there
    (:meth:`~optixstuff.light.Passband.moments`), and with any nodes the light of the
    band is exact. A spectrum with much of its light in one line can be negative at
    some nodes. The image of such a star is right near it and wrong far out, and
    ``passband.held_lod`` of its spectrum says from where on.

    Args:
        scene: The scene, of one system.
        passband: ``ready.passband`` of an exposure, or a rule for an ideal filter. A
            table needs one from ``BandRule.from_band``. For a coarse rule, use
            ``coarse.condense(result.flux, axis=1)`` on the result for the full one.
        start_s: Start of the window in seconds from the scene epoch.
        stop_s: End of the window.
    """
    tables = tuple(r.table for r in scene.spectral_reads() if r.path != "local_zodi")
    times = start_s, stop_s
    passband, quadrature, resolution = _resolve(scene, passband, times, tables)
    duration = eqx.error_if(
        jnp.asarray(stop_s - start_s), stop_s < start_s, "Reversed source window"
    )
    points, weights = leggauss(5)
    times_s = start_s + duration * jnp.asarray((points + 1) / 2)
    mean = jnp.asarray(weights / 2)
    geometry = planet_geometry(scene, times_s)
    star = _star_at_nodes(scene, passband, quadrature, resolution, geometry.time_d)
    star = scene.star.flux_scale * star
    flux = scene._node_planets(quadrature, resolution, geometry, star[None])[0]
    counted = passband.weights_nm * passband.response
    light = jnp.einsum("q,qkt->kt", counted, flux) * mean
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
        jnp.vstack((star @ mean, (flux @ mean).T)),
        jnp.concatenate(
            (jnp.zeros((1, 2, 2)), jnp.where(scene.valid[:, None, None], ends, 0))
        ),
    )


def lattice_flux(
    scene: Scene,
    passband: Passband | BandRule,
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
    reduce each cube in the body. ``passband`` is as for :func:`sources`.
    """
    if pointing.roll_stop_deg is not None:
        raise ValueError("The roll changes: take the pointing at one instant")
    times = time_s, pointing.roll_deg
    if scene.disk is None:
        passband, *_ = _resolve(scene, passband, times)
        return jnp.zeros((passband.nodes_nm.size, *lattice.grid.shape))
    passband, disk, star = _lit_disk(scene, passband, times)
    return disk.light_on_lattice(
        passband.nodes_nm,
        time_s / d2s,
        lattice,
        _cells_in_room(lattice),
        pointing,
        star=star,
        dist_pc=scene.dist_pc,
        inclination_deg=scene.midplane_inc_deg,
        position_angle_deg=scene.midplane_position_angle_deg,
        magnification=magnification,
    )


def disk_radiance(
    scene: Scene, passband: Passband | BandRule, time_s, offset_arcsec
) -> Array:
    """Return the disk's photons/s/m^2/nm/sr toward one place at the nodes, (Q,).

    It is the light that :func:`lattice_flux` puts on a lattice, before a telescope.

    Args:
        scene: The scene, of one system.
        passband: As for :func:`sources`.
        time_s: Time in seconds from the scene epoch.
        offset_arcsec: Place (east, north) of the star, shape (2,).
    """
    if scene.disk is None:
        passband, *_ = _resolve(scene, passband, (time_s,))
        return jnp.zeros(passband.nodes_nm.shape)
    passband, disk, star = _lit_disk(scene, passband, (time_s,))
    return disk.photon_radiance_at(
        passband.nodes_nm,
        time_s / d2s,
        *offset_arcsec,
        star=star,
        dist_pc=scene.dist_pc,
        inclination_deg=scene.midplane_inc_deg,
        position_angle_deg=scene.midplane_position_angle_deg,
    )


def _lit_disk(scene, passband, times_s):
    """Return the passband, the calibrated disk, and the star as the disk scatters it.

    The star holds its light at the nodes. A disk with a color of its own asks it for
    the product of the two, which is integrated as one spectrum.
    """
    star, dist_pc, time_d = scene.star, scene.dist_pc, times_s[0] / d2s
    tables = (star,) if is_table(star) else ()
    bands = scene.calibration_bands()
    passband, quadrature, resolution = _resolve(
        scene, passband, times_s, tables, bands if tables else ()
    )

    def product(share, breaks_nm, degree):
        def light(wavelength_nm):
            flux = star._photon_flux_density(wavelength_nm, time_d, dist_pc=dist_pc)
            return _times(share(wavelength_nm), flux)

        breaks_nm = np.append(breaks_nm, star.spectral_breaks_nm())
        rough = tables and degree is not None
        degree = degree + star.spectral_degree if rough else None
        return passband.moments(light, breaks_nm, degree)

    time_d = jnp.asarray(time_d)
    values = _star_at_nodes(scene, passband, quadrature, resolution, time_d[None])
    lit = _NodeStar(
        values[:, 0],
        star.angular_diameter_arcsec(dist_pc),
        getattr(star, "luminosity_Lsun", None),
        star.flux_scale,
        scene._calibration(resolution, bands, dist_pc),
        bands,
        product,
    )
    # A star at nodes has no knots: calibrate once against the scene's full star.
    disk = scene.disk.calibrated_against(star=lit, weight_star=star, dist_pc=dist_pc)
    return passband, disk, lit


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


def background(scene: Scene, passband: Passband | BandRule, time_s) -> Array:
    """Return the local zodiacal radiance at the nodes at the given date, shape (Q,).

    In photons/s/m^2/nm/sr, for the whole spectrum behind the filter. ``passband`` is as
    for :func:`sources`.
    """
    passband, *_ = _resolve(scene, passband, (time_s,))
    zodi = scene.local_zodi
    if zodi is None:
        return jnp.zeros(passband.nodes_nm.shape)
    table = is_table(zodi)
    return passband.moments(
        lambda nm: zodi.photon_radiance(nm, scene.sky_frame, time_s / d2s),
        zodi.knots if table else zodi.spectral_breaks_nm(),
        zodi.spectral_degree if table else None,
    )
