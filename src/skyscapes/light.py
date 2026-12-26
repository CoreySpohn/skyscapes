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
from hwoutils.quadrature import gauss_legendre_rule
from jax import Array
from optixstuff.exposure import Pointing
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, Lattice, Passband, as_passband
from optixstuff.spectral import Quadrature, Resolution
from orbix.observatory import AbstractObserver

from ._on_sky import on_sky
from ._tables import is_table
from .geometry import planet_geometry
from .scene import Scene
from .scene.star import _NodeStar, _times

_CELLS_PER_WAVE = 8
"""Cells per shortest wave of the lattice, so 0.125 lambda/D: how finely a disk is
integrated before it is put on a lattice."""

_PLACES_AT_A_TIME = 4096
"""Places at which a disk is read together, to bound the memory."""


class Sources(eqx.Module):
    """Window means for a star, its planet slots and the stars behind it.

    The star comes first, then the planets, then the slots of
    ``Scene.field_sources``, named ``"field[0]"`` and so on.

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


def _star_at_nodes(star, dist_pc, passband, quadrature, resolution, times_d):
    """Return the unscaled light of a star at the nodes, shape (Q, T)."""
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


def _field_at_nodes(field, *rest):
    """Return the light of stacked sources behind the star, shape (F, Q, T)."""

    def one(spectrum):
        return spectrum.flux_scale * _star_at_nodes(spectrum, *rest)

    light = eqx.filter_vmap(one)(field.spectrum)
    return jnp.where(field.valid[:, None, None], light, 0.0)


def sources(
    scene: Scene,
    passband: Passband | BandRule,
    start_s,
    stop_s,
    observer: AbstractObserver | None = None,
) -> Sources:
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
        observer: Where the telescope is, ``ready.telescope.observer`` of an exposure.
            Only stars and galaxies behind the target need it: they shift against the
            target with the parallax.
    """
    tables = tuple(r.table for r in scene.spectral_reads() if r.path != "local_zodi")
    times = start_s, stop_s
    passband, quadrature, resolution = _resolve(scene, passband, times, tables)
    duration = eqx.error_if(
        jnp.asarray(stop_s - start_s), stop_s < start_s, "Reversed source window"
    )
    points, mean = gauss_legendre_rule(0, 1, 5)
    times_s = start_s + duration * points
    geometry = planet_geometry(scene, times_s)
    rest = scene.dist_pc, passband, quadrature, resolution, geometry.time_d
    star = scene.star.flux_scale * _star_at_nodes(scene.star, *rest)
    flux = scene._node_planets(quadrature, resolution, geometry, star[None])[0]
    names = [f"planet[{i}]" for i in range(scene.n_planets)]
    offset_arcsec, valid = geometry.offset_arcsec, scene.valid
    if (field := scene.field_sources) is not None:
        names += [f"field[{i}]" for i in range(field.capacity)]
        light = jnp.moveaxis(_field_at_nodes(field, *rest), 0, 1)
        flux = jnp.concatenate((flux, light), axis=1)
        tracks = scene._field_tracks(field, geometry.time_d, observer)
        offset_arcsec = jnp.concatenate((offset_arcsec, tracks))
        valid = jnp.concatenate((valid, field.valid))
    counted = passband.weights_nm * passband.response
    light = jnp.einsum("q,qkt->kt", counted, flux) * mean
    total = light.sum(axis=-1, keepdims=True)
    fraction = jnp.where(total == 0, mean, light / jnp.where(total == 0, 1, total))
    center = jnp.einsum("kta,kt->ka", offset_arcsec, fraction)
    diameter = scene.star.angular_diameter_arcsec(scene.dist_pc)
    # The polynomial through the five samples, read at the edges of the window.
    to_ends = np.vander([-0.5, 0.5], 5) @ np.linalg.inv(np.vander(points - 0.5, 5))
    ends = jnp.einsum("et,kta->kea", to_ends, offset_arcsec)
    ends = jnp.where(valid[:, None, None], ends, 0)
    return Sources(
        ("star", *names),
        jnp.concatenate((jnp.ones(1, bool), valid)),
        jnp.vstack((jnp.zeros(2), jnp.where(valid[:, None], center, 0))),
        jnp.concatenate((diameter[None], jnp.zeros_like(valid, dtype=diameter.dtype))),
        jnp.vstack((star @ mean, (flux @ mean).T)),
        jnp.concatenate((jnp.zeros((1, 2, 2)), ends)),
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

    Against cells a quarter as wide, a point of a smooth ring is right to 1e-4 of the
    brightest one. Beside a sharp edge, and beside the star in dust that rises up to it,
    it is wrong by up to 1e-2.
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


def galaxy_flux(
    scene: Scene,
    passband: Passband | BandRule,
    time_s,
    lattice: Lattice,
    pointing: Pointing,
    magnification=None,
    observer: AbstractObserver | None = None,
) -> Array:
    """Return the galaxies' photons/s/m^2/nm on the points of a lattice, (Q, ny, nx).

    What :func:`lattice_flux` does for the disk, for ``Scene.field_galaxies``, each at
    its place at this time (:meth:`~skyscapes.scene.FieldGalaxies.light_on_lattice`
    says how well). ``observer`` is as for :func:`sources`, the rest as there.
    """
    if pointing.roll_stop_deg is not None:
        raise ValueError("The roll changes: take the pointing at one instant")
    galaxies, times = scene.field_galaxies, (time_s, pointing.roll_deg)
    if galaxies is None:
        passband, *_ = _resolve(scene, passband, times)
        return jnp.zeros((passband.nodes_nm.size, *lattice.grid.shape))
    return galaxies.light_on_lattice(
        *_galaxies(scene, passband, times, observer),
        lattice,
        _cells_in_room(lattice),
        pointing,
        magnification,
    )


def even_flux(lattice: Lattice) -> Array:
    """Return the light of an even sky on the points of a lattice, (ny, nx).

    The sky has one photon/s/m^2/nm/sr on the axes of the lattice, and ends with its
    room as that of :func:`lattice_flux` does. What an optic makes of it, taken from
    its image of a sky without an end, is what comes from beyond the room.
    """
    cells = _cells_in_room(lattice)
    return lattice.deposit_cells(jnp.full(cells.shape, cells.cell_area("sr")), cells)


def disk_brightness(
    scene: Scene,
    passband: Passband | BandRule,
    time_s,
    places_arcsec,
    pointing: Pointing,
    magnification=None,
) -> Array:
    """Return the disk's photons/s/m^2/nm/sr at places on the axes of an optic, (Q, M).

    It is what :func:`lattice_flux` puts on a lattice, per solid angle on these axes.

    Args:
        scene: The scene.
        passband: As for :func:`sources`.
        time_s: Time in seconds from the scene epoch.
        places_arcsec: Places (x, y) from the optical axis, two arrays of M numbers.
        pointing: As for :func:`lattice_flux`.
        magnification: As for :func:`lattice_flux`.
    """
    times = time_s, pointing.roll_deg
    if scene.disk is None:
        passband, *_ = _resolve(scene, passband, times)
        return jnp.zeros((passband.nodes_nm.size, *jnp.shape(places_arcsec[0])))
    passband, disk, star = _lit_disk(scene, passband, times)

    def at(place):
        return disk.photon_radiance_at(
            passband.nodes_nm,
            time_s / d2s,
            *place,
            star=star,
            dist_pc=scene.dist_pc,
            inclination_deg=scene.midplane_inc_deg,
            position_angle_deg=scene.midplane_position_angle_deg,
        )

    places = on_sky(*places_arcsec, pointing, magnification)
    radiance = jax.lax.map(at, places, batch_size=_PLACES_AT_A_TIME).T
    return radiance if magnification is None else radiance / magnification**2


def galaxy_brightness(
    scene: Scene,
    passband: Passband | BandRule,
    time_s,
    places_arcsec,
    pointing: Pointing,
    magnification=None,
    observer: AbstractObserver | None = None,
) -> Array:
    """Return the galaxies' photons/s/m^2/nm/sr at places on the axes of an optic.

    What :func:`disk_brightness` does for the disk, with ``observer`` as for
    :func:`sources`. The core of a galaxy can be far narrower than the places are apart.
    """
    galaxies, times = scene.field_galaxies, (time_s, pointing.roll_deg)
    if galaxies is None:
        passband, *_ = _resolve(scene, passband, times)
        return jnp.zeros((passband.nodes_nm.size, *jnp.shape(places_arcsec[0])))
    flux, centers = _galaxies(scene, passband, times, observer)
    east, north = on_sky(*places_arcsec, pointing, magnification)
    density = galaxies.surface_density(east, north, *centers.T)
    radiance = flux.T @ density
    return radiance if magnification is None else radiance / magnification**2


def _galaxies(scene, passband, times_s, observer):
    """Return the light of each galaxy at the nodes, (G, Q), and its center, (G, 2)."""
    galaxies = scene.field_galaxies
    tables = (galaxies.spectrum,) if is_table(galaxies.spectrum) else ()
    rest = _resolve(scene, passband, times_s, tables)
    time_d = jnp.asarray(times_s[0] / d2s)[None]
    flux = _field_at_nodes(galaxies, scene.dist_pc, *rest, time_d)[..., 0]
    return flux, scene._field_tracks(galaxies, time_d, observer)[:, 0]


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
    rest = passband, quadrature, resolution, time_d[None]
    values = _star_at_nodes(star, dist_pc, *rest)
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
