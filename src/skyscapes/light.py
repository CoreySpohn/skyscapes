"""Light at the telescope before throughput or band weights."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import d2s
from hwoutils.leaves import is_concrete
from hwoutils.precision import require_float64
from jax import Array
from numpy.polynomial.legendre import leggauss
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule
from optixstuff.spectral import Quadrature, Resolution, gauss_legendre_cells

from ._tables import is_table
from .disk._cells import integrate_disk
from .geometry import planet_geometry
from .scene import Scene
from .scene.star import _NodeStar


class Sources(eqx.Module):
    """Window means for a star and its planet slots, star first.

    The axes are source S and wavelength Q. Offsets are (S, 2) east and
    north of the star. Diameters are (S,) in arcsec, zero for points.
    Flux is (S, Q) in photons/s/m^2/nm. Skip absent slots before combining
    optical status, even though their flux and coordinates are zero.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    present: Array
    offset_arcsec: Array
    diameter_arcsec: Array
    flux: Array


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
    if not is_concrete(rule):
        raise ValueError("Close over a fixed BandRule for a tabulated spectrum")

    # A Gauss piece has equal first and last weights. Its weights sum to
    # its width. Verify the entire piece before using its local polynomials.
    x, w = np.asarray(nodes), np.asarray(weights)
    edges = band.low_nm + np.cumsum(w)
    edges[-1] = band.high_nm
    tol = 32 * np.spacing(band.high_nm)
    pieces = []
    start, lo = 0, band.low_nm
    while start < x.size:
        for stop in range(start + 1, x.size + 1):
            if w[stop - 1] != w[start] or w[start] <= 0:
                continue
            hi = edges[stop - 1]
            points, mass = gauss_legendre_cells((lo, hi), stop - start)
            if np.all(np.abs(points - x[start:stop]) <= tol) and np.all(
                np.abs(mass - w[start:stop]) <= tol
            ):
                pieces.append((lo, hi, stop - start))
                start, lo = stop, hi
                break
        else:
            raise ValueError("A table needs Gauss pieces from BandRule.from_band")

    with jax.ensure_compile_time_eval():
        quad = Quadrature((band,), nodes[None], weights[None], (pieces,))
        rules = (quad, *(Quadrature.build((b,)) for b in calibration))
        return quad, Resolution.build(rules, *tables)


def sources(scene: Scene, rule: BandRule, start_s, stop_s) -> Sources:
    """Mean flux and band photon centroid over seconds from the scene epoch.

    Five Gauss times share one orbital solve. A dark planet gets the plain
    time mean. Zero duration gives an instantaneous read. Split the window
    to resolve motion blur. For tables close over a fixed BandRule.from_band
    so the host can integrate each spectrum against the response polynomial.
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
    return Sources(
        ("star", *(f"planet[{i}]" for i in range(scene.n_planets))),
        jnp.concatenate((jnp.ones(1, bool), scene.valid)),
        jnp.vstack((jnp.zeros(2), jnp.where(scene.valid[:, None], center, 0))),
        jnp.concatenate(
            (diameter[None], jnp.zeros_like(scene.valid, dtype=diameter.dtype))
        ),
        jnp.vstack((scale * (star[0] @ mean), (flux @ mean).T)),
    )


def cell_flux(
    scene: Scene, rule: BandRule, time_s, cells: PixelGrid, roll_deg
) -> Array:
    """Integrate disk photons/s/m^2/nm on detector cells, shape (Q, ny, nx).

    Roll is the angle of +y from north through east. East is left at zero
    roll. For large surveys map with lax.map and reduce each cube in the body.
    """
    if cells.unit != "arcsec" or cells.orientation is not None:
        raise ValueError("Use a detector grid in arcsec without a sky orientation")
    star = scene.star
    tables = (star,) if scene.disk is not None and is_table(star) else ()
    bands = scene.calibration_bands() if tables else ()
    quad, resolution = _resolve(scene, rule, (time_s, roll_deg), tables, bands)
    time_d = time_s / d2s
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
    return integrate_disk(scene, rule.nodes_nm, time_d, cells, roll_deg, star)


def background(scene: Scene, rule: BandRule, time_s) -> Array:
    """Local zodiacal radiance (Q,) in photons/s/m^2/nm/sr at the given date."""
    zodi = scene.local_zodi
    tables = (zodi,) if is_table(zodi) else ()
    quad, resolution = _resolve(scene, rule, (time_s,), tables)
    if zodi is None:
        return jnp.zeros_like(rule.nodes_nm)
    return zodi.node_radiance(quad, resolution, scene.sky_frame, time_s / d2s)[0]
