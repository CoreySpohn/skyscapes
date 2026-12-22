"""Integrals of disk radiance in detector coordinates."""

from math import ceil

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.constants import arcsec2rad
from numpy.polynomial.legendre import leggauss
from optixstuff.exposure import Pointing
from optixstuff.grids import PixelGrid, SkyOrientation

from ._los import safe_sqrt
from .ayo_exozodi import AYOExozodi
from .composite import CompositeDisk


def _edge(x, y, dx, dy, radius):
    """Outside the hole, div(log(r/R) * (x, y) / r^2) = 1/r^2.

    Inside the hole the field is zero. In coordinates along
    the edge the integral is h log(r/R) du / r^2, h the signed distance to
    its line. Integrate from the circle crossing to each endpoint. A sinh
    substitution resolves close approaches even on very large cells.
    """
    length = jnp.hypot(dx, dy)
    h = (x * dy - y * dx) / length
    along = (x * dx + y * dy) / length
    scale = jnp.maximum(jnp.abs(h), radius)
    crossing = safe_sqrt(radius**2 - h**2)
    lower = jnp.arcsinh(crossing / scale)
    points, weights = leggauss(24)

    def primitive(endpoint):
        upper = jnp.arcsinh(jnp.abs(endpoint) / scale)
        width = jnp.maximum(upper - lower, 0)
        t = lower[..., None] + width[..., None] * jnp.asarray((points + 1) / 2)
        r2 = h[..., None] ** 2 + (scale[..., None] * jnp.sinh(t)) ** 2
        value = jnp.log(r2 / radius**2) * jnp.cosh(t) / r2
        return jnp.sign(endpoint) * width * (value @ jnp.asarray(weights / 4))

    return h * scale * (primitive(along + length) - primitive(along))


def integrate_disk(system, nodes, time_d, cells: PixelGrid, pointing: Pointing, star):
    """Sum disk components in photons/s/m^2/nm, sharing each cell boundary."""
    disk = system.disk
    if disk is None:
        return jnp.zeros((nodes.size, *cells.shape), dtype=nodes.dtype)
    if isinstance(disk, CompositeDisk):
        return disk.flux_scale * sum(
            integrate_disk(
                eqx.tree_at(lambda s: s.disk, system, component),
                nodes,
                time_d,
                cells,
                pointing,
                star,
            )
            for component in disk.components
        )

    ny, nx = cells.shape
    aim = pointing.offset_xy_arcsec

    def from_star(column, row):
        """Detector coordinates relative to the star, wherever it is pointed."""
        x, y = cells.pixel_to_unit(column, row)
        return (x, y) if aim is None else (x - aim[0], y - aim[1])

    if isinstance(disk, AYOExozodi):
        radius = disk._edge_arcsec(star, system.dist_pc)
        radius = eqx.error_if(
            radius,
            ~jnp.isfinite(radius) | (radius <= 0),
            "AYO inverse-square disk needs a positive inner radius or stellar limb",
        )
        row, col = jnp.indices((ny + 1, nx + 1))
        x, y = from_star(col - 0.5, row - 0.5)
        (a, b), (c, d) = cells.basis
        horizontal = _edge(x[:, :-1], y[:, :-1], a, c, radius)
        vertical = _edge(x[:-1], y[:-1], b, d, radius)
        total = jnp.diff(vertical, axis=1) - jnp.diff(horizontal, axis=0)
        area = jnp.sign(a * d - b * c) * total * arcsec2rad**2
        spectrum = disk._coefficient(nodes, time_d, star, system.dist_pc)
        return disk.flux_scale * spectrum[:, None, None] * area

    toward = SkyOrientation(pointing.roll_deg)
    count = ny * nx
    centers = jnp.indices(cells.shape, dtype=nodes.dtype)[::-1].reshape(2, -1).T

    def tensor(parts, order):
        points, weights = leggauss(order)
        bins = jnp.arange(parts)[:, None]
        offsets = ((bins + (points + 1) / 2) / parts - 0.5).ravel()
        w = jnp.tile(weights / (2 * parts), parts)
        delta = jnp.stack(jnp.meshgrid(offsets, offsets)).reshape(2, -1)
        return delta, jnp.outer(w, w).ravel()

    def read(center, delta):
        x, y = from_star(*(center[:, None] + delta))
        east, north = toward.detector_to_sky(x, y)
        return system.photon_radiance_at(nodes, time_d, east, north, star=star)

    low, w3 = tensor(1, 3)
    high, w4 = tensor(1, 4)
    delta = jnp.concatenate((low, high), axis=1)

    @jax.checkpoint
    def compare(center):
        values = read(center, delta)
        coarse = values[:, :9] @ w3
        flux = values[:, 9:] @ w4
        return flux, jnp.max(jnp.abs(flux - coarse))

    # Refine the worst eighth, with enough slots for a ring on a small grid.
    # Keep a fixed fine grid within a call. A coarse field needs more
    # subdivisions per cell to resolve the same angular structure.
    parts = min(24, max(4, ceil(128 / max(nx, ny))))
    fine, weights = tensor(parts, 4)
    batch = max(1, 4096 // weights.size)

    @jax.checkpoint
    def refine(center):
        return read(center, fine) @ weights

    budget = max(128, (count + 7) // 8)
    if count <= budget:
        flux = jax.lax.map(refine, centers, batch_size=min(count, batch))
    else:
        flux, error = jax.lax.map(compare, centers, batch_size=64)
        ranked, indices = jax.lax.top_k(error, budget + 1)
        selected = indices[:-1]
        refined = jax.lax.map(refine, centers[selected], batch_size=batch)
        # At a tie with the first omitted cell the correction and its
        # slope vanish. Above twice the cutoff use the full correction.
        cut = ranked[-1]
        width = jnp.maximum(cut, jnp.finfo(error.dtype).eps * jnp.max(jnp.abs(flux)))
        t = jnp.clip((ranked[:-1] - cut) / jnp.where(width > 0, width, 1), 0, 1)
        blend = t * t * (3 - 2 * t)
        flux = flux.at[selected].add(blend[:, None] * (refined - flux[selected]))
    return flux.T.reshape(nodes.size, ny, nx) * cells.cell_area("sr")
