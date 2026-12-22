"""Integrals of disk radiance in detector coordinates."""

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.constants import arcsec2rad
from hwoutils.conversions import au_to_arcsec
from numpy.polynomial.legendre import leggauss
from optixstuff.grids import SkyOrientation

from ._los import safe_sqrt
from .ayo_exozodi import AYOExozodi
from .composite import CompositeDisk


def _edge(x, y, dx, dy, radius):
    """Flux of log(r/R) * (x,y)/r^2 outside the hole, along directed edges.

    Its divergence is 1/r^2 outside and zero inside. In coordinates along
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


def integrate_disk(system, nodes, time_d, cells, roll_deg, inner_radius_AU):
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
                roll_deg,
                inner_radius_AU,
            )
            for component in disk.components
        )

    ny, nx = cells.shape
    if isinstance(disk, AYOExozodi):
        limb = system.star.angular_diameter_arcsec(system.dist_pc) / 2
        radius = limb
        if inner_radius_AU is not None:
            radius = jnp.maximum(limb, au_to_arcsec(inner_radius_AU, system.dist_pc))
        radius = eqx.error_if(
            radius,
            ~jnp.isfinite(radius) | (radius <= 0),
            "AYO inverse-square disk needs a positive inner radius or stellar limb",
        )
        row, col = jnp.indices((ny + 1, nx + 1))
        x, y = cells.pixel_to_unit(col - 0.5, row - 0.5)
        (a, b), (c, d) = cells.basis
        horizontal = _edge(x[:, :-1], y[:, :-1], a, c, radius)
        vertical = _edge(x[:-1], y[:-1], b, d, radius)
        total = jnp.diff(vertical, axis=1) - jnp.diff(horizontal, axis=0)
        area = jnp.sign(a * d - b * c) * total * arcsec2rad**2
        spectrum = system.photon_radiance_at(nodes, time_d, 1.0, 0.0)
        return spectrum[:, None, None] * area

    # Compare two tensor rules on each patch. Refine the largest absolute
    # discrepancies so that faint wings cannot consume the whole budget.
    # A fixed number of splits keeps the reverse pass and vmap rectangular.
    toward = SkyOrientation(roll_deg)
    low, high = 4, 8
    offsets, weights = [], []
    for order in (low, high):
        points, w = leggauss(order)
        offsets.append(jnp.stack(jnp.meshgrid(points, points)).reshape(2, -1) / 2)
        weights.append(jnp.outer(w, w).ravel() / 4)
    delta = jnp.concatenate(offsets, axis=1)

    def integrate(centers, side):
        @jax.checkpoint
        def read(center):
            x, y = cells.pixel_to_unit(*(center[:, None] + side * delta))
            east, north = toward.detector_to_sky(x, y)
            values = system.photon_radiance_at(nodes, time_d, east, north)
            coarse = values[:, : low**2] @ weights[0]
            fine = values[:, low**2 :] @ weights[1]
            return fine * side**2, jnp.max(jnp.abs(fine - coarse))

        return jax.lax.map(read, centers, batch_size=min(32, len(centers)))

    count = ny * nx
    budget = min(count, max(32, (count + 31) // 32))
    centers = jnp.indices(cells.shape, dtype=nodes.dtype)[::-1].reshape(2, -1).T
    flux, error = integrate(centers, 1.0)
    selected = jax.lax.top_k(error, budget)[1]
    quarter = jnp.array([[-1, -1], [1, -1], [-1, 1], [1, 1]]) / 4

    def split(_, carry):
        total, parent, pixels, previous, side = carry
        children = (parent[:, None, :] + quarter * side).reshape(-1, 2)
        values, error = integrate(children, side / 2)
        change = values.reshape(budget, 4, -1).sum(1) - previous
        total = total.at[pixels].add(change)
        keep = jax.lax.top_k(error, budget)[1]
        return total, children[keep], pixels[keep // 4], values[keep], side / 2

    initial = flux, centers[selected], selected, flux[selected], 1.0
    flux, *_ = jax.lax.fori_loop(0, 5, split, initial)
    return flux.T.reshape(nodes.size, ny, nx) * cells.cell_area("sr")
