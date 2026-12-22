"""Static knots and band-rule lookups for tabulated source spectra.

A tabulated spectrum holds its knots as a static ``optixstuff.spectral.Knots``
(immutable float64 host data, hashed by its digest), never as a leaf, so the
operator that integrates it on a band rule can be found inside a traced
program (``optixstuff.spectral.Resolution``) and no fit can move a knot. A
planet whose spectrum is tabulated is integrated as the product of its own
table and the host star's, on the union of the two sets of knots;
:class:`ProductTable` names that product to ``Resolution.build``, and
``Resolution.product_rule`` finds its operator again from the two static digests.
"""

from __future__ import annotations

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import wavenumber_cm_to_nm
from hwoutils.leaves import HostGrid
from hwoutils.precision import like
from hwoutils.provenance import stamp_tree
from optixstuff.spectral import (
    Knots,
    ProductEdges,
    ProductKey,
    SpectralTable,
    same_wavelength,
)

SMOOTH_DEGREE = 3
"""Degree declared for a smooth, non-polynomial factor between two knots.

The operator places ``ceil((order + degree) / 2)`` Gauss points on every cell
between knots. A smooth factor (a Planck spectrum, a phase-free gray albedo) is
not a polynomial; counting it as a cubic puts enough points on cells as narrow
as a tabulated grid's for its error to sit at round-off.
"""


def checked_wavelength(wave, knots: Knots, source: str):
    """Reject a query outside the static wavelength grid, including under jit.

    A query within the wavelength tolerance of an end is at that end, as a band
    edge is in ``Reduction.build``, and is moved onto it.

    Args:
        wave: Query wavelengths in nm.
        knots: Static wavelength grid of the table.
        source: Name of the tabulated model.

    Returns:
        Query wavelengths in nm, inside the grid.
    """
    wave = jnp.asarray(wave)
    wave = wave.astype(jnp.result_type(wave, 1.0))
    low, high = float(knots.nm[0]), float(knots.nm[-1])
    below = (wave < low) & ~same_wavelength(wave, low, xp=jnp)
    above = (wave > high) & ~same_wavelength(wave, high, xp=jnp)
    wave = eqx.error_if(
        wave,
        jnp.any(below | above),
        f"{source} cannot extrapolate. Use wavelengths from {low:g} to {high:g} nm.",
    )
    # The move onto an end is a constant, so the table's slope there is kept.
    return wave + jax.lax.stop_gradient(
        jnp.clip(wave, like(low, wave), like(high, wave)) - wave
    )


# Keyed by the grid's digest; an entry is one knot array, about 14 MB per grid at
# R = 1e6, so 32 entries hold about 450 MB in the extreme case.
@functools.lru_cache(maxsize=32)
def knots_of(grid: HostGrid) -> Knots:
    """Knots of a static host grid in nm, cached on its digest.

    Args:
        grid: A wavelength grid [nm].

    Returns:
        The grid as ``Knots``; raises when it is not a valid knot grid.
    """
    return Knots(grid.values)


@functools.lru_cache(maxsize=32)
def wavenumber_knots(nu_grid: HostGrid) -> Knots:
    """Knots [nm] of a static wavenumber grid [cm^-1], sorted, cached.

    The wavenumber grid stays the exact float64 values the opacity engine was
    built on; the knots are its float64 conversion to nm, never the other way
    round (a round trip through nm is not bitwise ``nu``).

    Args:
        nu_grid: Wavenumber grid [cm^-1].

    Returns:
        The grid wavelengths [nm] as ``Knots``.
    """
    return Knots(np.sort(np.asarray(wavenumber_cm_to_nm(nu_grid.values))))


def is_table(source) -> bool:
    """Whether ``source`` is a tabulated spectrum with static knots.

    Args:
        source: A star, a local-zodi model or a physical model.

    Returns:
        True when ``source`` implements ``SpectralTable`` and has knots.
    """
    return (
        isinstance(source, SpectralTable) and getattr(source, "knots", None) is not None
    )


def product_key(model, star) -> ProductKey:
    """Identify the two live spectral factors without merging their grids.

    Args:
        model: A tabulated planetary physical model.
        star: Its host star.

    Returns:
        The factor digests and the combined degree between knots.
    """
    if is_table(star):
        digest, degree = star.knot_digest, star.spectral_degree
    else:
        digest, degree = "smooth", SMOOTH_DEGREE
    return ProductKey(model.knot_digest, digest, model.spectral_degree + degree)


@functools.lru_cache(maxsize=32)
def _product_grid(key: ProductKey, model: Knots, star: Knots | None):
    """Cache only static grid facts, including for manually merged resolutions."""
    edges = model.nm
    if star is not None:
        low = max(edges[0], star.nm[0])
        high = min(edges[-1], star.nm[-1])
        if low >= high or same_wavelength(low, high):
            raise ValueError("the planet and star tables share no wavelengths")
        merged = np.union1d(edges, star.nm)
        keep = ((merged >= low) | same_wavelength(merged, low)) & (
            (merged <= high) | same_wavelength(merged, high)
        )
        edges = merged[keep]
    knots = ProductEdges(edges)
    return knots, stamp_tree((key, knots), coverage="full")


class ProductTable(eqx.Module):
    """A tabulated planet spectrum times its host star, on the union of knots.

    Host only: built by ``Scene.spectral_reads`` and read by
    ``Resolution.build``. Its cell edges are the raw union of the planet's and
    the star's knots, restricted to the wavelengths both tables cover, with no
    tolerance merge: a star knot within the wavelength tolerance of a planet
    knot stays a distinct edge, so the product of the two interpolants is
    integrated exactly on every cell, and the operator applies the
    ``Reduction.build`` edge rule to it as to a single table. A smooth star
    adds no knots. The degree is the sum of the two. It holds no interpolant,
    so the operator is the ``"fine"`` kind: the planet flux is evaluated on the
    operator's fine grid and reduced, or the ``"identity"`` kind when every
    edge is a piece edge.

    Attributes:
        knots: The cell edges, static ``ProductEdges`` (not ``Knots``: edges
            closer than the tolerance are allowed).
        knot_digest: Digest of the two factors and the exact merged grid.
        product_key: Static lookup key for the two factors.
    """

    knots: ProductEdges = eqx.field(static=True)
    knot_digest: str = eqx.field(static=True)
    product_key: ProductKey = eqx.field(static=True)

    @property
    def spectral_degree(self) -> int:
        """Combined polynomial degree between two consecutive knots."""
        return self.product_key.degree

    def __init__(self, model, star):
        """Take the union of the knots of a tabulated model and its host star.

        Args:
            model: A physical model that declares knots.
            star: The host star.
        """
        self.product_key = product_key(model, star)
        self.knots, self.knot_digest = _product_grid(
            self.product_key, model.knots, star.knots if is_table(star) else None
        )

    def spectral_breaks_nm(self) -> np.ndarray:
        """Return the cell edges [nm].

        Returns:
            Strictly increasing wavelengths in nm.
        """
        return self.knots.values
