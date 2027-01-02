"""Reads, static knots and band-rule lookups for tabulated source spectra.

A table says what its numbers are. ``held="linear"``: points of a curve, one at
each wavelength, with a straight line between two of them. ``held="bins"``:
means over bins, each a mean over wavelength of the tabulated quantity in the
unit of the table; the wavelengths are then the edges of the bins, one more than
the numbers, and the table holds its number across each bin.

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
from typing import TypeGuard

import equinox as eqx
import interpax
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import nm_to_wavenumber_cm, wavenumber_cm_to_nm
from hwoutils.interpolation import interp_linear
from hwoutils.leaves import HostGrid, require_range
from hwoutils.numerics import round_up, split_host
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


HELD = (
    'held="linear" says the numbers are points of a curve, one at each '
    'wavelength, and held="bins" says they are means over bins, whose '
    "wavelengths are then the edges, one more than the numbers."
)


def check_held(held, n_wavelengths: int, n_rows: int, source: str) -> None:
    """Refuse a table that does not say what its numbers are, or does not fit it.

    Args:
        held: ``"linear"`` or ``"bins"``.
        n_wavelengths: Number of wavelengths of the table.
        n_rows: Number of values along its wavelength axis.
        source: Name of the tabulated model.

    Raises:
        TypeError: If ``held`` was not given.
        ValueError: If ``held`` is another word, or the number of rows does not
            fit it.
    """
    if held is None:
        raise TypeError(f"{source} needs held: {HELD}")
    if held not in ("linear", "bins"):
        raise ValueError(f"{source} got held={held!r}: {HELD}")
    bins = held == "bins"
    wanted = n_wavelengths - 1 if bins else n_wavelengths
    if n_rows != wanted:
        what = "edges of its bins" if bins else "points of its curve"
        raise ValueError(
            f'{source} with held="{held}" takes its {n_wavelengths} wavelengths as '
            f"the {what}, so it needs {wanted} rows along wavelength, not {n_rows}"
        )


def check_contrasts(cube, held, n_wavelengths: int, n_last: int, source: str) -> None:
    """Refuse a cube of contrasts that does not fit its two grids.

    Args:
        cube: Contrasts, shape ``(K, W, L)``.
        held: ``"linear"`` or ``"bins"``.
        n_wavelengths: Number of wavelengths of the table.
        n_last: Number of phases or times, ``L``.
        source: Name of the tabulated model.

    Raises:
        TypeError: If ``held`` was not given.
        ValueError: If the shape does not fit, or a contrast is negative or not
            finite.
    """
    source = f"{source} contrast_grid"
    if cube.ndim != 3 or cube.shape[2] != n_last:
        raise ValueError(
            f"{source} must have the shape (planets, wavelengths, {n_last}), "
            f"not {cube.shape}"
        )
    check_held(held, n_wavelengths, cube.shape[1], source)
    require_range(source, cube, 0.0)


def bin_middles(edges_nm) -> np.ndarray:
    """Middle of each bin [nm], where a mean in Jy is turned into photons.

    Args:
        edges_nm: Edges of the bins [nm].

    Returns:
        The middles, one fewer than the edges.
    """
    edges_nm = np.asarray(edges_nm, dtype=np.float64)
    return (edges_nm[1:] + edges_nm[:-1]) / 2


def midpoint_edges(centers_nm) -> np.ndarray:
    """Edges [nm] of bins centred on a grid, halfway between neighbors.

    The two end edges lie as far outside the end centres as the neighboring edge
    lies inside them.

    Args:
        centers_nm: Increasing bin centres [nm], at least two.

    Returns:
        The edges, one more than the centres.
    """
    centers = np.asarray(centers_nm, dtype=np.float64)
    middle = (centers[1:] + centers[:-1]) / 2
    return np.concatenate(
        ([2 * centers[0] - middle[0]], middle, [2 * centers[-1] - middle[-1]])
    )


def _points(wavelength_nm, knots, values):
    """Straight lines between the points of a 1D table, NaN outside."""
    return interp_linear(wavelength_nm, knots, values, left=jnp.nan, right=jnp.nan)


def read_table(held, knots, values, wavelength_nm, at=None, at_knots=None, points=None):
    """Read a tabulated spectrum, in the dtypes the caller has set.

    Args:
        held: ``"linear"`` or ``"bins"``, static.
        knots: Wavelengths of the table [nm]: the points of a curve, or the
            edges of its bins.
        values: One row per point or bin along the first axis, and a second axis
            over ``at_knots`` when ``at`` is given. Rows of a bin table beyond
            the last bin are never read.
        wavelength_nm: Query wavelengths [nm].
        at: Second coordinate of each query (a time, a phase angle), read with
            straight lines between ``at_knots``; broadcast with the wavelengths.
        at_knots: Grid of the second coordinate.
        points: Another 1D reader of a curve's points,
            ``f(wavelength_nm, knots, values)``, such as ``interp_linear``, which
            holds the end values outside.

    Returns:
        Values in the shape of the broadcast queries, NaN outside the table.
    """
    if at is None:
        if held == "linear":
            return (points or _points)(wavelength_nm, knots, values)
    else:
        wave, at = jnp.broadcast_arrays(wavelength_nm, at)
        outside = jnp.asarray(jnp.nan, dtype=wave.dtype)
        if held == "linear":
            return interpax.interp2d(
                wave.reshape(-1),
                at.reshape(-1),
                knots,
                at_knots,
                values,
                method="linear",
                extrap=outside,
            ).reshape(wave.shape)
        wavelength_nm = wave
    bin_of = jnp.searchsorted(knots, wavelength_nm, side="right") - 1
    inside = (wavelength_nm >= knots[0]) & (wavelength_nm <= knots[-1])
    # The last edge belongs to the last bin.
    rows = values[jnp.clip(bin_of, 0, knots.shape[0] - 2)]
    if at is not None:
        flat = jax.vmap(
            lambda row, x: interpax.interp1d(
                x, at_knots, row, method="linear", extrap=jnp.nan
            )
        )(rows.reshape(-1, rows.shape[-1]), at.reshape(-1))
        rows = flat.reshape(wave.shape)
    return jnp.where(inside, rows, jnp.nan)


_OUTSIDE = "{source} cannot extrapolate. Use wavelengths from {low:g} to {high:g} nm."


def covered_wavelength(wave, nu_grid: HostGrid, source: str):
    """Refuse wavelengths beside a spectrum on a wavenumber grid, and return the rest.

    A host query stays there, where it is read exactly. A single point has no ends.

    Args:
        wave: Query wavelengths in nm.
        nu_grid: Wavenumber grid [cm^-1] of the spectrum.
        source: Name of the model.

    Returns:
        Query wavelengths in nm, inside the grid to rounding.
    """
    ends = wavenumber_cm_to_nm(nu_grid.values[[0, -1]])
    if len(nu_grid) == 1:
        return wave
    low, high = np.sort(ends)
    if isinstance(wave, jax.Array):
        return checked_wavelength(wave, Knots(np.array([low, high])), source)
    host = np.asarray(wave, dtype=float)
    beside = (host < low) & ~same_wavelength(host, low)
    beside |= (host > high) & ~same_wavelength(host, high)
    if np.any(beside):
        raise ValueError(_OUTSIDE.format(source=source, low=low, high=high))
    return wave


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
        _OUTSIDE.format(source=source, low=low, high=high),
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


def _wavenumber_cell(nu_grid, wavelength_nm, dtype):
    """Return right cell indices, widths and offsets at the working precision."""
    n = len(nu_grid)
    host_knots = not isinstance(nu_grid, jax.Array)
    host_query = not isinstance(wavelength_nm, jax.Array)
    if host_knots and host_query:
        knots = np.asarray(nu_grid, dtype=np.float64)
        wave = np.asarray(wavelength_nm, dtype=np.float64).reshape(-1)
        with np.errstate(divide="ignore"):
            target = nm_to_wavenumber_cm(wave)
        right = np.clip(np.searchsorted(knots, target, side="right"), 1, n - 1)
        return (
            jnp.asarray(right, dtype=jnp.int32),
            jnp.asarray(knots[right] - knots[right - 1], dtype=dtype),
            jnp.asarray(target - knots[right - 1], dtype=dtype),
        )

    wave = jnp.asarray(wavelength_nm, dtype=dtype).reshape(-1)
    target = nm_to_wavenumber_cm(wave)
    if host_knots and np.dtype(dtype).itemsize < np.dtype(np.float64).itemsize:
        knots = np.asarray(nu_grid, dtype=np.float64)
        wave_knots = wavenumber_cm_to_nm(knots)
        high, low = split_host(wave_knots, dtype)
        # Floor each threshold so a working-width wavelength compares to the
        # exact host knot even when multiple knots round to the same value.
        floor = -round_up(-wave_knots, dtype)
        right = n - jnp.searchsorted(jnp.asarray(floor[::-1]), wave, side="left")
        right = jnp.clip(jnp.where(wave < 0, 1, right), 1, n - 1)
        left = right - 1
        # nu(w) - nu(w0) = nu(w0) * (w0 - w) / w. Split the host
        # wavelength knot so the small difference survives the transfer.
        delta_nm = (jnp.asarray(high)[left] - wave) + jnp.asarray(low, dtype=dtype)[
            left
        ]
        offset = jnp.asarray(knots, dtype=dtype)[left] * (delta_nm / wave)
        return right, jnp.asarray(np.diff(knots), dtype=dtype)[left], offset

    knots = jnp.asarray(nu_grid, dtype=dtype)
    right = jnp.clip(jnp.searchsorted(knots, target, side="right"), 1, n - 1)
    return right, knots[right] - knots[right - 1], target - knots[right - 1]


def read_wavenumbers(spectrum, nu_grid, wavelength_nm, dtype):
    """Read a spectrum at wavelengths, linear in wavenumber.

    Args:
        spectrum: Shape ``(..., n_nu)``.
        nu_grid: Its wavenumbers [cm^-1], ascending.
        wavelength_nm: Wavelengths [nm], shape ``(W,)``.
        dtype: Precision of the read.

    Returns:
        Shape ``(..., W)``.
    """
    spectrum = jnp.asarray(spectrum, dtype=dtype)
    if len(nu_grid) == 1:
        shape = (*spectrum.shape[:-1], np.size(wavelength_nm))
        return jnp.broadcast_to(spectrum, shape)
    right, width, offset = _wavenumber_cell(nu_grid, wavelength_nm, dtype)
    y0, y1 = spectrum[..., right - 1], spectrum[..., right]
    degenerate = width == 0
    fraction = offset / jnp.where(degenerate, jnp.ones_like(width), width)
    return jnp.where(degenerate, y1, y0 + fraction * (y1 - y0))


def is_table(source) -> TypeGuard[SpectralTable]:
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


def in_common_range(edges, *grids) -> np.ndarray:
    """Keep the edges in the range that every grid covers, its two ends included.

    Args:
        edges: Wavelengths [nm], among them those of every grid.
        *grids: Increasing wavelengths [nm], one array for each table.

    Returns:
        The edges in the common range.

    Raises:
        ValueError: If the grids share no range.
    """
    low = max(grid[0] for grid in grids)
    high = min(grid[-1] for grid in grids)
    if low >= high or same_wavelength(low, high):
        raise ValueError("Use spectra with overlapping wavelength ranges")
    above = (edges >= low) | same_wavelength(edges, low)
    return edges[above & ((edges <= high) | same_wavelength(edges, high))]


@functools.lru_cache(maxsize=32)
def _product_grid(key: ProductKey, model: Knots, star: Knots | None):
    """Cache only static grid facts, including for manually merged resolutions."""
    edges = model.nm
    if star is not None:
        edges = in_common_range(np.union1d(edges, star.nm), edges, star.nm)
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
