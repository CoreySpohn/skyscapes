"""Occurrence-rate grid and planet-type table behind the planet population draw.

The grid is built from the Dulz et al. (2020) nominal occurrence-rate tables
(mass and radius versions) the way the ExoVista planet generator builds it:
the radius table covers planets smaller than 10 Earth radii, the mass table
the giants, and each table is convolved with the Chen and Kipping (2017)
mass-radius scatter to fill the other's regime. The result is a grid of
expected planets per star in cells of (scaled semi-major axis, mass), where
the scaled semi-major axis is ``a / sqrt(L)`` in AU for a host of ``L`` solar
luminosities. Cell edges are refined at the radius and stellar-flux bin edges of
``planetbins.dat`` so that every cell lies inside one planet-type bin.

Below 10 Earth radii a cell is a range of radius, and its mass is only a name:
the mean mass at that radius. A drawn planet keeps the radius and gets a mass with
the scatter. Above, a cell is a range of mass, and the radius gets the scatter.
"""

import csv
import gzip
import io
import math
from functools import cache
from importlib import resources
from typing import NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.interpolation import interp_linear
from optixstuff.spectral import Knots, as_knots
from scipy.interpolate import RectBivariateSpline
from scipy.stats import norm

from .._tables import checked_wavelength

# Chen and Kipping (2017) mean mass-radius relation, in Earth units:
# R = _CK_COEFFICIENT * M**_CK_TERRAN below _M_BREAK_1, the continuous
# _CK_NEPTUNIAN power law up to _M_BREAK_2 and the continuous _CK_JOVIAN power
# law above it. The _CK_SCATTER_* values are the factors of the intrinsic radius
# scatter of the three regimes, one standard deviation in ln(radius).
_CK_COEFFICIENT = 1.008  # radius at one Earth mass of the terran branch
_CK_TERRAN, _CK_NEPTUNIAN, _CK_JOVIAN = 0.279, 0.589, -0.044
_M_BREAK_1, _M_BREAK_2 = 2.04, 131.6  # regime breaks [Earth masses]
_CK_SCATTER_TERRAN = 1.0403
_CK_SCATTER_NEPTUNIAN = 1.1460
_CK_SCATTER_JOVIAN = 1.0737
_R_SPLIT = 10.0  # Earth radii: the radius table below, the mass table above
_R_AT_BREAK_1 = _CK_COEFFICIENT * _M_BREAK_1**_CK_TERRAN
_R_AT_BREAK_2 = _R_AT_BREAK_1 * (_M_BREAK_2 / _M_BREAK_1) ** _CK_NEPTUNIAN
_M_SPLIT = (_R_SPLIT / _R_AT_BREAK_1) ** (1 / _CK_NEPTUNIAN) * _M_BREAK_1
# Radius at which the host inverse switches to the Jovian branch: the Neptunian
# power law evaluated at the upper break without the lower-break normalization,
# a tabulated threshold kept as built.
_R_JOVIAN_TOP = _R_AT_BREAK_1 * _M_BREAK_2**_CK_NEPTUNIAN


def _forward(xp, m):
    """Chen and Kipping radius of masses `m`; `xp` is ``numpy`` or ``jax.numpy``.

    The Jovian power is taken on the mass clamped to the upper break, which keeps
    the inactive negative power away from zero and leaves every active value
    unchanged.
    """
    giant = xp.maximum(m, _M_BREAK_2)
    return xp.where(
        m <= _M_BREAK_1,
        _CK_COEFFICIENT * m**_CK_TERRAN,
        xp.where(
            m <= _M_BREAK_2,
            _R_AT_BREAK_1 * (m / _M_BREAK_1) ** _CK_NEPTUNIAN,
            _R_AT_BREAK_2 * (giant / _M_BREAK_2) ** _CK_JOVIAN,
        ),
    )


def _inverse(xp, r):
    """Lower-mass Chen and Kipping inverse of radii `r`.

    Above the radius of the upper break the Neptunian branch is extrapolated.
    """
    return xp.where(
        r <= _R_AT_BREAK_1,
        (r / _CK_COEFFICIENT) ** (1 / _CK_TERRAN),
        _M_BREAK_1 * (r / _R_AT_BREAK_1) ** (1 / _CK_NEPTUNIAN),
    )


def mass_to_radius(mass_Mearth):
    """Chen and Kipping (2017) mean piecewise power law, in Earth units.

    R = 1.008 M**0.279 below M=2.04; the continuous next branch has
    exponent 0.589 up to M=131.6; the Jovian exponent is -0.044.
    Positive masses are supported. The common invertible range with
    radius_to_mass is 0 < M <= 131.6 (0 < R <= 14.312546...); above it
    radii overlap the lower-mass branch, so no single-valued inverse exists.
    The genuine slope jumps have finite one-sided autodiff derivatives
    (the lower branch at equality), not a classical derivative at the kink.
    Returns a JAX array, preserving floating input precision under tracing.

    Args:
        mass_Mearth: Planet mass [Earth masses], any shape.

    Returns:
        Mean planet radius [Earth radii], same shape as the input.
    """
    return _forward(jnp, jnp.asarray(mass_Mearth))


def radius_to_mass(radius_Rearth):
    """Lower-mass inverse of Chen and Kipping (2017), in Earth units.

    Exactly inverts mass_to_radius up to floating-point rounding on
    0 < R <= R(131.6), with 0 < M <= 131.6. The Jovian branch overlaps
    this radius interval and cannot be inverted without an extra branch
    label. Above R(131.6) this function extrapolates the 0.589 branch;
    that extrapolation is not an inverse. At R(2.04) autodiff returns the
    finite lower-branch derivative; the physical relation has a slope jump.
    Pure JAX, including float32 jit/vmap/grad; no inactive negative power.

    Args:
        radius_Rearth: Planet radius [Earth radii], any shape.

    Returns:
        Planet mass [Earth masses], same shape as the input.
    """
    return _inverse(jnp, jnp.asarray(radius_Rearth))


def _radius_scatter_width(xp, m):
    """Standard deviation of ln(radius) at masses `m` [Earth masses]."""
    return xp.where(
        m <= _M_BREAK_1,
        math.log(_CK_SCATTER_TERRAN),
        xp.where(
            m <= _M_BREAK_2,
            math.log(_CK_SCATTER_NEPTUNIAN),
            math.log(_CK_SCATTER_JOVIAN),
        ),
    )


def _mass_scatter_width(xp, m):
    """Standard deviation of ln(mass) at the radius that has the mean mass `m`.

    It is the radius scatter over the slope of the mean relation. It holds for
    planets smaller than 10 Earth radii, none of which are Jovian.
    """
    return xp.where(
        m <= _M_BREAK_1,
        math.log(_CK_SCATTER_TERRAN) / _CK_TERRAN,
        math.log(_CK_SCATTER_NEPTUNIAN) / _CK_NEPTUNIAN,
    )


def _scattered(nominal_mass, z):
    """Mass and radius of planets, from the masses that name their cells.

    The rates are published in radius below 10 Earth radii and in mass above.
    What was published stays as drawn, and the other of the two gets the scatter
    `z`, in standard deviations.
    """
    mean_radius = mass_to_radius(nominal_mass)
    small = nominal_mass < _M_SPLIT
    ln_mass = _mass_scatter_width(jnp, nominal_mass) * z
    ln_radius = _radius_scatter_width(jnp, nominal_mass) * z
    mass = nominal_mass * jnp.exp(jnp.where(small, ln_mass, 0.0))
    radius = mean_radius * jnp.exp(jnp.where(small, 0.0, ln_radius))
    return mass, radius


def _scatter_log_density(mass, radius):
    """The two ways to draw a planet of this mass and radius.

    Returns, with a leading axis for (named by its radius, named by its mass),
    the mass that names the cell, the log density of mass and radius per
    ln(nominal mass) [1/(Earth mass * Earth radius)], and whether planets are
    drawn that way.
    """

    def log_normal(ln_x, width):
        return -0.5 * (ln_x / width) ** 2 - jnp.log(width * math.sqrt(2 * math.pi))

    by_radius = radius_to_mass(radius)
    slope = jnp.where(by_radius <= _M_BREAK_1, _CK_TERRAN, _CK_NEPTUNIAN)
    mass_given_radius = log_normal(
        jnp.log(mass / by_radius), _mass_scatter_width(jnp, by_radius)
    )
    radius_given_mass = log_normal(
        jnp.log(radius / mass_to_radius(mass)), _radius_scatter_width(jnp, mass)
    )
    per_area = -jnp.log(mass) - jnp.log(radius)
    return (
        jnp.stack([by_radius, mass]),
        per_area + jnp.stack([mass_given_radius - jnp.log(slope), radius_given_mass]),
        jnp.stack([by_radius < _M_SPLIT, mass >= _M_SPLIT]),
    )


def _host_mass_to_radius(mass_Mearth):
    """Mean radius in Earth radii of a planet, Chen and Kipping (2017) forecaster.

    Host-only table construction in float64 NumPy; the traced version differs
    only in running on JAX arrays.
    """
    return _forward(np, np.asarray(mass_Mearth, float))


def _host_radius_to_mass(radius_Rearth):
    """Mass in Earth masses for a radius, the inverse of `mass_to_radius`.

    The Jovian branch is not monotonic; like the generator this returns the
    lower-mass branch, and it is only used for radius bin edges below 10 Earth radii.
    Unlike the traced `radius_to_mass` it switches to the Jovian branch above
    ``_R_JOVIAN_TOP``, preserving the tabulated extrapolation.
    """
    r = np.asarray(radius_Rearth, float)
    return np.where(
        r > _R_JOVIAN_TOP,
        (r / _R_AT_BREAK_2) ** (1.0 / _CK_JOVIAN) * _M_BREAK_2,
        _inverse(np, r),
    )


def _read_gz_csv(name):
    """Columns of a gzipped numeric CSV as arrays keyed by header (spaces removed)."""
    raw = resources.files("skyscapes.population").joinpath("data", name).read_bytes()
    text = gzip.decompress(raw).decode()
    header = [h.replace(" ", "") for h in text.splitlines()[0].split(",")]
    values = np.loadtxt(io.StringIO(text), delimiter=",", skiprows=1)
    return {h: values[:, k] for k, h in enumerate(header)}


def _read_text(name):
    return resources.files("skyscapes.population").joinpath("data", name).read_text()


def _read_planet_bins():
    """Radius bin edges and, per radius bin, scaled semi-major-axis edges in AU."""
    lines = _read_text("planetbins.dat").splitlines()
    if lines[0].strip() != "Radius" or lines[2].strip() != "Flux":
        raise ValueError("unexpected planetbins.dat layout")
    radius_edges = np.array(lines[1].split(), float)
    flux_edges = np.array([row.split() for row in lines[3:] if row.strip()], float)
    return radius_edges, 1.0 / np.sqrt(flux_edges)


def _mid_and_edges(centers):
    """Log-spaced bin midpoints (as given) and their edges, extended at both ends."""
    edge = np.empty(centers.size + 1)
    edge[0] = centers[0] * np.sqrt(centers[0] / centers[1])
    edge[-1] = centers[-1] * np.sqrt(centers[-1] / centers[-2])
    edge[1:-1] = np.sqrt(centers[:-1] * centers[1:])
    return edge


def _log_step(values, label):
    step = np.diff(np.log(values))
    if np.abs(step.max() - step.min()) / np.abs(step.min()) > 0.01:
        raise ValueError(
            f"{label} spacing of the occurrence tables is not constant in ln"
        )
    return step[0]


_PAD = 10  # extra table cells on each side, for the scatter convolution


class _Tables(NamedTuple):
    """The two nominal occurrence tables and their regular axes.

    Attributes:
        mass: Columns of the mass table by header.
        radius: Columns of the radius table by header.
        m_vec: Distinct mass midpoints.
        r_vec: Distinct radius midpoints.
        a_vec: Distinct scaled semi-major-axis midpoints.
        dlnm: Constant ln step of the mass axis.
        dlnr: Constant ln step of the radius axis.
        dlna: Constant ln step of the semi-major axis.
    """

    mass: dict
    radius: dict
    m_vec: np.ndarray
    r_vec: np.ndarray
    a_vec: np.ndarray
    dlnm: float
    dlnr: float
    dlna: float


class _Cells(NamedTuple):
    """Refined cell edges and midpoints of the output grid.

    Attributes:
        m_edge: Mass cell edges.
        m_mid: Mass cell midpoints.
        r_mid: Radius cell midpoints.
        a_edge: Scaled semi-major-axis cell edges.
        a_mid: Scaled semi-major-axis cell midpoints.
        m_size: Ratio of upper to lower mass edge per cell.
        r_size: Ratio of upper to lower radius edge per cell.
        a_size: Ratio of upper to lower semi-major-axis edge per cell.
    """

    m_edge: np.ndarray
    m_mid: np.ndarray
    r_mid: np.ndarray
    a_edge: np.ndarray
    a_mid: np.ndarray
    m_size: np.ndarray
    r_size: np.ndarray
    a_size: np.ndarray


def _read_tables():
    """Read both occurrence tables and the regular axes they sit on."""
    table_m, table_r = (
        _read_gz_csv("NominalOcc_Mass.csv.gz"),
        _read_gz_csv("NominalOcc_Radius.csv.gz"),
    )
    m_vec = np.unique(table_m["M_mid"])
    r_vec = np.unique(table_r["R_mid"])
    a_vec = np.unique(table_m["a_mid"])
    dlnm, dlnr, dlna = (
        _log_step(m_vec, "mass"),
        _log_step(r_vec, "radius"),
        _log_step(a_vec, "semi-major axis"),
    )
    return _Tables(table_m, table_r, m_vec, r_vec, a_vec, dlnm, dlnr, dlna)


def _refined_cells(tables, r_bound, a_bound):
    """Cell edges of the output grid, refined at the planet-bin edges.

    The radius table covers the cells below ``_R_SPLIT`` and the mass table the
    cells above it; the other axis of each half follows from the mass-radius map.
    """
    m_vec, r_vec, a_vec = tables.m_vec, tables.r_vec, tables.a_vec
    npix = a_vec.size
    m_bins = np.exp(np.linspace(np.log(m_vec[0]), np.log(m_vec[-1]), npix))
    r_bins = np.exp(np.linspace(np.log(r_vec[0]), np.log(r_vec[-1]), npix))
    a_bins = np.exp(np.linspace(np.log(a_vec[0]), np.log(a_vec[-1]), npix))

    m_edge_t = np.sort(
        np.concatenate(
            [_mid_and_edges(m_bins), [_M_SPLIT], _host_radius_to_mass(r_bound[1:-1])]
        )
    )
    m_mid_t = np.sqrt(m_edge_t[:-1] * m_edge_t[1:])
    r_edge_t = np.sort(
        np.concatenate([_mid_and_edges(r_bins), [_R_SPLIT], r_bound[1:-1]])
    )
    r_mid_t = np.sqrt(r_edge_t[:-1] * r_edge_t[1:])
    r_mid_alt, r_edge_alt = (
        _host_mass_to_radius(m_mid_t),
        _host_mass_to_radius(m_edge_t),
    )
    m_mid_alt, m_edge_alt = (
        _host_radius_to_mass(r_mid_t),
        _host_radius_to_mass(r_edge_t),
    )
    a_edge = np.sort(
        np.concatenate([_mid_and_edges(a_bins), np.unique(a_bound[:, 1:-1].ravel())])
    )
    a_mid = np.sqrt(a_edge[:-1] * a_edge[1:])
    a_size = a_edge[1:] / a_edge[:-1]

    r_split_i = np.where(r_mid_t >= _R_SPLIT)[0][0]
    m_split_i = np.where(m_mid_t >= _M_SPLIT)[0][0]
    m_edge = np.concatenate((m_edge_alt[:r_split_i], m_edge_t[m_split_i:]))
    m_mid = np.concatenate((m_mid_alt[:r_split_i], m_mid_t[m_split_i:]))
    r_edge = np.concatenate((r_edge_t[:r_split_i], r_edge_alt[m_split_i:]))
    r_mid = np.concatenate((r_mid_t[:r_split_i], r_mid_alt[m_split_i:]))
    r_size, m_size = r_edge[1:] / r_edge[:-1], m_edge[1:] / m_edge[:-1]
    return _Cells(m_edge, m_mid, r_mid, a_edge, a_mid, m_size, r_size, a_size)


def _padded_axis(vec, step):
    """`vec` extended by ``_PAD`` cells of ln-step `step` on each side."""
    out = np.zeros(vec.size + 2 * _PAD)
    out[_PAD:-_PAD] = vec
    for i in range(_PAD):
        out[_PAD - 1 - i] = out[_PAD - i] / np.exp(step)
        out[-_PAD + i] = out[-_PAD - 1 + i] * np.exp(step)
    return out


def _padded_occurrence(tables):
    """Both occurrence tables on dense (a, axis) arrays, edge cells repeated outward."""
    pad = _PAD
    a_vec, m_vec, r_vec = tables.a_vec, tables.m_vec, tables.r_vec
    occ_r_pad = np.zeros((a_vec.size, r_vec.size + 2 * pad))
    occ_m_pad = np.zeros((a_vec.size, m_vec.size + 2 * pad))
    ia = np.searchsorted(a_vec, tables.mass["a_mid"])
    im = np.searchsorted(m_vec, tables.mass["M_mid"])
    ir = np.searchsorted(r_vec, tables.radius["R_mid"])
    occ_r_pad[ia, ir + pad] = tables.radius["Occ"]
    occ_m_pad[ia, im + pad] = tables.mass["Occ"]
    occ_r_pad[:, :pad] = occ_r_pad[:, [pad]]
    occ_r_pad[:, -pad:] = occ_r_pad[:, [-pad - 1]]
    occ_m_pad[:, :pad] = occ_m_pad[:, [pad]]
    occ_m_pad[:, -pad:] = occ_m_pad[:, [-pad - 1]]
    return occ_r_pad, occ_m_pad


def _scatter_convolved(tables, occ_r_pad, occ_m_pad):
    """Each table filled into the other's regime through the mass-radius scatter.

    Returns the rates per cell of the radius and mass tables, before the division
    by the cell sizes in ln.

    The scatter widths are those of the draws. This differs from ExoVista on
    purpose: its ``generate_planets.py`` compares the masses with the logs of the
    regime breaks, which gives every mass above about 4.9 Earth masses the Jovian
    radius scatter.
    """
    pad = _PAD
    m_vec, r_vec, a_vec = tables.m_vec, tables.r_vec, tables.a_vec
    table_m, table_r = tables.mass, tables.radius
    r_vec_p, r_min_p, r_max_p = (
        _padded_axis(np.unique(table_r[k]), tables.dlnr)
        for k in ("R_mid", "R_min", "R_max")
    )
    m_vec_p, m_min_p, m_max_p = (
        _padded_axis(np.unique(table_m[k]), tables.dlnm)
        for k in ("M_mid", "M_min", "M_max")
    )

    cv_r = np.zeros((a_vec.size, r_vec.size))
    cv_m = np.zeros((a_vec.size, m_vec.size))
    for i in range(r_vec.size):
        if r_vec[i] < _R_SPLIT:
            cv_r[:, i] = occ_r_pad[:, i + pad]
        if m_vec[i] > _M_SPLIT:
            cv_m[:, i] = occ_m_pad[:, i + pad]

    new_r_pad = np.log(_host_mass_to_radius(m_vec_p))
    new_m_pad = np.log(_host_radius_to_mass(r_vec_p))
    sig_r = _radius_scatter_width(np, m_vec_p)
    # Fill the radius grid at 10 Earth radii and above from the mass table.
    r_lo, r_hi = np.log(r_min_p), np.log(r_max_p)
    for i in range(m_vec_p.size):
        if np.exp(new_r_pad[i]) < _R_SPLIT:
            continue
        w = np.abs(
            norm.cdf(r_hi, new_r_pad[i], sig_r[i])
            - norm.cdf(r_lo, new_r_pad[i], sig_r[i])
        )
        cv_r += occ_m_pad[:, [i]] * w[None, pad:-pad]
    sig_m = _mass_scatter_width(np, _host_radius_to_mass(r_vec_p))
    m_lo, m_hi = np.log(m_min_p), np.log(m_max_p)
    for i in range(r_vec_p.size):
        if np.exp(new_m_pad[i]) > _M_SPLIT:
            continue
        w = np.abs(
            norm.cdf(m_hi, new_m_pad[i], sig_m[i])
            - norm.cdf(m_lo, new_m_pad[i], sig_m[i])
        )
        cv_m += occ_r_pad[:, [i]] * w[None, pad:-pad]
    return cv_r, cv_m


def _resampled_rate(tables, cv_r, cv_m, cells):
    """Expected planets per cell of the refined grid, from splines of both tables."""
    cv_r = cv_r / (tables.dlnr * tables.dlna)
    cv_m = cv_m / (tables.dlnm * tables.dlna)
    ln_a = np.log(tables.a_vec)
    interp_r = RectBivariateSpline(np.log(tables.r_vec), ln_a, cv_r.T)
    interp_m = RectBivariateSpline(np.log(tables.m_vec), ln_a, cv_m.T)
    split = np.where(cells.r_mid >= _R_SPLIT)[0][0]
    occ = np.zeros((cells.a_mid.size, cells.m_mid.size))
    occ[:, :split] = interp_r(np.log(cells.r_mid[:split]), np.log(cells.a_mid)).T
    occ[:, split:] = interp_m(np.log(cells.m_mid[split:]), np.log(cells.a_mid)).T
    occ = occ * (occ > 0)
    occ[:, :split] *= np.outer(np.log(cells.a_size), np.log(cells.r_size))[:, :split]
    occ[:, split:] *= np.outer(np.log(cells.a_size), np.log(cells.m_size))[:, split:]
    return occ


def _build_grid():
    """Occurrence grid refined at the planet-bin edges (the usebins branch)."""
    r_bound, a_bound = _read_planet_bins()
    tables = _read_tables()
    cells = _refined_cells(tables, r_bound, a_bound)
    occ_r_pad, occ_m_pad = _padded_occurrence(tables)
    cv_r, cv_m = _scatter_convolved(tables, occ_r_pad, occ_m_pad)
    occ = _resampled_rate(tables, cv_r, cv_m, cells)
    bin_id = _bin_ids(
        occ.shape, r_bound, a_bound, cells.m_edge, cells.m_mid, cells.a_mid
    )
    return occ, cells.m_edge, cells.a_edge, bin_id


def _bin_ids(shape, r_bound, a_bound, m_edge, m_mid, a_mid):
    """Planet-bin index of every cell, -1 for cells outside all bins.

    A bin is one radius bin of ``planetbins.dat`` crossed with one stellar-flux
    sub-bin; a cell belongs to the bin whose edges contain its midpoint.
    """
    m_bound = _host_radius_to_mass(r_bound)
    m_bound[-1] = m_edge[-1]
    bin_id = np.full(shape, -1, np.int64)

    def first_at_or_above(values, edge, default):
        hits = np.where(values >= edge)[0]
        return int(hits[0]) if hits.size else default

    count = 0
    for i in range(r_bound.size - 1):
        lo = first_at_or_above(m_mid, m_bound[i], 0)
        hi = first_at_or_above(m_mid, m_bound[i + 1], m_mid.size)
        for j in range(a_bound.shape[1] - 1):
            a_lo = first_at_or_above(a_mid, a_bound[i, j], 0)
            a_hi = first_at_or_above(a_mid, a_bound[i, j + 1], a_mid.size)
            bin_id[a_lo:a_hi, lo:hi] = count
            count += 1
    return bin_id


@cache
def _grid():
    return _build_grid()


class OccurrenceTable(eqx.Module):
    """Expected planets per star in (scaled semi-major axis, mass) cells.

    Attributes:
        rate: ``float[n_a, n_m]`` expected planets per star in each cell.
        a_edges_AU: ``float[n_a + 1]`` cell edges of ``a / sqrt(L)`` in AU.
        mass_edges_Mearth: ``float[n_m + 1]`` cell edges of planet mass in Earth
            masses. Below 10 Earth radii (71.6 Earth masses) they stand for the
            radii that have these mean masses.
        bin_id: ``int[n_a, n_m]`` planet bin of each cell (a radius bin crossed with a
            stellar-flux sub-bin); the draw fixes the planet count of each bin.
        n_bins: Number of planet bins.
        total_rate: Expected planets per star over the binned cells.
    """

    rate: jnp.ndarray
    a_edges_AU: jnp.ndarray
    mass_edges_Mearth: jnp.ndarray
    bin_id: jnp.ndarray
    n_bins: int = eqx.field(static=True)
    total_rate: float = eqx.field(static=True)


def occurrence_table_from_grid(rate, a_edges_AU, mass_edges_Mearth, bin_id):
    """Build an `OccurrenceTable` from a rate grid and the bin index of each cell.

    Args:
        rate: ``[n_a, n_m]`` expected planets per star per cell.
        a_edges_AU: ``[n_a + 1]`` edges of the scaled semi-major axis.
        mass_edges_Mearth: ``[n_m + 1]`` edges of the planet mass.
        bin_id: ``int[n_a, n_m]`` planet bin of each cell, -1 outside every bin.

    Returns:
        The assembled `OccurrenceTable`.
    """
    rate, bin_id = np.asarray(rate, float), np.asarray(bin_id, np.int32)
    return OccurrenceTable(
        rate=jnp.asarray(rate),
        a_edges_AU=jnp.asarray(a_edges_AU),
        mass_edges_Mearth=jnp.asarray(mass_edges_Mearth),
        bin_id=jnp.asarray(bin_id),
        n_bins=int(bin_id.max()) + 1,
        total_rate=float(rate[bin_id >= 0].sum()),
    )


def load_occurrence_table():
    """The Dulz et al. (2020) nominal occurrence grid, built the way ExoVista builds it.

    The radius scatter regime compares log masses. ExoVista compares linear masses
    against log thresholds, which gives every mass above about 5 Earth masses the
    Jovian scatter width, so the grid differs from ExoVista above that mass.

    Returns:
        The nominal `OccurrenceTable`.
    """
    rate, m_edge, a_edge, bin_id = _grid()
    return occurrence_table_from_grid(rate, a_edge, m_edge, bin_id)


class PlanetTypes(eqx.Module):
    """Planet types, the ranges that select them and their albedo spectra.

    Read the spectra only within their common wavelength range.

    Attributes:
        names: One name per type.
        radius_min_Rearth: ``[n_types]`` lower radius edge; for exoEarth-candidate
            types the edge is scaled by ``1 / sqrt(a_scaled)``.
        radius_max_Rearth: ``[n_types]`` upper radius edge.
        a_min_AU: ``[n_types]`` lower edge of the scaled semi-major axis.
        a_max_AU: ``[n_types]`` upper edge of the scaled semi-major axis.
        weight: ``[n_types]`` conditional selection weight among types eligible
            at a planet's radius and separation, not a marginal frequency.
        earth_candidate: ``bool[n_types]`` whether the type is an exoEarth candidate.
        wavelength_nm: ``[n_wavelengths]`` static wavelength knots of the spectra.
        albedo: ``[n_types, n_wavelengths]`` geometric albedo spectra.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    radius_min_Rearth: jnp.ndarray
    radius_max_Rearth: jnp.ndarray
    a_min_AU: jnp.ndarray
    a_max_AU: jnp.ndarray
    weight: jnp.ndarray
    earth_candidate: jnp.ndarray
    wavelength_nm: Knots = eqx.field(static=True, converter=as_knots)
    albedo: jnp.ndarray

    def geometric_albedo(self, type_index, wavelength_nm):
        """Geometric albedo of the planets of `type_index` at one wavelength.

        Args:
            type_index: Integer index of each planet's type, any shape.
            wavelength_nm: A single wavelength [nm].

        Returns:
            Geometric albedo, dimensionless, with the shape of ``type_index``.
        """
        return _type_albedo(type_index, wavelength_nm, self.wavelength_nm, self.albedo)


def _type_albedo(type_index, wavelength_nm, wavelengths_nm, spectrum):
    """Shared indexed spectrum interpolation for tables and scene reflectors."""
    wave = checked_wavelength(wavelength_nm, wavelengths_nm, "PlanetTypes")
    spectra = interp_linear(wave, wavelengths_nm.nm, spectrum, axis=1, tail="clamp")
    return spectra[jnp.asarray(type_index, jnp.int32)]


def load_planet_types():
    """Load ExoVista planet types with spectra from 301 through 1999 nm.

    Returns:
        The `PlanetTypes` table with its albedo spectra.
    """
    rows = list(csv.reader(io.StringIO(_read_text("albedo_list.csv"))))
    rows = [[field.strip() for field in row] for row in rows[1:] if row]
    names = tuple(row[0] for row in rows)

    def column(k):
        return jnp.asarray([float(row[k]) for row in rows])

    spectra = np.load(
        resources.files("skyscapes.population").joinpath("data", "albedo_spectra.npz")
    )
    if tuple(str(n) for n in spectra["names"]) != names:
        raise ValueError("albedo_spectra.npz does not match albedo_list.csv")
    return PlanetTypes(
        names=names,
        radius_min_Rearth=column(1),
        radius_max_Rearth=column(2),
        a_min_AU=column(3),
        a_max_AU=column(4),
        weight=column(5),
        earth_candidate=jnp.asarray([row[6] == "True" for row in rows]),
        wavelength_nm=spectra["wavelength_nm"],
        albedo=jnp.asarray(spectra["albedo"]),
    )
