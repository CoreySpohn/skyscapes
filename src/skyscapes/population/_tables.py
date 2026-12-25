"""Occurrence rates and planet types behind the planet population.

The rates are the two nominal tables of Dulz et al. (2020), in planets per star. Each
keeps its own side: the table in radius holds the planets smaller than 10 Earth
radii, and the table in mass the larger ones. A planet is then counted once, and the
counts of both tables come out as published. The cells are those of the files, in
scaled semi-major axis ``a / sqrt(L)`` (AU, for a host of ``L`` solar luminosities)
and in mass.

Below 10 Earth radii a cell is a range of radius, and its mass is only a name: the
mean mass at that radius. A drawn planet keeps the radius and gets a mass with the
scatter of Chen and Kipping (2017). Above, a cell is a range of mass, and the radius
gets the scatter. The scatter is cut where the other table begins. So no planet of 10
Earth radii or more is lighter than 71.6 Earth masses, the mean mass at 10 radii, and
no smaller planet is heavier.
"""

import csv
import gzip
import io
import math
from functools import cache
from importlib import resources

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import priorities
from hwoutils.interpolation import interp_linear
from hwoutils.leaves import (
    as_float_leaf,
    require_increasing,
    require_index,
    require_range,
)
from jaxtyping import Array
from optixstuff.spectral import Knots, as_knots

from .._tables import checked_wavelength

# Chen and Kipping (2017) mean mass-radius relation, in Earth units:
# R = _CK_COEFFICIENT * M**_CK_TERRAN below _M_BREAK_1, the continuous
# _CK_NEPTUNIAN power law up to _M_BREAK_2 and the continuous _CK_JOVIAN power
# law above it. The _CK_SCATTER_* values are one standard deviation of the radius in
# the three regimes, in log10. ExoVista takes them for ln(1 + scatter), which is 2.4
# times narrower.
_CK_COEFFICIENT = 1.008  # radius at one Earth mass of the terran branch
_CK_TERRAN, _CK_NEPTUNIAN, _CK_JOVIAN = 0.279, 0.589, -0.044
_M_BREAK_1, _M_BREAK_2 = 2.04, 131.6  # regime breaks [Earth masses]
_CK_SCATTER_TERRAN, _CK_SCATTER_NEPTUNIAN, _CK_SCATTER_JOVIAN = 0.0403, 0.146, 0.0737
_R_SPLIT = 10.0  # Earth radii: the radius table below, the mass table above
_R_AT_BREAK_1 = _CK_COEFFICIENT * _M_BREAK_1**_CK_TERRAN
_R_AT_BREAK_2 = _R_AT_BREAK_1 * (_M_BREAK_2 / _M_BREAK_1) ** _CK_NEPTUNIAN
_M_SPLIT = (_R_SPLIT / _R_AT_BREAK_1) ** (1 / _CK_NEPTUNIAN) * _M_BREAK_1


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
    The Jovian power is taken on the mass clamped to the upper break, which keeps
    the inactive negative power away from zero.

    Args:
        mass_Mearth: Planet mass [Earth masses], any shape.

    Returns:
        Mean planet radius [Earth radii], same shape as the input.
    """
    m = jnp.asarray(mass_Mearth)
    giant = jnp.maximum(m, _M_BREAK_2)
    return jnp.where(
        m <= _M_BREAK_1,
        _CK_COEFFICIENT * m**_CK_TERRAN,
        jnp.where(
            m <= _M_BREAK_2,
            _R_AT_BREAK_1 * (m / _M_BREAK_1) ** _CK_NEPTUNIAN,
            _R_AT_BREAK_2 * (giant / _M_BREAK_2) ** _CK_JOVIAN,
        ),
    )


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
    dex = xp.where(
        m <= _M_BREAK_1,
        _CK_SCATTER_TERRAN,
        xp.where(m <= _M_BREAK_2, _CK_SCATTER_NEPTUNIAN, _CK_SCATTER_JOVIAN),
    )
    return dex * math.log(10)


def _radius_slope(xp, m):
    """Slope of ln(radius) in ln(mass) at masses `m`, for planets below 10 radii."""
    return xp.where(m <= _M_BREAK_1, _CK_TERRAN, _CK_NEPTUNIAN)


def _mass_scatter_width(xp, m):
    """Standard deviation of ln(mass) at the radius that has the mean mass `m`.

    It is the radius scatter over the slope of the mean relation, for planets
    smaller than 10 Earth radii.
    """
    return _radius_scatter_width(xp, m) / _radius_slope(xp, m)


def _mass_law(mean_mass):
    """Mass of planets below 10 Earth radii, from the mean mass at their radius."""
    scatter = priorities.LogNormal(
        jnp.log(mean_mass), _mass_scatter_width(jnp, mean_mass)
    )
    return priorities.TruncatedDistribution(scatter, high=_M_SPLIT)


def _radius_law(mass):
    """Radius of planets of 10 Earth radii or more, from their mass."""
    scatter = priorities.LogNormal(
        jnp.log(mass_to_radius(mass)), _radius_scatter_width(jnp, mass)
    )
    return priorities.TruncatedDistribution(scatter, low=_R_SPLIT)


def _draw_mass_and_radius(key, named_mass):
    """Draw masses and radii of planets, from the masses that name their cells."""
    mass_key, radius_key = jax.random.split(key)
    small = named_mass < _M_SPLIT
    # Each law gets masses of its own side only.
    mass = _mass_law(jnp.where(small, named_mass, 1.0)).sample(mass_key)
    radius = _radius_law(jnp.where(small, _M_SPLIT, named_mass)).sample(radius_key)
    return (
        jnp.where(small, mass, named_mass),
        jnp.where(small, mass_to_radius(named_mass), radius),
    )


def _mass_radius_log_density(mass, radius):
    """Log density of masses and radii inside their cells, and the cells' names.

    Returns the mass that names the cell, and the log density of mass and radius per
    ln(named mass) [1/(Earth mass * Earth radius)]. It is -inf for a planet of 10
    Earth radii or more that is lighter than the mean mass there, and for a smaller
    one that is heavier.
    """
    small = radius < _R_SPLIT
    named = jnp.where(small, radius_to_mass(jnp.where(small, radius, 1.0)), mass)
    by_radius, by_mass = (
        jnp.where(small, named, 1.0),
        jnp.where(small, _M_SPLIT, mass),
    )
    log_density = jnp.where(
        small,
        _mass_law(by_radius).log_prob(mass)
        - jnp.log(_radius_slope(jnp, by_radius) * radius),
        _radius_law(by_mass).log_prob(radius) - jnp.log(mass),
    )
    possible = small == (mass < _M_SPLIT)
    return named, jnp.where(possible, log_density, -jnp.inf)


def _read_text(name):
    return resources.files("skyscapes.population").joinpath("data", name).read_text()


def _published(name):
    """Planets per star of a published table, and the edges of its cells.

    The files list cells of (separation or period, mass or radius) in order. Inside a
    cell the planets are even in both logarithms.
    """
    raw = resources.files("skyscapes.population").joinpath("data", name).read_bytes()
    lines = gzip.decompress(raw).decode().splitlines()[1:]
    occ, x_low, _, x_high, y_low, _, y_high = np.loadtxt(lines, delimiter=",").T
    x_edges, y_edges = (
        np.append(np.unique(low), high.max())
        for low, high in ((x_low, x_high), (y_low, y_high))
    )
    return occ.reshape(x_edges.size - 1, y_edges.size - 1), x_edges, y_edges


def _cut(rate, edges, low, high, at=()):
    """Cells of a published table from low to high, also cut at the values `at`."""
    low, high = max(low, edges[0]), min(high, edges[-1])
    inner = edges[(edges > low) & (edges < high)]
    cut = np.unique(np.concatenate([[low, high], inner, at]))
    cell = np.searchsorted(edges, np.sqrt(cut[:-1] * cut[1:]), side="right") - 1
    share = np.diff(np.log(cut)) / np.diff(np.log(edges))[cell]
    return rate[:, cell] * share, cut


@cache
def _grid():
    """Planets per star in cells, and the edges of the cells in mass and separation.

    The cell of 2.04 Earth masses, where the mean relation bends, is cut there, so
    that planets are even in ln(mass) and in ln(radius) inside every cell.
    """
    by_mass, a_edges, mass_edges = _published("NominalOcc_Mass.csv.gz")
    by_radius, _, radius_edges = _published("NominalOcc_Radius.csv.gz")
    small, radius_edges = _cut(by_radius, radius_edges, 0, _R_SPLIT, [_R_AT_BREAK_1])
    large, mass_edges = _cut(by_mass, mass_edges, _M_SPLIT, np.inf)
    named = _inverse(np, radius_edges[:-1])
    return np.hstack([small, large]), np.concatenate([named, mass_edges]), a_edges


class OccurrenceTable(eqx.Module):
    """Expected planets per star in (scaled semi-major axis, mass) cells.

    Attributes:
        rate: ``float[n_a, n_m]`` expected planets per star in each cell.
        a_edges_AU: ``float[n_a + 1]`` cell edges of ``a / sqrt(L)`` in AU.
        mass_edges_Mearth: ``float[n_m + 1]`` cell edges of planet mass in Earth
            masses. Below 10 Earth radii (71.6 Earth masses) they stand for the
            radii that have these mean masses.
    """

    rate: Array = eqx.field(converter=as_float_leaf)
    a_edges_AU: Array = eqx.field(converter=as_float_leaf)
    mass_edges_Mearth: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse rates and edges that are no numbers, negative, unsorted or unequal."""
        cells = self.a_edges_AU.size - 1, self.mass_edges_Mearth.size - 1
        if self.rate.shape != cells:
            raise ValueError(
                f"rate has shape {self.rate.shape}, but the edges make {cells} cells "
                "in separation and mass"
            )
        require_range("rate", self.rate, 0.0)
        for name in ("a_edges_AU", "mass_edges_Mearth"):
            require_range(name, getattr(self, name), 0.0, open_low=True)
            require_increasing(name, getattr(self, name))


def load_occurrence_table():
    """The nominal occurrence rates of Dulz et al. (2020).

    10.93 planets per star: 10.65 smaller than 10 Earth radii, from the table in
    radius, and 0.27 larger ones, from the table in mass. ExoVista fills each table
    from the other one also on the side that the table holds already, which counts
    planets near 10 Earth radii twice.

    Returns:
        The nominal `OccurrenceTable`.
    """
    rate, mass_edges, a_edges = _grid()
    return OccurrenceTable(rate, a_edges, mass_edges)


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
        require_index("type_index", type_index, len(self.names))
        if jnp.ndim(wavelength_nm):
            raise ValueError("wavelength_nm is a single wavelength; map over several")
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
