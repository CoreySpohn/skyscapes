"""Target stars of the Habitable Worlds Observatory from the public input catalog.

Reference: Tuchow, N. W., Stark, C. C. and Mamajek, E. (2024), HPIC: The Habitable
Worlds Observatory Preliminary Input Catalog, arXiv:2402.08038. The file
``full_HPIC.txt`` is in the archive at https://doi.org/10.5281/zenodo.17178761 (version
1.1, CC BY 4.0). It has one line for a star, columns separated by ``|`` and ``null`` for
a missing value.

Two things in the file are easily misread. ``st_lum`` is the logarithm of the
luminosity. ``brightest_Gmag`` and ``nearest_Gmag`` are the G magnitudes of the
neighbor itself. The README of version 1.1 calls them differences from the target.
"""

import csv
from dataclasses import dataclass, replace
from os import PathLike

import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import JOHNSON_V_VEGA_ZERO_POINT_JY, Rsun2m
from hwoutils.conversions import jy_to_photons_per_nm_per_m2

from ..population import HostStars
from ..scene.star import BlackbodyStar

_V_NM = 545.0
"""Effective wavelength of Johnson V for the zero point of Bessell et al. (1998)."""

_MAGNITUDES = {
    "U": "sy_ujmag",
    "B": "sy_bmag",
    "V": "sy_vmag",
    "R": "sy_rcmag",
    "I": "sy_icmag",
    "J": "sy_jmag",
    "H": "sy_hmag",
    "Ks": "sy_kmag",
    "T": "sy_tmag",
    "G": "sy_gaiamag",
}

_NEEDED = {
    "sy_dist": "distance",
    "sy_vmag": "V",
    "st_lum": "luminosity",
    "st_mass": "mass",
    "st_teff": "temperature",
    "st_rad": "radius",
}


@dataclass(frozen=True)
class Companions:
    """Neighbors of each star on the sky, one column for each source.

    A binary that several catalogs list fills several columns, so the columns are not
    a count. Most Gaia neighbors within 10 arcsec are faint stars far behind the target.
    A value that the catalog does not have is NaN.

    Attributes:
        sources: What the columns are: ``"wds"`` is the Washington Double Star catalog,
            ``"gaia_brightest"`` and ``"gaia_nearest"`` are the brightest and the
            nearest Gaia star within 10 arcsec, and ``"gcns"`` is the companion in
            the Gaia Catalog of Nearby Stars.
        bands: Band of the magnitudes of each column.
        separation_arcsec: Separation from the target [arcsec], shape
            ``(S, columns)``.
        delta_mag: Magnitude of the neighbor minus that of the target, shape
            ``(S, columns)``. It is negative for a brighter neighbor.
    """

    sources: tuple[str, ...]
    bands: tuple[str, ...]
    separation_arcsec: np.ndarray
    delta_mag: np.ndarray


@dataclass(frozen=True)
class TargetCatalog:
    """Stars of a target list, with what a survey needs to know of each.

    Attributes:
        names: Name of each star in the catalog.
        stars: The stars as hosts of planets, in the same order. Each ``star_id`` is the
            place of the star in the file, from 0.
        magnitudes: Magnitude of each star by band, NaN where missing.
        companions: Neighbors on the sky.
        dwarf: Whether the catalog counts the star as a dwarf.
        left_out: For each star that was not read, its name and what is missing.
    """

    names: tuple[str, ...]
    stars: HostStars
    magnitudes: dict[str, np.ndarray]
    companions: Companions
    dwarf: np.ndarray
    left_out: dict[str, str]

    def index(self, name: str) -> int:
        """Place of a star in the arrays.

        Args:
            name: Name of the star in the catalog.

        Returns:
            The place, from 0.

        Raises:
            KeyError: If the star was left out, with the reason, or is unknown.
        """
        if name in self.left_out:
            raise KeyError(f"{name} was left out: it has no {self.left_out[name]}")
        if name not in self.names:
            raise KeyError(f"{name} is not in this catalog")
        return self.names.index(name)

    def select(self, keep) -> "TargetCatalog":
        """Keep some of the stars.

        Args:
            keep: A truth value for each star, or places in the order wanted.

        Returns:
            The catalog of these stars.
        """
        keep = np.asarray(keep)
        places = np.flatnonzero(keep) if keep.dtype == bool else keep
        near = self.companions
        return replace(
            self,
            names=tuple(self.names[i] for i in places),
            stars=jax.tree.map(lambda x: x[places], self.stars),
            magnitudes={k: v[places] for k, v in self.magnitudes.items()},
            companions=replace(
                near,
                separation_arcsec=near.separation_arcsec[places],
                delta_mag=near.delta_mag[places],
            ),
            dwarf=self.dwarf[places],
        )


def _numbers(rows, column):
    """One column as float64, NaN for a missing value."""
    return np.array([float("nan" if r[column] == "null" else r[column]) for r in rows])


def _companions(rows):
    """Separations and magnitude differences, each source in a column."""
    target = _numbers(rows, "sy_gaiamag")
    columns = {
        "wds": ("V", _numbers(rows, "wds_sep"), _numbers(rows, "wds_deltamag")),
        "gaia_brightest": (
            "G",
            _numbers(rows, "brightest_sep"),
            _numbers(rows, "brightest_Gmag") - target,
        ),
        "gaia_nearest": (
            "G",
            _numbers(rows, "nearest_sep"),
            _numbers(rows, "nearest_Gmag") - target,
        ),
        "gcns": ("G", _numbers(rows, "GCNS_sep"), _numbers(rows, "GCNS_mag_diff")),
    }
    bands, separation, delta = zip(*columns.values(), strict=True)
    separation = np.stack(separation, axis=1)
    # The double star catalog writes -1 or 0 for a separation that it does not know.
    separation = np.where(separation > 0, separation, np.nan)
    return Companions(tuple(columns), bands, separation, np.stack(delta, axis=1))


def read_hpic(path: str | PathLike) -> TargetCatalog:
    """Read the public HWO input catalog into stars that can host planets.

    A star without a distance, V magnitude, luminosity, mass, temperature or radius is
    left out and named in ``left_out``: none of them is guessed.

    Each star shines as a blackbody of its temperature and radius, scaled so that it
    has its V magnitude at 545 nm. It is good near V. In the near infrared compare it
    with the magnitudes, and for lines use a model atmosphere.

    Args:
        path: The file ``full_HPIC.txt``.

    Returns:
        The stars with their magnitudes and neighbors on the sky.

    Raises:
        ValueError: If the file has other columns, or no complete star.
    """
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file, delimiter="|", quoting=csv.QUOTE_NONE))
    missing = [c for c in _NEEDED if not rows or c not in rows[0]]
    if missing:
        raise ValueError(f"{path} is not the catalog: it has no column {missing}")
    left_out, kept, places = {}, [], []
    for place, row in enumerate(rows):
        absent = [what for c, what in _NEEDED.items() if row[c] == "null"]
        if absent:
            left_out[row["star_name"]] = ", ".join(absent)
        else:
            kept.append(row)
            places.append(place)
    if not kept:
        raise ValueError(f"{path} holds no star with all of {list(_NEEDED.values())}")
    values = {column: _numbers(kept, column) for column in _NEEDED}
    dist_pc = jnp.asarray(values["sy_dist"])
    star = BlackbodyStar(
        jnp.asarray(values["st_teff"]), jnp.asarray(values["st_rad"] * Rsun2m)
    )
    wanted = jy_to_photons_per_nm_per_m2(
        JOHNSON_V_VEGA_ZERO_POINT_JY * 10 ** (-0.4 * values["sy_vmag"]), _V_NM
    )
    scale = wanted / star.photon_flux_density(
        jnp.asarray(_V_NM), jnp.zeros(()), dist_pc=dist_pc
    )
    star = replace(star, flux_scale=scale)
    return TargetCatalog(
        names=tuple(r["star_name"] for r in kept),
        stars=HostStars(
            places, values["st_mass"], 10 ** values["st_lum"], dist_pc, star
        ),
        magnitudes={band: _numbers(kept, c) for band, c in _MAGNITUDES.items()},
        companions=_companions(kept),
        dwarf=np.array([r["dwarf_fl"] == "1" for r in kept]),
        left_out=left_out,
    )
