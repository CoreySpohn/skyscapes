"""Readers of published cooling tracks of planets and brown dwarfs.

- ATMO 2020: Phillips, M. W. et al. (2020), A&A 637, A38. Chemical equilibrium or
  vertical mixing, no clouds, 0.5 to 75 Jupiter masses, and atmospheres down to 200 K.
  Magnitudes come with the tracks. The files write 0 for every magnitude of an object
  hotter than their last atmosphere of 3000 K, which is read as NaN. The archive states
  no license, and its README asks to write to the authors before the models are used in
  a publication.
- Sonora Diamondback: Morley, C. V. et al. (2024), ApJ 975, 59,
  https://doi.org/10.5281/zenodo.12735103 (CC BY 4.0). With and without clouds, at
  three metallicities, no magnitudes in the tracks. The radii of its files are in
  Jupiter radii, although their header says ``R/Rsun``: only so do they give the
  printed gravities and luminosities.
"""

from collections.abc import Iterable, Mapping
from os import PathLike

import numpy as np
from hwoutils.constants import Rsun2m

from ..cooling import CoolingTrack, CoolingTracks, MagnitudeBand

_RJUP_M = 7.1492e7  # IAU 2015 Resolution B3, nominal equatorial radius of Jupiter
_ATMO = ("Mass", "Age", "Teff", "Luminosity", "Radius", "Gravity")
_SONORA = ["M/MSun", "age(Gyr)", "log", "L/Lsun", "Teff(K)", "log", "g", "R/Rsun"]


def read_atmo2020_tracks(
    paths: Iterable[str | PathLike],
    *,
    bands: Mapping[str, MagnitudeBand] | None = None,
) -> CoolingTracks:
    """Read ATMO 2020 tracks, one file for each mass.

    The files of one directory, such as ``JWST_phot_NIRCAM_modB``, differ in mass and
    share the same magnitudes, in the Vega system.

    Args:
        paths: The files, in any order.
        bands: Magnitudes to read, by the name they get. ``column`` is the name in the
            file, such as ``"NIRCAM-F444W"``.

    Returns:
        The tracks.

    Raises:
        ValueError: If a file is not such a track, or :class:`CoolingTracks` refuses it.
        KeyError: If a file has no such magnitude.
    """
    tracks = []
    for path in paths:
        with open(path, encoding="utf-8") as file:
            names = file.readline().lstrip("# ").split()
        if tuple(names[:6]) != _ATMO:
            raise ValueError(
                f"{path} is not an ATMO 2020 track: its columns are {names}"
            )
        table = np.loadtxt(path, ndmin=2)
        mass, age, teff, log_l, radius, _ = table[:, :6].T
        columns = np.where(table[:, 6:] == 0, np.nan, table[:, 6:])
        magnitudes = dict(zip(names[6:], columns.T, strict=True))
        tracks.append(
            CoolingTrack(float(mass[0]), age, teff, radius, 10**log_l, magnitudes)
        )
    return CoolingTracks(tracks, bands=bands, source="ATMO 2020, Phillips et al. 2020")


def read_sonora_tracks(path: str | PathLike) -> CoolingTracks:
    """Read the tracks of Sonora Diamondback from one of its files for given masses.

    These are the files whose names end in ``_mass``, such as ``nc_m0.0_mass`` without
    clouds and ``hybrid-grav_f2_m0.0_mass`` with clouds that go as the object cools.

    Args:
        path: The file.

    Returns:
        The tracks, without magnitudes.

    Raises:
        ValueError: If the file has other columns, or :class:`CoolingTracks` refuses it.
    """
    with open(path, encoding="utf-8") as file:
        names = file.readline().split()
        if names != _SONORA:
            raise ValueError(f"{path} is not a file of tracks: its columns are {names}")
        # The lines between two masses have words in them.
        rows = [line.split() for line in file if "M" not in line and line.strip()]
    table = np.array(rows, dtype=np.float64)
    tracks = []
    for mass in np.unique(table[:, 0]):
        _, age, log_l, teff, _, radius_Rjup = table[table[:, 0] == mass].T
        radius = radius_Rjup * (_RJUP_M / Rsun2m)
        tracks.append(CoolingTrack(float(mass), age, teff, radius, 10**log_l))
    return CoolingTracks(tracks, source="Sonora Diamondback, Morley et al. 2024")
