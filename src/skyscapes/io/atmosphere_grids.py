"""Families of published model atmospheres, read into the bins of an instrument.

Each reader takes the models that are asked for, averages the photons of each over the
bins once, and gives a :class:`~skyscapes.atmosphere_grid.SpectralGrid`. A list of
values makes an axis. A single number takes the models at that value and makes none.

- :func:`read_diamondback_grid`: 900 to 2400 K, with and without clouds.
- :func:`read_elf_owl_grid`: 275 to 2400 K, without clouds, with vertical mixing.
- :func:`read_phoenix_grid`: stars of 2000 to 12000 K.

The archives of the first two are large, up to 10 GB for each file. They come from
Zenodo and are not downloaded here.
"""

import io
import itertools
import json
import zipfile
from collections.abc import Callable, Sequence
from os import PathLike
from pathlib import Path

import h5py
import numpy as np
from hwoutils.constants import c, h, nm2m

from .._tables import midpoint_edges
from ..atmosphere_grid import GRAVITY, TEFF, GridAxis, SpectralGrid
from ..datasets import fetch_phoenix
from .model_spectra import mean_photon_flux, read_model_spectrum
from .phoenix import atmosphere_surface_flux

Values = float | Sequence[float]

# The files name rounded gravities in m/s^2, and the models are spaced evenly in dex.
_DIAMONDBACK_G = {3.5: "31", 4.0: "100", 4.5: "316", 5.0: "1000", 5.5: "3160"}
_ELF_OWL_G = {
    3.25: "17.0",
    3.5: "31.0",
    3.75: "56.0",
    4.0: "100.0",
    4.25: "178.0",
    4.5: "316.0",
    4.75: "562.0",
    5.0: "1000.0",
    5.25: "1780.0",
    5.5: "3160.0",
}


def _read_grid(
    values: dict[str, Values],
    edges_nm,
    means: Callable[..., np.ndarray],
    source: str,
) -> SpectralGrid:
    """Call ``means(*values)`` for every model and stack what it gives."""
    rows = [
        means(*(float(v) for v in model))
        for model in itertools.product(*(np.atleast_1d(v) for v in values.values()))
    ]
    axes = [GridAxis(k, tuple(np.ravel(v))) for k, v in values.items() if np.ndim(v)]
    table = np.reshape(rows, (*(len(a.values) for a in axes), -1))
    return SpectralGrid(axes, edges_nm, table, source=source)


def _gravity_name(names: dict[float, str], value: float) -> str:
    """How the files write a gravity."""
    if value not in names:
        raise ValueError(
            f"there is no model with {GRAVITY} = {value:g}, only {sorted(names)}"
        )
    return names[value]


def read_diamondback_grid(
    path: str | PathLike,
    edges_nm: np.ndarray,
    *,
    teff_K: Values,
    log_gravity_cgs: Values,
    f_sed: Values,
    metallicity_dex: Values = 0.0,
) -> SpectralGrid:
    """Read Sonora Diamondback: warm substellar atmospheres with and without clouds.

    Morley et al. (2024), ApJ 975, 59. The spectra are ``spectra.zip`` of
    doi:10.5281/zenodo.12735103 (CC BY 4.0). They cover 0.3 to 250 micron, with a
    step of ``w / 30000`` around 4 micron.

    The spectra do not change smoothly with ``f_sed``, so a value between two models is
    a rough guess. A cloudy model gives off 4 to 14 percent more light than
    ``sigma T^4``; see :meth:`~skyscapes.atmosphere_grid.SpectralGrid.light_share`.

    Args:
        path: ``spectra.zip``, or a folder that holds its members.
        edges_nm: Increasing edges of the bins [nm].
        teff_K: Temperatures, among 900 to 2400 K in steps of 100.
        log_gravity_cgs: Gravities, among 3.5 to 5.5 in steps of 0.5.
        f_sed: Sedimentation efficiencies, among 1, 2, 3, 4, 8 and ``inf`` for a sky
            without clouds.
        metallicity_dex: Metallicities, among -0.5, 0 and 0.5.

    Returns:
        The grid, with an axis for each argument that is a list.

    Raises:
        FileNotFoundError: If a model is not there. The message names it.
    """
    path = Path(path)
    archive = zipfile.ZipFile(path) if path.is_file() else None
    found = archive.namelist() if archive else map(str, path.rglob("*.spec"))
    members = {Path(name).name: name for name in found}

    def means(teff, gravity, sed, metallicity):
        cloud = "nc" if np.isinf(sed) else f"f{sed:g}"
        metal = f"{metallicity:+.1f}" if metallicity else "0.0"
        g = _gravity_name(_DIAMONDBACK_G, gravity)
        name = f"t{teff:g}g{g}{cloud}_m{metal}_co1.0.spec"
        if name not in members:
            raise FileNotFoundError(f"{path} has no model {name}")
        file = members[name]
        if archive:
            file = io.StringIO(archive.read(file).decode())
        spectrum = read_model_spectrum(
            file, wavelength_unit="um", flux_unit="W / m3", skip_rows=3
        )
        return mean_photon_flux(*spectrum, edges_nm)

    values = {
        TEFF: teff_K,
        GRAVITY: log_gravity_cgs,
        "f_sed": f_sed,
        "metallicity_dex": metallicity_dex,
    }
    source = "Sonora Diamondback, Morley et al. 2024, doi:10.5281/zenodo.12735103"
    try:
        return _read_grid(values, edges_nm, means, source)
    finally:
        if archive:
            archive.close()


def read_elf_owl_grid(
    folder: str | PathLike,
    edges_nm: np.ndarray,
    *,
    teff_K: Values,
    log_gravity_cgs: Values,
    log_kzz_cgs: Values,
    metallicity_dex: Values = 0.0,
    c_to_o_over_solar: Values = 1.0,
) -> SpectralGrid:
    """Read Sonora Elf Owl, version 2: substellar atmospheres out of equilibrium.

    Mukherjee et al. (2024), ApJ 963, 73, with the gases of Wogan et al. (2025), RNAAS
    9, 108. The spectra are doi:10.5281/zenodo.15150865 (Y dwarfs), 15150874 (T) and
    15150881 (L), all CC BY 4.0, to be unpacked. They cover 0.6 to 15 micron at points
    of ``w / 60000``.

    Version 1 has too little CO2 and is refused. Version 2 kept the temperatures of
    version 1 with other gases, so a cold model gives off more light than its
    temperature says; see
    :meth:`~skyscapes.atmosphere_grid.SpectralGrid.light_share`.

    Args:
        folder: Folder with the files, at any depth.
        edges_nm: Increasing edges of the bins [nm].
        teff_K: Temperatures, among 275 to 2400 K in steps of 25, 50 and 100.
        log_gravity_cgs: Gravities, among 3.25 to 5.5 in steps of 0.25.
        log_kzz_cgs: Log10 of the eddy diffusion [cm^2/s], among 2, 4, 7, 8 and 9.
        metallicity_dex: Metallicities, among -1, -0.5, 0, 0.5, 0.7 and 1.
        c_to_o_over_solar: C/O over the solar 0.458, among 0.5, 1, 1.5 and 2.5.

    Returns:
        The grid, with an axis for each argument that is a list.

    Raises:
        FileNotFoundError: If a model is not there. The message names it.
        ValueError: If a file is of version 1.
    """
    files = {p.name: p for p in Path(folder).rglob("spectra_logzz_*.nc")}

    def means(teff, gravity, kzz, metallicity, c_to_o):
        g = _gravity_name(_ELF_OWL_G, gravity)
        name = (
            f"spectra_logzz_{kzz:.1f}_teff_{teff:.1f}_grav_{g}"
            f"_mh_{metallicity + 0.0:.1f}_co_{c_to_o:.1f}.nc"
        )
        if name not in files:
            raise FileNotFoundError(f"{folder} has no model {name}")
        with h5py.File(files[name]) as file:
            if "CO2" not in json.loads(file.attrs.get("planet_params", "{}")):
                raise ValueError(f"{name} is of version 1, whose CO2 is wrong")
            wavelength_nm = np.asarray(file["wavelength"], dtype=np.float64) * 1e3
            # One erg/s/cm^2/cm is 1e-10 W/m^2/nm.
            flux = np.asarray(file["flux"], dtype=np.float64) * 1e-10
        order = np.argsort(wavelength_nm)
        return mean_photon_flux(wavelength_nm[order], flux[order], edges_nm)

    values = {
        TEFF: teff_K,
        GRAVITY: log_gravity_cgs,
        "log_kzz_cgs": log_kzz_cgs,
        "metallicity_dex": metallicity_dex,
        "c_to_o_over_solar": c_to_o_over_solar,
    }
    source = "Sonora Elf Owl v2, Mukherjee et al. 2024, Wogan et al. 2025"
    return _read_grid(values, edges_nm, means, source)


def read_phoenix_grid(
    edges_nm: np.ndarray,
    *,
    teff_K: Values,
    log_gravity_cgs: Values,
    fetch: Callable[[int], str] = fetch_phoenix,
) -> SpectralGrid:
    """Read the PHOENIX stars of :func:`~skyscapes.io.from_phoenix` into bins.

    The table holds means over its own bins of ``w / 14900`` in the infrared. Narrower
    bins than those show no more lines.

    Args:
        edges_nm: Increasing edges of the bins [nm].
        teff_K: Temperatures of the table, 2000 to 12000 K.
        log_gravity_cgs: Gravities of the table, in steps of 0.5.
        fetch: Gives the path of the file of a temperature. The default downloads it.

    Returns:
        The grid, with an axis for each argument that is a list.

    Raises:
        ValueError: If a value is not that of a model, or the bins leave the table.
    """
    edges_nm = np.asarray(edges_nm, dtype=np.float64)

    def means(teff, gravity):
        wave, flux = atmosphere_surface_flux(teff, gravity, (round(teff),), fetch)
        own = midpoint_edges(wave)
        if edges_nm[0] < own[0] or edges_nm[-1] > own[-1]:
            raise ValueError(f"the table runs from {own[0]:g} to {own[-1]:g} nm")
        points = np.union1d(edges_nm, own[(own > edges_nm[0]) & (own < edges_nm[-1])])
        row = np.searchsorted(own, points[:-1], side="right") - 1
        photons = (flux * wave)[row] * nm2m / (h * c) * np.diff(points)
        first = np.searchsorted(points, edges_nm[:-1])
        return np.add.reduceat(photons, first) / np.diff(edges_nm)

    values = {TEFF: teff_K, GRAVITY: log_gravity_cgs}
    return _read_grid(values, edges_nm, means, "PHOENIX, Allard et al., STScI")
