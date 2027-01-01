"""Published model spectra of atmospheres, and their light in spectrograph bins.

A model of a cool atmosphere is published as the flux that leaves its surface at each
wavelength, in a table with two columns. The tables differ in units, order and step.
:func:`read_model_spectrum` brings one to increasing nm and W/m^2/nm, and
:func:`mean_photon_flux` takes its mean over bins.

A bin holds many lines. Its light is the integral over them, and not the value at its
middle. The contrast of two objects in a bin is the ratio of their two means. It is not
the mean of their ratio, which weighs the gaps between the lines of the star as much as
its bright parts.
"""

from os import PathLike
from typing import TextIO

import astropy.units as u
import numpy as np
from hwoutils.constants import c, h, nm2m


def read_model_spectrum(
    path: str | PathLike | TextIO,
    *,
    wavelength_unit: str,
    flux_unit: str,
    columns: tuple[int, int] = (0, 1),
    log10_flux: bool = False,
    skip_rows: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a table of wavelength and surface flux density.

    Lines that start with ``#`` are skipped and exponents may be written with ``D``.
    Rows may be in any order, and of rows with one wavelength the first is kept.

    Args:
        path: Text file, which may be compressed with gzip, or an open one.
        wavelength_unit: Unit of the wavelength as astropy writes it, such as
            ``"AA"`` or ``"um"``.
        flux_unit: Unit of the flux density, per wavelength or per frequency, such as
            ``"erg / (s cm2 AA)"``, ``"W / (m2 um)"`` or ``"Jy"``.
        columns: Places of the wavelength and the flux among the columns.
        log10_flux: Whether the flux column holds logarithms to base ten.
        skip_rows: Lines to pass over at the top of the file.

    Returns:
        ``(wavelength_nm, flux_w_m2_nm)``, float64 with increasing wavelength.

    Raises:
        ValueError: If a flux is negative or not a number, or a unit does not fit.
    """

    def number(text):
        return float(text.replace("D", "e").replace("d", "e"))

    wavelength, flux = np.loadtxt(
        path, usecols=columns, skiprows=skip_rows, converters=number, unpack=True
    )
    if log10_flux:
        flux = 10.0**flux
    wavelength_nm = u.Quantity(wavelength, wavelength_unit).to_value(u.nm)
    wavelength_nm, first = np.unique(wavelength_nm, return_index=True)
    flux_w_m2_nm = u.Quantity(flux[first], flux_unit).to_value(
        u.W / u.m**2 / u.nm, equivalencies=u.spectral_density(wavelength_nm * u.nm)
    )
    if not np.all(np.isfinite(flux_w_m2_nm) & (flux_w_m2_nm >= 0)):
        raise ValueError(f"{path} has fluxes that are negative or not a number")
    return wavelength_nm, flux_w_m2_nm


def mean_photon_flux(
    wavelength_nm: np.ndarray, flux_w_m2_nm: np.ndarray, edges_nm: np.ndarray
) -> np.ndarray:
    """Mean photon flux density of a spectrum over each bin.

    The photon density is a straight line between two points of the table, as in a
    :class:`~skyscapes.scene.Star` with ``held="linear"``, and is integrated exactly.
    A mean times the width of its bin is the number of photons in it.

    Args:
        wavelength_nm: Increasing wavelengths of the table [nm], shape ``(W,)``.
        flux_w_m2_nm: Flux density at each, shape ``(..., W)``.
        edges_nm: Increasing edges of the bins [nm], inside the table.

    Returns:
        Means [ph s^-1 m^-2 nm^-1], one fewer than the edges along the last axis.

    Raises:
        ValueError: If the bins leave the table or do not increase.
    """
    wave = np.asarray(wavelength_nm, dtype=np.float64)
    edges = np.asarray(edges_nm, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("expected at least two increasing edges in nm")
    if edges[0] < wave[0] or edges[-1] > wave[-1]:
        raise ValueError(
            f"the bins run from {edges[0]:g} to {edges[-1]:g} nm and the spectrum only "
            f"from {wave[0]:g} to {wave[-1]:g} nm"
        )
    photons = np.asarray(flux_w_m2_nm, dtype=np.float64) * wave * nm2m / (h * c)
    points = np.union1d(edges, wave[(wave > edges[0]) & (wave < edges[-1])])
    cell = np.clip(np.searchsorted(wave, points, side="right") - 1, 0, wave.size - 2)
    share = (points - wave[cell]) / np.diff(wave)[cell]
    values = photons[..., cell] * (1 - share) + photons[..., cell + 1] * share
    # Each bin has a sum of its own. In the difference of two running sums a bin in a
    # deep band would drown in the rounding of the light before it.
    light = (values[..., 1:] + values[..., :-1]) / 2 * np.diff(points)
    first = np.searchsorted(points, edges[:-1])
    return np.add.reduceat(light, first, axis=-1) / np.diff(edges)
