"""PHOENIX model-atmosphere spectra from the STScI reference-atlas grid.

The grid is the solar-metallicity ``phoenixm00`` BT-Settl set distributed with
the STScI reference atlases (``cdbs``). Each file holds one effective
temperature and every tabulated surface gravity, on a common wavelength grid
of 103000 samples from 1.3 nm to 77.6 micron, 13700 steps in each e-fold of
wavelength from 68 nm to 2.7 micron and 14900 beyond. The file headers record
the units: wavelength in ``ANGSTROM`` and
flux in ``FLAM`` (erg/cm^2/s/Angstrom), the emergent flux at the stellar
surface. The loader converts both through the header unit strings, so a file
in other units fails loudly instead of being misread.

What the numbers are. The history cards of the STScI PHOENIX files say that the
native spectra were resampled with pysynphot onto a log grid so as to conserve
flux, so each tabulated flux is the mean over a bin around its wavelength. The
reader builds the ``Star`` with ``held="bins"`` and takes the edges halfway
between neighboring wavelengths.

Interpolation. Between Teff nodes and between ``logg`` nodes the loader
interpolates the logarithm of the flux linearly (bilinear in Teff and
``logg``). The flux falls exponentially with wavelength on the Wien side and
the band depths of molecular absorbers change smoothly in log flux with
temperature, so a linear blend in flux is too bright between the nodes: between nodes
at 3500 and 3600 K by 7 percent at 200 nm and 1.5 percent at 550 nm. At a node the
weight is exactly zero for the neighbor, so the node spectrum is returned
unchanged.
"""

from collections.abc import Callable

import astropy.units as u
import jax.numpy as jnp
import numpy as np
from astropy.io import fits
from hwoutils.constants import Jy, Rsun2m, c, nm2m, pc2m
from hwoutils.conversions import angular_diameter_arcsec

from .._tables import bin_middles, midpoint_edges
from ..datasets import PHOENIX_TEFF_K, fetch_phoenix
from ..scene.star import Star

# Header unit strings the reader accepts, mapped to astropy units.
_WAVELENGTH_UNITS = {"ANGSTROM": u.AA}
_FLUX_UNITS = {"FLAM": u.erg / u.cm**2 / u.s / u.AA}
_SURFACE_FLUX_UNIT = u.W / u.m**2 / u.nm

# IAU 2015 Resolution B3 nominal solar effective temperature, K (hwoutils
# carries the nominal radius but not this value).
_TEFF_SUN_K = 5772.0


def _read_model(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Read one STScI model-atmosphere FITS file in SI-derived units.

    Args:
        path: Path to a PHOENIX or ATLAS9 STScI FITS table.

    Returns:
        ``(wavelength_nm, logg, flux_w_m2_nm, teff_K)`` where ``flux_w_m2_nm``
        has shape ``(n_logg, n_wavelength)`` and is the surface flux density.
    """
    with fits.open(path) as hdul:
        teff_K = float(hdul[0].header["TEFF"])
        table = hdul[1].data
        header = hdul[1].header
        columns = [name for name in table.columns.names if name != "WAVELENGTH"]

        wl_unit_key = str(header["TUNIT1"]).strip().upper()
        if wl_unit_key not in _WAVELENGTH_UNITS:
            raise ValueError(f"{path}: unsupported wavelength unit {wl_unit_key!r}")
        wavelength_nm = (
            np.asarray(table["WAVELENGTH"], dtype=float)
            * _WAVELENGTH_UNITS[wl_unit_key]
        ).to_value(u.nm)

        logg = np.array([int(name[1:]) / 10.0 for name in columns])
        flux = np.empty((len(columns), wavelength_nm.size))
        for i, name in enumerate(columns):
            unit_key = str(header[f"TUNIT{table.columns.names.index(name) + 1}"])
            unit_key = unit_key.strip().upper()
            if unit_key not in _FLUX_UNITS:
                raise ValueError(f"{path}: unsupported flux unit {unit_key!r}")
            flux[i] = (
                np.asarray(table[name], dtype=float) * _FLUX_UNITS[unit_key]
            ).to_value(_SURFACE_FLUX_UNIT)
    return wavelength_nm, logg, flux, teff_K


def _bracket(value: float, nodes: np.ndarray, name: str) -> tuple[int, int, float]:
    """Indices of the bracketing nodes and the weight of the upper one."""
    if not nodes[0] <= value <= nodes[-1]:
        raise ValueError(
            f"{name} = {value} is outside the grid range {nodes[0]} to {nodes[-1]}."
        )
    hi = int(np.searchsorted(nodes, value))
    if nodes[hi] == value:
        return hi, hi, 0.0
    lo = hi - 1
    return lo, hi, float((value - nodes[lo]) / (nodes[hi] - nodes[lo]))


def phoenix_surface_flux(
    teff_K: float,
    logg: float,
    mh: float = 0.0,
    *,
    fetch: Callable[[int], str] = fetch_phoenix,
) -> tuple[np.ndarray, np.ndarray]:
    """Surface flux density of a PHOENIX model at the requested parameters.

    Interpolates log flux bilinearly in ``teff_K`` and ``logg`` (module
    docstring). The result is the emergent flux per unit stellar surface
    area; multiply by ``(radius / distance)**2`` for the flux at the observer.

    Args:
        teff_K: Effective temperature in kelvin, within the registered grid.
        logg: Surface gravity, log10 of cgs gravity in cm/s^2.
        mh: Metallicity [M/H] in dex. Only 0.0 is registered.
        fetch: Callable mapping a node Teff in kelvin to a local FITS path.
            The default downloads and caches through pooch.

    Returns:
        ``(wavelength_nm, flux_w_m2_nm)``: wavelength in nm and surface flux
        density in W/m^2/nm, both float64 numpy arrays on the model grid.

    Raises:
        ValueError: If ``mh`` is not 0.0 or a parameter is outside the grid.
    """
    if mh != 0.0:
        raise ValueError("Only solar metallicity ([M/H] = 0) is registered.")
    if teff_K > PHOENIX_TEFF_K[-1]:
        raise ValueError(
            "PHOENIX ends at 12000 K; use from_castelli_kurucz for hotter stars."
        )
    return atmosphere_surface_flux(teff_K, logg, PHOENIX_TEFF_K, fetch)


def atmosphere_surface_flux(
    teff_K: float,
    logg: float,
    temperatures_K: tuple[int, ...] | list[int] | np.ndarray,
    fetch: Callable[[int], str],
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate log flux on one user-supplied STScI atmosphere grid.

    Give effective temperature in K, log10 gravity in cm/s^2 and increasing
    integer temperature nodes in K. For each requested node, fetch must supply
    a FITS path at the same composition with WAVELENGTH in ANGSTROM and gNN
    columns in FLAM. Absent (all-zero) gravity columns are ignored.

    Returns matching vectors of wavelength in nm and emergent surface flux in
    W/m^2/nm. Rejects extrapolation, wrong units or TEFF, and unequal wavelength
    grids. The caller chooses the composition and how to interpret the samples.
    """
    nodes = np.asarray(temperatures_K, dtype=float)
    if (
        nodes.ndim != 1
        or not nodes.size
        or not np.all(np.isfinite(nodes))
        or np.any(nodes != np.floor(nodes))
        or np.any(np.diff(nodes) <= 0)
    ):
        raise ValueError("expected increasing integer temperature nodes in K")
    lo, hi, t_weight = _bracket(float(teff_K), nodes, "teff_K")

    # Each entry is (weight, log10 flux or the node flux itself for an exact
    # logg node); a lone weight-one entry returns the node bytes unchanged.
    parts = []
    wavelength_nm = None
    for index, weight in ((lo, 1.0 - t_weight), (hi, t_weight)):
        if weight == 0.0:
            continue
        wave, logg_nodes, flux, temperature = _read_model(fetch(int(nodes[index])))
        if temperature != nodes[index]:
            raise ValueError("TEFF differs from requested temperature")
        if parts and not np.array_equal(wavelength_nm, wave):
            raise ValueError("Atmospheres must share a wavelength grid")
        wavelength_nm = wave
        available = np.any(flux > 0, axis=1)
        logg_nodes, flux = logg_nodes[available], flux[available]
        if not logg_nodes.size:
            raise ValueError("no populated gravity columns")
        order = np.argsort(logg_nodes)
        logg_nodes, flux = logg_nodes[order], flux[order]
        g_lo, g_hi, g_weight = _bracket(float(logg), logg_nodes, "logg")
        if g_weight == 0.0:
            parts.append((weight, flux[g_lo]))
        else:
            with np.errstate(divide="ignore"):
                log_flux = (1.0 - g_weight) * np.log10(flux[g_lo])
                log_flux = log_flux + g_weight * np.log10(flux[g_hi])
            parts.append((weight, 10.0**log_flux))
    if len(parts) == 1:
        return wavelength_nm, parts[0][1]
    with np.errstate(divide="ignore"):
        log_blend = sum(weight * np.log10(flux) for weight, flux in parts)
    return wavelength_nm, 10.0**log_blend


def from_phoenix(
    teff_K: float,
    logg: float,
    *,
    dist_pc: float,
    radius_m: float,
    mh: float = 0.0,
    wavelength_range_nm: tuple[float, float] | None = (100.0, 30000.0),
    fetch: Callable[[int], str] = fetch_phoenix,
) -> Star:
    """Build a static-spectrum ``Star`` from a PHOENIX model atmosphere.

    The surface flux is diluted by ``(radius_m / distance)**2``, the same
    geometric normalization as ``BlackbodyStar``, converted to Jy and handed
    to ``Star`` as means over bins (module docstring). The angular diameter is
    ``2 R / d`` and the luminosity is ``4 pi R^2 sigma Teff^4`` in solar units.

    Args:
        teff_K: Effective temperature in kelvin.
        logg: Surface gravity, log10 of cgs gravity in cm/s^2.
        dist_pc: Distance in parsecs.
        radius_m: Stellar radius in meters.
        mh: Metallicity [M/H] in dex. Only 0.0 is registered.
        wavelength_range_nm: Crop of the model grid in nm, or ``None`` for the
            full 1.3 nm to 77.6 micron range. The bins whose centers lie in the
            range are kept, whole.
        fetch: Callable mapping a node Teff in kelvin to a local FITS path.

    Returns:
        A ``Star`` whose ``photon_flux_density`` is the observer flux in
        ph/s/m^2/nm.
    """
    wavelength_nm, surface_flux = phoenix_surface_flux(teff_K, logg, mh, fetch=fetch)
    return from_surface_flux(
        wavelength_nm,
        surface_flux,
        teff_K=teff_K,
        dist_pc=dist_pc,
        radius_m=radius_m,
        wavelength_range_nm=wavelength_range_nm,
        held="bins",
    )


def from_surface_flux(
    wavelength_nm: np.ndarray,
    flux_w_m2_nm: np.ndarray,
    *,
    teff_K: float,
    dist_pc: float,
    radius_m: float,
    wavelength_range_nm: tuple[float, float] | None,
    held: str,
) -> Star:
    """Build a static Star from emergent surface flux, diluted by (R/d)^2.

    Supply increasing wavelengths in nm and matching fluxes in W/m^2/nm,
    effective temperature in K for the luminosity, distance in pc and radius
    in m. Choose "linear" for point values or "bins" for bin means. A closed
    wavelength interval keeps points or whole bins by center. None keeps all.
    Bin edges require at least two original centers and are computed
    before cropping. A linear spectrum needs two points after cropping.

    Rejects mismatched vectors, invalid sampling, an empty crop, negative
    flux or nonpositive physical scales. The observer spectrum is in Jy.
    """
    wavelength_nm = np.asarray(wavelength_nm, dtype=np.float64)
    surface_flux = np.asarray(flux_w_m2_nm)
    if wavelength_nm.ndim != 1 or surface_flux.shape != wavelength_nm.shape:
        raise ValueError("expected matching wavelength and surface flux vectors")
    if (
        not np.all(np.isfinite(wavelength_nm))
        or np.any(wavelength_nm <= 0)
        or np.any(np.diff(wavelength_nm) <= 0)
    ):
        raise ValueError("expected positive increasing wavelengths in nm")
    if not np.all(np.isfinite(surface_flux) & (surface_flux >= 0)):
        raise ValueError("expected finite nonnegative surface flux")
    if not all(0 < value < np.inf for value in (teff_K, dist_pc, radius_m)):
        raise ValueError("temperature, distance and radius must be finite and positive")
    if held not in ("linear", "bins"):
        raise ValueError('choose held="linear" or held="bins"')
    keep = np.ones(wavelength_nm.shape, dtype=bool)
    if wavelength_range_nm is not None:
        keep = (wavelength_nm >= wavelength_range_nm[0]) & (
            wavelength_nm <= wavelength_range_nm[1]
        )
    if not keep.any():
        raise ValueError("no samples in the wavelength range")
    knots_nm = wavelength_nm[keep]
    surface_flux = surface_flux[keep]
    wavelength_nm_of_rows = knots_nm
    if held == "bins":
        if wavelength_nm.size < 2:
            raise ValueError("at least two centers are needed to infer bin edges")
        # Edges from the whole grid, so that a crop keeps whole bins.
        first = int(np.argmax(keep))
        knots_nm = midpoint_edges(wavelength_nm)[first : first + keep.sum() + 1]
        wavelength_nm_of_rows = bin_middles(knots_nm)

    dilution = (radius_m / (dist_pc * pc2m)) ** 2
    # F_nu = F_lambda lambda^2 / c, with F_lambda converted from per nm to per m.
    flux_jy = (
        surface_flux / nm2m * (wavelength_nm_of_rows * nm2m) ** 2 / c * dilution / Jy
    )
    return Star(
        wavelengths_nm=knots_nm,
        times_d=jnp.zeros(1),
        flux_density_jy=jnp.asarray(flux_jy)[:, None],
        fixed_diameter_arcsec=angular_diameter_arcsec(radius_m, dist_pc),
        luminosity_Lsun=(radius_m / Rsun2m) ** 2 * (teff_K / _TEFF_SUN_K) ** 4,
        held=held,
    )
