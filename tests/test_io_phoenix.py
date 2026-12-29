"""PHOENIX model-atmosphere loader: units, normalization, interpolation, bands.

The offline tests read four real STScI cdbs nodes (3500, 3600, 5800 and 5900 K)
stored in ``tests/data``: block-averaged by 25 samples outside 4.0 to 5.0
micron, native sampling inside, ``logg`` 4.5 and 5.0 only. Block averaging
conserves the integrated flux. The slow test reads the full-resolution file
from the archive; a cold cache without network skips with a reason, and
``SKYSCAPES_REQUIRE_DATA=1`` turns that skip into a failure.
"""

import os
from pathlib import Path

import equinox as eqx
import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from hwoutils.constants import Rsun2m, h, k_B, nm2m, pc2m, sigma_SB
from hwoutils.constants import c as c_si
from hwoutils.testing import ulps
from optixstuff.spectral import Band, Knots, Quadrature

from skyscapes._tables import midpoint_edges, read_table
from skyscapes.datasets import fetch_castelli_kurucz, fetch_phoenix
from skyscapes.io import (
    atmosphere_surface_flux,
    castelli_kurucz_surface_flux,
    from_castelli_kurucz,
    from_phoenix,
    from_surface_flux,
    phoenix_surface_flux,
)
from skyscapes.io.phoenix import _read_model

DATA = Path(__file__).parent / "data"
SIGMA_SB_TEST = 5.670374419e-8  # typed once here; parity with hwoutils asserted below
REQUIRE_DATA = os.environ.get("SKYSCAPES_REQUIRE_DATA") == "1"


def fixture_path(teff_K: int) -> str:
    return str(DATA / f"phoenixm00_{teff_K}_test.fits")


def photon_energy_flux_w_m2(star, wavelength_nm):
    """Integral of photon flux density times hc/lambda over wavelength."""
    photons = np.asarray(
        star.photon_flux_density(wavelength_nm, jnp.zeros(()), dist_pc=10.0)
    )
    energy_w_m2_nm = photons * h * c_si / (wavelength_nm * 1e-9)
    return np.trapezoid(energy_w_m2_nm, wavelength_nm)


def band_mean(wavelength_nm, values, low_nm, high_nm):
    keep = (wavelength_nm >= low_nm) & (wavelength_nm <= high_nm)
    return values[keep].mean()


def planck_lambda(wavelength_nm, teff_K):
    """Shape of the Planck spectral radiance per wavelength (arbitrary scale)."""
    x = h * c_si / (wavelength_nm * 1e-9 * k_B * teff_K)
    return 1.0 / (wavelength_nm**5 * np.expm1(x))


def co_band_depth_of(wavelength_nm, flux, teff_K):
    """Fractional CO depth of 4.55-4.95 micron relative to 3.95-4.25 micron.

    Both windows are divided by a same-Teff Planck shape first, so a blackbody
    has depth exactly zero.
    """
    keep = (wavelength_nm >= 3900.0) & (wavelength_nm <= 5000.0)
    wavelength_nm = wavelength_nm[keep]
    ratio = flux[keep] / planck_lambda(wavelength_nm, teff_K)
    band = band_mean(wavelength_nm, ratio, 4550.0, 4950.0)
    continuum = band_mean(wavelength_nm, ratio, 3950.0, 4250.0)
    return 1.0 - band / continuum


def co_band_depth(teff_K, logg):
    """CO depth of a fixture model."""
    wavelength_nm, flux = phoenix_surface_flux(teff_K, logg, fetch=fixture_fetch)
    return co_band_depth_of(wavelength_nm, flux, teff_K)


def fixture_fetch(teff_K):
    return fixture_path(teff_K)


def test_a_grid_of_a_model_is_the_middle_of_its_bins():
    """Fails if an end bin is half as wide, or an edge belongs to the bin before."""
    edges = midpoint_edges([500.0, 510.0, 530.0])
    np.testing.assert_array_equal(edges, [495.0, 505.0, 520.0, 540.0])
    values = jnp.array([1.0, 2.0, 3.0])
    read = read_table("bins", jnp.asarray(edges), values, jnp.asarray(edges))
    np.testing.assert_array_equal(read, [1.0, 2.0, 3.0, 3.0])


def test_sigma_parity():
    """Fails if the typed Stefan-Boltzmann constant drifts from hwoutils."""
    np.testing.assert_allclose(SIGMA_SB_TEST, sigma_SB, rtol=1e-9)


@vv.case("stellar-photometry", "code-verification")
@pytest.mark.parametrize(("teff_K", "logg"), [(3500, 5.0), (3600, 5.0), (5800, 4.5)])
def test_surface_flux_integrates_to_sigma_teff4(teff_K, logg):
    """Integrated surface flux equals sigma Teff^4 within 5 percent.

    Truth: the Stefan-Boltzmann law for a model atmosphere that conserves flux.
    Basis: spike. The full-resolution files integrate to 0.994 (3500 K), 0.985
    (3600 K) and 0.970 (5800 K) of sigma Teff^4 over 1.3 nm to 77.6 micron, a
    shortfall of the model flux convergence. The block-averaged copies agree
    to 1e-5. A wrong erg-to-joule, Angstrom-to-nm or cm^2-to-m^2 factor moves
    the integral by 10^3 or more, and a missing pi by 3.

    Fails if the header unit conversion of wavelength or flux is wrong.
    """
    wavelength_nm, flux = phoenix_surface_flux(teff_K, logg, fetch=fixture_fetch)
    bolometric = np.trapezoid(flux, wavelength_nm)
    np.testing.assert_allclose(bolometric, SIGMA_SB_TEST * teff_K**4, rtol=0.05)


@vv.seam("skyscapes", "coronagraphoto")
@vv.case("stellar-photometry", "code-verification")
def test_star_photon_flux_energy_matches_dilution():
    """Energy carried by the Star photon flux times 4 pi d^2 is 4 pi R^2 sigma T^4.

    Truth: Stefan-Boltzmann luminosity of a 0.4 Rsun, 3500 K dwarf at 5 pc.
    Tolerance 5 percent (basis: spike, the 0.6 percent flux shortfall of the
    3500 K model plus trapezoid error on the block-averaged fixture).

    Fails if the surface flux is not diluted by (R / d)^2, or if the Jy and
    photon conversions between the model and ``Star`` are off by a unit.
    """
    teff_K, radius_m, dist_pc = 3500.0, 0.4 * Rsun2m, 5.0
    star = from_phoenix(
        teff_K,
        5.0,
        dist_pc=dist_pc,
        radius_m=radius_m,
        wavelength_range_nm=None,
        fetch=fixture_fetch,
    )
    wavelength_nm, _ = phoenix_surface_flux(teff_K, 5.0, fetch=fixture_fetch)
    energy = photon_energy_flux_w_m2(star, wavelength_nm)
    expected = SIGMA_SB_TEST * teff_K**4 * (radius_m / (dist_pc * pc2m)) ** 2
    np.testing.assert_allclose(energy, expected, rtol=0.05)
    np.testing.assert_allclose(
        star.angular_diameter_arcsec(dist_pc),
        np.degrees(2 * radius_m / (dist_pc * pc2m)) * 3600.0,
        rtol=1e-6,
    )
    assert float(star.luminosity_Lsun) == pytest.approx(
        (radius_m / Rsun2m) ** 2 * (teff_K / 5772.0) ** 4
    )


@vv.case("stellar-photometry", "code-verification")
def test_interpolation_at_a_node_and_between_two():
    """A node returns the node; between two the log fluxes have linear weights.

    Basis: exact-algebra (tolerance is floating-point, rtol 1e-12), away from the
    middle, where exchanged weights would be seen. The gravity is checked on one
    node because the 3500 and 3600 K files both tabulate 4.5 and 5.0.

    Fails if a node picks up weight from its neighbor, or if the blend is
    linear in flux instead of log flux.
    """
    with pytest.raises(ValueError, match="TEFF"):
        phoenix_surface_flux(3550, 5.0, fetch=lambda _: fixture_fetch(3500))
    wl, node = phoenix_surface_flux(3500, 5.0, fetch=fixture_fetch)
    _, logg_nodes, flux_nodes, _ = _read_model(fixture_path(3500))
    np.testing.assert_array_equal(node, flux_nodes[list(logg_nodes).index(5.0)])

    _, upper = phoenix_surface_flux(3600, 5.0, fetch=fixture_fetch)
    _, near = phoenix_surface_flux(3525, 5.0, fetch=fixture_fetch)
    np.testing.assert_allclose(near, node**0.75 * upper**0.25, rtol=1e-12)

    _, low_g = phoenix_surface_flux(3500, 4.5, fetch=fixture_fetch)
    _, near_g = phoenix_surface_flux(3500, 4.6, fetch=fixture_fetch)
    np.testing.assert_allclose(near_g, low_g**0.8 * node**0.2, rtol=1e-12)
    assert wl.size == node.size


def test_out_of_grid_requests_raise():
    """Teff or logg outside the grid and mh != 0 raise instead of clamping.

    Fails if a request outside the registered grid returns the edge model.
    """
    with pytest.raises(ValueError, match="teff_K"):
        phoenix_surface_flux(1500.0, 5.0, fetch=fixture_fetch)
    with pytest.raises(ValueError, match="logg"):
        phoenix_surface_flux(3500.0, 3.0, fetch=fixture_fetch)
    with pytest.raises(ValueError, match="metallicity"):
        phoenix_surface_flux(3500.0, 5.0, mh=-0.5, fetch=fixture_fetch)


@vv.case("stellar-photometry", "code-verification")
def test_co_band_depth_cool_dwarf():
    """The 3500 K dwarf has a CO fundamental depth of 12 percent, twice a Sun's.

    Depth: 1 - (mean of F / Planck over 4.55-4.95 micron) / (mean over
    3.95-4.25 micron), logg 5.0. Expected 0.122 +/- 0.02 (basis: spike on the
    cdbs 3500 K file, 0.1224 full resolution); the 5800 K, logg 4.5 model gives
    0.054, so the cool model must be deeper by a factor above 1.8. A
    blackbody has depth zero by construction, which is the failure this
    loader exists to remove.

    Fails if the model spectrum is read at the wrong wavelength scale or
    column, which moves the CO band out of the window.
    """
    cool = co_band_depth(3500, 5.0)
    sunlike = co_band_depth(5800, 4.5)
    assert cool == pytest.approx(0.122, abs=0.02)
    assert cool > 1.8 * sunlike


def test_star_jit_matches_eager():
    """Jitted and eager Star evaluation of a PHOENIX spectrum agree to 4 ULP.

    Fails if the loaded spectrum holds a non-array leaf or a host-side branch
    that behaves differently under tracing.
    """
    star = from_phoenix(
        3550.0,
        5.0,
        dist_pc=5.0,
        radius_m=0.4 * Rsun2m,
        wavelength_range_nm=(3000.0, 6000.0),
        fetch=fixture_fetch,
    )
    wavelength_nm = jnp.linspace(3900.0, 5000.0, 64)
    time_d = jnp.zeros(())
    eager = star.photon_flux_density(wavelength_nm, time_d, dist_pc=10.0)
    jitted = eqx.filter_jit(lambda s, w, t: s.photon_flux_density(w, t, dist_pc=10.0))(
        star, wavelength_nm, time_d
    )
    np.testing.assert_array_max_ulp(np.asarray(jitted), np.asarray(eager), maxulp=4)


@pytest.mark.slow
def test_archive_node_matches_vendored_copy():
    """The archive file at 3500 K agrees with the vendored block-averaged copy.

    Reads the full-resolution file through pooch (hash-verified), checks the
    full-resolution bolometric flux (0.994 of sigma Teff^4, tolerance 1
    percent, basis: spike) and the CO depth against the vendored copy's
    depth to 0.005 (basis: the copy is block-averaged outside the band
    windows' continuum edge only).

    Fails if the registered hash, URL or file layout no longer matches the
    archive, or the vendored fixture drifts from the real file.
    """
    try:
        path = fetch_phoenix(3500)
    except OSError as error:
        if REQUIRE_DATA:
            raise
        pytest.skip(
            f"data-absent: PHOENIX 3500 K node not cached and no network ({error})"
        )
    wavelength_nm, logg, flux, teff_K = _read_model(path)
    assert teff_K == 3500.0
    full = flux[list(logg).index(5.0)]
    np.testing.assert_allclose(
        np.trapezoid(full, wavelength_nm), SIGMA_SB_TEST * 3500.0**4, rtol=0.01
    )
    depth = co_band_depth_of(wavelength_nm, full, 3500.0)
    assert float(depth) == pytest.approx(float(co_band_depth(3500, 5.0)), abs=0.005)


@pytest.mark.parametrize(
    "teff_K, logg, factor", [(12000.0, 4.0, 1.0), (12125.0, 4.25, 4.0)]
)
def test_castelli_kurucz_synthetic_units_and_missing_gravity(
    tmp_path, teff_K, logg, factor
):
    """Fails if CK04 columns, gravity, log blends, or spectral units are misread.

    Constant F_lambda gives a photon density linear in wavelength. Its bin
    mean equals its central value. Allow 16 roundings for stellar dilution,
    spectral interpolation and unit conversions, plus the depth of the
    weighted sum and its normalization.
    """
    wave_angstrom = np.array([9000.0, 10000.0, 20000.0, 40000.0, 60000.0])
    paths = {}
    # The last one has wavelengths of its own.
    for temperature, scale, moved in (
        (12000, 1.0, 0.0),
        (12250, 4.0, 0.0),
        (12500, 4.0, 5.0),
    ):
        primary = fits.PrimaryHDU()
        primary.header["TEFF"] = temperature
        wave = wave_angstrom + moved
        columns = [
            fits.Column(name="WAVELENGTH", format="D", unit="ANGSTROM", array=wave)
        ]
        for name, value in (("g45", 4 * scale), ("g00", 0.0), ("g40", scale)):
            columns.append(
                fits.Column(name=name, format="D", unit="FLAM", array=np.full(5, value))
            )
        path = tmp_path / f"ckp00_{temperature}.fits"
        fits.HDUList([primary, fits.BinTableHDU.from_columns(columns)]).writeto(path)
        paths[temperature] = str(path)
    star = from_castelli_kurucz(
        teff_K,
        logg,
        dist_pc=10,
        radius_m=Rsun2m,
        wavelength_range_nm=None,
        fetch=paths.__getitem__,
        held="linear",
    )
    wave, flux = atmosphere_surface_flux(
        teff_K, logg, [12000, 12250], paths.__getitem__
    )
    custom = from_surface_flux(
        wave,
        flux,
        teff_K=teff_K,
        dist_pc=10,
        radius_m=Rsun2m,
        wavelength_range_nm=None,
        held="linear",
    )
    np.testing.assert_array_equal(custom.flux_density_jy, star.flux_density_jy)
    with pytest.raises(ValueError, match="bin edges"):
        from_surface_flux(
            wave[:1],
            flux[:1],
            teff_K=teff_K,
            dist_pc=10,
            radius_m=Rsun2m,
            wavelength_range_nm=None,
            held="bins",
        )
    bands = (Band(1300.0, 1700.0), Band(4000.0, 5000.0))
    rule = Quadrature.build(bands, star)
    centers = np.asarray([b.center_nm for b in bands])
    surface = (factor * u.erg / u.cm**2 / u.s / u.AA).to_value(u.W / u.m**2 / u.nm)
    expected = surface * (Rsun2m / (10 * pc2m)) ** 2 * centers * nm2m / (h * c_si)
    np.testing.assert_allclose(
        rule.mean(star.photon_flux_density(rule.nodes_nm, 0.0, dist_pc=10.0)),
        expected,
        rtol=float(ulps(16 + 2 * int(np.ceil(np.log2(rule.nodes_nm.shape[-1]))), 1.0)),
    )
    for bad_temperature, bad_gravity in ((12000, 0.0), (51000, 4.0)):
        with pytest.raises(ValueError):
            castelli_kurucz_surface_flux(
                bad_temperature, bad_gravity, fetch=paths.__getitem__
            )
    with pytest.raises(ValueError, match="metallicity"):
        castelli_kurucz_surface_flux(12000, 4.0, mh=-0.5, fetch=paths.__getitem__)
    with pytest.raises(ValueError, match="share a wavelength grid"):
        castelli_kurucz_surface_flux(12300, 4.0, fetch=paths.__getitem__)
    with pytest.raises(ValueError, match="from_castelli_kurucz"):
        from_phoenix(12500, 4.0, dist_pc=10, radius_m=Rsun2m)


@pytest.mark.slow(
    reason="Downloads two public atmosphere grids for independent model comparison"
)
def test_castelli_kurucz_phoenix_overlap_bin_flux():
    """Fails if ATLAS9 and PHOENIX disagree by more than 5 percent at 1-5 micron.

    These independent atmosphere models need not agree at individual lines.
    Eight contiguous 500 nm bins test their broad infrared normalization at
    10000 K and logg 4.0, using identical radius and distance.
    """
    try:
        ck_path, ph_path = fetch_castelli_kurucz(10000), fetch_phoenix(10000)
    except OSError as error:
        if REQUIRE_DATA:
            raise
        pytest.skip(
            f"data-absent: atmosphere grids not cached and no network ({error})"
        )
    kwargs = dict(
        dist_pc=10.0,
        radius_m=Rsun2m,
        wavelength_range_nm=(900.0, 5100.0),
    )
    ck = from_castelli_kurucz(
        10000, 4.0, fetch=lambda _: ck_path, **kwargs, held="linear"
    )
    ph = from_phoenix(10000, 4.0, fetch=lambda _: ph_path, **kwargs)
    bands = Band(1000.0, 5000.0).split(8)

    @eqx.filter_jit
    def evaluate(star, rule):
        return rule.mean(star.photon_flux_density(rule.nodes_nm, 0.0, dist_pc=10.0))

    ck_flux = evaluate(ck, Quadrature.build(bands, ck))
    ph_flux = evaluate(ph, Quadrature.build(bands, ph))
    print("CK04/PHOENIX bin ratios:", np.asarray(ck_flux / ph_flux))
    np.testing.assert_allclose(ck_flux, ph_flux, rtol=0.05, atol=0)


def test_loaded_knots_are_the_file_grid():
    """Fails if the loader rounds the file grid or crops into a bin.

    Exact digest. The star holds bins: its knots are the float64 midpoints of
    the whole file grid of the fixture node, read here with the FITS reader,
    around the file wavelengths inside the requested range. Rounding them to
    float32, or taking midpoints after the cut, would change the digest.
    """
    star = from_phoenix(
        5800.0,
        4.5,
        dist_pc=10.0,
        radius_m=Rsun2m,
        wavelength_range_nm=(400.0, 900.0),
        fetch=fixture_path,
    )
    with fits.open(fixture_path(5800)) as hdul:
        angstrom = np.asarray(hdul[1].data["WAVELENGTH"], dtype=np.float64)
    wave = (angstrom * u.AA).to_value(u.nm)
    middles = 0.5 * (wave[1:] + wave[:-1])
    ends = 2 * wave[[0, -1]] - middles[[0, -1]]
    edges = np.concatenate((ends[:1], middles, ends[1:]))
    inside = np.flatnonzero((wave >= 400.0) & (wave <= 900.0))
    assert star.held == "bins"
    assert star.knots.digest == Knots(edges[inside[0] : inside[-1] + 2]).digest
