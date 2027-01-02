"""Planets and stars from a family of model spectra, against made-up families.

Most tests use a family whose ``ln flux`` is a straight line in one over the temperature
and in gravity, as light far short of its peak is. The blend between models is then
exact, and the truth is the formula at any place in the grid.
"""

import io
import json
import zipfile
from itertools import pairwise
from pathlib import Path

import equinox as eqx
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import Rearth2m, c, h, k_B, pc2m, sigma_SB
from jax.test_util import check_grads
from optixstuff.spectral import Band, Quadrature

from skyscapes.atmosphere_grid import GridAtmosphere, GridAxis, SpectralGrid
from skyscapes.cooling import CoolingTrack, CoolingTracks
from skyscapes.geometry import planet_geometry
from skyscapes.io import (
    mean_photon_flux,
    phoenix_surface_flux,
    read_diamondback_grid,
    read_elf_owl_grid,
    read_phoenix_grid,
)
from skyscapes.physical_model import GridEmissionModel
from skyscapes.scene import BlackbodyStar, CoolingPlanet, GridStar, Planet, Scene

TEFF = (900.0, 1000.0, 1200.0)
GRAVITY = (3.5, 4.0, 4.5, 5.0)
EDGES = 3000.0 * np.exp(np.arange(61) / 2700)
MIDDLES = (EDGES[1:] + EDGES[:-1]) / 2
DIST_PC = 10.0
JUPITER = 11.2  # radii of the Earth


def surface(teff, gravity, wave=MIDDLES):
    """Photon flux density with lines that grow with gravity."""
    wave = np.asarray(wave)
    lines = 1.5 * np.cos(wave * 0.9) * (gravity - 3.0)
    planck = 2 * np.pi * c / (wave * 1e-9) ** 4 * 1e-9
    return planck * np.exp(lines - h * c / (wave * 1e-9 * k_B * teff))


@pytest.fixture(scope="module")
def family():
    """Three temperatures and four gravities on sixty bins of R = 2700."""
    table = [[surface(t, g) for g in GRAVITY] for t in TEFF]
    axes = (GridAxis("teff_K", TEFF), GridAxis("log_gravity_cgs", GRAVITY))
    return SpectralGrid(axes, EDGES, table, source="made up")


def one_scene(star, planet, mass_Msun, **kwargs):
    """Planets on wide orbits at ten parsecs."""
    return Scene.from_classical(
        star,
        (planet,),
        star_mass_Msun=1.0,
        planet_mass_Msun=mass_Msun,
        dist_pc=DIST_PC,
        a_AU=50.0 * jnp.arange(1.0, planet.n_planets + 1),
        e=0.0,
        i_rad=0.5,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.3,
        **kwargs,
    )


def test_models_are_returned_and_places_between_them_blended(family, precision):
    """Every model comes back, and a place between four of them follows the formula.

    Fails if an axis is swapped or read along another coordinate. In float64 a blend
    along T and not 1/T is wrong by 2 percent here. The logarithms are near 55.
    """
    rtol = 400 * np.finfo(precision).eps
    teff, gravity = (a.ravel() for a in np.meshgrid(TEFF, GRAVITY, indexing="ij"))
    nodes = GridAtmosphere(family, teff_K=teff, log_gravity_cgs=gravity)
    truth = [surface(t, g) for t, g in zip(teff, gravity, strict=True)]
    np.testing.assert_allclose(nodes.in_bins(), truth, rtol=rtol)
    between = GridAtmosphere(family, teff_K=1080.0, log_gravity_cgs=4.2)
    truth = surface(1080.0, 4.2)
    np.testing.assert_allclose(between.in_bins(), truth, rtol=rtol)
    edges = jnp.asarray(EDGES, precision)
    np.testing.assert_allclose(between.photon_flux_density(edges[:-1]), truth, rtol)
    np.testing.assert_allclose(between.photon_flux_density(edges[-1]), truth[-1], rtol)


@pytest.mark.float64_only(reason="central differences of a smooth blend")
def test_slopes_in_temperature_and_gravity(family):
    """Fails if a parameter is held fixed or read from the wrong side of a model.

    The slope of ln flux with T is ``hc / (w k T^2)``, exactly. Differences are taken
    at 1e-6 of the value and agree to 1e-6.
    """

    def log_light(teff, gravity):
        body = GridAtmosphere(family, teff_K=teff, log_gravity_cgs=gravity)
        return jnp.log(body.in_bins())

    for place in ((1080.0, 4.2), (950.0, 3.6)):
        check_grads(log_light, place, order=1, rtol=1e-6, eps=1e-4)
    slope = jax.jacfwd(log_light)(1080.0, 4.2)
    np.testing.assert_allclose(
        slope, h * c / (MIDDLES * 1e-9 * k_B * 1080.0**2), rtol=1e-10
    )


def test_what_is_not_in_the_grid_is_refused(family):
    """Places beside the models or the bins, missing and unknown names, empty bins.

    Fails if anything is extrapolated, inside or outside jit.
    """
    with pytest.raises(ValueError, match="outside the models"):
        GridAtmosphere(family, teff_K=899.0, log_gravity_cgs=4.0)
    body = GridAtmosphere(family, teff_K=1000.0, log_gravity_cgs=4.0)

    @eqx.filter_jit
    def at(body, teff, wave):
        body = eqx.tree_at(lambda b: b.parameters["teff_K"], body, teff)
        return body.photon_flux_density(wave)

    assert jnp.all(jnp.isfinite(at(body, jnp.array(1200.0), jnp.array(3010.0))))
    for teff, wave in ((1201.0, 3010.0), (899.0, 3010.0), (1000.0, 2990.0)):
        with pytest.raises(eqx.EquinoxRuntimeError, match=r"outside|extrapolate"):
            at(body, jnp.array(teff), jnp.array(wave))
    clouds = SpectralGrid(
        [GridAxis("f_sed", (1.0, 2.0))], [3e3, 3001.0], [[1.0], [2.0]]
    )
    with pytest.raises(ValueError, match="missing"):
        GridAtmosphere(clouds)
    with pytest.raises(ValueError, match="state teff_K, or"):
        GridAtmosphere(family, log_gravity_cgs=4.0).in_bins()
    with pytest.raises(ValueError, match="unknown"):
        GridAtmosphere(family, teff_K=1000.0, log_gravity_cgs=4.0, f_sed=2.0)
    with pytest.raises(ValueError, match="log_gravity_cgs"):
        GridAtmosphere(family, teff_K=1000.0).in_bins()
    with pytest.raises(ValueError, match="no light"):
        SpectralGrid((), [3000.0, 3001.0], [0.0])
    with pytest.raises(ValueError, match="increase"):
        GridAxis("teff_K", (1000.0, 900.0))


def test_an_atmosphere_without_clouds_is_the_end_of_the_cloud_axis(precision):
    """Fails if an infinite ``f_sed`` gives NaN in a value or in a slope.

    Halfway between 8 and infinity in one over ``f_sed`` is 16.
    """
    grid = SpectralGrid(
        [GridAxis("f_sed", (2.0, 8.0, np.inf))],
        [3e3, 3e3 + 1],
        np.exp([[1.0], [2], [4]]),
    )

    def log_light(f_sed):
        return jnp.log(GridAtmosphere(grid, f_sed=f_sed).in_bins()[0])

    rtol = 20 * np.finfo(precision).eps
    for f_sed, expected in ((8.0, 2.0), (16.0, 3.0), (np.inf, 4.0)):
        value, slope = jax.value_and_grad(log_light)(precision.type(f_sed))
        np.testing.assert_allclose(value, expected, rtol=rtol)
        # ln flux is 4 - 16 / f_sed here.
        if f_sed == 16.0:
            np.testing.assert_allclose(slope, 16 / f_sed**2, rtol=rtol)
        assert np.isfinite(slope)


@pytest.mark.float64_only(reason="an energy sum over 4000 bins of a wide table")
def test_the_light_of_a_black_body_is_that_of_its_temperature():
    """The light in the bins and the light beside them add up to ``sigma T^4``.

    The light beyond the edges is the series of the Planck integral. Fails if the grid
    counts photons for energy, or if light in a part of the range exceeds the whole.
    Bins of 1/800 are read at their middle, good to 1e-6.
    """
    edges = np.geomspace(1000.0, 30000.0, 4001)
    wave = (edges[1:] + edges[:-1]) / 2 * 1e-9
    teff = np.array([500.0, 1000.0, 2000.0])[:, None]
    x = h * c / (wave * k_B * teff)
    grid = SpectralGrid(
        [GridAxis("teff_K", teff[:, 0])],
        edges,
        2 * np.pi * c / wave**4 / np.expm1(x) * 1e-9,
    )

    def share_below(edge_nm):
        x = h * c / (edge_nm * 1e-9 * k_B * teff)
        n = np.arange(1, 200)
        terms = np.exp(-n * x) * (x**3 / n + 3 * x**2 / n**2 + 6 * x / n**3 + 6 / n**4)
        return 15 / np.pi**4 * terms.sum(axis=1)

    beside = share_below(edges[0]) + 1 - share_below(edges[-1])
    share = grid.light_share()
    np.testing.assert_allclose(share + beside, 1.0, rtol=2e-6)
    photons = np.exp(grid.log_flux)
    energy = np.cumsum(photons * h * c / wave * np.diff(edges), axis=1)
    assert np.all(energy < sigma_SB * teff**4)


def test_a_planet_takes_its_gravity_from_mass_and_radius(family, precision):
    """Light at the observer of three planets, one for each temperature of the grid.

    Gravity is ``G M / R^2``, so a fit that moves a radius moves the lines too. Fails
    if the table is split among the planets because their number is that of its first
    axis, if an idle slot leaves the grid, or if a stated gravity that is not the
    planet's own is taken in silence.
    """
    mass_kg = np.array([3.0, 6.0, 9.0]) * 1.898e27
    teff = [950.0, 1000.0, 1180.0]
    gravity = np.log10(6.6743e-11 * mass_kg / (JUPITER * Rearth2m) ** 2 * 100)
    model = GridEmissionModel(GridAtmosphere(family, teff_K=teff))
    star = GridStar(GridAtmosphere(family, teff_K=1200.0, log_gravity_cgs=5.0), 7e8)
    dilution = (JUPITER * Rearth2m / (DIST_PC * pc2m)) ** 2
    rtol = 3000 * np.finfo(precision).eps + 1e-4  # tol: physical, constants typed here
    planet = Planet(jnp.full(3, JUPITER), model)
    quadrature = Quadrature.build([Band(EDGES[i], EDGES[i + 1]) for i in range(5)])
    for valid in ([True, True, True], [True, True, False]):
        scene = one_scene(star, planet, mass_kg / 1.98841e30, valid=jnp.asarray(valid))
        sources = scene.sources(quadrature, scene.resolution(quadrature), jnp.zeros(1))
        got = np.asarray(sources.planets)[..., 0]
        for k in range(3):
            expected = surface(teff[k], gravity[k])[:5] * dilution * valid[k]
            seen = np.moveaxis(got, np.shape(got).index(3), 0)[k]
            np.testing.assert_allclose(
                seen.reshape(5, -1),
                np.repeat(expected[:, None], seen.size // 5, 1),
                rtol=rtol,
            )
    wrong = GridEmissionModel(
        GridAtmosphere(family, teff_K=teff, log_gravity_cgs=[4.0, 4.0, 4.0])
    )
    scene = one_scene(star, Planet(jnp.full(3, JUPITER), wrong), mass_kg / 1.98841e30)
    with pytest.raises(eqx.EquinoxRuntimeError, match="another gravity"):
        scene.sources(quadrature, scene.resolution(quadrature), jnp.zeros(1))


def cooling_tracks():
    """Made-up power laws for 3 to 20 Jupiter masses."""

    def body(mass, age):
        teff = 1000.0 * (mass / 0.008) ** 0.5 * age**-0.1
        return teff, 0.1 * age**-0.02 * (mass / 0.008) ** -0.1

    tracks = []
    for mass in (0.003, 0.008, 0.02):
        age = np.geomspace(0.1, 10.0, 9)
        teff, radius = body(mass, age)
        light = radius**2 * (teff / 5772.0) ** 4
        tracks.append(CoolingTrack(mass, age, teff, radius, light))
    return CoolingTracks(tracks)


def first_bins(scene, count=5):
    """Light of every planet in the first bins of the family, ``(K, bins)``."""
    read = [scene.planet_flux_densities(nm, jnp.zeros(1)) for nm in MIDDLES[:count]]
    return jnp.concatenate(read, 1)


@pytest.mark.float64_only(reason="finite differences")
def test_the_size_and_light_of_a_cooling_planet_follow_from_mass_and_age(family):
    """Radius, temperature, gravity and light are those of the tracks, read by hand.

    One mass moves all of them: its slope through the scene is the central difference,
    1e-5. Fails if an idle slot, of no mass and an impossible age, changes the others or
    breaks a slope, or if a planet of unknown mass shines.
    """
    tracks = cooling_tracks()
    model = GridEmissionModel(GridAtmosphere(family))
    star = BlackbodyStar(5800.0, 7e8)
    mass, age = np.array([0.008, 0.0095]), np.array([1.0, 0.5])
    scene = one_scene(star, CoolingPlanet(age, tracks, model), mass)
    found = tracks.at(mass, age)
    view = planet_geometry(scene, 0.0)
    np.testing.assert_allclose(view.Rp_Rearth, found.radius_Rearth, rtol=1e-12)
    np.testing.assert_allclose(view.teff_K, found.teff_K, rtol=1e-12)
    by_hand = GridAtmosphere(
        family, teff_K=found.teff_K, log_gravity_cgs=found.log_gravity_cgs
    )
    size = (found.radius_Rearth * Rearth2m / (DIST_PC * pc2m)) ** 2
    want = by_hand.in_bins(np.arange(5)) * size[:, None]
    np.testing.assert_allclose(first_bins(scene), want, rtol=1e-12)

    def light(mass):
        idle = jnp.append(mass, 0.0), np.append(age, 1e6)
        planets = CoolingPlanet(idle[1], tracks, model)
        valid = jnp.array([True, True, False])
        return first_bins(one_scene(star, planets, idle[0], valid=valid))

    np.testing.assert_allclose(light(mass)[:2], want, rtol=1e-12)
    np.testing.assert_array_equal(light(mass)[2], 0.0)
    slope = jax.jacfwd(light)(jnp.asarray(mass))
    step = np.array([0.0, 1e-7])
    want = (light(mass + step) - light(mass - step)) / 2e-7
    np.testing.assert_allclose(slope[..., 1], want, rtol=1e-5)
    back = jax.grad(lambda m: light(m).sum())(jnp.asarray(mass))
    np.testing.assert_allclose(back, slope.sum((0, 1)), rtol=1e-10)
    with pytest.raises(eqx.EquinoxRuntimeError, match="solar masses"):
        first_bins(one_scene(star, CoolingPlanet(age, tracks, model), [0.008, 0.0]))


def test_a_temperature_is_stated_or_follows(family):
    """A stated one is kept, and a planet without one is refused."""
    tracks, star = cooling_tracks(), BlackbodyStar(5800.0, 7e8)
    stated = GridEmissionModel(GridAtmosphere(family, teff_K=[1100.0]))
    scene = one_scene(star, CoolingPlanet([1.0], tracks, stated), 0.008)
    model = scene.planets[0].physical_model.at_geometry(planet_geometry(scene, 0.0))
    np.testing.assert_allclose(model.atmosphere.parameters["teff_K"], [1100.0])
    unknown = Planet([JUPITER], GridEmissionModel(GridAtmosphere(family)))
    with pytest.raises(eqx.EquinoxRuntimeError, match="no temperature is known"):
        first_bins(one_scene(star, unknown, 0.008))
    with pytest.raises(ValueError, match="one age per planet"):
        CoolingPlanet(4.5, tracks, stated)


@pytest.mark.float64_only(reason="band rules are built in float64")
def test_contrast_beside_a_star_with_lines_is_the_ratio_of_the_means(family):
    """Bands of five and a half bins, whose edges fall inside bins of both tables.

    The truth is a sum over the cells between the edges of the two tables. Fails if the
    planet's light is taken as a contrast times the star's, which the lines of the star
    change by 10 percent here.
    """
    star_edges = 2990.0 * np.exp(np.arange(150) / 5000)
    middle = (star_edges[1:] + star_edges[:-1]) / 2
    table = 1e26 * (1.0 + 0.9 * np.cos(middle * 1.1))
    grid = SpectralGrid([GridAxis("teff_K", (5800.0,))], star_edges, table[None])
    star = GridStar(GridAtmosphere(grid, teff_K=5800.0), 7e8, flux_scale=0.8)
    body = GridAtmosphere(family, teff_K=[1080.0], log_gravity_cgs=[4.2])
    planet = Planet([JUPITER], GridEmissionModel(body))
    scene = one_scene(star, planet, 0.0)
    bands = [(3002.0, 3008.1), (3010.3, 3016.4)]
    quadrature = Quadrature.build([Band(*b) for b in bands])
    sources = scene.sources(quadrature, scene.resolution(quadrature), jnp.zeros(1))

    def mean(edges, values, band):
        cells = np.clip(edges, *band)
        return np.sum(np.diff(cells) * values) / np.ptp(band)

    def band_light(values):
        return np.sum(np.asarray(values).reshape(2, -1) * quadrature.weights_nm, axis=1)

    seen = band_light(sources.planets) / band_light(sources.star)
    size = (JUPITER * Rearth2m / 7e8) ** 2
    for i, band in enumerate(bands):
        planet_light = mean(EDGES, surface(1080.0, 4.2), band) * size
        star_light = 0.8 * mean(star_edges, table, band)
        np.testing.assert_allclose(seen[i], planet_light / star_light, rtol=1e-10)
        ratio = surface(1080.0, 4.2, middle) * size / (0.8 * table)
        inside = (middle > band[0]) & (middle < band[1])
        assert abs(ratio[inside].mean() / seen[i] - 1) > 0.05
    with pytest.raises(LookupError, match="point-rule"):
        star.calibration_flux_density(Band(*bands[0]), 0.0, dist_pc=DIST_PC)


def fine(teff, gravity):
    """A published spectrum with many lines in a bin [nm, W/m^2/nm]."""
    wave = np.linspace(2950.0, 3100.0, 20001)
    photons = surface(teff, gravity, wave) * (2 + np.cos(wave * 31.0))
    return wave, photons * h * c / (wave * 1e-9)


def direct(teff, gravity):
    """Mean photon density in each bin from a dense sum over the table."""
    wave, flux = fine(teff, gravity)
    photons = flux * wave * 1e-9 / (h * c)
    return np.array(
        [
            np.trapezoid(np.interp(x, wave, photons), x) / (x[-1] - x[0])
            for x in (np.linspace(*pair, 4001) for pair in pairwise(EDGES))
        ]
    )


@pytest.mark.float64_only(reason="sums over the files are in float64")
def test_diamondback_files_from_a_folder_and_from_the_archive(tmp_path):
    """Names, units and order of the published files, and the axes that they make.

    Each bin equals a dense sum over the table to 1e-4. Fails if a gravity, a cloud or a
    metallicity is read from another file, or if a missing model is passed over.
    """
    archive = tmp_path / "spectra.zip"
    with zipfile.ZipFile(archive, "w") as file:
        for t in (1100, 1200):
            for name, tilt in (("f2", 0.0), ("nc", 0.3)):
                wave, flux = fine(t, 4.5 - tilt)
                text = io.StringIO()
                rows = np.stack([wave / 1e3, flux * 1e9], axis=1)[::-1]
                np.savetxt(text, rows, header="a\nb\nc", comments="", fmt="%.12e")
                member = f"spectra/t{t}g316{name}_m-0.5_co1.0.spec"
                file.writestr(member, text.getvalue())
        file.extractall(tmp_path / "folder")
    for path in (archive, tmp_path / "folder"):
        grid = read_diamondback_grid(
            path,
            EDGES,
            teff_K=[1100, 1200],
            log_gravity_cgs=4.5,
            f_sed=[2, np.inf],
            metallicity_dex=-0.5,
        )
        assert [a.name for a in grid.axes] == ["teff_K", "f_sed"]
        for i, t in enumerate((1100, 1200)):
            for j, tilt in enumerate((0.0, 0.3)):
                np.testing.assert_allclose(
                    np.exp(grid.log_flux[i, j]), direct(t, 4.5 - tilt), rtol=1e-4
                )
    with pytest.raises(FileNotFoundError, match=r"t1300g316f2_m0\.0_co1\.0"):
        read_diamondback_grid(archive, EDGES, teff_K=1300, log_gravity_cgs=4.5, f_sed=2)
    with pytest.raises(ValueError, match="no model with log_gravity_cgs"):
        read_diamondback_grid(
            archive, EDGES, teff_K=[1100], log_gravity_cgs=[4.4], f_sed=2
        )


@pytest.mark.float64_only(reason="sums over the files are in float64")
def test_elf_owl_files_of_the_second_version(tmp_path):
    """Names, units and order of the published files. Version 1 is refused."""

    def write(teff, parameters):
        wave, flux = fine(teff, 4.0)
        name = f"spectra_logzz_4.0_teff_{teff}.0_grav_100.0_mh_0.0_co_1.0.nc"
        with h5py.File(tmp_path / name, "w") as file:
            file["wavelength"] = wave[::-1] / 1e3
            file["flux"] = flux[::-1] * 1e10
            file.attrs["planet_params"] = json.dumps(parameters)

    write(500, {"PH3": "remove", "CO2": "updated"})
    write(550, {"PH3": "remove", "CO2": "updated"})
    write(600, {"teff": 600})
    models = dict(log_gravity_cgs=4.0, log_kzz_cgs=4)
    grid = read_elf_owl_grid(tmp_path, EDGES, teff_K=[500, 550], **models)
    np.testing.assert_allclose(np.exp(grid.log_flux[1]), direct(550, 4.0), rtol=1e-4)
    with pytest.raises(ValueError, match="version 1"):
        read_elf_owl_grid(tmp_path, EDGES, teff_K=600, **models)
    with pytest.raises(FileNotFoundError, match=r"teff_575\.0"):
        read_elf_owl_grid(tmp_path, EDGES, teff_K=575, **models)


@pytest.mark.float64_only(reason="sums over the files are in float64")
def test_phoenix_bins_hold_the_photons_of_the_table():
    """Wide bins hold the photons of the table's own bins, at a model and between two.

    The table between models is blended along T there and along 1/T here. Halfway
    between 3500 and 3600 K the two differ by less than 1e-3.
    """
    data = Path(__file__).parent / "data"

    def fetch(teff):
        return str(data / f"phoenixm00_{teff}_test.fits")

    wave, flux = phoenix_surface_flux(3500.0, 4.5, fetch=fetch)
    own = (wave[1:] + wave[:-1]) / 2
    edges = own[np.searchsorted(own, [4100.0, 4200.0, 4300.0])]
    grid = read_phoenix_grid(
        edges, teff_K=[3500, 3600], log_gravity_cgs=[4.5, 5.0], fetch=fetch
    )
    photons = flux * wave * 1e-9 / (h * c)
    for i in (0, 1):
        inside = (wave > edges[i]) & (wave < edges[i + 1])
        cells = np.diff(own)[np.searchsorted(own, wave[inside]) - 1]
        mean = np.sum(photons[inside] * cells) / (edges[i + 1] - edges[i])
        np.testing.assert_allclose(np.exp(grid.log_flux[0, 0, i]), mean, rtol=1e-9)
    body = GridAtmosphere(grid, teff_K=3550.0, log_gravity_cgs=4.5)
    wave, flux = phoenix_surface_flux(3550.0, 4.5, fetch=fetch)
    np.testing.assert_allclose(
        body.in_bins(), mean_photon_flux(wave, flux, edges), rtol=1e-3
    )
