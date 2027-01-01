"""Cooling tracks: what mass and age give, and the tables that are refused."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from skyscapes.cooling import CoolingTrack, CoolingTracks, MagnitudeBand
from skyscapes.io import read_atmo2020_tracks, read_sonora_tracks

# Names, a zero point, a pivot and a width like those of NIRCam F444W.
RED = {"red": MagnitudeBand("NIRCAM-F444W", 184.0, 4401.0, 1024.0)}
MASSES = (0.001, 0.003, 0.01)


def cooling(mass, age):
    """Made-up power laws in the units of the tables."""
    teff = 700.0 * (mass / 0.005) ** 0.8 * (age / 0.1) ** -0.3
    radius = 0.105 * (age / 0.1) ** -0.02 * (mass / 0.005) ** 0.01
    return teff, radius, radius**2 * (teff / 5772.0) ** 4


def red_magnitude(luminosity_Lsun, share):
    """Magnitude of an object with a share of its light in the band."""
    flux = luminosity_Lsun * 3.828e26 / (4 * np.pi * (10 * 3.0856775814913673e16) ** 2)
    width_hz = 2.99792458e8 * 1024.0 / (4401.0**2 * 1e-9)
    return -2.5 * np.log10(share * flux / width_hz / 1e-26 / 184.0)


def ages_of(mass):
    """Lighter objects reach the coldest atmosphere earlier."""
    return np.geomspace(0.001, 400.0 * mass, 12)


def write_atmo(folder, share=0.3):
    """Files of the ATMO 2020 form, hotter than the last atmosphere at the start."""
    paths = []
    for mass in MASSES:
        age = ages_of(mass)
        teff, radius, luminosity = cooling(mass, age)
        red = red_magnitude(luminosity, share)
        red[0] = 0.0
        table = np.column_stack(
            [0 * age + mass, age, teff, np.log10(luminosity), radius, 0 * age + 4, red]
        )
        names = "Mass Age Teff Luminosity Radius Gravity NIRCAM-F444W\n M/Msun Gyr K"
        paths.append(folder / f"{mass}_{share}.txt")
        np.savetxt(paths[-1], table, fmt="%.10e", header=names)
    return paths


def test_a_grid_point_is_returned_and_the_end_of_a_track_is_an_end(tmp_path, precision):
    """Temperature, radius, gravity and magnitude at the coldest point of a track.

    Fails if a logarithm is not undone, if a neighbor that ended earlier spoils a mass
    that has a track, if a cooler object is given in silence, or if the 0 that the
    files write for no magnitude is read as one.
    """
    tracks = read_atmo2020_tracks(write_atmo(tmp_path), bands=RED)
    # Logarithms up to 20 are undone, and the files hold 11 digits.
    rtol = max(300 * np.finfo(precision).eps, 1e-9)
    for mass in MASSES:
        age = ages_of(mass)[-1]
        teff, radius, luminosity = cooling(mass, age)
        found = tracks.at(precision.type(mass), precision.type(age))
        np.testing.assert_allclose(found.teff_K, teff, rtol=rtol)
        np.testing.assert_allclose(
            found.radius_Rearth, radius * 6.957e8 / 6.3781e6, rtol=rtol
        )
        np.testing.assert_allclose(found.luminosity_Lsun, luminosity, rtol=rtol)
        red = red_magnitude(luminosity, 0.3)
        np.testing.assert_allclose(found.absolute_magnitude["red"], red, rtol=rtol)
        np.testing.assert_allclose(
            found.flux_density_jy_10pc["red"],
            184.0 * 10 ** (-0.4 * red),
            rtol=10 * rtol,
        )
        gravity = 6.6743e-11 * mass * 1.988409870698051e30 / (radius * 6.957e8) ** 2
        np.testing.assert_allclose(
            found.log_gravity_cgs, np.log10(100 * gravity), rtol=rtol
        )
    young = tracks.at(MASSES[1], ages_of(MASSES[1])[0])
    assert np.isnan(young.absolute_magnitude["red"]) and young.teff_K > 0

    for mass, age, what in (
        (0.001, 0.5, "older than its cooling track"),
        (0.002, 0.5, "older than its cooling track"),
        (0.003, 0.0005, "before the start"),
        (0.02, 0.1, "0.001 to 0.01 solar masses"),
    ):
        with pytest.raises(eqx.EquinoxRuntimeError, match=what):
            eqx.filter_jit(tracks.at)(mass, age)
    # The made-up laws are powers of age, so the continuation is the law itself.
    old = tracks.at(0.001, 2.0, continue_cooling=True)
    np.testing.assert_allclose(old.teff_K, cooling(0.001, 2.0)[0], rtol=100 * rtol)
    assert np.isnan(old.absolute_magnitude["red"])


@pytest.mark.float64_only(reason="finite differences")
def test_between_the_points_light_balances_and_slopes_are_right(tmp_path):
    """Power laws of mass and age are met between the points, with their slopes.

    Fails if the lines are not straight in the logarithms (2 percent in temperature
    here), or if luminosity no longer matches radius and temperature.
    """
    tracks = read_atmo2020_tracks(write_atmo(tmp_path), bands=RED)
    mass, age = jnp.array([0.0017, 0.006]), jnp.array([0.02, 0.3])
    found = tracks.at(mass, age)
    teff, _, luminosity = cooling(np.asarray(mass), np.asarray(age))
    np.testing.assert_allclose(found.teff_K, teff, rtol=1e-8)
    np.testing.assert_allclose(found.luminosity_Lsun, luminosity, rtol=1e-8)
    check_grads(
        lambda m, t: tracks.at(m, t).teff_K, (mass, age), order=1, rtol=1e-4, eps=1e-7
    )
    slope = jax.grad(lambda m: tracks.at(m, 0.02).teff_K)(0.0017)
    np.testing.assert_allclose(slope, 0.8 * teff[0] / 0.0017, rtol=1e-7)


def test_tables_that_cannot_be_right_are_refused(tmp_path):
    """Fails if a band with more light than the object passes, or a column in another
    unit, such as a radius in Jupiter radii under the name of solar ones.
    """
    with pytest.raises(ValueError, match="holds 7 times all the light"):
        read_atmo2020_tracks(write_atmo(tmp_path, share=7.0), bands=RED)
    age = ages_of(0.003)
    teff, radius, luminosity = cooling(0.003, age)
    good = CoolingTrack(0.003, age, teff, radius, luminosity)
    for track, what in (
        (good._replace(mass_Msun=0.005, radius_Rsun=9.95 * radius), "radius and temp"),
        (good._replace(mass_Msun=0.005, age_Gyr=age[::-1]), "increasing"),
        (good, "one mass"),
    ):
        with pytest.raises(ValueError, match=what):
            CoolingTracks([good, track])


def test_sonora_tracks_are_in_jupiter_radii(tmp_path):
    """Two masses between their headings, with the file's heading ``R/Rsun``.

    Fails if the heading is believed, a heading inside is read as data, or the order
    of luminosity and temperature is that of the other family.
    """
    path = tmp_path / "nc_mass"
    lines = ["   M/MSun      age(Gyr)    log L/Lsun   Teff(K)      log g     R/Rsun \t"]
    for mass in MASSES[:2]:
        lines.append(f"{mass} M_Sun, 1.0 M_Jup \t")
        for age in ages_of(mass):
            teff, radius, luminosity = cooling(mass, age)
            row = [
                mass,
                age,
                np.log10(luminosity),
                teff,
                4,
                radius * 6.957e8 / 7.1492e7,
            ]
            lines.append("\t".join(f"{x:.8f}" for x in row))
    path.write_text("\n".join(lines) + "\n")
    tracks = read_sonora_tracks(path)
    found = tracks.at(0.001, ages_of(0.001)[3])
    teff, radius, _ = cooling(0.001, ages_of(0.001)[3])
    np.testing.assert_allclose(found.teff_K, teff, rtol=1e-4)
    np.testing.assert_allclose(
        found.radius_Rearth, radius * 6.957e8 / 6.3781e6, rtol=1e-4
    )
    assert found.absolute_magnitude == {}
    with pytest.raises(ValueError, match="not an ATMO"):
        read_atmo2020_tracks([path])
