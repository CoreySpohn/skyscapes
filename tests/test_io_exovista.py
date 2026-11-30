"""skyscapes.io.exovista -- ExoVista FITS to scene.System."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from hwoutils.epoch import Epoch
from hwoutils.precision import precision_of

from skyscapes.disk import ExovistaDisk
from skyscapes.io import (
    from_exovista,
    get_earth_like_planet_indices,
)
from skyscapes.scene import Planet, Scene, Star


def test_from_exovista_returns_scene_system(fits_fixture):
    """from_exovista returns a scene.System instance."""
    sys_obj = from_exovista(fits_fixture)
    assert isinstance(sys_obj, Scene)


def test_from_exovista_star_is_spectrum_star(fits_fixture):
    """Fails if the star loses its type or the scene loses the stellar mass."""
    sys_obj = from_exovista(fits_fixture)
    assert isinstance(sys_obj.star, Star)
    assert sys_obj.star_mass_Msun > 0.0


def test_from_exovista_planets_are_tuple(fits_fixture):
    """Planets is a non-empty tuple of scene.Planet."""
    sys_obj = from_exovista(fits_fixture)
    assert isinstance(sys_obj.planets, tuple)
    assert len(sys_obj.planets) > 0
    for p in sys_obj.planets:
        assert isinstance(p, Planet)


def test_from_exovista_planets_coplanar_with_disk(fits_fixture):
    """Loaded planets are coplanar with the disk midplane.

    Each planet's orbital inclination matches the system midplane inclination
    (within the small mutual spread). Regression guard for the double
    sky-rotation bug that tilted every planetary system off its disk.
    """
    sys_obj = from_exovista(fits_fixture)
    disk_inc = sys_obj.midplane_inc_deg
    for inc in sys_obj.dynamics.orbits.to_classical()["i_rad"]:
        i_deg = float(jnp.rad2deg(inc))
        # The disk plane is i == disk_inc (or its 180 - i mirror).
        delta = min(abs(i_deg - disk_inc), abs(i_deg - (180.0 - disk_inc)))
        assert delta < 8.0, (
            f"planet inclination {i_deg:.1f} deg not coplanar with disk "
            f"midplane {disk_inc:.1f} deg"
        )


def test_from_exovista_disk_is_exovista_disk(fits_fixture):
    """Loaded disk is an ExovistaDisk."""
    sys_obj = from_exovista(fits_fixture)
    assert isinstance(sys_obj.disk, ExovistaDisk)


def test_from_exovista_load_disk_false_skips_disk(fits_fixture):
    """load_disk=False leaves Scene.disk as None."""
    sys_obj = from_exovista(fits_fixture, load_disk=False)
    assert sys_obj.disk is None


def test_from_exovista_zodi_default_custom_and_none(fits_fixture):
    """The zodi keyword defaults to AYOZodi, takes any local zodi, or None."""
    from skyscapes import AYOZodi, LeinertZodi

    default = from_exovista(fits_fixture, load_disk=False)
    assert isinstance(default.local_zodi, AYOZodi)
    assert default.local_zodi.surface_brightness_mag_arcsec2 == 22.0
    custom = from_exovista(
        fits_fixture,
        load_disk=False,
        local_zodi=AYOZodi(surface_brightness_mag_arcsec2=21.5),
    )
    assert custom.local_zodi.surface_brightness_mag_arcsec2 == 21.5
    assert isinstance(
        from_exovista(
            fits_fixture, load_disk=False, local_zodi=LeinertZodi()
        ).local_zodi,
        LeinertZodi,
    )
    assert (
        from_exovista(fits_fixture, load_disk=False, local_zodi=None).local_zodi is None
    )
    assert default.disk is None
    assert isinstance(from_exovista(fits_fixture).disk, ExovistaDisk)


@pytest.mark.float32_only(reason="needs float64 off at import and on at the call")
def test_from_exovista_default_zodi_takes_the_precision_of_the_call(fits_fixture):
    """Fails if the default local zodi is built once, at import.

    Truth: the precision contract, under which a scene loaded with float64
    enabled holds float64 leaves only. A default built at import in float32
    mixes with the float64 scene and ``precision_of`` raises. Exact: dtypes.
    """
    with jax.enable_x64(True):
        scene = from_exovista(fits_fixture, load_disk=False)
        assert precision_of(scene) == np.float64


def test_from_exovista_only_earths_filters(fits_fixture):
    """only_earths=True keeps only Earth-like planets."""
    sys_obj_all = from_exovista(fits_fixture)
    sys_obj_earths = from_exovista(fits_fixture, only_earths=True)
    assert len(sys_obj_earths.planets) <= len(sys_obj_all.planets)


def test_from_exovista_respects_planet_indices(fits_fixture):
    """Explicit planet_indices controls the set of planets loaded."""
    sys_obj = from_exovista(fits_fixture, planet_indices=[0, 2])
    assert len(sys_obj.planets) == 2


def test_get_earth_like_planet_indices_returns_list(fits_fixture):
    """Earth-like filter produces a list of integer planet indices."""
    idx = get_earth_like_planet_indices(fits_fixture)
    assert isinstance(idx, list)
    assert all(isinstance(i, int) for i in idx)


def test_from_exovista_positions_runnable(fits_fixture):
    """Sanity: a Scene loaded from FITS can be propagated."""
    sys_obj = from_exovista(fits_fixture, planet_indices=[0])
    t0 = sys_obj.dynamics.orbits.epoch_d
    pos = sys_obj.positions(jnp.atleast_1d(t0))
    assert pos.shape[0] == 2
    assert pos.shape[2] == 1


@pytest.mark.parametrize(
    ("mode", "expected_contrast", "expected_flux"),
    [
        (
            "time",
            [
                [2.356564187987321e-10, 2.56341309788488e-10, 1.8167898333894579e-10],
                [5.670880637443406e-12, 1.5466097976366512e-10, 1.3689403177376184e-10],
                [5.45207491898194e-10, 3.7782533688573034e-10, 2.0653046850982173e-10],
            ],
            [
                [0.00018996762923968123, 0.00020664215787096466, 0.0001464552755384602],
                [4.571416963254523e-06, 0.00012467549074775237, 0.0001103531777563576],
                [
                    0.00043950330403718193,
                    0.00030457300454933436,
                    0.00016648858396715383,
                ],
            ],
        ),
    ],
)
def test_exovista_flux_preserved_with_standard_phase(
    fits_fixture, mode, expected_contrast, expected_flux
):
    """Preserve imported spectra while exposing the standard phase angle.

    The 600 nm contrasts and photon fluxes are recorded outputs for demo
    planets 0, 2, 4 at FITS epochs 0, 10, 25. Time-indexed spectra must be
    unchanged by corrections to the imported orbit. The tolerance allows
    float32 solver tables on any backend.

    Green (1985), Spherical Astronomy, ch. 17; Brandt et al. (2021),
    AJ 162, 186: raw z points away. Brown (2005), ApJ 624, 1010, Eq. 4
    uses the standard star-planet-observer phase angle.
    """
    system = from_exovista(
        fits_fixture, planet_indices=[0, 2, 4], load_disk=False, planet_spectra=mode
    )
    times = jnp.asarray(system.epoch.days(jd=[2451545.0, 2451645.0, 2451795.0]))
    np.testing.assert_allclose(
        system.contrasts(600.0, times), expected_contrast, rtol=1e-6, atol=0
    )
    np.testing.assert_allclose(
        system.planet_flux_densities(600.0, times), expected_flux, rtol=1e-6, atol=0
    )
    ephemeris = system.ephemeris(times)
    for target in jnp.asarray(system.body_index, dtype=int) + 1:
        raw = ephemeris.position_AU[target] - ephemeris.position_AU[0]
        phase = ephemeris.phase_angle_rad(target)
        dist = ephemeris.distance_AU(target)
        np.testing.assert_allclose(jnp.cos(phase), raw[..., 2] / dist, atol=1e-6)


def test_exovista_disk_and_planet_share_east_north_chart(fits_fixture):
    """Image and orbit second moments have the same projected major axis.

    Sky PA runs north through east (-column), modulo 180 deg.
    The demo disk and outer orbit need not align exactly: the planets have
    small mutual inclinations and the brightness weights disk structure.
    The measured axes are 122.66 deg (disk) and 121.54 deg (outer orbit).
    A 3 deg tolerance allows their 1.12 deg spread but rejects the mirrored
    image at 57.34 deg (64.20 deg from the orbit, modulo 180).
    """
    system = from_exovista(fits_fixture)
    disk = system.disk
    brightness = np.asarray(
        disk.photon_radiance(
            jnp.asarray(550.0),
            jnp.asarray(system.epoch.days(jd=2451545.0)),
            star=system.star,
            grid=disk.native_grid,
            dist_pc=system.dist_pc,
            inclination_deg=system.midplane_inc_deg,
            position_angle_deg=system.midplane_position_angle_deg,
        ).data,
        dtype=float,
    )
    row, col = np.indices(brightness.shape, dtype=float)

    def major_axis_angle(x, y, weights):
        """Brightness-weighted central second-moment axis, modulo 180 deg."""
        x = x - np.average(x, weights=weights)
        y = y - np.average(y, weights=weights)
        xx = np.average(x * x, weights=weights)
        yy = np.average(y * y, weights=weights)
        xy = np.average(x * y, weights=weights)
        return np.degrees(0.5 * np.arctan2(2 * xy, yy - xx)) % 180

    disk_angle = major_axis_angle(-col, row, brightness)
    target = int(jnp.argmax(system.dynamics.orbits.a_AU)) + 1
    period = system.dynamics.orbits.period_d[target - 1]
    times = system.dynamics.orbits.epoch_d[target - 1] + period * jnp.linspace(
        0.0, 1.0, 1024, endpoint=False
    )
    ephemeris = system.ephemeris(times)
    east, north = map(np.asarray, ephemeris.offset_arcsec(target))
    orbit_angle = major_axis_angle(east, north, np.ones_like(east))
    difference = abs((disk_angle - orbit_angle + 90) % 180 - 90)
    assert difference < 3.0, (
        f"disk major axis {disk_angle:.2f} deg vs planet orbit "
        f"{orbit_angle:.2f} deg: {difference:.2f} deg apart in the east/north chart"
    )

    # The axis angle is blind to a row-for-column mistake (both mirrors map
    # theta to 180 - theta). The near, forward-scattering half of the disk
    # lies on the side of the major axis where the orbit is toward the
    # observer, which a row flip would move across the axis. Measured: the
    # brightness centroid sits 10.6 px toward that side.
    r_sky = np.asarray(ephemeris.position_AU[target] - ephemeris.position_AU[0]).T
    near = r_sky[:2, r_sky[2] < 0].mean(axis=1)
    near = near / np.hypot(*near)
    centre = (np.array(brightness.shape, dtype=float) - 1) / 2
    offset = np.average(
        -(col - centre[1]) * near[0] + (row - centre[0]) * near[1], weights=brightness
    )
    assert offset > 2.0, (
        f"disk near side lies {offset:.2f} px from the orbit's near side"
    )


def test_exovista_cube_is_used_as_written(fits_fixture):
    """FITS rows are north and columns west; no spatial flip at load."""
    disk = from_exovista(fits_fixture).disk
    with fits.open(fits_fixture) as hdul:
        expected = hdul[2].data[:-1].astype(np.float32)
    np.testing.assert_array_equal(disk.contrast_cube, expected)


def test_exovista_supplied_epoch_keeps_absolute_dates(fits_fixture):
    """A supplied scene epoch moves the time origin, not the scene.

    The same Julian dates give the same sky positions and contrasts whether
    the epoch is the file's first timestamp or one 1000.25 days earlier.
    The quarter-day offsets and their bracketing demo knots have exact binary
    representations, so translating them preserves the reads exactly.
    """
    kwargs = dict(planet_indices=[0, 2], load_disk=False, planet_spectra="time")
    default = from_exovista(fits_fixture, **kwargs)
    shared = Epoch(2450544.0, 0.75)
    moved = from_exovista(fits_fixture, **kwargs, epoch=shared)
    assert moved.epoch == shared
    dates = [2451545.0, 2451645.5, 2451795.0]
    t_default = jnp.asarray(default.epoch.days(jd=dates))
    t_moved = jnp.asarray(moved.epoch.days(jd=dates))
    np.testing.assert_array_equal(t_moved - t_default, 1000.25)
    np.testing.assert_array_equal(
        moved.positions(t_moved), default.positions(t_default)
    )
    np.testing.assert_array_equal(
        moved.contrasts(600.0, t_moved), default.contrasts(600.0, t_default)
    )
