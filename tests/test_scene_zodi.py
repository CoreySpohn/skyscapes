"""Scene holds the local zodi and sky position; an analytic exozodi is a disk."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps

from skyscapes import AYOZodi, Scene
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, FlatStar, Planet, Star


def _scene(**extra):
    planet = Planet(jnp.ones(1), LambertianPhysicalModel(Ag=jnp.array([0.3])))
    return Scene.from_classical(
        FlatStar(1e9),
        (planet,),
        star_mass_Msun=1.0,
        planet_mass_Msun=3e-6,
        dist_pc=10.0,
        a_AU=jnp.array([1.0]),
        e=0.0,
        i_rad=0.5,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.0,
        **extra,
    )


def test_zodi_defaults_to_none_and_is_stored():
    """from_classical and the constructor carry the zodi on the scene."""
    assert _scene().local_zodi is None
    zodi = AYOZodi()
    scene = _scene(local_zodi=zodi)
    assert scene.local_zodi is zodi
    direct = Scene(scene.star, scene.planets, scene.dynamics, local_zodi=zodi)
    assert direct.local_zodi is zodi
    assert "local_zodi: AYOZodi" in repr(scene)
    assert "local_zodi: None" in repr(_scene())


def test_batches_reject_zodi():
    """A zodi has no batch axes, so packing or batching a zodi scene fails."""
    with pytest.raises(ValueError, match="disk or local zodi"):
        Scene.from_scenes([_scene(local_zodi=AYOZodi())])
    batch = Scene.from_scenes([_scene()])
    with pytest.raises(ValueError, match="no local zodi"):
        Scene(
            batch.star,
            batch.planets,
            batch.dynamics,
            valid=batch.valid,
            local_zodi=AYOZodi(),
        )


ARCSEC2RAD = np.pi / (180 * 3600)
H_PLANCK = 6.62607015e-34
# One AB zero point and the Stark et al. (2014) solar absolute V magnitude.
AB_ZERO_JY = 10 ** (-0.4 * 48.60) * 1e4 / 1e7 / 1e-26
MV_SUN = 4.83


def _read(disk, star, wave, east, north, dist_pc):
    return disk.photon_radiance_at(
        wave,
        0.0,
        east,
        north,
        star=star,
        dist_pc=dist_pc,
        inclination_deg=0.0,
        position_angle_deg=0.0,
    )


@pytest.mark.float64_only(reason="float64 photometry reference")
def test_ayo_exozodi_solar_twin_reduces_to_the_flat_ab_law():
    """Regression pin: a flat-AB star of M = 4.83 gives the magnitude-zero AB law.

    This pins the normalization, not the star scaling (the pre-fix law passed
    it too; the non-solar and colour tests below fail on the old law). The
    22 mag arcsec^-2 level is an AB surface brightness at the observing
    wavelength, and M_V,sun = 4.83 is applied in that same AB convention.

    Basis: float64 unit arithmetic, rtol 1e-12 (the log and power round trip
    through the magnitude costs a few ulps). The star is at 10 pc, one AU is
    0.1 arcsec there, and the expected value is built from SI primitives.
    """
    disk = AYOExozodi()
    np.testing.assert_array_equal(disk.spectral_breaks_nm(), np.empty(0))
    waves = jnp.array([450.0, 550.0, 750.0])
    twin = Star(
        wavelengths_nm=waves,
        times_d=jnp.array([0.0]),
        flux_density_jy=jnp.full((3, 1), AB_ZERO_JY * 10 ** (-0.4 * MV_SUN)),
        luminosity_Lsun=1.0,
        interpolation_method="linear",
    )
    zero_ph = AB_ZERO_JY * 1e-26 / (H_PLANCK * np.asarray(waves))
    expected = zero_ph * 3 * 10 ** (-0.4 * 22) / ARCSEC2RAD**2
    got = _read(disk, twin, waves, 0.1, 0.0, 10.0)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=0)
    got = _read(AYOExozodi(6.0, 23.0), twin, waves, 0.0, 0.1, 10.0)
    np.testing.assert_allclose(got, expected * 2 * 10 ** (-0.4), rtol=1e-12, atol=0)


@pytest.mark.float64_only(reason="float64 photometry reference")
def test_ayo_exozodi_matches_stark_2014_eq_c4_for_a_non_solar_star():
    """Eq. C4 at the EEID, written from primitives, for a 25 pc star of M_V = 2.

    Basis: float64, rtol 1e-12. Stark et al. (2014) Eq. C4 gives
    n F0V 10^(-0.4 (MV - MVsun)) 10^(-0.4 x) / L at the EEID, sqrt(L) AU. The
    star's V flux at 10 pc is F0V 10^(-0.4 MV), so the test builds the
    observer flux from a chosen F0V and MV, evaluates the law at the EEID of
    a 6.3 Lsun star and compares with Eq. C4 directly. The exozodi level is 2.
    """
    f0v = 1.1e9  # ph s^-1 m^-2 nm^-1, any value: it cancels against the star
    mv, luminosity, dist_pc, n_zodi = 2.0, 6.3, 25.0, 2.0
    observer_flux = f0v * 10 ** (-0.4 * mv) * (10.0 / dist_pc) ** 2
    eeid_au = np.sqrt(luminosity)
    separation_arcsec = eeid_au / dist_pc
    c4 = (
        n_zodi
        * f0v
        * 10 ** (-0.4 * (mv - MV_SUN))
        * 10 ** (-0.4 * 22)
        / luminosity
        / ARCSEC2RAD**2
    )
    got = _read(
        AYOExozodi(n_zodi),
        FlatStar(observer_flux),
        550.0,
        separation_arcsec,
        0.0,
        dist_pc,
    )
    np.testing.assert_allclose(got, c4, rtol=1e-12, atol=0)


@pytest.mark.float64_only(reason="float64 photometry reference")
def test_ayo_exozodi_follows_the_host_colour_and_flux_scale():
    """The radiance ratio between two wavelengths is the star's, not 1/lambda.

    Basis: float64, rtol 1e-12 for the colour identity (the law is linear in
    the host photon flux density). The flat-AB law has a photon ratio of
    450/750 between these wavelengths; a 4000 K blackbody differs by far
    more than the tolerance.
    """
    star = BlackbodyStar(4000.0, 4.0e8)
    waves = jnp.array([450.0, 750.0])
    disk = AYOExozodi()
    got = np.asarray(_read(disk, star, waves, 0.1, 0.0, 10.0))
    host = np.asarray(star.photon_flux_density(waves, 0.0, dist_pc=10.0))
    np.testing.assert_allclose(got[1] / got[0], host[1] / host[0], rtol=1e-12)
    assert abs(got[1] / got[0] - 450.0 / 750.0) > 0.1 * 450.0 / 750.0
    scaled = BlackbodyStar(4000.0, 4.0e8, flux_scale=3.0)
    np.testing.assert_allclose(
        _read(disk, scaled, waves, 0.1, 0.0, 10.0), 3.0 * got, rtol=1e-12
    )


def test_ayo_exozodi_projected_separation_law():
    """Check r^-2 with physical separation = distance_pc * angle_arcsec.

    Exact powers of two set the ratios; 1e-12 allows JIT rounding at float64
    and float32 gets 32 ulps.
    """
    disk = AYOExozodi()
    distances = jnp.array([10.0, 20.0, 10.0, 20.0])
    separations = jnp.array([0.1, 0.1, 0.2, 0.05])

    # The host is fixed at 10 pc, so its flux scales as distance^-2 and the
    # product with the 10 pc rescaling inside the law leaves the radiance
    # set by the separation alone.
    def read(distance, separation):
        star = FlatStar(1e9 * (10.0 / distance) ** 2)
        return _read(disk, star, 550.0, separation, 0.0, distance)

    base = 1e9 * 10 ** (0.4 * MV_SUN) * 3 * 10 ** (-0.4 * 22) / ARCSEC2RAD**2
    expected = jnp.array([1.0, 0.25, 0.25, 1.0]) * base
    rtol = max(1e-12, float(ulps(32, expected.dtype.type(1))))
    np.testing.assert_allclose(
        jax.vmap(read)(distances, separations), expected, rtol=rtol, atol=0
    )
    np.testing.assert_allclose(
        jax.jit(jax.vmap(read))(distances, separations), expected, rtol=rtol, atol=0
    )


def test_ayo_exozodi_disk_on_a_grid_and_in_a_scene():
    """Wavelength axes lead the sky grid, and Scene forwards to the disk."""
    scene = _scene(disk=AYOExozodi())
    east = jnp.linspace(0.1, 0.5, 4)[:, None]
    north = jnp.linspace(0.1, 0.3, 3)[None, :]
    wave = jnp.array([500.0, 600.0, 700.0])
    got = scene.photon_radiance_at(wave, 0.0, east, north)
    assert got.shape == (3, 4, 3)
    assert np.all(np.asarray(got) > 0)


def test_scene_position_is_read_from_the_frame_and_defaults_to_unplaced():
    """from_classical places the scene on the frame; omitting it leaves it unplaced."""
    assert _scene().ra_deg is None
    assert _scene().dec_deg is None
    placed = _scene(ra_deg=100.0, dec_deg=-20.0)
    np.testing.assert_allclose(placed.ra_deg, 100.0)
    np.testing.assert_allclose(placed.dec_deg, -20.0)
    assert placed.dynamics.frame.ra_deg is placed.ra_deg
    assert "ra_deg" not in vars(placed.star)


def test_from_scenes_refuses_a_mix_of_placed_and_unplaced_scenes():
    """A batch is all placed or all unplaced, never a mix."""
    placed = _scene(ra_deg=100.0, dec_deg=-20.0)
    with pytest.raises(ValueError, match="must all be placed"):
        Scene.from_scenes([placed, _scene()])
    batch = Scene.from_scenes([placed, _scene(ra_deg=10.0, dec_deg=5.0)])
    np.testing.assert_allclose(batch.ra_deg, [100.0, 10.0])
    assert Scene.from_scenes([_scene(), _scene()]).ra_deg is None


def test_table_round_trip_keeps_the_sky_position():
    """to_table and from_table preserve the placed frame and its epoch."""
    batch = Scene.from_scenes([_scene(ra_deg=100.0, dec_deg=-20.0)] * 2)
    back = Scene.from_table(batch.to_table(), template=batch)
    np.testing.assert_allclose(back.ra_deg, [100.0, 100.0])
    np.testing.assert_allclose(back.dec_deg, [-20.0, -20.0])
    assert back.epoch == batch.epoch


def test_scene_sky_frame_is_the_dynamics_frame():
    """Scene.sky_frame is the frame the dynamics own, placed or not."""
    scene = _scene(ra_deg=100.0, dec_deg=-20.0)
    assert scene.sky_frame is scene.dynamics.frame
    assert scene.sky_frame.ra_deg is scene.ra_deg
    assert _scene().sky_frame.ra_deg is None
