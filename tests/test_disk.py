"""Absolute disk photometry, sky orientation and JAX contracts from primitives."""

import dataclasses
import math
from dataclasses import replace
from typing import ClassVar

import equinox as eqx
import interpax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import arcsec2rad, h
from hwoutils.conversions import jy_to_photons_per_nm_per_m2
from hwoutils.kernels import not_a_knot_operator
from hwoutils.leaves import as_float_leaf
from hwoutils.map_coordinates import map_coordinates
from hwoutils.numerics import eps
from hwoutils.testing import ulps
from optixstuff.grids import Measure, PixelGrid, SkyOrientation, resample
from zodi import DensityDust, SurfaceBrightnessDust

from skyscapes.disk import (
    AbstractDisk,
    AnchoredHenyeyGreensteinPhase,
    AYOExozodi,
    CompositeDisk,
    ExovistaDisk,
    ExovistaRadialProfile,
    GaussianVerticalProfile,
    ParametricDisk,
    TwoPowerLawRadialProfile,
    density_level,
    surface_brightness_level,
    zero_magnitude_photon_flux_density,
)
from skyscapes.scene import FlatStar, Star
from skyscapes.scene.star import AbstractStar

from .conftest import sky_grid

# Face-on, major axis north; a stored cube or the analytic exozodi ignores it.
FACE_ON = {"inclination_deg": 0.0, "position_angle_deg": 0.0}


def solar_star(magnitude=4.83, luminosity=1.0):
    """A host at 10 pc with the stated absolute V magnitude and luminosity."""
    return Star(
        wavelengths_nm=jnp.array([500.0, 550.0, 650.0]),
        times_d=jnp.array([0.0]),
        flux_density_jy=jnp.full((3, 1), 3636.0 * 10 ** (-0.4 * magnitude)),
        luminosity_Lsun=luminosity,
        held="linear",
    )


class _JanskyFlatStar(AbstractStar):
    """A smooth host flat in flux density per frequency, carrying a luminosity."""

    jansky: jax.Array = eqx.field(converter=as_float_leaf)
    luminosity_Lsun: jax.Array = eqx.field(converter=as_float_leaf)
    flux_scale: jax.Array = eqx.field(
        default=1.0, converter=as_float_leaf, kw_only=True
    )
    apparent_spectrum: ClassVar[bool] = True

    def angular_diameter_arcsec(self, dist_pc):
        return jnp.asarray(0.0)

    def _photon_flux_density(self, wavelength_nm, time_d, *, dist_pc):
        return jy_to_photons_per_nm_per_m2(self.jansky, jnp.asarray(wavelength_nm))


def profile(kind="exovista", amplitude=None, order=48, **extra):
    """Gray isotropic disks with support at the reference radius, at any sampling.

    ``"exovista"`` is a ring of ExoVista radial form, ``"augereau"`` a two-power
    belt with the slopes of an Augereau law of ``beta = 1``.
    """
    amplitude = (
        SurfaceBrightnessDust(level=jnp.asarray(3.0))
        if amplitude is None
        else amplitude
    )
    if kind == "exovista":
        surface_density = ExovistaRadialProfile(1.0, 0.3, 0.1, 1.0, 0.1, 3.0, 0.05)
        vertical = GaussianVerticalProfile(math.sqrt(2.0) * 0.03, 1.0, 1.0)
    else:
        surface_density = TwoPowerLawRadialProfile(1.0, 6.0, -4.0, 0.1, 3.0, 0.05)
        vertical = GaussianVerticalProfile(0.03, 1.0, 1.0)
    return ParametricDisk(
        surface_density=surface_density,
        vertical=vertical,
        phase=AnchoredHenyeyGreensteinPhase(g=jnp.array([0.0])),
        amplitude=amplitude,
        n_los_nodes=order,
        **extra,
    )


def point_grid(step=0.01, radius=0.1):
    """The single pixel is at east=radius arcsec for any pixel size."""
    return PixelGrid.regular(
        (1, 1),
        step,
        "arcsec",
        center=(radius / step, 0.0),
        orientation=SkyOrientation(0.0),
    )


@pytest.mark.parametrize("kind", ["exovista", "augereau"])
def test_calibration_anchor_and_pixel_area(kind):
    """Fails for missing calibration, host contrast dialect, or pixel-area factors.

    1e-6 relative is the required LOS bound, checked at orders 24, 48, 96;
    common-point pixel equality is roundoff (2e-14), without interpolation.
    The V zero point is the explicit 3636 Jy monochromatic convention.
    """
    amplitude = SurfaceBrightnessDust(level=3)
    disk, star = profile(kind, amplitude), solar_star()
    zero = 3636.0 * 1e-26 / (6.62607015e-34 * 550e-9) * 1e-9
    omega_arcsec2 = (np.pi / (180 * 3600)) ** 2
    assert h == 6.62607015e-34
    np.testing.assert_allclose(arcsec2rad**2, omega_arcsec2, rtol=2e-15)
    np.testing.assert_allclose(
        zero_magnitude_photon_flux_density(amplitude.passband), zero, rtol=2e-15
    )
    expected = 3 * 10 ** (-0.4 * 22)
    image = disk.photon_radiance(
        550.0, 0.0, star=star, dist_pc=10.0, grid=point_grid(), **FACE_ON
    )
    actual = image.data.item() / zero * omega_arcsec2
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
    np.testing.assert_allclose(
        -2.5 * np.log10(actual), 22 - 2.5 * np.log10(3), rtol=2e-15
    )
    # Hold the calibrated density fixed while doubling the render order; do not
    # recalibrate each rule, which would make this convergence check circular.
    density = DensityDust(
        level=density_level(amplitude, disk, star=star, dist_pc=10.0),
        profile_id=disk.profile_id,
        calibration_id="anchor",
    )
    values = [
        profile(kind, density, order)
        .photon_radiance(
            550.0, 0.0, star=star, dist_pc=10.0, grid=point_grid(), **FACE_ON
        )
        .data.item()
        for order in (24, 48, 96)
    ]
    np.testing.assert_allclose(values, image.data.item(), rtol=1e-6)
    print("LOS order 24/48/96:", np.asarray(values) / values[-1] - 1)
    fine = disk.photon_radiance(
        550.0, 0.0, star=star, dist_pc=10.0, grid=point_grid(0.005), **FACE_ON
    )
    np.testing.assert_allclose(fine.data, image.data, rtol=2e-14)
    pixel_contrast = (
        image.data.item()
        * point_grid().pixel_area
        * omega_arcsec2
        / star.photon_flux_density(550.0, 0.0, dist_pc=10.0)
    )
    expected_pixel = 3 * 10 ** (-0.4 * 22) / 10 ** (-0.4 * 4.83) * 0.010**2
    np.testing.assert_allclose(pixel_contrast, expected_pixel, rtol=1e-6)
    assert image.measure == Measure.density("sr")
    assert image.quantity == "ph s^-1 m^-2 nm^-1"


@pytest.mark.parametrize("kind", ["exovista", "augereau"])
def test_amplitude_round_trip_and_profile_identity(kind):
    """Fails if conversions omit the profile or mix profile normalizations.

    Tolerance 8 ulps of the level in float64: the multiplication and
    division of the two conversions round a few times, measured 1 ulp.
    """
    amplitude = SurfaceBrightnessDust(level=jnp.asarray(3.0))
    disk, star = profile(kind, amplitude), solar_star()
    density = DensityDust(
        level=density_level(amplitude, disk, star=star, dist_pc=10.0),
        profile_id=disk.profile_id,
        calibration_id="round-trip",
    )
    restored = replace(
        amplitude,
        level=surface_brightness_level(
            density, disk, calibration=amplitude, star=star, dist_pc=10.0
        ),
    )
    np.testing.assert_allclose(
        restored.level, amplitude.level, rtol=0, atol=float(ulps(8, 3.0))
    )
    with pytest.raises(ValueError, match="profile_id"):
        profile(kind, replace(density, profile_id="wrong-profile"))
    with pytest.raises(TypeError, match="amplitude"):
        profile(kind, 3.0)


@pytest.mark.parametrize("kind", ["exovista", "augereau"])
def test_host_scaling_once(kind):
    """Fails if a K dwarf's band/bolometric host correction is counted twice.

    K dwarf M_V=7 and L=0.2 at 10 pc; compare at sqrt(0.2) AU.
    The float64 analytic ratios allow 32 rounding operations for magnitude and
    radius conversion, LOS normalization, eight-point band mean and division.
    """
    star = solar_star(magnitude=7.0, luminosity=0.2)
    # The bolometric rule averages the host over the calibration band, so it
    # needs a smooth star here: flat in Jy, whose band mean the eight-point rule
    # reproduces to round-off and whose point value at 550 nm is the same star.
    smooth = _JanskyFlatStar(3636.0 * 10 ** (-0.4 * 7.0), 0.2)
    band = SurfaceBrightnessDust(level=3, luminosity_rule="band")
    bolo = replace(band, luminosity_rule="bolometric")
    grid = point_grid(radius=np.sqrt(0.2) / 10)
    values = [
        profile(kind, a)
        .photon_radiance(550.0, 0.0, star=host, dist_pc=10.0, grid=grid, **FACE_ON)
        .data
        for a, host in ((band, star), (bolo, smooth))
    ]
    solar = (
        profile(kind, band)
        .photon_radiance(
            550.0, 0.0, star=solar_star(), dist_pc=10.0, grid=grid, **FACE_ON
        )
        .data
    )
    # The same physical profile and point cancel, leaving independently stated
    # host luminosities. This also catches a common extra factor in BOTH rules.
    np.testing.assert_allclose(
        values[0] / solar, 10 ** (-0.4 * (7.0 - 4.83)), rtol=32 * eps(solar)
    )
    np.testing.assert_allclose(values[1] / solar, 0.2, rtol=32 * eps(solar))
    ratio = 0.2 / 10 ** (-0.4 * (7.0 - 4.83))
    np.testing.assert_allclose(values[1] / values[0], ratio, rtol=32 * eps(solar))
    np.testing.assert_allclose(
        bolo.at_eeid(host_band_abs_mag=7.0, host_luminosity_lsun=0.2)
        / band.at_eeid(host_band_abs_mag=7.0, host_luminosity_lsun=0.2),
        ratio,
        rtol=8 * eps(solar),
    )
    assert abs(ratio - 1) > 0.1  # doubling the correction is distinguishable


def test_orientation_and_rotated_grid():
    """Fails for swapped PA axes, reversed near side, or detector-axis assumptions.

    PA=0 has nodes north and the near half west; PA=90 has nodes east.
    Cubic resampling uses a 0.0015 arcsec reference: 0.4% peak tolerance
    bounds sampling error at the radial slope breaks, far below axis errors.
    """
    disk, star = profile("augereau"), solar_star()
    disk = eqx.tree_at(lambda d: d.phase.g, disk, jnp.array([0.2]))
    tilted = {"inclination_deg": 60.0, "position_angle_deg": 0.0}
    grid = PixelGrid.regular((81, 81), 0.003, "arcsec", orientation=SkyOrientation(0.0))
    north = disk.photon_radiance(
        550.0, 0.0, star=star, dist_pc=10.0, grid=grid, **tilted
    )
    east, n = grid.orientation.detector_to_sky(*grid.coordinates())
    assert jnp.sum(north.data * n * n) > 2 * jnp.sum(north.data * east * east)
    assert jnp.sum(north.data * (east < 0)) > jnp.sum(north.data * (east > 0))
    data = disk.photon_radiance(
        550.0,
        0.0,
        star=star,
        dist_pc=10.0,
        grid=grid,
        inclination_deg=60.0,
        position_angle_deg=90.0,
    ).data
    assert jnp.sum(data * east * east) > 2 * jnp.sum(data * n * n)
    rotated = replace(grid, orientation=SkyOrientation(30.0))
    reference = PixelGrid.regular(
        (241, 241), 0.0015, "arcsec", orientation=SkyOrientation(0.0)
    )
    ref = disk.photon_radiance(
        550.0, 0.0, star=star, dist_pc=10.0, grid=reference, **tilted
    )
    direct = disk.photon_radiance(
        550.0, 0.0, star=star, dist_pc=10.0, grid=rotated, **tilted
    )
    np.testing.assert_allclose(
        direct.data,
        resample(ref, rotated, reconstruction="cubic").data,
        rtol=0,
        atol=0.004 * direct.data.max(),
    )
    # Both handednesses describe the identical sky when columns are reversed.
    other = disk.photon_radiance(
        550.0,
        0.0,
        star=star,
        dist_pc=10.0,
        grid=replace(grid, orientation=SkyOrientation(0.0, parity=1)),
        **tilted,
    )
    np.testing.assert_allclose(other.data, north.data[:, ::-1], rtol=2e-14, atol=0)


@pytest.mark.parametrize("kind", ["exovista", "augereau"])
def test_jax_radiance_contract(kind):
    """Fails for detached amplitude levels or wavelength-axis broadcasting.

    Allow 32 rounded operations for sky rotation, density and phase evaluation,
    the positive LOS sum and flux scaling. The linear derivative cancels
    its amplitude within four products/divisions. Two wavelength axes survive.
    """
    disk, star, grid = profile(kind), solar_star(), point_grid()
    waves = jnp.array([[510.0, 550.0], [580.0, 620.0]])

    def render(d, w):
        return d.photon_radiance(w, 0.0, star=star, dist_pc=10.0, grid=grid, **FACE_ON)

    eager = render(disk, waves)
    np.testing.assert_allclose(
        eqx.filter_jit(render)(disk, waves).data, eager.data, rtol=32 * eps(eager.data)
    )
    assert eager.leading_axes == ("wavelength_0", "wavelength_1")
    mapped = jax.vmap(lambda w: render(disk, w).data)(waves.ravel())
    loop = jnp.stack([render(disk, w).data for w in waves.ravel()])
    np.testing.assert_allclose(mapped, loop, rtol=32 * eps(eager.data))

    def scalar(level):
        return render(
            eqx.tree_at(lambda d: d.amplitude.level, disk, level), 550.0
        ).data.sum()

    value, gradient = jax.value_and_grad(scalar)(disk.amplitude.level)
    np.testing.assert_allclose(
        gradient, value / disk.amplitude.level, rtol=4 * eps(value)
    )


def test_exovista_disk_flux_shape():
    """Fails if stored pixel contrast is treated as a density or re-area-scaled.

    Two rotations, pixel scaling, bilinear interpolation and area conversion
    take up to 16 rounded operations. The peak sets the absolute scale at
    the null pixel where neighbouring light can enter through interpolation.
    """
    wave = jnp.array([500.0, 550.0, 650.0])
    cube = jnp.arange(3 * 4 * 6, dtype=float).reshape(3, 4, 6) * 1e-10
    grid = PixelGrid.regular((4, 6), 0.01, "arcsec", orientation=SkyOrientation(30.0))
    disk = ExovistaDisk(grid, wave, cube)
    star = solar_star()
    image = disk.photon_radiance(
        wave, 0.0, star=star, dist_pc=10.0, grid=grid, **FACE_ON
    )
    assert image.leading_axes == ("wavelength",)
    expected = cube * star.photon_flux_density(wave, 0.0, dist_pc=10.0)[:, None, None]
    omega = 0.01**2 * (np.pi / (180 * 3600)) ** 2
    np.testing.assert_allclose(
        image.data * omega,
        expected,
        rtol=0,
        atol=float(ulps(16, expected.max())),
    )
    assert isinstance(disk, AbstractDisk)


def test_system_radiance_owns_midplane_override():
    """Fails if Scene ignores its angle or multiplies stellar flux a second time.

    The density-normalized solar anchor at zero inclination is independent of
    system plumbing; tolerance 1e-6 is the LOS calibration convergence bound.
    The zero-disk branch and nested composite use the identical requested grid.
    """
    from skyscapes.disk import CompositeDisk
    from skyscapes.scene import Scene

    disk = profile()
    empty = jnp.empty(0)
    system = Scene.from_classical(
        solar_star(),
        (),
        star_mass_Msun=1.0,
        planet_mass_Msun=empty,
        a_AU=empty,
        e=empty,
        W_rad=empty,
        i_rad=empty,
        w_rad=empty,
        M0_rad=empty,
        dist_pc=10.0,
        disk=CompositeDisk((CompositeDisk((disk,)), disk)),
        midplane_inc_deg=0.0,
        midplane_position_angle_deg=17.0,
    )
    grid = point_grid()
    data = system.photon_radiance(550.0, 0.0, grid=grid).data
    zero = 3636.0 * 1e-26 / (6.62607015e-34 * 550e-9) * 1e-9
    expected = 2 * 3 * 10 ** (-0.4 * 22) * zero / (np.pi / (180 * 3600)) ** 2
    np.testing.assert_allclose(data, expected, rtol=1e-6)
    no_disk = eqx.tree_at(lambda s: s.disk, system, None)
    np.testing.assert_array_equal(
        no_disk.photon_radiance(550.0, 0.0, grid=grid).data, 0.0
    )
    with pytest.raises(ValueError, match="SkyOrientation"):
        system.photon_radiance(550.0, 0.0, grid=replace(grid, orientation=None))


def test_scene_midplane_is_the_one_live_orientation():
    """Fails if a disk keeps its own orientation, ignores the scene's, or mixes them.

    Truth: the scene's midplane leaves are the only orientation. Basis: the
    gradient of the summed radiance on a 16 by 16 grid with respect to
    ``midplane_inc_deg`` matches a central difference at a 1e-4 deg step to
    1e-5 relative (x64; the second-order step error is about 1e-9 relative);
    the standalone read with explicit angles and the composite sum are
    bitwise equal because they run the same operations in the same order.
    """
    from skyscapes.disk import AbstractDisk, CompositeDisk
    from skyscapes.scene import Scene

    names = {f.name for f in dataclasses.fields(ParametricDisk)}
    assert not names & {"inclination_deg", "position_angle_deg"}

    ring = profile("augereau", order=31)
    outer = eqx.tree_at(
        lambda d: d.surface_density.peak_radius_AU, ring, jnp.asarray(1.4)
    )
    composite = CompositeDisk((ring, outer))
    empty = jnp.empty(0)
    scene = Scene.from_classical(
        solar_star(),
        (),
        star_mass_Msun=1.0,
        planet_mass_Msun=empty,
        a_AU=empty,
        e=empty,
        W_rad=empty,
        i_rad=empty,
        w_rad=empty,
        M0_rad=empty,
        dist_pc=10.0,
        disk=composite,
        midplane_inc_deg=60.0,
        midplane_position_angle_deg=35.0,
    )
    assert scene.midplane_inc_deg.dtype == scene.midplane_position_angle_deg.dtype
    assert isinstance(scene.midplane_inc_deg, jax.Array)
    grid = PixelGrid.regular((16, 16), 0.02, "arcsec", orientation=SkyOrientation(0.0))

    def total(inc):
        moved = eqx.tree_at(lambda s: s.midplane_inc_deg, scene, inc)
        return jnp.sum(moved.photon_radiance(550.0, 0.0, grid=grid).data)

    inc = jnp.asarray(60.0)
    gradient = jax.grad(total)(inc)
    step = 1e-4
    central = (total(inc + step) - total(inc - step)) / (2 * step)
    assert float(central) != 0.0
    np.testing.assert_allclose(gradient, central, rtol=1e-5, atol=0)

    angles = {
        "inclination_deg": scene.midplane_inc_deg,
        "position_angle_deg": scene.midplane_position_angle_deg,
    }
    read = dict(star=scene.star, dist_pc=scene.dist_pc, grid=grid, **angles)
    from_scene = scene.photon_radiance(550.0, 0.0, grid=grid).data
    np.testing.assert_array_equal(
        composite.photon_radiance(550.0, 0.0, **read).data, from_scene
    )
    parts = [c.photon_radiance(550.0, 0.0, **read).data for c in composite.components]
    np.testing.assert_array_equal(parts[0] + parts[1], from_scene)
    assert isinstance(composite, AbstractDisk)


@pytest.mark.parametrize("kind", ["exovista", "augereau", "cube", "composite", None])
def test_system_point_radiance_matches_grid(kind):
    """Fails if a disk point uses a different sky frame or wavelength sampling.

    Two rotations, a spectral cubic, bilinear sampling or a density and
    phase evaluation at depths laid by a logarithm and an exponential, a
    positive LOS sum and flux conversion allow 96
    rounded operations. The rotated target lies between native pixels.
    """
    from skyscapes.disk import CompositeDisk
    from skyscapes.scene import Scene

    grid = PixelGrid.regular(
        (3, 4),
        0.005,
        "arcsec",
        center=(19.5, 1.1),
        orientation=SkyOrientation(20.0),
    )
    wave = jnp.array([500.0, 575.0, 650.0])
    if kind in ("cube", "composite"):
        native = replace(
            grid,
            shape=(13, 13),
            center_x=18.0,
            center_y=-9.0,
            orientation=SkyOrientation(70.0),
        )
        cube = 1e-10 * jnp.linspace(1.0, 3.0, 3 * 13 * 13).reshape(3, 13, 13)
        disk = ExovistaDisk(native, wave, cube)
        if kind == "composite":
            disk = CompositeDisk((profile(), disk))
    else:
        disk = None if kind is None else profile(kind)
    empty = jnp.empty(0)
    scene = Scene.from_classical(
        solar_star(),
        (),
        star_mass_Msun=1.0,
        planet_mass_Msun=empty,
        a_AU=empty,
        e=empty,
        W_rad=empty,
        i_rad=empty,
        w_rad=empty,
        M0_rad=empty,
        dist_pc=10.0,
        disk=disk,
        midplane_inc_deg=20.0,
        midplane_position_angle_deg=31.0,
    )
    # Non-knot wavelengths exercise the cube's spectral interpolant.
    query = jnp.array([[520.0], [580.0]])
    east, north = grid.orientation.detector_to_sky(*grid.coordinates())
    expected = scene.photon_radiance(query, 0.0, grid=grid).data
    actual = eqx.filter_jit(scene.photon_radiance_at)(
        query, jnp.asarray(0.0), east, north
    )
    np.testing.assert_allclose(actual, expected, rtol=96 * eps(actual), atol=0)
    if kind == "cube":
        # The input is affine in wavelength, so interpax reproduces linear
        # interpolation. Resample the independent native radiance as before.
        from optixstuff.grids import Image

        contrast = cube[0] + (query - wave[0])[..., None, None] * (
            (cube[-1] - cube[0]) / (wave[-1] - wave[0])
        )
        flux = scene.star.photon_flux_density(query, 0.0, dist_pc=scene.dist_pc)
        radiance = (
            contrast * flux[..., None, None] / (native.pixel_area * arcsec2rad**2)
        )
        native_image = Image(
            radiance,
            native,
            ("wave_row", "wave_column"),
            Measure.density("sr"),
            "ph s^-1 m^-2 nm^-1",
        )
        np.testing.assert_allclose(
            actual, resample(native_image, grid).data, rtol=48 * eps(actual)
        )
    if kind is None:
        np.testing.assert_array_equal(actual, 0.0)


def _scaled_disks():
    """One disk of each kind with a calibrated or tabulated radiance."""
    wavelengths = jnp.array([500.0, 650.0])
    native = PixelGrid.regular((9, 9), 0.1, "arcsec", orientation=SkyOrientation(0.0))
    cube = jnp.linspace(1.0, 2.0, 2 * 81).reshape(2, 9, 9) * 1e-9
    tabulated = ExovistaDisk(native, wavelengths, cube)
    return {
        "exovista": tabulated,
        "parametric": profile("exovista", SurfaceBrightnessDust(level=3)),
        "augereau": profile("augereau", SurfaceBrightnessDust(level=3)),
        "ayo": AYOExozodi(level_zodis=3.0),
        "composite": CompositeDisk(
            (profile("augereau", SurfaceBrightnessDust(level=3)), tabulated)
        ),
    }


@pytest.mark.parametrize(
    "name", ["exovista", "parametric", "augereau", "ayo", "composite"]
)
def test_flux_scale_is_applied_once_in_the_base(name):
    """Fails if the scale is skipped, doubled, not live, or cancelled by calibration.

    Basis: exact equality for the disk's own scale (the public method is the
    hook times one scalar), and linearity to rounding in the star's scale, which a
    disk defined relative to the star must follow even where it is calibrated
    against the star's flux, the analytic exozodi included.
    """
    disk, star = _scaled_disks()[name], solar_star()
    args = (jnp.array([550.0]), 0.0, jnp.array([0.05, 0.1]), jnp.array([0.0, 0.02]))
    kwargs = dict(star=star, dist_pc=10.0, **FACE_ON)
    hook = disk._photon_radiance_at(*args, **kwargs)
    assert float(disk.flux_scale) == 1.0
    np.testing.assert_array_equal(disk.photon_radiance_at(*args, **kwargs), hook)

    scaled = eqx.tree_at(lambda d: d.flux_scale, disk, jnp.asarray(2.5))
    np.testing.assert_array_equal(
        scaled.photon_radiance_at(*args, **kwargs), 2.5 * hook
    )
    grad = eqx.filter_grad(lambda d: jnp.sum(d.photon_radiance_at(*args, **kwargs)))(
        disk
    )
    np.testing.assert_allclose(grad.flux_scale, jnp.sum(hook), rtol=1e-14)

    assert float(jnp.max(jnp.abs(hook))) > 0.0
    brighter = eqx.tree_at(lambda s: s.flux_scale, star, jnp.asarray(2.0))
    follows = disk.photon_radiance_at(*args, star=brighter, dist_pc=10.0, **FACE_ON)
    # The analytic exozodi reads the star through an AB magnitude, whose log and
    # power round trip errs by about the magnitude (up to ~30) times one ulp.
    rtol = max(1e-13, float(ulps(32, hook.dtype.type(1))))
    np.testing.assert_allclose(follows, 2.0 * hook, rtol=rtol)


def test_a_disk_flux_scale_is_checked_finite_not_positive():
    """Fails if a signed scale is refused or a nonfinite one is accepted."""
    assert float(AYOExozodi(3.0, flux_scale=-1.0).flux_scale) == -1.0
    for build in (
        lambda v: AYOExozodi(3.0, flux_scale=v),
        lambda v: replace(profile("augereau"), flux_scale=v),
    ):
        with pytest.raises(ValueError, match="finite"):
            build(jnp.nan)


def _live_disk():
    """A four-knot disk whose cube differs per plane, with a non-uniform grid."""
    wavelengths = jnp.array([450.0, 500.0, 580.0, 700.0, 760.0])
    native = PixelGrid.regular((6, 7), 0.05, "arcsec", orientation=SkyOrientation(20.0))
    rng = np.random.default_rng(3)
    cube = jnp.asarray(rng.uniform(0.5, 2.0, (5, 6, 7)) * 1e-9)
    return ExovistaDisk(native, wavelengths, cube, flux_scale=1.3)


def test_exovista_disk_spline_operator_is_the_interpax_spline():
    """Fails if the derived spline differs from the one interpax would store.

    The two representations apply a five-knot cubic recurrence or a
    five-term dot product. Allow two operations per knot at the largest
    coefficient, including coefficients that cancel to zero.
    """
    disk = _live_disk()
    operator = not_a_knot_operator(disk.knots)
    assert operator.shape == (4, 4, 5)
    derived = jnp.einsum("jkm,myx->kjyx", operator, disk.contrast_cube)
    stored = interpax.CubicSpline(disk.wavelengths_nm, disk.contrast_cube, axis=0).c
    np.testing.assert_allclose(
        derived,
        stored,
        rtol=0,
        atol=float(ulps(2 * operator.shape[-1], jnp.max(jnp.abs(stored)))),
    )


def test_exovista_disk_render_equals_the_stored_spline_render():
    """Fails if the disk extrapolates or misreads the spline within its knots.

    Reference: the full interpax spline evaluated per wavelength, then the same
    bilinear sampling, including both endpoints.
    Allow 32 operations for the five-term coefficient sum, cubic Horner
    evaluation, bilinear weights and radiance scaling in both orders.
    """
    disk = _live_disk()
    stored = interpax.CubicSpline(disk.wavelengths_nm, disk.contrast_cube, axis=0)
    east = jnp.array([0.02, -0.05, 0.1])
    north = jnp.array([0.0, 0.07, -0.04])
    wave = jnp.array([450.0, 499.0, 580.0, 640.0, 760.0])
    star = FlatStar(2.5e9)

    def read(wavelength):
        return disk._photon_radiance_at(
            wavelength, 0.0, east, north, star=star, dist_pc=10.0, **FACE_ON
        )

    with pytest.raises(
        eqx.EquinoxRuntimeError, match="ExovistaDisk cannot extrapolate"
    ):
        read(jnp.array([430.0, 450.0]))
    with pytest.raises(
        eqx.EquinoxRuntimeError, match="ExovistaDisk cannot extrapolate"
    ):
        eqx.filter_jit(read)(jnp.array([760.0, 780.0]))
    # A band edge within the shared wavelength tolerance is the table end.
    np.testing.assert_array_equal(
        read(jnp.array([449.9999, 760.0001])), read(jnp.array([450.0, 760.0]))
    )
    actual = read(wave)
    grid = disk.native_grid
    pixels = grid.unit_to_pixel(*grid.orientation.sky_to_detector(east, north))
    expected = []
    for w in np.asarray(wave):
        plane = stored(w)
        sample = map_coordinates(plane, (pixels.y, pixels.x), order=1)
        flux = star.photon_flux_density(jnp.asarray(w), 0.0, dist_pc=10.0)
        expected.append(sample * flux / grid.cell_area("sr"))
    np.testing.assert_allclose(
        actual, jnp.stack(expected), rtol=32 * eps(actual), atol=0
    )


def test_exovista_disk_cube_is_a_live_leaf_with_exact_gradient():
    """Fails if a change to the cube is ignored or its gradient is wrong.

    The old stored spline made the cube dead (gradient exactly zero). Render
    is linear in the cube, so a central difference along a random direction
    matches the gradient to 1e-8 relative; the path is jitted.
    """
    disk, star = _live_disk(), FlatStar(2.5e9)
    east, north = jnp.array([0.02, -0.05]), jnp.array([0.0, 0.07])
    weights = jnp.array([[1.0, 0.3], [0.5, -0.2], [0.7, 0.9]])

    @jax.jit
    def objective(cube):
        live = eqx.tree_at(lambda d: d.contrast_cube, disk, cube)
        out = live.photon_radiance_at(
            jnp.array([470.0, 600.0, 750.0]),
            0.0,
            east,
            north,
            star=star,
            dist_pc=10.0,
            **FACE_ON,
        )
        return jnp.sum(weights * out)

    cube = disk.contrast_cube
    base = objective(cube)
    assert float(objective(2.0 * cube)) == pytest.approx(2.0 * float(base), rel=1e-12)
    grad = jax.jit(jax.grad(objective))(cube)
    assert float(jnp.max(jnp.abs(grad))) > 0.0
    direction = jnp.asarray(np.random.default_rng(4).normal(size=cube.shape)) * 1e-9
    step = 1e-3
    fd = (objective(cube + step * direction) - objective(cube - step * direction)) / (
        2 * step
    )
    np.testing.assert_allclose(jnp.vdot(grad, direction), fd, rtol=1e-8)
    assert not any(
        "interp" in name or name == "wavelengths_nm"
        for name in (f.name for f in dataclasses.fields(disk))
    )


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_a_grid_centre_beside_a_sample_keeps_its_offset(jit):
    """Fails if a sub-pixel offset of 1.5e-8 pixels is lost before the read.

    Truth: the point read at the offset itself, east and north of the star by
    2**-26 of a pixel. Thirty-two roundings cover the color and the inverse
    square law.
    """
    centre = 1 + 2**-26
    grid = replace(sky_grid(2, 2, 0.12), center_x=centre, center_y=centre)
    offset = (1 - centre) * grid.step
    disk = AYOExozodi(3.0)
    read = dict(
        star=FlatStar(4.0), dist_pc=10.0, inclination_deg=10.0, position_angle_deg=10.0
    )

    def image(disk):
        return disk.photon_radiance(jnp.asarray(560.0), 10.0, grid=grid, **read).data

    actual = (eqx.filter_jit(image) if jit else image)(disk)[1, 1]
    expected = disk.photon_radiance_at(
        jnp.asarray(560.0), 10.0, jnp.asarray(offset), jnp.asarray(offset), **read
    )
    assert np.isfinite(actual)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=float(ulps(32, expected)))
