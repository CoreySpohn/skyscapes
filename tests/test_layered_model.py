"""Planets whose light is computed from their gases, clouds, ground and heat.

The gases are invented, so that no list of lines is needed, apart from the last tests,
which take those of HITRAN if they were downloaded before.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import equinox as eqx
import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
import pytest
from exojax.database.multimol import database_path_hitran12
from hwoutils.constants import G_si, Mearth2kg, Msun2kg, Rearth2AU, Rearth2m, pc2AU
from hwoutils.constants import c as C
from hwoutils.constants import h as H
from hwoutils.constants import k_B as KB

from skyscapes.geometry import Geometry
from skyscapes.physical_model import (
    LambertianPhysicalModel,
    LayeredPhysicalModel,
    lambert_phase,
)
from skyscapes.physical_model.atmosphere import (
    EARTH_MODERN_VMRS,
    Atmosphere,
    Column,
    ConstantProfile,
    EpochCover,
    EvenCover,
    FlatSurface,
    GasOpacity,
    GrayCloud,
    MieCloud,
    NoCloud,
    Opacities,
    PartialPressureProfile,
    PolynomialTPProfile,
    PowerLawTPProfile,
    RemainderProfile,
    TroposphericProfile,
    WavelengthDependentSurface,
    vmr_dict_to_earth_profile_dict,
)
from skyscapes.physical_model.atmosphere.cia import TabulatedCIA
from skyscapes.scene import FlatStar, Planet, Scene

pytestmark = pytest.mark.float64_only(reason="the solve with directions is in float64")

WAVES = 24
EARTH = Mearth2kg / Msun2kg


class Band:
    """A band of made-up lines that grows with pressure and temperature."""

    def __init__(self, size, waves=WAVES):
        self.shape = size * jnp.exp(-((jnp.linspace(-3, 3, waves)) ** 2))

    def xsmatrix(self, temperature, pressure, share):
        """Cross-section [cm^2/molecule], ``(layers, waves)``."""
        grows = (temperature / 300.0) ** 2 * (pressure / 1.0) ** 0.5
        return grows[:, None] * self.shape


def invented(low_nm=500.0, high_nm=700.0, layers=8, pairs=None, size=3e-24):
    """Opacities of nitrogen, which scatters, and water, which absorbs in a band."""
    nu = np.geomspace(1e7 / high_nm, 1e7 / low_nm, WAVES)
    scatters = 4e-27 * (nu / 18000.0) ** 4
    gases = {
        "N2": GasOpacity(28.0, None, scatters),
        "H2O": GasOpacity(18.0, Band(size), 0.7 * scatters),
        "O2": GasOpacity(32.0, None, scatters),
    }
    return Opacities(nu, np.geomspace(1e-4, 2.0, layers + 1), gases, pairs or {})


def air(**changes):
    """One Earth with water, a ground and a cloud."""
    fields = dict(
        gases={
            "N2": PartialPressureProfile(0.0),
            "H2O": TroposphericProfile(-2.0, -5.0, -0.7, 0.2),
        },
        tp_profile=PowerLawTPProfile(288.0, 0.15),
        surface=FlatSurface(jnp.log10(0.2)),
        clouds=GrayCloud(-0.3, 0.5, ssa=0.99, g=0.6),
        log_gravity_cgs=jnp.log10(G_si * Mearth2kg / Rearth2m**2 * 100),
    )
    return Atmosphere(**(fields | changes))


def layered(directions=3, atmosphere=None, **opacities):
    """A planet for tests of anything else. Its heat is that of 288 K."""
    return LayeredPhysicalModel(
        air() if atmosphere is None else atmosphere, invented(**opacities), directions
    )


def seen(phase=(0.0, 1.0), **changes):
    """One planet of the size of the Earth at some phases, 1 AU from its star."""
    return Geometry.at_phase(jnp.asarray(phase, float)[None], 1.0, 1.0, **changes)


def planck(wavelength_nm, temperature_K):
    """Photon radiance of a black body [ph/s/m^2/nm/sr]."""
    wave = np.asarray(wavelength_nm) * 1e-9
    return 2e-9 * C / wave**4 / np.expm1(H * C / (wave * KB * temperature_K))


def orbit(model, *, times_d=None, mass=EARTH, **changes):
    """A scene with one planet of 1 Earth radius on a circle of 1 AU, edge on."""
    options = dict(
        star_mass_Msun=1.0,
        planet_mass_Msun=jnp.array([mass]),
        dist_pc=10.0,
        a_AU=jnp.ones(1),
        e=0.0,
        i_rad=np.pi / 2,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.3,
    )
    star = changes.pop("star", FlatStar(3.0))
    planet = Planet(jnp.ones(1), model)
    return Scene.from_classical(star, (planet,), **(options | changes))


@pytest.mark.medium(reason="solves layers for both lights")
def test_what_an_isothermal_planet_does_not_reflect_it_sends_out():
    """Kirchhoff's law through a Scene, for gas, two skies and ground of 1500 K.

    The heat is that of a black ball, less the part of even light that the planet sends
    back. That part is the integral of its reflected light over all directions, so the
    two lights hold each other, and with them every factor of radius and distance.
    Tolerance: 1e-3, stated before the first run, for 32 phases and 8 directions.
    """
    hot = 1500.0
    sky = Column(clouds=NoCloud())
    planet = air(
        tp_profile=PolynomialTPProfile([hot]), columns=(sky,), cover=EvenCover([0.3])
    )
    model = layered(8, planet)
    scene = orbit(model)
    x, weight = np.polynomial.legendre.leggauss(32)
    phases, weight = np.pi * (x + 1) / 2, np.pi * weight / 2
    times = np.linspace(0, 365.25, 2001)
    angles = np.unwrap(scene.ephemeris(times).phase_angle_rad(1, 0))
    half = slice(np.argmin(angles), np.argmax(angles) + 1)
    if half.stop <= half.start + 1:  # the year starts past full phase
        half = slice(np.argmin(angles), None)
    times = np.interp(phases, angles[half], times[half])
    angles = np.asarray(scene.ephemeris(times).phase_angle_rad(1, 0))
    np.testing.assert_allclose(angles, phases, atol=1e-5)
    waves = model.knots.nm[[2, 12, 21]]  # between its points Planck's curve bends
    contrast = np.stack([scene.reflected_contrasts(w, times)[0] for w in waves])
    back = 2 * (contrast * np.sin(angles)) @ weight / Rearth2AU**2
    heat = np.stack([scene.own_flux_densities(w, times[:2])[0] for w in waves])
    black = np.pi * planck(waves, hot) * (Rearth2AU / (10 * pc2AU)) ** 2
    assert np.ptp(back) > 0.05
    np.testing.assert_allclose(heat[:, 0], heat[:, 1], rtol=1e-12)
    np.testing.assert_allclose(heat[:, 0] / black, 1 - back, rtol=1e-3)


@pytest.mark.parametrize(
    "directions",
    ["column", pytest.param(4, marks=pytest.mark.medium(reason="solves layers"))],
)
def test_clear_air_over_a_ground_is_a_matte_ball(directions):
    """A planet whose gas does nothing has the light and the heat of its ground.

    The ground is brighter in the red and glows at a temperature of its own. A cloud of
    no depth changes nothing, and neither does moving it: its slope is zero, not NaN.
    """
    spectrum = WavelengthDependentSurface(
        -0.5, [400.0, 800.0], [0.2, 1.0], temperature_K=1400.0
    )
    clear = air(surface=spectrum, clouds=GrayCloud(-1.0, -jnp.inf))
    nothing = invented(size=0.0).without_rayleigh()
    model = LayeredPhysicalModel(clear, nothing, directions)
    wave, view = model.knots.nm[[1, 12, -2]], seen()
    albedo = 10**-0.5 * np.interp(wave, [400, 800], [0.2, 1.0])
    phase = lambert_phase(view.phase_rad)[..., None]
    want = 2 / 3 * albedo * phase * Rearth2AU**2
    # The quadrature over the disk.
    got = model.reflected_contrast(wave, view)
    np.testing.assert_allclose(got, want, rtol=2e-3)
    glow = np.pi * (1 - albedo) * planck(wave, 1400.0) * (Rearth2AU / 10 / pc2AU) ** 2
    heat = model.own_flux_density(wave, view)
    np.testing.assert_allclose(heat, glow * np.ones((1, 2, 1)), rtol=1e-4)

    def brightness(deck):
        where = lambda m: m.atmosphere.clouds.log_pressure_bar  # noqa: E731
        return eqx.tree_at(where, model, deck).photon_flux_density(
            600.0, view, FlatStar(3.0)
        )[0, 1]

    value, slope = jax.value_and_grad(brightness)(jnp.asarray(-0.5))
    here = model.photon_flux_density(600.0, view, FlatStar(3.0))[0, 1]
    np.testing.assert_allclose(value, here, rtol=1e-12)
    assert slope == 0.0


def test_colliding_oxygen_darkens_by_the_square_of_the_air():
    """Pure oxygen of 250 K over a ground, at 1 and 2 bar.

    Nothing scatters, so the ground is seen through the air twice and the light at full
    phase falls by ``3 int mu^2 exp(-2 depth / mu)``, with the depth
    ``k (p / k_B T)^2 H / 2``. Fails if the depth goes as the density, if its weight is
    that of dry air, or if the absorption is not in the light. Twelve directions: with
    eight the light is 0.11 percent off, and with six 0.21.
    """
    size, mu = 3e-46, np.polynomial.legendre.leggauss(200)
    mu, weight = (mu[0] + 1) / 2, mu[1] / 2
    table = (jnp.full((2, WAVES), size * 1e35, float).at[:, WAVES // 2 :].set(0.0),)
    pairs = {
        "O2-O2": TabulatedCIA(("O2", "O2"), (jnp.array([200.0, 300.0]),), table, WAVES)
    }
    opacities = invented(layers=90, pairs=pairs).without_rayleigh()
    for bar in (1.0, 2.0):
        planet = air(
            gases={"O2": PartialPressureProfile(np.log10(bar))},
            tp_profile=PolynomialTPProfile([250.0]),
            clouds=NoCloud(),
            log_gravity_cgs=3.0,
        )
        model = LayeredPhysicalModel(planet, opacities, 12, lights={"reflected"})
        clear, dark = model.reflected_contrast(jnp.array([510.0, 690.0]), seen([0.0]))[
            0, 0
        ]
        thermal = KB * 1e7 * 250.0
        height = thermal / (32.0 * 1.66053906660e-24 * 1e3)
        depth = size * (bar * 1e6 / thermal) ** 2 * height / 2
        expected = 3 * np.sum(weight * mu**2 * np.exp(-2 * depth / mu))
        assert 0.3 < expected < 0.95
        np.testing.assert_allclose(dark / clear, expected, rtol=1e-3)


@pytest.mark.medium(reason="solves layers")
@pytest.mark.parametrize("directions", ["column", 3])
def test_columns_mix_by_their_part_of_the_face(directions):
    """A planet with two kinds of place is the mean of two planets, for both lights.

    The second place has other water, other temperatures, no cloud and a bright ground.
    The parts change after ten days.
    """
    dry = dict(
        gases={"H2O": ConstantProfile(-5.0)},
        tp_profile=PowerLawTPProfile(1400.0, 0.1),
        clouds=NoCloud(),
        surface=FlatSurface(-0.2),
    )
    one, other = air(tp_profile=PowerLawTPProfile(1500.0, 0.1)), None
    other = eqx.tree_at(lambda a: a.gases["H2O"], one, dry["gases"]["H2O"])
    other = Atmosphere(
        **{f: getattr(other, f) for f in ("gases", "log_gravity_cgs")}
        | {k: v for k, v in dry.items() if k != "gases"}
    )
    cover = EpochCover([[0.25], [0.6]], [0.0, 10.0])
    both = Atmosphere(
        **{f: getattr(one, f) for f in Atmosphere.__dataclass_fields__}
        | dict(columns=(Column(**dry),), cover=cover)
    )
    view = seen((0.4, 0.4, 2.0), time_d=[3.0, 10.0, 400.0])
    wave = jnp.array([530.0, 590.0])
    for read in ("reflected_contrast", "own_flux_density"):
        mixed, first, second = (
            getattr(layered(directions, a), read)(wave, view)
            for a in (both, one, other)
        )
        part = jnp.array([0.25, 0.6, 0.6])[:, None]
        assert np.all(abs(first / second - 1) > 0.01)
        np.testing.assert_allclose(mixed, (1 - part) * first + part * second, rtol=1e-9)
    with pytest.raises(eqx.EquinoxRuntimeError, match="starts on day 0"):
        layered(directions, both).reflected_contrast(wave, seen((0.4,), time_d=[-1.0]))


def test_covers_that_no_globe_has_are_refused():
    """Parts over one, without columns, or of the wrong number."""
    sky = Column(clouds=NoCloud())
    with pytest.raises(ValueError, match="parts"):
        EvenCover([1.2])
    with pytest.raises(ValueError, match="one row"):
        EpochCover([0.2, 0.3], [0.0, 1.0])
    with pytest.raises(ValueError, match="1 columns after the first, and there are 2"):
        air(columns=(sky, sky), cover=EvenCover([0.5]))
    with pytest.raises(ValueError, match="there are 1"):
        air(columns=(sky,))
    with pytest.raises(ValueError, match="which the planet lacks"):
        air(
            columns=(Column(gases={"CH4": ConstantProfile(-6)}),),
            cover=EvenCover([0.5]),
        )
    with pytest.raises(ValueError, match="fill the air"):
        Column(gases={"N2": PartialPressureProfile(0.0)})
    crowded = air(columns=(sky, sky), cover=EvenCover([0.7, 0.7]))
    with pytest.raises(eqx.EquinoxRuntimeError, match="from 0 to 1"):
        layered("column", crowded).reflected_contrast(600.0, seen())


@pytest.mark.medium(reason="compiles slopes of two solves")
def test_every_number_of_the_planet_has_its_slope():
    """Reverse slopes of both lights against differences, for twelve numbers at once.

    The planet has two skies and three kinds of scatterers, with clouds of gray and of
    colored drops. Its light is read through a Scene, which gives gravity.
    """
    drops = MieCloud(-0.5, 0.2, np.full(WAVES, 0.95), np.linspace(0.5, 0.7, WAVES))
    planet = air(
        tp_profile=PowerLawTPProfile(1500.0, 0.1),
        columns=(Column(clouds=drops, gases={"H2O": ConstantProfile(-2.5)}),),
        cover=EvenCover([0.4]),
        log_gravity_cgs=None,
    )
    scene, times = orbit(layered(3, planet)), jnp.array([20.0, 90.0])
    numbers, rest = eqx.partition(
        planet, lambda x: eqx.is_inexact_array(x) and x.ndim < 2
    )
    flat, back = jax.flatten_util.ravel_pytree(numbers)

    def light(flat):
        ready = eqx.combine(back(flat), rest)
        where = lambda s: s.planets[0].physical_model.atmosphere  # noqa: E731
        sky = eqx.tree_at(where, scene, ready)
        return 1e9 * jnp.sum(sky.contrast_cube(jnp.array([540.0, 600.0]), times))

    value, slope = jax.jit(jax.value_and_grad(light))(flat)
    step, light = 1e-5, jax.jit(light)
    assert flat.size > 12 and np.all(np.isfinite(slope))
    for i in range(flat.size):
        up, down = (light(flat.at[i].add(d * step * flat[i])) for d in (1, -1))
        difference = (up - down) / (2 * step)
        np.testing.assert_allclose(
            slope[i] * flat[i], difference, atol=1e-6 * value, rtol=1e-4
        )


def test_a_cloud_hides_the_warm_air_below_it():
    """A giant at 1.1 micron under a cloud of depth 3 that scatters nearly all of it.

    It looks colder than without the cloud, by more than what the cloud absorbs: light
    that is scattered back stays in the warm layers.
    """
    gases = {"N2": RemainderProfile(1.0), "H2O": ConstantProfile(-3.0)}
    settings = dict(
        gases=gases, surface=None, tp_profile=PowerLawTPProfile(1400.0, 0.2)
    )
    flux = {}
    for name, cloud in (
        ("clear", NoCloud()),
        ("absorbs", GrayCloud(-0.5, np.log10(0.15), ssa=0.0)),
        ("scatters", GrayCloud(-0.5, np.log10(3.0), ssa=0.95, g=0.6)),
    ):
        planet = air(clouds=cloud, **settings)
        opacities = invented(1000.0, 1200.0)
        model = LayeredPhysicalModel(planet, opacities, 4, lights={"own"})
        flux[name] = float(model.own_flux_density(1100.0, seen())[0, 0])
    assert flux["clear"] > flux["absorbs"] > 1.3 * flux["scatters"]


def test_gravity_follows_from_mass_and_radius_unless_it_is_stated():
    """One Earth mass in one Earth radius has the Earth's gravity, and no other one."""
    stated, open_ = layered("column"), layered("column", air(log_gravity_cgs=None))
    times = jnp.array([30.0])
    one, other = (orbit(m).contrasts(600.0, times) for m in (stated, open_))
    np.testing.assert_allclose(one, other, rtol=1e-12)
    heavier = orbit(open_, mass=2 * EARTH).contrasts(600.0, times)
    assert abs(heavier / other - 1) > 1e-3
    with pytest.raises(eqx.EquinoxRuntimeError, match="gravity"):
        orbit(stated, mass=2 * EARTH).contrasts(600.0, times)
    with pytest.raises(ValueError, match="state log_gravity_cgs"):
        open_.atmosphere.gravity_cgs()
    with pytest.raises(ValueError, match="one planet, not 2"):
        stated.contrast(600.0, Geometry.at_phase(jnp.ones((2, 1)), 1.0, 1.0))


def test_an_idle_slot_stays_dark_and_flat():
    """A planet that is not there has no light, and its numbers have no slope.

    Fails if gravity of a missing mass makes NaN that the mask cannot hide.
    """
    model = layered("column", air(log_gravity_cgs=None))
    for valid in (True, False):
        scene = orbit(model, mass=EARTH * valid, valid=[valid])

        def light(numbers, scene=scene):
            sky = eqx.tree_at(lambda s: s.planets, scene, numbers)
            return jnp.sum(sky.contrast_cube(jnp.array([550.0, 650.0]), jnp.ones(2)))

        value, slope = eqx.filter_jit(eqx.filter_value_and_grad(light))(scene.planets)
        assert (value > 0) == valid
        for leaf in jax.tree.leaves(slope):
            assert np.all(np.isfinite(leaf))
            assert valid or np.all(leaf == 0)


@pytest.mark.medium(reason="solves layers twice")
def test_compiled_and_plain_reads_agree():
    """Outside of ``jit`` the numbers are the same, for all lights and for one."""
    model, view = layered(3), seen()
    wave, star = jnp.array([530.0, 610.0]), FlatStar(3.0)
    compiled = eqx.filter_jit(lambda m: m.photon_flux_density(wave, view, star))(model)
    plain = model.photon_flux_density(wave, view, star)
    np.testing.assert_allclose(compiled, plain, rtol=1e-10)
    alone = LayeredPhysicalModel(model.atmosphere, model.opacities, 3, lights={"own"})
    with pytest.raises(ValueError, match="no reflected light, only own"):
        alone.reflected_contrast(wave, view)
    np.testing.assert_allclose(
        alone.own_flux_density(wave, view),
        model.own_flux_density(wave, view),
        rtol=1e-10,
    )


def test_a_wavelength_beside_the_grid_is_refused():
    """The range of the opacities is the range of the planet."""
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="LayeredPhysical"):
        layered("column").contrast(900.0, seen(), FlatStar(3.0))


def test_a_model_says_what_it_is_and_what_it_lacks():
    """Names of the pairs, of the angles and of the gases; and bad settings."""
    gases = {"N2": PartialPressureProfile(0.0), "O2": PartialPressureProfile(-0.6)}
    infrared = invented(1000.0, 1300.0)
    model = LayeredPhysicalModel(air(gases=gases), infrared, "column")
    missing = model.left_out()
    assert {"pair O2-O2", "pair O2-N2", "angles", "continuum of water"} <= set(missing)
    assert "pair N2-H2O" not in missing
    assert "angles" not in LayeredPhysicalModel(air(), infrared, 6).left_out()
    assert "O2 PartialPressureProfile" in repr(model)
    assert "Pairs left out: O2-O2" in repr(model)
    for directions in ("angles", 1, 6.0):
        with pytest.raises(ValueError, match="directions"):
            layered(directions)
    with pytest.raises(ValueError, match="lights"):
        LayeredPhysicalModel(air(), infrared, 6, lights={"heat"})
    with pytest.raises(ValueError, match="CH4"):
        layered(6, air(gases=gases | {"CH4": ConstantProfile(-6.0)}))


@pytest.mark.medium(reason="solves layers")
def test_even_light_and_directions_agree_for_a_matte_planet():
    """Thin isotropic gas over a ground: the two ways differ by a few percent at most.

    Two streams are an approximation, so this finds a wrong factor and not a small one.
    """
    planet = air(clouds=NoCloud())
    quick, full = (layered(d, planet) for d in ("column", 6))
    for read in ("reflected_contrast", "own_flux_density"):
        one, other = (getattr(m, read)(510.0, seen([1.0])) for m in (quick, full))
        np.testing.assert_allclose(one, other, rtol=0.1)


DATABASES = Path.home() / ".cache" / "skyscapes" / "exojax"
# T(P) = sum a_i log10(P / bar)^i.
TWIN = (285.218, 146.626, 99.703, 23.120, 1.674)
TWIN_VMRS = {"H2O": -2.8, "CO2": -3.56, "O3": -6.74, "CH4": -5.51, "N2O": -6.67}


def _lines_cached(names) -> bool:
    return all(
        (DATABASES / database_path_hitran12(m)).exists()
        or (DATABASES / m / f"{m}.hdf5").exists()
        for m in names
    )


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:.*has no HITRAN lines:UserWarning")
def test_the_heat_of_an_earth_comes_from_where_it_should():
    """Brightness temperatures of an Earth with the lines of HITRAN.

    In the window at 11 micron the ground is seen, to 4 K. At 15 micron carbon dioxide
    shows the coldest air, and ozone at 9.6 and water at 6.3 micron lie between. The
    polynomial of the temperature is good down to 1e-4 bar. Tolerance basis: spike.
    """
    if not _lines_cached(TWIN_VMRS):
        pytest.skip(f"data-absent: HITRAN line lists of {list(TWIN_VMRS)}")
    gases = {name: ConstantProfile(x) for name, x in TWIN_VMRS.items()}
    planet = air(
        gases=gases | {"N2": PartialPressureProfile(0.0)},
        tp_profile=PolynomialTPProfile(TWIN),
        surface=FlatSurface(-jnp.inf),
        clouds=NoCloud(),
    )
    # A sketch of the whole range. The default grid takes minutes.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="R_grid=50000 is below")
        opacities = Opacities.from_hitran(
            tuple(planet.gases),
            low_nm=5900.0,
            high_nm=15600.0,
            edges_bar=np.geomspace(1e-4, 1.1, 31),
            resolving_power=5e4,
            without_pairs=("N2-N2",),
        )
    model = LayeredPhysicalModel(planet, opacities, "column", lights={"own"})
    flux = model.own_flux_density(model.knots.nm, seen())[0, 0]
    radiance = np.asarray(flux) / np.pi / (Rearth2AU / 10 / pc2AU) ** 2
    wave = model.knots.nm * 1e-9
    warm = H * C / (wave * KB) / np.log1p(2e-9 * C / wave**4 / radiance)
    band = lambda low, high: warm[(wave > low * 1e-6) & (wave < high * 1e-6)]  # noqa: E731
    window = np.median(band(10.5, 11.5))
    assert window == pytest.approx(TWIN[0], abs=4.0)
    coldest = planet.tp_profile.temperature(np.geomspace(1e-4, 1.0, 200)).min()
    assert coldest - 0.5 < band(14.5, 15.5).min() < coldest + 6.0
    assert band(9.4, 9.9).min() < window - 25.0
    assert np.median(band(6.0, 7.0)) < window - 40.0


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:.*has no HITRAN lines:UserWarning")
def test_the_band_of_oxygen_converges_with_the_grid():
    """The depth of the A band at a resolution of 140, for two grids, within 0.005."""
    gases = ("H2O", "O2")
    if not _lines_cached(gases):
        pytest.skip(f"data-absent: HITRAN line lists of {list(gases)}")
    vmrs = {name: EARTH_MODERN_VMRS[name] for name in gases}
    planet = air(gases=vmr_dict_to_earth_profile_dict(vmrs))
    depth = []
    for power in (3e5, 6e5):
        opacities = Opacities.from_hitran(
            (*gases, "N2"),
            low_nm=750.0,
            high_nm=778.0,
            edges_bar=np.geomspace(1e-4, 1.1, 31),
            resolving_power=power,
            without_pairs=("O2-O2", "O2-N2"),
        )
        model = LayeredPhysicalModel(planet, opacities, "column", lights={"reflected"})
        nm = model.knots.nm
        light = model.reflected_contrast(nm, seen([0.0]))[0, 0]
        means = [
            np.trapezoid(light[at], nm[at]) / np.ptp(nm[at])
            for low, high in ((750.5, 756.0), (759.5, 765.0))
            for at in [(nm > low) & (nm < high)]
        ]
        depth.append(means[1] / means[0])
    assert 0.3 < depth[1] < 0.9
    assert depth[0] == pytest.approx(depth[1], abs=0.005)


def test_a_gray_planet_is_not_a_layered_one():
    """A planet with layers joins a simple one in a Scene, each by its own model."""
    scene = Scene.from_classical(
        FlatStar(3.0),
        (
            Planet(jnp.ones(1), layered("column")),
            Planet([2.0], LambertianPhysicalModel(0.3)),
        ),
        star_mass_Msun=1.0,
        planet_mass_Msun=jnp.array([EARTH, EARTH]),
        dist_pc=10.0,
        a_AU=jnp.array([1.0, 2.0]),
        e=0.0,
        i_rad=1.0,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.3,
    )
    wave, times = jnp.array([520.0, 600.0]), jnp.zeros(1)
    cube = scene.contrast_cube(wave, times)
    alone = orbit(layered("column"), i_rad=1.0).contrast_cube(wave, times)
    np.testing.assert_allclose(cube[:, :1], alone, rtol=1e-12)
    assert cube[0, 1, 0] == cube[1, 1, 0] > 0
