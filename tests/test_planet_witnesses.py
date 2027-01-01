"""Two measured planets beside the reflected-light model, as standing comparisons.

Nothing here was adjusted to the measurements, and no agreement is claimed. Each test
holds the distance between model and planet as it is now. A change of the model moves
it, and then the new distance is written here, whether it is smaller or larger.

Earth: the phase curve that Robinson (2025, arXiv 2507.22258) inferred from 400 to
700 nm. Jupiter: the albedo spectrum of Karkoschka (1998, Icarus 133, 134), at a phase
angle of 6.8 degrees, from the Planetary Data System (gbat_0001, 1995low.tab), 4 percent
in scale.
"""

from pathlib import Path

import equinox as eqx
import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import AU2m, Rearth2m

from skyscapes.physical_model.exojax import (
    EARTH_MODERN_VMRS,
    Atmosphere,
    ExoJaxPhysicalModel,
    FlatSurface,
    GrayCloud,
    PowerLawTPProfile,
    build_exojax_engines,
    vmr_dict_to_earth_profile_dict,
)

CACHE = Path.home() / ".cache" / "skyscapes" / "exojax"
PHASES_DEG = np.array([0.0, 30.0, 60.0, 90.0, 120.0])
# Middle [nm], methane [1/(km amagat)] and albedo, means over 4 nm of the table.
JUPITER = {
    727: (3.9096, 0.2287),
    750: (0.0124, 0.5205),
    862: (4.0909, 0.1955),
    889: (32.1925, 0.0368),
}


def albedo(model, phase_deg, wavelength_nm):
    """Mean brightness of the disk over that of a white screen, shape ``(W, T)``."""

    @eqx.filter_jit
    def contrast(model, phase, wave):
        return model.contrast_cube(phase, jnp.ones_like(phase), wave, jnp.ones(1))

    phase = jnp.deg2rad(jnp.atleast_1d(jnp.asarray(phase_deg, float)))[None]
    light = contrast(model, phase, jnp.asarray(wavelength_nm))
    return np.asarray(light)[:, 0] * (AU2m / Rearth2m) ** 2


def planet(species, cloud, *, temperature, exponent, ground, gravity, **kwargs):
    """One planet with a gray cloud given as ``(bar, depth, albedo, asymmetry)``."""
    bar, depth, ssa, g = cloud
    return Atmosphere(
        species=species,
        tp_profile=PowerLawTPProfile(
            T_eq_K=jnp.array([temperature]), T_alpha=jnp.array([exponent])
        ),
        surface=FlatSurface(log_albedo=jnp.log10(jnp.array([ground]))),
        log_gravity_cgs=jnp.log10(jnp.array([gravity])),
        clouds=GrayCloud(
            jnp.log10(jnp.array([bar])), jnp.log10(jnp.array([depth])), ssa=ssa, g=g
        ),
        **kwargs,
    )


def earth_over_measured(cover, ground, directions):
    """Visual brightness of a model of the Earth over the measured one, by phase."""
    engines = build_exojax_engines(
        molecules=("O3",),
        low_nm=398.0,
        high_nm=702.0,
        n_wavenumbers=48,
        n_layers=30,
        pressure_btm_bar=1.013,
    )
    # Oxygen scatters here like nitrogen and has no lines.
    engines["species_prebuilt"]["O2"] = {
        "molmass": 31.998,
        "opa": None,
        "rayleigh_xs": engines["bulk_prebuilt"]["rayleigh_xs"],
    }
    gases = {name: EARTH_MODERN_VMRS[name] for name in ("O2", "O3")}
    air = planet(
        vmr_dict_to_earth_profile_dict(gases),
        (0.7, 10.0, 1.0, 0.85),
        temperature=288.0,
        exponent=0.07,
        ground=ground,
        gravity=981.0,
        cloud_cover=jnp.array([cover]),
    )
    model = ExoJaxPhysicalModel.from_engines(engines, air, directions=directions)
    wave = np.arange(412.5, 700.0, 25.0)
    photons = wave**-4 / np.expm1(1.4387769e7 / wave / 5772.0)
    visual = photons @ albedo(model, PHASES_DEG, wave) / photons.sum()
    # Equation 14 of the paper: f = 0.23 and g = -0.33 in a Henyey-Greenstein curve.
    f, g = 0.23, -0.33
    scattering = (1 + g * g + 2 * g * np.cos(np.deg2rad(PHASES_DEG))) ** -1.5
    return visual / (f * scattering / scattering[0])


@vv.regression
@pytest.mark.slow
@pytest.mark.float64_only(reason="the solve with directions is in float64")
def test_earth_against_its_measured_phase_curve():
    """Two thirds of the globe under a cloud of depth 10, over a ground of 0.09.

    Cover, depth and ground are round climate means. The weather moves the measured
    brightness by 11 percent from day to day.
    """
    if not (CACHE / "psg_o3_xs.txt").exists():
        pytest.skip("data-absent: cross-sections of ozone")
    ratio = earth_over_measured(0.67, 0.09, 6)
    print("Earth, model over measured at", PHASES_DEG, ratio.round(3))
    np.testing.assert_allclose(ratio, [1.02, 1.15, 1.42, 1.47, 1.17], atol=0.02)


def jupiter_over_measured(middle):
    """Methane of the line list and albedo of a model over the measured ones."""
    engines = build_exojax_engines(
        molecules=("CH4",),
        bulk_gas="H2",
        low_nm=middle - 3.0,
        high_nm=middle + 3.0,
        n_layers=40,
        pressure_top_bar=1e-3,
        pressure_btm_bar=5.0,
    )
    wave = 1e7 / np.asarray(engines["nu_grid"])[::-1]
    inside = np.abs(wave - middle) <= 2.0
    lines = engines["species_prebuilt"]["CH4"]["opa"]
    at = (jnp.array([220.0]), jnp.array([0.5]), jnp.array([0.0]))
    section = 0.0 if lines is None else lines.xsmatrix(*at)[0][::-1][inside].mean()
    # A fraction 0.00204 of the molecules is methane, the rest hydrogen.
    share = 0.00204 * 16.04 / (0.00204 * 16.04 + 0.99796 * 2.016)
    air = planet(
        {"CH4": jnp.log10(jnp.array([share]))},
        (0.7, 20.0, 0.997, 0.7),
        temperature=165.0,
        exponent=0.3,
        ground=1e-6,
        gravity=2479.0,
        bulk="H2",
    )
    model = ExoJaxPhysicalModel.from_engines(engines, air, directions=8)
    light = albedo(model, 6.8, wave[inside]).mean()
    methane, measured = JUPITER[middle]
    molecules = 2.6868e24  # per cm^2 in one km amagat
    return float(section) * molecules / methane, light / measured


@vv.regression
@pytest.mark.slow
@pytest.mark.float64_only(reason="line opacity is in float64")
@pytest.mark.parametrize(
    ("middle", "methane", "light"),
    [(727, 0.25, 1.49), (750, 0.0, 0.88), (862, 1.15, 0.51), (889, 0.68, 1.94)],
)
def test_jupiter_against_its_measured_spectrum(middle, methane, light):
    """Hydrogen and methane over one cloud of depth 20 at 0.7 bar.

    The list of lines holds a quarter of the methane that the planets show at 727 nm and
    none at 750. Helium, ammonia and the blue haze are not in the model.
    """
    if not (CACHE / "CH4" / "CH4.hdf5").exists():
        pytest.skip("data-absent: HITRAN line list for CH4")
    ratios = jupiter_over_measured(middle)
    print(f"Jupiter at {middle} nm, methane and albedo over measured:", ratios)
    np.testing.assert_allclose(ratios, [methane, light], atol=0.02)
