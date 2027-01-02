"""Which numbers go by planet is what an object says, and not their count.

Every table here has as many rows as there are planets, on every axis where it can. A
rule that went by length would take a table of kinds, masses, wavelengths or dates for a
list of planets.
"""

from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import Mearth2kg, Msun2kg

from skyscapes.atmosphere_grid import GridAtmosphere, GridAxis, SpectralGrid
from skyscapes.cooling import CoolingTrack, CoolingTracks
from skyscapes.geometry import Spin
from skyscapes.physical_model import (
    AbstractPhysicalModel,
    BlackbodyPhysicalModel,
    EvenResponse,
    GridEmissionModel,
    GridPhysicalModel,
    LambertianPhysicalModel,
    PrecomputedPhysicalModel,
    SumPhysicalModel,
    TimeSeriesPhysicalModel,
    TypedPhysicalModel,
)
from skyscapes.physical_model.atmosphere import (
    EvenCover,
    MapCover,
    log_gravity_cgs_from_mass_radius,
)
from skyscapes.scene import CoolingPlanet, FlatStar, Planet, Scene

from .conftest import stack_scenes

WAVES = np.array([500.0, 600.0, 700.0])
RADII = np.array([1.0, 1.4, 0.7])
TABLE = np.linspace(0.05, 0.9, 27).reshape(3, 3, 3) ** 2
TEFF = np.array([600.0, 1000.0, 1600.0])
MASS = np.array([0.004, 0.008, 0.015])


def family():
    """Three temperatures, three gravities and two bins with three edges."""
    axes = GridAxis("teff_K", tuple(TEFF)), GridAxis("log_gravity_cgs", (3.0, 5.0, 8.0))
    return SpectralGrid(axes, WAVES, 1e20 * (1 + TABLE[..., :2]))


def tracks():
    """Three masses at three ages."""

    def one(mass):
        teff = 1000.0 * (mass / 0.008) ** 0.2 * np.array([1.1, 1.0, 0.92])
        radius = np.array([0.11, 0.10, 0.09])
        light = radius**2 * (teff / 5772.0) ** 4
        return CoolingTrack(mass, np.array([0.1, 1.0, 10.0]), teff, radius, light)

    return CoolingTracks([one(mass) for mass in (0.003, 0.008, 0.02)])


def kept(cover):
    """Four columns at three wavenumbers."""
    nu = np.sort(1e7 / WAVES)
    return PrecomputedPhysicalModel(
        EvenResponse(jnp.asarray(TABLE[:, 0].repeat(2, 0)[:4]), None), nu, cover
    )


# Each planet group, and the leaves that only_planet has to take one row of.
COMMON = {".Rp_Rearth", ".flux_scale"}
CASES = {
    "typed": (
        lambda: Planet(
            RADII, TypedPhysicalModel([1, 0, 1], WAVES, TABLE, [0.0, 60.0, 180.0])
        ),
        COMMON | {".physical_model.type_index"},
    ),
    "phase table": (
        lambda: Planet(
            RADII,
            GridPhysicalModel(
                WAVES,
                [0.0, 90.0, 180.0],
                1e-9 * TABLE,
                phase_bounds_deg=[[0.0, 180.0], [10.0, 170.0], [20.0, 160.0]],
                held="linear",
            ),
        ),
        COMMON | {".physical_model.contrast_grid", ".physical_model.phase_bounds_deg"},
    ),
    "time table": (
        lambda: Planet(
            RADII,
            TimeSeriesPhysicalModel(
                WAVES, [0.0, 50.0, 400.0], 1e-9 * TABLE, held="linear"
            ),
        ),
        COMMON | {".physical_model.contrast_grid"},
    ),
    "family": (
        lambda: Planet(
            RADII,
            GridEmissionModel(
                GridAtmosphere(
                    family(),
                    teff_K=[700.0, 900.0, 1500.0],
                    log_gravity_cgs=log_gravity_cgs_from_mass_radius(
                        MASS * Msun2kg / Mearth2kg, RADII
                    ),
                )
            ),
        ),
        COMMON
        | {
            ".physical_model.atmosphere.parameters['teff_K']",
            ".physical_model.atmosphere.parameters['log_gravity_cgs']",
        },
    ),
    "cooling": (
        lambda: CoolingPlanet(
            [0.5, 1.0, 5.0], tracks(), GridEmissionModel(GridAtmosphere(family()))
        ),
        {".age_Gyr", ".flux_scale"},
    ),
    "sum": (
        lambda: Planet(
            RADII,
            SumPhysicalModel(
                (
                    TypedPhysicalModel([2, 0, 1], WAVES, TABLE[:, :1]),
                    BlackbodyPhysicalModel(TEFF),
                )
            ),
        ),
        COMMON
        | {
            ".physical_model.components[0].type_index",
            ".physical_model.components[1].teff_K",
        },
    ),
    "kept, mixed": (lambda: Planet(RADII, kept(EvenCover([0.1, 0.2, 0.3]))), COMMON),
    "kept, on a map": (
        lambda: Planet(
            RADII,
            kept(MapCover(TABLE / 3, 4)),
            spin=Spin([9e4, 5e4, 7e4], [0.1, 0.2, 0.3], [0.0, 1.0, 2.0], [0.0, 0.5, 1]),
        ),
        COMMON
        | {
            f".spin.{name}"
            for name in ("period_s", "obliquity_rad", "azimuth_rad", "longitude_rad")
        },
    ),
}


def scene(group, valid=(True, True, True), weighs=None):
    """Three planets at 1, 3 and 9 AU, of which some may have no mass."""
    valid = jnp.asarray(valid)
    weighs = valid if weighs is None else weighs
    return Scene.from_classical(
        FlatStar(1e3),
        group,
        star_mass_Msun=1.0,
        planet_mass_Msun=jnp.where(weighs, MASS, 0.0),
        dist_pc=10.0,
        a_AU=np.array([1.0, 3.0, 9.0]),
        e=0.1,
        i_rad=1.0,
        W_rad=0.0,
        w_rad=0.3,
        M0_rad=np.array([0.3, 1.0, 2.0]),
        valid=valid,
    )


def light(system):
    """Light of every planet at two wavelengths and three dates."""
    days = jnp.array([0.0, 40.0, 90.0])
    read = [system.planet_flux_densities(nm, days) for nm in (540.0, 660.0)]
    return jnp.stack(read, -1)


@pytest.mark.medium(reason="compiles a scene for each model")
@pytest.mark.float64_only(reason="sums over the chain of masses are in float64")
@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("idle", [0, 2])
def test_an_idle_slot_leaves_the_others_alone(name, idle):
    """Three planets, and the same with one slot without a planet.

    Its entries are overwritten before the light is computed. Fails if the row of a
    table that the planets share is overwritten with them. In the truth the slot has a
    planet without mass, which moves nothing.
    """
    group = CASES[name][0]()
    valid = np.arange(3) != idle
    got = light(scene(group, valid))
    if name == "cooling":
        # No track is for a planet without mass, so the truth states what they say.
        found = group.tracks.at(MASS, group.age_Gyr)
        air = GridAtmosphere(
            family(), teff_K=found.teff_K, log_gravity_cgs=found.log_gravity_cgs
        )
        group = Planet(found.radius_Rearth, GridEmissionModel(air))
    want = light(scene(group, weighs=valid))
    np.testing.assert_allclose(got[valid], want[valid], rtol=1e-11)
    assert np.all(got[idle] == 0)
    assert np.all(got[valid] > 0)


@pytest.mark.parametrize("name", CASES)
def test_one_planet_takes_only_its_own_rows(name):
    """``only_planet`` cuts the named leaves and hands on the tables whole."""
    build, own = CASES[name]
    system = scene(build())
    for planet in range(3):
        alone, _ = system.only_planet(planet)
        whole = jax.tree_util.tree_leaves_with_path(system.planets[0])
        cut = set()
        for (path, full), got in zip(whole, jax.tree.leaves(alone), strict=True):
            if jnp.shape(full) != jnp.shape(got):
                cut.add(jax.tree_util.keystr(path))
                np.testing.assert_array_equal(got, full[planet])
            else:
                np.testing.assert_array_equal(got, full)
        assert cut == own


def test_stacked_scenes_of_as_many_kinds():
    """Three scenes of three planets of three kinds read as each by itself.

    A table that is not stacked with the scenes is refused: its kinds would be taken
    for scenes.
    """
    scenes = [
        scene(Planet(RADII, TypedPhysicalModel(kinds, WAVES, TABLE[:, :1])), valid)
        for kinds, valid in (
            ([0, 1, 2], (True, True, True)),
            ([2, 2, 0], (False, True, True)),
            ([1, 0, 1], (True, False, True)),
        )
    ]
    days = jnp.array([0.0, 40.0])
    got = stack_scenes(scenes).planet_flux_densities(600.0, days)
    want = jnp.stack([one.planet_flux_densities(600.0, days) for one in scenes])
    np.testing.assert_allclose(got, want, rtol=1e-6)
    with pytest.raises(ValueError, match="takes one system"):
        stack_scenes(scenes).only_planet(1)
    rows = jax.vmap(lambda one: one.only_planet(1)[0].Rp_Rearth)(stack_scenes(scenes))
    np.testing.assert_array_equal(rows, np.full(3, RADII[1]))
    with pytest.raises(ValueError, match="the table stacked"):
        TypedPhysicalModel(jnp.zeros((3, 3), int), WAVES, TABLE[:, :1])
    with pytest.raises(ValueError, match="the tracks stacked"):
        CoolingPlanet(jnp.ones((3, 3)), tracks(), LambertianPhysicalModel([0.3]))


def test_a_number_for_all_planets_stays():
    """One albedo for three planets is not cut, and a model has to name its fields."""
    model = LambertianPhysicalModel(0.3)
    alone, _ = scene(Planet(RADII, model)).only_planet(1)
    assert float(alone.physical_model.Ag) == pytest.approx(0.3)

    class Silent(AbstractPhysicalModel):
        lights: ClassVar[tuple[str, ...]] = ("reflected",)

        def _read(self, wavelength_nm, geometry, lights):
            return None, None

    with pytest.raises(TypeError, match="planet_fields"):
        Silent()
