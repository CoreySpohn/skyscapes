"""Planets whose layers were solved beforehand, kept in memory and in a file."""

from __future__ import annotations

from dataclasses import replace

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import Rearth2AU
from hwoutils.testing import ulps

from skyscapes.geometry import Geometry, Spin
from skyscapes.physical_model import (
    EvenResponse,
    PrecomputedPhysicalModel,
    Response,
)
from skyscapes.physical_model.atmosphere import (
    Column,
    EpochCover,
    EvenCover,
    MapCover,
    NoCloud,
)
from skyscapes.scene import FlatStar

from .test_layered_model import air, layered, seen

STAR = FlatStar(3.0)
GRID = np.array([10000.0, 15000.0, 25000.0])


def _table(values, nu=GRID, dtype=None):
    """One planet that reflects a share of even light at each point of a grid."""
    share = jnp.asarray(values, dtype)[None]
    return PrecomputedPhysicalModel(EvenResponse(share, None), nu)


@pytest.mark.float64_only(reason="the solve with directions is in float64")
@pytest.mark.parametrize(
    "directions",
    ["column", pytest.param(3, marks=pytest.mark.medium(reason="solves layers"))],
)
def test_a_kept_planet_is_the_live_one(directions, tmp_path):
    """Both lights at all phases and between the points of the grid, also from a file.

    The planet has two skies. Halfway in wavenumber between two points of the grid the
    contrast is the mean of those at the two.
    """
    sky = Column(clouds=NoCloud())
    planet = air(columns=(sky,), cover=EvenCover([0.3]))
    live = layered(directions, planet)
    kept = PrecomputedPhysicalModel.from_physical_model(live)
    assert isinstance(
        kept.response, EvenResponse if directions == "column" else Response
    )
    kept.save(tmp_path / "new folder" / "planet.npz")
    read = PrecomputedPhysicalModel.load(tmp_path / "new folder" / "planet.npz")
    wave, view = (
        jnp.array([520.0, 555.5, 640.0]),
        seen((0.1, 1.2, 2.5), time_d=[0, 5, 9]),
    )
    assert kept.lights == live.lights == read.lights
    for name in ("reflected_contrast", "own_flux_density"):
        truth = getattr(live, name)(wave, view)
        for model in (kept, read):
            got = getattr(model, name)(wave, view)
            np.testing.assert_allclose(got, truth, rtol=1e-12)
    jitted = eqx.filter_jit(read.contrast)(wave, view, STAR)
    np.testing.assert_allclose(jitted, live.contrast(wave, view, STAR), rtol=1e-11)
    nu = live.opacities.nu_grid.values[10:12]
    ends, middle = (kept.reflected_contrast(1e7 / n, view) for n in (nu, nu.mean()))
    np.testing.assert_allclose(middle, ends.mean(-1), rtol=1e-11)
    np.testing.assert_array_equal(read.spectral_breaks_nm(), live.spectral_breaks_nm())


@pytest.mark.parametrize("light", ["reflected", "own"])
@pytest.mark.parametrize(
    "directions",
    ["column", pytest.param(3, marks=pytest.mark.medium(reason="solves layers"))],
)
def test_a_file_holds_one_light(directions, light, tmp_path):
    """A planet of which one light was solved comes back from a file with that one."""
    live = replace(layered(directions), lights=(light,))
    PrecomputedPhysicalModel.from_physical_model(live).save(tmp_path / "planet.npz")
    read = PrecomputedPhysicalModel.load(tmp_path / "planet.npz")
    assert read.lights == (light,)
    name = {"reflected": "reflected_contrast", "own": "own_flux_density"}[light]
    got, want = (getattr(m, name)(600.0, seen((0.1, 1.2))) for m in (read, live))
    np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.float64_only(reason="the solve with directions is in float64")
def test_many_planets_of_one_kind_share_a_solve():
    """Each has its own size, distance and phase, as if it stood alone."""
    kept = PrecomputedPhysicalModel.from_physical_model(layered("column"))
    phase, distance = np.array([[0.3, 1.0], [2.0, 0.1]]), np.array([[1.0], [3.0]])
    both = Geometry.at_phase(phase, distance, [1.0, 2.0])
    light = kept.photon_flux_density(600.0, both, STAR)
    for k, radius in enumerate((1.0, 2.0)):
        alone = Geometry.at_phase(phase[k : k + 1], distance[k], radius)
        np.testing.assert_allclose(
            light[k], kept.photon_flux_density(600.0, alone, STAR)[0], rtol=1e-14
        )


@pytest.mark.parametrize(
    "cover",
    [
        EpochCover([[0.1], [0.9]], [0.0, 5.0]),
        MapCover(np.linspace(0, 1, 8).reshape(1, 2, 4), places=5),
    ],
    ids=["epochs", "map"],
)
def test_a_kept_planet_keeps_its_cover(cover, tmp_path):
    """Two skies that change, or that lie in their places, also from a file."""
    sky = Column(clouds=NoCloud())
    live = layered("column", air(columns=(sky,), cover=cover))
    PrecomputedPhysicalModel.from_physical_model(live).save(tmp_path / "planet.npz")
    read = PrecomputedPhysicalModel.load(tmp_path / "planet.npz")
    spin = Spin([86164.0], [0.4], [0.2], [1.0])
    view = seen((0.1, 1.2, 2.5), time_d=[0, 5, 9], spin=spin)
    for name in ("reflected_contrast", "own_flux_density"):
        got, want = (getattr(model, name)(600.0, view) for model in (read, live))
        np.testing.assert_allclose(got, want, rtol=1e-12)


def test_a_kept_planet_states_its_gravity():
    """There is no planet to take it from."""
    with pytest.raises(ValueError, match="state log_gravity_cgs"):
        PrecomputedPhysicalModel.from_physical_model(
            layered("column", air(log_gravity_cgs=None))
        )


@pytest.mark.parametrize("version", [1, 3, 9999])
def test_a_file_of_another_format_is_refused(tmp_path, version):
    """An older or a newer file is not read as if it were of today."""
    path = tmp_path / "planet.npz"
    np.savez(path, cache_format_version=version, nu_grid=GRID)
    with pytest.raises(ValueError, match=f"format version {version}"):
        PrecomputedPhysicalModel.load(path)


def test_a_bright_ball_has_the_contrast_of_lambert():
    """A share of 1.5 gives a geometric albedo of 1: ``(R / a)^2 / pi`` at 90 deg."""
    view = Geometry.at_phase([[np.pi / 2]], 1.0, 1.0)
    got = _table([1.5, 1.5, 1.5]).contrast(600.0, view)
    np.testing.assert_allclose(got, Rearth2AU**2 / np.pi, rtol=1e-6)


def test_a_spectrum_in_32_bits_is_read_at_the_same_places():
    """Fails if 32 bits read another place between two knots.

    Truth: a share that grows evenly with the wavenumber, read in 64 bits.
    """
    nu = np.geomspace(1e4, 1.01e4, 3001)
    wave, view = (
        1e7 / (nu[:-1] + 0.3 * np.diff(nu)),
        Geometry.at_phase([[0.0]], 1.0, 1.0),
    )
    got = _table((nu - 9e3) / 2e3, nu, jnp.float32).contrast(wave, view)[0, 0]
    want = 2 / 3 * (1e7 / wave - 9e3) / 2e3 * Rearth2AU**2
    np.testing.assert_allclose(got, want, rtol=1e-6)


@pytest.mark.parametrize("repeated", [False, True])
def test_a_read_between_close_knots_follows_the_line(repeated):
    """Fails if knots 6e-7 apart in relative terms are merged or misplaced.

    Truth: halfway between the two close knots, or the later value at a repeated one.
    Eight roundings cover the interpolation and the scaling.
    """
    nu = np.array([1.5e4, 1.5e4 if repeated else 1.5e4 * (1 + 6e-7), 2e4])
    model = _table([0.25, 0.25, 0.5] if repeated else [0.25, 0.5, 0.5], nu)
    wave, view = 1e7 / nu[:2].mean(), Geometry.at_phase([[0.0]], 1.0, 1.0)
    want = 2 / 3 * (0.25 if repeated else 0.375) * Rearth2AU**2
    for read in (model.contrast, eqx.filter_jit(model.contrast)):
        got = float(read(wave, view)[0, 0])
        # The place between knots 0.009 apart is known to 12 digits less 7.
        np.testing.assert_allclose(got, want, rtol=max(float(ulps(8, 1.0)), 1e-9))


def test_a_cover_of_other_columns_is_refused():
    """Two columns without a cover would both count in full."""
    two = EvenResponse(jnp.ones((2, 3)), None)
    with pytest.raises(ValueError, match="2 columns, and the cover is for 1"):
        PrecomputedPhysicalModel(two, GRID)
    with pytest.raises(ValueError, match="2 columns, and the cover is for 3"):
        PrecomputedPhysicalModel(two, GRID, EvenCover([0.2, 0.3]))


def test_a_falling_grid_is_refused():
    """Fails if a table in ascending wavelength is read as one in wavenumber."""
    with pytest.raises(ValueError, match="ascending wavenumber"):
        _table([0.1, 0.2, 0.9], GRID[::-1])


def test_a_planet_says_what_was_solved():
    """Range, points and lights."""
    text = repr(_table([0.1, 0.2, 0.9]))
    assert "400 to 1000 nm, 3 points, 1 columns, lights=reflected" in text
    with pytest.raises(ValueError, match="no own light, only reflected"):
        _table([0.1, 0.2, 0.9]).own_flux_density(
            600.0, Geometry.at_phase([[0.0]], 1, 1)
        )
