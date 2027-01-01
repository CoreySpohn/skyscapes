"""What is read of each gas: its lines, its tables, its scattering and the grid."""

from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.files import difference, load, save
from hwoutils.precision import PrecisionError

from skyscapes.geometry import Geometry
from skyscapes.physical_model import LayeredPhysicalModel, PrecomputedPhysicalModel
from skyscapes.physical_model.atmosphere import (
    Atmosphere,
    ConstantProfile,
    FlatSurface,
    Opacities,
    PartialPressureProfile,
    PowerLawTPProfile,
    grid_resolving_power,
    molecules,
)
from skyscapes.scene import FlatStar

pytestmark = pytest.mark.float64_only(reason="line opacity is in float64")


def test_lines_are_refused_in_32_bits(tmp_path):
    """They need float64, which is told before HITRAN is opened."""
    with (
        jax.enable_x64(False),
        patch.object(
            molecules,
            "MdbHitran",
            side_effect=AssertionError("opened HITRAN"),
        ) as reader,
        pytest.raises(PrecisionError, match="requires float64"),
    ):
        Opacities.from_hitran(
            ("O2",),
            low_nm=760.0,
            high_nm=770.0,
            edges_bar=[0.1, 1.0],
            databases_dir=tmp_path,
        )
    reader.assert_not_called()


@pytest.mark.parametrize("failure", [None, "no-lines", "activation", "opacity"])
def test_hitran_reader_closes_after_extraction(monkeypatch, failure):
    """The lazy reader closes on success, empty selections, and build failures.

    Fails too if one isotopologue only is asked for, if lines beside the grid are left
    out, or if the weakest line is judged at another temperature than that of the list.
    Without lines a gas still scatters.
    """
    events = []
    opacity = SimpleNamespace(molmass=32.0)

    class Frame:
        def close(self):
            events.append("close")

    class Database:
        engine = "vaex"

        def __init__(self, path, *, nurange, isotope, crit, Ttyp, activation):
            assert activation is False and isotope is None
            assert (crit, Ttyp) == (1e-30, 296.0)
            np.testing.assert_allclose(nurange, (12400.0, 13700.0))
            self.df = Frame()

        def activate(self, frame):
            assert frame is self.df
            events.append("extract")
            if failure == "no-lines":
                raise ValueError("No line found")
            if failure == "activation":
                raise RuntimeError("activation failed")

    def build_opacity(mdb, nu_grid):
        assert events == ["extract", "close"]
        assert not hasattr(mdb, "df")
        if failure == "opacity":
            raise RuntimeError("opacity failed")
        return opacity

    monkeypatch.setattr(molecules, "MdbHitran", Database)
    monkeypatch.setattr(molecules, "LineListOpacity", build_opacity)

    def build():
        return molecules.read_gas("O2", grid, ".", 1e-30)

    grid = jnp.array([13000.0, 13100.0])
    if failure == "no-lines":
        with pytest.warns(UserWarning, match="has no HITRAN lines"):
            mass, opa, scattered = build()
        assert opa is None
        assert mass == pytest.approx(31.998, rel=1e-4)
    elif failure is not None:
        with pytest.raises(RuntimeError, match=f"{failure} failed"):
            build()
    else:
        molmass, opa, scattered = build()
        assert molmass == 32.0
        assert opa.built is opacity
    assert events == ["extract", "close"]
    if failure in (None, "no-lines"):
        np.testing.assert_array_equal(
            scattered, molecules._build_rayleigh_xs(grid, "O2", None)
        )


def test_the_grid_follows_its_resolving_power_or_its_count():
    """600000 points for each factor of e, an even number of them, and both ends."""
    grid = molecules.spectral_grid(400.0, 1000.0, None, 6e5, lines=True)
    count = int(np.ceil(6e5 * np.log(1000.0 / 400.0)))
    assert len(grid) == count + count % 2
    np.testing.assert_array_equal(grid[[0, -1]], [1e7 / 1000.0, 1e7 / 400.0])
    assert grid_resolving_power(grid) == pytest.approx(6e5, rel=1e-5)
    for power in (None, 3e5, -1.0):
        counted = molecules.spectral_grid(400.0, 1000.0, 101, power, lines=False)
        assert len(counted) == 102
    for power in (None, 0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="resolving_power"):
            molecules.spectral_grid(400.0, 1000.0, None, power, lines=False)


@pytest.mark.parametrize(
    ("gases", "high_nm", "grid", "warns"),
    [
        (("O2",), 660.0, {"resolving_power": 2000.0}, True),
        (("O2",), 660.0, {"resolving_power": 2.9e5}, True),
        (("O2",), 660.0, {"resolving_power": 3.0e5}, False),
        (("O2",), 660.0, {"resolving_power": 3.0e5, "n_wavenumbers": 2001}, True),
        (("O3", "N2"), 660.0, {"resolving_power": 2000.0}, False),  # a table
        (("N2",), 660.0, {"resolving_power": 2000.0}, False),
        (("O3",), 9700.0, {"resolving_power": 2000.0}, True),  # lines, and no table
        (("O2",), 9700.0, {"resolving_power": 4.9e5}, True),
        (("O2",), 9700.0, {"resolving_power": 5.0e5}, False),
        (("O2",), 9700.0, {}, False),
    ],
)
def test_only_lines_need_a_fine_grid(
    monkeypatch, tmp_path, gases, high_nm, grid, warns
):
    """Too coarse a grid for lines is told, for visible light and for heat."""
    # What is read has no part in the choice of the grid.
    monkeypatch.setattr(
        "skyscapes.physical_model.atmosphere.opacities.read_gas",
        lambda name, nu, *_: (32.0, None, jnp.zeros(len(nu))),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        opacities = Opacities.from_hitran(
            gases,
            low_nm=0.98 * high_nm,
            high_nm=high_nm,
            edges_bar=[0.1, 1.0],
            without_pairs=("O2-O2",),
            databases_dir=tmp_path,
            **grid,
        )
    assert len(caught) == warns
    power = grid_resolving_power(opacities.nu_grid.values)
    if not grid:
        assert power == pytest.approx(6e5, rel=1e-3)
    for warning in caught:
        assert f"R_grid={power:.0f} " in str(warning.message)
        assert "physical_models" in str(warning.message)


class _Lines:
    """Stands in for ``MdbHitran``: no line list."""

    engine = "vaex"

    def __init__(self, *args, **kwargs):
        self.df = type("Frame", (), {"close": lambda self: None})()

    def activate(self, frame):
        """Nothing to extract."""


class _FlatOpacity:
    """Stands in for ``LineListOpacity``: a flat cross-section that grows with T."""

    molmass = 18.0

    def __init__(self, lines, nu_grid):
        self.n_nu = len(nu_grid)

    def xsmatrix(self, temperature, pressure, share):
        return 1.0e-24 * (temperature / 300.0)[:, None] * jnp.ones(self.n_nu)


def _spectra(models):
    """Light of every model at one phase."""
    view, star = Geometry.at_phase([[1.0]], 1.0, 1.0), FlatStar(3.0)
    wave = jnp.array([610.0, 690.0])
    return [model.photon_flux_density(wave, view, star) for model in models]


_MODELS_OF_A_FILE = """
import sys
sys.path.insert(0, sys.argv[1])
import jax
jax.config.update("jax_enable_x64", True)
from hwoutils.files import load, save
from skyscapes.physical_model.atmosphere import molecules
import test_molecules as t

molecules.MdbHitran, molecules.LineListOpacity = t._Lines, t._FlatOpacity
models = load(sys.argv[2])
spectra = t._spectra(models)
save(sys.argv[3], (models, spectra))
"""


@pytest.mark.medium(reason="starts another process")
@pytest.mark.filterwarnings("ignore:R_grid=:UserWarning")
def test_a_file_holds_planets_with_their_opacities(tmp_path, monkeypatch):
    """They come back in another process and make the same spectra, bit for bit.

    Ozone takes its table below 650 nm and lines beyond it, which is where the table
    ends, so both are in the file.
    """
    monkeypatch.setattr(molecules, "MdbHitran", _Lines)
    monkeypatch.setattr(molecules, "LineListOpacity", _FlatOpacity)
    # The table is in the cache already, so nothing is fetched.
    (tmp_path / "psg_o3_xs.txt").write_text(
        "#TEMP: 200 300\n0.55 1e-22 2e-22\n0.65 3e-22 4e-22\n"
    )
    opacities = Opacities.from_hitran(
        ("H2O", "O3", "N2"),
        low_nm=600.0,
        high_nm=700.0,
        edges_bar=np.geomspace(1e-3, 1.0, 6),
        n_wavenumbers=200,
        databases_dir=tmp_path,
    )
    planet = Atmosphere(
        gases={
            "H2O": ConstantProfile(-3.0),
            "O3": ConstantProfile(-6.0),
            "N2": PartialPressureProfile(-0.1),
        },
        tp_profile=PowerLawTPProfile(288.0, 0.07),
        surface=FlatSurface(-0.5),
        log_gravity_cgs=2.99,
    )
    summed = LayeredPhysicalModel(planet, opacities, "column")
    kept = LayeredPhysicalModel(planet, opacities.at_state(planet), "column")
    models = [summed, kept, PrecomputedPhysicalModel.from_physical_model(summed)]
    save(tmp_path / "models", models)
    args = (Path(__file__).parent, tmp_path / "models", tmp_path / "back")
    subprocess.run(
        [sys.executable, "-c", _MODELS_OF_A_FILE, *args], check=True, timeout=300
    )
    back, spectra = load(tmp_path / "back")
    assert difference(models, back) is None
    assert difference(_spectra(models), spectra) is None
    assert all(jnp.all(jnp.isfinite(s)) and jnp.all(s > 0) for s in spectra)
