"""Tables of the absorption by colliding pairs of molecules.

The tables are made up. What HITRAN holds is read only from a local copy.
"""

from pathlib import Path
from unittest.mock import patch

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps

from skyscapes.physical_model.atmosphere import Opacities, molecules
from skyscapes.physical_model.atmosphere.cia import CIA_FILES, load_cia

FILES = {pair: name for pair, (name, *_) in CIA_FILES.items()}
CACHE = Path.home() / ".cache" / "skyscapes" / "cia"


def _write_cia(path, pair, blocks):
    with path.open("w") as stream:
        for temperature, nu, coefficients in blocks:
            stream.write(f"{pair:>20} {nu[0]} {nu[-1]} {len(nu)} {temperature} 0 0\n")
            for x, y in zip(nu, coefficients, strict=True):
                stream.write(f"{x} {y} 0\n")  # optional uncertainty column


def test_a_missing_file_is_told_before_lines_are_read(tmp_path):
    """Its path, where it comes from, and how to do without the pair.

    Fails if a list of lines is opened, which takes minutes, before the file is missed.
    """
    with (
        patch.object(
            molecules, "MdbHitran", side_effect=AssertionError("opened HITRAN first")
        ) as reader,
        pytest.raises(FileNotFoundError) as told,
    ):
        Opacities.from_hitran(
            ("O2",),
            low_nm=1200.0,
            high_nm=1300.0,
            edges_bar=[0.1, 1.0],
            cia_dir=tmp_path,
            databases_dir=tmp_path,
        )
    reader.assert_not_called()
    for part in (str(tmp_path / FILES["O2-O2"]), "https://hitran.org/cia/", "pairs"):
        assert part in str(told.value)


def test_cia_variable_grids_temperatures_and_spectral_gaps(tmp_path):
    """Disjoint bands stay zero, and the coefficient is linear in temperature.

    Floating-point bound: one conversion, two linear interpolations (four
    operations each) and one band sum, in nm^5 per molecule pair.
    """
    _write_cia(
        tmp_path / FILES["N2-N2"],
        "N2-N2",
        [
            (300, [100, 200, 300], [2e-44, 4e-44, 6e-44]),
            (200, [100, 300], [1e-44, 3e-44]),
            (200, [500, 600], [8e-44, 8e-44]),
            (200, [800, 900], [-1e-44, 2e-44]),  # noise, and air absorbs or does not
        ],
    )
    at = np.array([50, 100, 200, 300, 400, 550, 700, 800, 900])
    cia = load_cia("N2-N2", tmp_path, at)
    for pair, nu, message in (
        ("O2-O2", [100, 200, 300], "header"),
        ("O2-N2", [100, 300, 200], "data block"),
    ):
        _write_cia(tmp_path / FILES["O2-N2"], pair, [(300, nu, [1e-44] * 3)])
        with pytest.raises(ValueError, match=message):
            load_cia("O2-N2", tmp_path, np.array([150.0]))
    temperatures = jnp.array([250.0])
    actual = cia.coefficient_matrix_nm5(temperatures)[0]
    rtol = float(ulps(10, 1.0))
    np.testing.assert_allclose(
        actual, [0, 1.5e-9, 3e-9, 4.5e-9, 0, 8e-9, 0, 0, 2e-9], rtol=rtol, atol=0
    )
    np.testing.assert_allclose(
        eqx.filter_jit(lambda c: c.coefficient_matrix_nm5(jnp.array([250.0])))(cia)[0],
        actual,
        rtol=rtol,
        atol=0,
    )


@pytest.mark.parametrize("pair", FILES)
@pytest.mark.slow
def test_cached_cia_matches_tabulated_point(pair):
    """A direct file sample is reproduced at its temperature and frequency."""
    path = CACHE / FILES[pair]
    if not path.exists():
        pytest.skip(f"data-absent: {path}")
    with path.open() as stream:
        header = stream.readline().split()
        rows = np.array(
            [
                list(map(float, stream.readline().split()[:2]))
                for _ in range(int(header[3]))
            ]
        )
    index = np.argmax(rows[:, 1])
    nu, expected = rows[index]
    cia = load_cia(pair, CACHE, np.array([nu]))
    actual = cia.coefficient_matrix_nm5(jnp.array([float(header[4])]))[0, 0]
    np.testing.assert_allclose(actual, expected * 1e35, rtol=1e-6, atol=0)


def test_adjacent_cia_bands_with_overlapping_edges_keep_both(tmp_path):
    """Both bands contribute in the overlap.

    Three roundings cover coefficient conversion, storage and addition.
    """
    _write_cia(
        tmp_path / FILES["O2-O2"],
        "O2-O2",
        [
            (200, [100, 200, 300], [1e-44, 1e-44, 1e-44]),
            (200, [290, 400, 500], [2e-44, 2e-44, 2e-44]),
        ],
    )
    cia = load_cia("O2-O2", tmp_path, np.array([150, 295, 450]))
    np.testing.assert_allclose(
        cia.coefficient_matrix_nm5(jnp.array([200.0]))[0],
        [1e-9, 3e-9, 2e-9],
        rtol=float(ulps(3, 1.0)),
        atol=0,
    )


def test_repeated_temperature_only_replaces_covered_frequencies(tmp_path):
    """A later alternate measurement cannot delete an uncovered band wing.

    Two roundings cover the conversion to nm^5 and table storage.
    """
    _write_cia(
        tmp_path / FILES["O2-O2"],
        "O2-O2",
        [
            (200, [100, 200, 300, 400], [1e-44] * 4),
            (200, [200, 300, 400, 500], [2e-44] * 4),
        ],
    )
    cia = load_cia("O2-O2", tmp_path, np.array([150, 250, 450]))
    np.testing.assert_allclose(
        cia.coefficient_matrix_nm5(jnp.array([200.0]))[0],
        [1e-9, 2e-9, 2e-9],
        rtol=float(ulps(2, 1.0)),
        atol=0,
    )


def test_a_temperature_without_a_measurement_is_read_from_its_neighbors(tmp_path):
    """Sets of one band that cover different ranges, as those of O2-O2 near 577 nm.

    Fails if the set at 250 K, which begins at 200 per cm, reads as zero below that and
    opens a gap in temperature there. Ten roundings cover three interpolations.
    """
    _write_cia(
        tmp_path / FILES["O2-O2"],
        "O2-O2",
        [
            (200, [100, 400], [1e-44, 1e-44]),
            (300, [100, 400], [3e-44, 3e-44]),
            (250, [200, 500], [5e-44, 5e-44]),
        ],
    )
    cia = load_cia("O2-O2", tmp_path, np.array([50, 150, 300, 450]))
    np.testing.assert_allclose(
        cia.coefficient_matrix_nm5(jnp.array([200.0, 250.0, 275.0])),
        [[0, 1e-9, 1e-9, 5e-9], [0, 2e-9, 5e-9, 5e-9], [0, 2.5e-9, 4e-9, 5e-9]],
        rtol=float(ulps(10, 1.0)),
        atol=0,
    )
