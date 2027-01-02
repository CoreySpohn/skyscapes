"""Absorption by colliding pairs of molecules, from local HITRAN CIA tables.

Two molecules absorb together while they collide, at wavelengths where neither absorbs
alone. The depth of a layer goes as the product of both densities, so with the square of
the density of the air. The tables are those of Karman et al. (2019), Icarus 328, 160.

ExoJAX 2.5's reader assumes a single rectangular spectral grid. Four of
these files instead contain multiple bands, changing grids, and sometimes
an uncertainty column. Its OpaCIA lookup also selects the next spectral bin
and does not zero spectral extrapolation. We preinterpolate each block in
wavenumber and interpolate coefficients linearly in temperature with JAX.
"""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from exojax.database.cia.io import read_cia
from hwoutils.constants import cm2nm
from hwoutils.interpolation import interp_linear
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array

# File of each pair, and the wavenumbers [cm^-1] between which it has a table.
CIA_FILES = {
    "N2-N2": ("N2-N2_2021.cia", 0.0, 5000.0),
    "O2-O2": ("O2-O2_2024.cia", 1150.0, 33670.0),
    "O2-N2": ("O2-N2_2024.cia", 1300.0, 13839.6),
    "CO2-CO2": ("CO2-CO2_2024.cia", 1.0, 4499.6),
    "N2-H2O": ("N2-H2O_2018.cia", 1930.0, 2830.0),
    "H2-H2": ("H2-H2_2011.cia", 20.0, 10000.0),
    "H2-He": ("H2-He_2011.cia", 20.0, 20000.0),
}

# Pairs that HITRAN has too and that are not read here.
OTHER_PAIRS = (
    "CO2-CH4",
    "CO2-H2",
    "CO2-H2O",
    "CO2-He",
    "CH4-CH4",
    "CH4-He",
    "H2-CH4",
    "N2-CH4",
    "N2-H2",
    "N2-He",
    "O2-CO2",
)


def prepare_pairs(
    pairs: tuple[str, ...], directory: str | Path | None
) -> dict[str, Path]:
    """Find the file of every pair, before anything slow is built.

    Args:
        pairs: Keys of ``CIA_FILES``, each once.
        directory: See :func:`cia_path`.

    Returns:
        Path of the file of each pair.
    """
    if len(set(pairs)) != len(pairs):
        raise ValueError("a pair is named twice")
    return {pair: cia_path(pair, directory) for pair in pairs}


class TabulatedCIA(eqx.Module):
    """CIA coefficients [nm^5 molecule^-2] on the spectral grid of a model.

    Bands carry independent temperature grids. Outside each spectral block
    the coefficient is zero; temperatures clamp to each band's endpoints.

    Attributes:
        partners: Names of the two colliding molecules, for example
            ``("N2", "N2")``.
        temperatures: One ascending temperature grid [K] per spectral band,
            each of shape ``(n_T,)``.
        coefficients_nm5: One coefficient table [nm^5 molecule^-2] per band, each
            of shape ``(n_T, n_nu)`` on the model wavenumber grid.
        n_nu: Number of points of the wavenumber grid.
    """

    partners: tuple[str, str] = eqx.field(static=True)
    temperatures: tuple[Array, ...]
    coefficients_nm5: tuple[Array, ...]
    n_nu: int = eqx.field(static=True)

    def part(self, coefficients_nm5: tuple[Array, ...], n_nu: int) -> TabulatedCIA:
        """Give the table on some points of the grid.

        Args:
            coefficients_nm5: Columns of the table at these points, for each band.
            n_nu: Number of these points.

        Returns:
            The table there.
        """
        return TabulatedCIA(self.partners, self.temperatures, coefficients_nm5, n_nu)

    def coefficient_matrix_nm5(self, temperature_K: Array) -> Array:
        """Interpolate layer temperatures, returning shape (n_layers, n_nu).

        Args:
            temperature_K: Layer temperatures [K], shape ``(n_layers,)``.

        Returns:
            CIA coefficients [nm^5 molecule^-2], shape ``(n_layers, n_nu)``,
            summed over bands.
        """
        result = jnp.zeros(
            (temperature_K.shape[0], self.n_nu),
            dtype=jnp.result_type(temperature_K, jnp.float32),
        )
        for temperatures, coefficients in zip(
            self.temperatures, self.coefficients_nm5, strict=True
        ):
            result = result + jax.vmap(interp_linear, (None, None, 1), out_axes=1)(
                temperature_K, temperatures, coefficients
            )
        return result


def cia_path(pair: str, directory: str | Path | None) -> Path:
    """Resolve a supported cached table without fetching or creating files.

    Args:
        pair: Collision pair, a key of ``CIA_FILES`` such as ``"N2-N2"``.
        directory: Directory holding the HITRAN CIA files. ``None`` selects
            ``~/.cache/skyscapes/cia``.

    Returns:
        Path of the existing table file for ``pair``.
    """
    if pair not in CIA_FILES:
        raise ValueError(
            f"Unsupported CIA pair {pair!r}; choose from {tuple(CIA_FILES)}"
        )
    directory = (
        Path.home() / ".cache" / "skyscapes" / "cia"
        if directory is None
        else Path(directory).expanduser()
    )
    path = directory / CIA_FILES[pair][0]
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing CIA file {path}. Obtain it from https://hitran.org/cia/; "
            "it is not downloaded for you. Or leave the pair out with "
            f"without_pairs=({pair!r},)."
        )
    return path


def _read_blocks(path: Path, pair: str):
    """Read HITRAN header/count blocks, accepting an extra uncertainty column."""
    if pair == "N2-H2O":
        # This file is rectangular and works with ExoJAX's native reader.
        nu, temperatures, coefficients = read_cia(str(path), -np.inf, np.inf)
        return [(t, nu, row) for t, row in zip(temperatures, coefficients, strict=True)]
    blocks = []
    with path.open() as stream:
        for header in stream:
            if not header.strip():
                continue
            fields = header.split()
            if fields[0] != pair:
                raise ValueError(f"Unexpected CIA header in {path}: {header.strip()}")
            count, temperature = int(fields[3]), float(fields[4])
            rows = np.array(
                [list(map(float, next(stream).split()[:2])) for _ in range(count)]
            )
            if (
                rows.shape != (count, 2)
                or not np.all(np.isfinite(rows))
                or np.any(np.diff(rows[:, 0]) <= 0)
            ):
                raise ValueError(f"Invalid CIA data block in {path}")
            # Experimental baselines can be negative; absorption cannot.
            blocks.append((temperature, rows[:, 0], np.maximum(rows[:, 1], 0.0)))
    return blocks


def _fill_from_other_temperatures(rows: dict[float, np.ndarray]) -> None:
    """Read a temperature that was not measured at a wavenumber from those that were.

    The sets of one band end at different wavenumbers. A missing value is no zero, and
    is read on a straight line in temperature, with the ends held. Where no temperature
    was measured it is zero.
    """
    at = np.array(sorted(rows))
    table = np.stack([rows[t] for t in at])
    measured = np.isfinite(table)
    patterns, which = np.unique(measured, axis=1, return_inverse=True)
    for i, known in enumerate(patterns.T):
        columns = which.ravel() == i
        if not known.any():
            table[:, columns] = 0.0
        elif not known.all():
            have = table[np.ix_(known, columns)]
            table[:, columns] = np.stack(
                [np.interp(at, at[known], column) for column in have.T], axis=1
            )
    rows.update(zip(at.tolist(), table, strict=True))


def load_cia(pair: str, directory: str | Path | None, nu_grid: Array) -> TabulatedCIA:
    """Load cached bands and prepare their coefficients on ``nu_grid``.

    Substantially overlapping blocks are temperature samples of the same band,
    including unsorted temperature sets with different spectral coverage.
    At a repeated temperature, later blocks take precedence only inside their
    coverage. Adjacent bands retain separate temperature grids and add in any
    small edge overlap; spectral gaps remain zero. Where a band was not measured at
    one of its temperatures, the others give the value there.

    Args:
        pair: Collision pair, a key of ``CIA_FILES`` such as ``"N2-N2"``.
        directory: Directory holding the HITRAN CIA files. ``None`` selects
            ``~/.cache/skyscapes/cia``.
        nu_grid: Wavenumber grid [cm^-1], shape ``(n_nu,)``, to interpolate
            the coefficients onto.

    Returns:
        A :class:`TabulatedCIA` with coefficients [nm^5 molecule^-2] on
        ``nu_grid``.
    """
    path = cia_path(pair, directory)
    nu_grid = np.asarray(nu_grid)
    blocks = _read_blocks(path, pair)
    # Temperature-dependent grids overlap over most of their width. Requiring
    # half the narrower interval separates adjacent bands with small edge overlaps
    # while joining the unsorted N2 fundamental temperature sets.
    ordered_blocks = sorted(enumerate(blocks), key=lambda item: item[1][1][0])
    bands = []
    for index, block in ordered_blocks:
        lo, hi = block[1][[0, -1]]
        if bands:
            band_lo, band_hi, _ = bands[-1]
            overlap = min(hi, band_hi) - lo
            same_band = overlap >= 0.5 * min(hi - lo, band_hi - band_lo)
        else:
            same_band = False
        if same_band:
            bands[-1][1] = max(bands[-1][1], hi)
            bands[-1][2].append((index, block))
        else:
            bands.append([lo, hi, [(index, block)]])
    temperatures, coefficients = [], []
    for _, _, band in bands:
        rows = {}
        for _, (t, nu, coefficient) in sorted(band, key=lambda item: item[0]):
            covered = (nu_grid >= nu[0]) & (nu_grid <= nu[-1])
            row = rows.setdefault(t, np.full(nu_grid.shape, np.nan))
            row[covered] = np.interp(nu_grid[covered], nu, coefficient)
        _fill_from_other_temperatures(rows)
        if not any(np.any(row) for row in rows.values()):
            continue
        ordered = sorted(rows)
        temperatures.append(as_float_leaf(ordered))
        # HITRAN uses cm^5; many molecular coefficients underflow in float32.
        coefficients.append(
            as_float_leaf(np.stack([rows[t] for t in ordered]) * cm2nm**5)
        )
    return TabulatedCIA(
        partners=tuple(pair.split("-")),
        temperatures=tuple(temperatures),
        coefficients_nm5=tuple(coefficients),
        n_nu=len(nu_grid),
    )
