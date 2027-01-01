"""Absorption by colliding pairs of molecules, from local HITRAN CIA tables.

Two molecules absorb together while they collide, at wavelengths where neither absorbs
alone. The depth of a layer goes as the product of both densities, so with the square of
the density of the air. Reflected and thermal light read the same depth,
:func:`pair_optical_depth`. The tables are those of Karman et al. (2019), Icarus 328,
160.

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
from exojax.utils.constants import m_u
from hwoutils.constants import J2erg, bar2dyn_cm2, cm2nm, k_B, nm2cm
from hwoutils.interpolation import interp_linear
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array

CIA_FILES = {
    "N2-N2": "N2-N2_2021.cia",
    "O2-O2": "O2-O2_2024.cia",
    "O2-N2": "O2-N2_2024.cia",
    "CO2-CO2": "CO2-CO2_2024.cia",
    "N2-H2O": "N2-H2O_2018.cia",
    "H2-H2": "H2-H2_2011.cia",
    "H2-He": "H2-He_2011.cia",
}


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
        raise ValueError("cia_pairs must not contain duplicates")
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
        """Give the table on ``n_nu`` points of the grid, from its columns there."""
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


def pair_optical_depth(
    tables: tuple[TabulatedCIA, ...],
    shares: dict[str, Array],
    *,
    temperature_K: Array,
    pressure_bar: Array,
    pressure_width_bar: Array,
    mean_molecular_weight: Array,
    gravity_cgs: Array,
) -> Array:
    """Optical depth of every layer by pairs: ``k n_a n_b dz``.

    The thickness of a layer is hydrostatic, ``dz = k_B T / (mu m_u g) dP / P``. Two
    partners of one kind give the square of their density, without a factor of two.

    Args:
        tables: Coefficients of each pair, at least one.
        shares: Part of the molecules that each partner makes up, a scalar or one value
            for each layer.
        temperature_K: Layer temperatures [K], shape ``(n_layers,)``.
        pressure_bar: Pressure at the middle of each layer [bar].
        pressure_width_bar: Difference of pressure across each layer [bar].
        mean_molecular_weight: Mean mass of a molecule [u], a scalar or by layer.
        gravity_cgs: Gravity [cm/s^2], a scalar.

    Returns:
        Optical depth, shape ``(n_layers, n_nu)``.
    """
    k_cgs = k_B * J2erg
    # Lengths in nm: in cm the coefficients are below the range of float32.
    per_nm3 = pressure_bar * (bar2dyn_cm2 * nm2cm**3 / k_cgs) / temperature_K
    thickness_nm = (
        (k_cgs * cm2nm / m_u)
        * temperature_K
        / (mean_molecular_weight * gravity_cgs)
        * pressure_width_bar
        / pressure_bar
    )
    column = per_nm3**2 * thickness_nm
    depth = jnp.zeros(())
    for table in tables:
        a, b = table.partners
        amount = shares[a] * shares[b] * column
        depth = depth + table.coefficient_matrix_nm5(temperature_K) * amount[:, None]
    return depth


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
    path = directory / CIA_FILES[pair]
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing CIA file {path}. Obtain it from https://hitran.org/cia/; "
            "CIA files are never downloaded automatically."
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
