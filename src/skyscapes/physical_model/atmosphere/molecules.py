"""Gases: where their lines and tables come from, and how they scatter.

To add a gas that HITRAN has, register a recipe in :data:`MOLECULE_RECIPES`.

**Rayleigh scattering.** N2, O2, CO2, N2O and CH4 scatter by their refractive index at
each wavelength and by the King factor, which counts that a molecule is not round. The
formulas are those of He et al. (2021), Atmos. Chem. Phys. 21, 14927, CC BY 4.0.

- From 330 to 710 nm the cross-sections are within 2 percent of the measured ones.
- Beyond, the same formulas are carried on without a seam. For dry air they are within
  0.5 percent of Bodhaine et al. (1999) from 250 to 1000 nm. At 200 nm they are 3.5
  percent above the formula of that paper, which was fitted down to 250 nm.
- Toward 1700 nm hardly anything changes but the fourth power of the wavenumber. The
  bands of CO2, N2O and CH4 farther out are left out of the index.
- Below 180 nm, where O2 absorbs, index and King factor stay as they are at 180 nm.

Every other gas takes one polarizability for all light from ExoJAX, and a King factor of
1 where ExoJAX knows none, as for H2, He and H2O.

**Isotopologues.** A gas is the mixture found on Earth. Its line list is read with every
isotopologue, and the strengths of HITRAN hold their terrestrial shares already, so a
cross-section is that of the mean molecule and the molar mass is the mean one too. The
rare ones matter more than their share, because their lines still absorb more where
those of the main one are black. They have 0.5 percent of the strength of the O2 band at
760 nm, and take away 7.5 percent of the light that an Earth reflects at its bottom.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from math import ceil, log
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from exojax.database import molinfo
from exojax.database.hitran.api import MdbHitran
from exojax.database.multimol import database_path_hitran12
from exojax.opacity.opacont import OpaRayleigh
from exojax.opacity.rayleigh import xsvector_rayleigh_gas_from_refractive_index
from exojax.utils.constants import Tref_original
from exojax.utils.grids import wavenumber_grid
from exojax.utils.isotopes import molmass_hitran
from hwoutils.conversions import nm_to_wavenumber_cm
from jaxtyping import Array

from .line_list import LineListOpacity, wavenumber_range
from .psg_xs import PsgCrossSectionOpacity

# ---------------------------------------------------------------------------
# Objects of ExoJAX
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False, repr=False)
class _WhenNeeded:
    """An object of ExoJAX, kept as the call that makes it.

    A file can hold the call but not the object. Every attribute that this class
    does not have is the object's, which is made when the first one is read.

    Attributes:
        make: A function at the top of a module.
        arguments: Its keyword arguments.
    """

    make: Callable
    arguments: dict

    @cached_property
    def built(self) -> Any:
        """The object itself, made at the first read.

        Returns:
            What ``make`` returns.
        """
        # The first read may be inside jit, and what is kept must hold no tracer.
        with jax.ensure_compile_time_eval():
            return self.make(**self.arguments)

    def __getattr__(self, name: str) -> Any:
        """Read an attribute of the object.

        Args:
            name: Name of the attribute.

        Returns:
            Its value.

        Raises:
            AttributeError: For the names of Python's own protocols.
        """
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.built, name)


# ---------------------------------------------------------------------------
# Recipe registry (construction-time)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoleculeRecipe:
    """Build instructions for one molecule.

    Attributes:
        name: Molecule name (must match ExoJAX's HITRAN / polarizability
            keys when those tables apply).
        psg_xs_url: Where a file of cross-sections
            (:class:`~.psg_xs.PsgCrossSectionOpacity`) is found, for a gas that absorbs
            without lines in the ultraviolet and visible. It is used at the wavelengths
            that it covers, and lines elsewhere.
        psg_xs_molmass: Molar mass [g/mol], beside ``psg_xs_url``.
        psg_last_nm: Longest wavelength of that file [nm].
        lines: Whether its lines are read from HITRAN. Without them it only scatters.
        molmass: Molar mass [g/mol] of a gas without lines.
        polarizability_override: Explicit polarizability [cm^3] for the
            Rayleigh cross-section, with a King factor of ExoJAX. ``None``
            takes the refractive index of the gas if it is known here
            (N2, O2, CO2, N2O, CH4), and else ExoJAX's polarizability.
    """

    name: str
    psg_xs_url: str | None = None
    psg_xs_molmass: float | None = None
    psg_last_nm: float = 0.0
    lines: bool = True
    molmass: float | None = None
    polarizability_override: float | None = None

    def has_lines_at(self, high_nm: float) -> bool:
        """Whether a range takes lines of the gas.

        Args:
            high_nm: Wavelength at which the range ends [nm].

        Returns:
            False where the table of the gas has all of the range.
        """
        return self.lines and high_nm > self.psg_last_nm


# PSG cross-section URLs for molecules where the visible/NIR absorption
# is dominated by electronic transitions (HITRAN line lists are sparse
# or absent in this range). See https://psg.gsfc.nasa.gov/helpatm.php
# for the full catalog.
PSG_O3_URL = "https://psg.gsfc.nasa.gov/data/linelists/xuv/data/o3.txt"
PSG_SO2_URL = "https://psg.gsfc.nasa.gov/data/linelists/xuv/data/so2.txt"

MOLECULE_RECIPES: dict[str, MoleculeRecipe] = {
    "H2O": MoleculeRecipe("H2O"),
    "CO2": MoleculeRecipe("CO2"),
    "CH4": MoleculeRecipe("CH4"),
    "O2": MoleculeRecipe("O2"),
    "O3": MoleculeRecipe(
        "O3", psg_xs_url=PSG_O3_URL, psg_xs_molmass=47.99820, psg_last_nm=1100.0
    ),
    "CO": MoleculeRecipe("CO"),
    "N2O": MoleculeRecipe("N2O"),
    "SO2": MoleculeRecipe(
        "SO2", psg_xs_url=PSG_SO2_URL, psg_xs_molmass=64.063, psg_last_nm=403.7
    ),
    "N2": MoleculeRecipe("N2", lines=False, molmass=28.0134),
    "H2": MoleculeRecipe("H2", lines=False, molmass=2.01588),
    "He": MoleculeRecipe("He", lines=False, molmass=4.002602),
}


@dataclass(frozen=True)
class _Refraction:
    """Refractive index and King factor of a gas against ``x = nu^2`` [cm^-2].

    ``(n - 1) 1e8 = constant + sum(strength / (pole - x))``. The King factor counts that
    a molecule is not round: ``sum(king[k] x^k) / sum(king_below[k] x^k)``.

    Attributes:
        number_density: Of the gas that the index was measured in [cm^-3].
        constant: Part of the index that all light sees.
        poles: Pairs ``(strength, pole)``.
        king: Coefficients of the King factor, lowest power first.
        king_below: The same for what it is divided by.
    """

    number_density: float
    constant: float
    poles: tuple[tuple[float, float], ...]
    king: tuple[float, ...] = (1.0,)
    king_below: tuple[float, ...] = (1.0,)

    def cross_section(self, nu: Array) -> Array:
        """Rayleigh cross-section.

        Args:
            nu: Wavenumbers [cm^-1].

        Returns:
            Cross-section [cm^2], in the shape of the wavenumbers.
        """
        x = jnp.minimum(nu, _LAST_NU) ** 2
        excess = self.constant + sum(b / (pole - x) for b, pole in self.poles)
        king, below = (
            sum(c * x**k for k, c in enumerate(row))
            for row in (self.king, self.king_below)
        )
        return xsvector_rayleigh_gas_from_refractive_index(
            nu, 1.0 + 1e-8 * excess, self.number_density, king / below
        )


_AT_15_C, _AT_0_C = 2.546899e19, 2.68678e19  # molecules in a cm^3 at 1013.25 hPa
_LAST_NU = nm_to_wavenumber_cm(180.0)

# He et al. (2021): Table 1 for N2, O2 and CO2, and Eqs. 9 and 10, their fits to all
# measurements, for N2O and CH4. They take the index of N2 from Bates (1984), of O2 from
# Hohm (1993), of CO2 from Bideau-Mehu et al. (1973), and the King factors from Bates,
# Sneep and Ubachs (2005) and Alms et al. (1975). The term of CO2 for its band at 4.1 um
# is left out: it is below 1e-5 of the index at wavelengths below 1.7 um.
_REFRACTION = {
    "N2": _Refraction(
        _AT_15_C, 5677.465, ((3.1881874e14, 1.44e10),), king=(1.034, 3.17e-12)
    ),
    "O2": _Refraction(
        _AT_0_C,
        20564.8,
        ((2.480899e13, 4.09e9),),
        king=(1.09, 1.385e-11, 1.448e-20),
    ),
    "CO2": _Refraction(
        _AT_15_C,
        0.0,
        (
            (1.1427e11 * 5799.25, 128908.9**2),
            (1.1427e11 * 120.05, 89223.8**2),
            (1.1427e11 * 5.3334, 75037.5**2),
            (1.1427e11 * 4.3244, 67837.7**2),
        ),
        king=(1.1364, 2.53e-11),
    ),
    "N2O": _Refraction(
        _AT_15_C,
        22095.0,
        ((1.66291e14, 6.75226e9),),
        king=(3.3462, 7.08e-11),
        king_below=(2.7692, -4.72e-11),
    ),
    "CH4": _Refraction(_AT_15_C, 3603.09, ((4.40362e14, 1.1741e10),)),
}


def _build_rayleigh_xs(
    nu_grid: Array, name: str, polarizability_override: float | None
) -> Array:
    """Compute Rayleigh cross-section [cm^2/molecule] vs wavenumber.

    A gas that is not in ``_REFRACTION`` has one polarizability for all light.
    """
    if polarizability_override is None and name in _REFRACTION:
        return _REFRACTION[name].cross_section(nu_grid)
    ray = OpaRayleigh(nu_grid, molname=name)
    if polarizability_override is not None:
        ray.polarizability = polarizability_override
        ray.check_ready()
    return ray.xsvector()


def _read_lines(
    *,
    name: str,
    databases_dir: str | None,
    nu_grid: Array,
    crit: float,
) -> LineListOpacity:
    """Read the HITRAN lines of one molecule, of every isotopologue."""
    if databases_dir is None:
        databases_dir = Path.home() / ".cache" / "skyscapes" / "exojax"
        databases_dir.mkdir(parents=True, exist_ok=True)
    mdb = MdbHitran(
        str(Path(databases_dir) / database_path_hitran12(name)),
        nurange=wavenumber_range(nu_grid),
        isotope=None,  # all, and the molar mass is then the mean one
        crit=crit,
        Ttyp=Tref_original,  # the temperature of the strengths in the list
        activation=False,
    )
    try:
        # Extract the same line arrays before releasing the lazy reader.
        # Deferred activation also lets us close empty line selections.
        mdb.activate(mdb.df)
    finally:
        if mdb.engine == "vaex":
            mdb.df.close()
        del mdb.df
    return LineListOpacity(mdb, nu_grid)


def _no_lines(name: str, nu_grid) -> None:
    """Warn that HITRAN has no line of a gas in the range."""
    low, high = wavenumber_range(nu_grid)
    warnings.warn(
        f"{name!r} has no HITRAN lines in [{low:.0f}, {high:.0f}] cm^-1, so there it "
        "only scatters.",
        UserWarning,
        stacklevel=2,
    )


@dataclass(frozen=True, eq=False, repr=False)
class _TableAndLines:
    """A measured table where it reaches, and lines at all other wavenumbers.

    Attributes:
        table: The cross-sections of the table.
        lines: The lines.
        measured: Whether the table covers each point of the grid.
    """

    table: PsgCrossSectionOpacity
    lines: Any
    measured: np.ndarray

    def xsmatrix(self, temperature: Array, pressure: Array, share: Array) -> Array:
        """Cross-section in every layer.

        Args:
            temperature: Temperatures of the layers [K].
            pressure: Their pressures [bar].
            share: Their shares of the gas.

        Returns:
            Cross-section [cm^2/molecule], ``(layers, waves)``.
        """
        state = temperature, pressure, share
        return jnp.where(
            self.measured, self.table.xsmatrix(*state), self.lines.xsmatrix(*state)
        )


def _lines_of(name, nu_grid, databases_dir, crit):
    """Opacity from the lines of a gas and its molar mass, or None without a line."""
    home = Path.home() / ".cache" / "skyscapes" / "exojax"
    arguments = {
        "name": name,
        # None is the reader's own cache, wherever the file is read.
        "databases_dir": None if Path(databases_dir) == home else databases_dir,
        "nu_grid": nu_grid,
        "crit": crit,
    }
    try:
        engine = _read_lines(**arguments)
    except ValueError as error:
        if "No line found" not in str(error):
            raise
        _no_lines(name, nu_grid)
        return None, None
    opa = _WhenNeeded(_read_lines, arguments)
    opa.__dict__["built"] = engine  # made already, to read the molar mass
    return opa, engine.molmass


def read_gas(
    name: str, nu_grid: Array, databases_dir: str, crit: float
) -> tuple[float, Any, Array]:
    """Molar mass, absorption and Rayleigh scattering of one gas.

    Args:
        name: Name of the gas, a key of :data:`MOLECULE_RECIPES`.
        nu_grid: Wavenumber grid [cm^-1].
        databases_dir: Folder of the line lists and tables.
        crit: Weakest line that is read, by its strength at 296 K [cm].

    Returns:
        Molar mass [g]; what gives ``xsmatrix``, or None for a gas that does not absorb
        in the range; and the Rayleigh cross-section [cm^2/molecule] on ``nu_grid``.
    """
    recipe = MOLECULE_RECIPES[name]
    scattering = _build_rayleigh_xs(nu_grid, name, recipe.polarizability_override)
    if recipe.psg_xs_url is not None:
        table = PsgCrossSectionOpacity(
            name=name,
            url=recipe.psg_xs_url,
            molmass=recipe.psg_xs_molmass,
            nu_grid=nu_grid,
            cache_dir=databases_dir,
        )
        if table.measured.all():
            return recipe.psg_xs_molmass, table, scattering
        lines, _ = _lines_of(name, nu_grid, databases_dir, crit)
        if lines is not None and table.measured.any():
            lines = _TableAndLines(table, lines, table.measured)
        elif lines is None and table.measured.any():
            lines = table
        return recipe.psg_xs_molmass, lines, scattering
    if not recipe.lines:
        return recipe.molmass, None, scattering
    opa, mass = _lines_of(name, nu_grid, databases_dir, crit)
    return default_molmass(name) if mass is None else mass, opa, scattering


def _wavenumbers(low_nm: float, high_nm: float, count: int) -> np.ndarray:
    """Return a grid [cm^-1] in even steps of the logarithm that ends at both limits.

    ExoJAX's grids have an even number of points, so an odd count takes one more.
    """
    ends = nm_to_wavenumber_cm(high_nm), nm_to_wavenumber_cm(low_nm)
    grid, _, _ = wavenumber_grid(
        *ends, count + count % 2, xsmode="premodit", unit="cm-1"
    )
    # Roundoff in logspace must not exclude the declared wavelength limits.
    grid[[0, -1]] = ends
    return grid


# Sampling resolving power at which the step of the grid is 2.4 Doppler widths (standard
# deviations) of CO2 at 220 K. A line shared by two points then keeps its width.
DEFAULT_RESOLVING_POWER = 6.0e5


def grid_resolving_power(nu_grid: Array) -> float:
    """Sampling resolving power of an ascending logarithmic wavenumber grid.

    Returns ``N / ln(nu_max / nu_min)`` for the ESLOG grid of the line
    opacity (Kawahara et al. 2022, ApJS 258, 31, Sec. 2.1.2). This uses
    the point-count convention; the interval-count value is smaller by
    a relative fraction 1/N.
    Intended for setup diagnostics, outside JIT.

    Args:
        nu_grid: Ascending logarithmic wavenumber grid [cm^-1], shape
            ``(N,)``.

    Returns:
        Resolving power (dimensionless) of the grid sampling.
    """
    return len(nu_grid) / log(float(nu_grid[-1]) / float(nu_grid[0]))


# Below these the light of an Earth is off by more than 2 percent in the middle of the
# band of water at 940 nm, and by more than 1 percent at a resolution of 100 in the band
# of CO2 at 4.3 um, whose light comes from the thinnest air.
_COARSE, _COARSE_INFRARED = 3.0e5, 5.0e5
_INFRARED_NM = 2500.0  # tol: physical, where the heat of an Earth begins to count


def spectral_grid(
    low_nm: float,
    high_nm: float,
    n_wavenumbers: int | None,
    resolving_power: float | None,
    *,
    lines: bool,
) -> np.ndarray:
    """Wavenumber grid [cm^-1] of a spectral range, from a resolving power or a count.

    Args:
        low_nm: Short-wavelength end of the range [nm].
        high_nm: Long-wavelength end of the range [nm].
        n_wavenumbers: Number of points, or None for ``resolving_power``.
        resolving_power: Sampling resolving power, read if there is no count.
        lines: Whether it has to resolve lines. A grid too coarse for them warns.

    Returns:
        The grid.
    """
    if n_wavenumbers is None:
        if (
            resolving_power is None
            or not np.isfinite(resolving_power)
            or resolving_power <= 0
        ):
            raise ValueError(
                "resolving_power must be positive and finite when "
                "n_wavenumbers is None."
            )
        n_wavenumbers = ceil(resolving_power * log(high_nm / low_nm))
    # The warning below replaces ExoJAX's, which asks for 700000 for every opacity.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Resolution may be too small\. R=",
            category=UserWarning,
            module=r"exojax\.utils\.grids",
        )
        nu_grid = _wavenumbers(low_nm, high_nm, n_wavenumbers)
    grid = grid_resolving_power(nu_grid)
    coarsest = _COARSE_INFRARED if high_nm > _INFRARED_NM else _COARSE
    if lines and grid < coarsest:
        warnings.warn(
            f"R_grid={grid:.0f} is below {coarsest:.0f}, and lines of thin air come "
            "out too wide. Bands of water at 940 nm are 2 percent too dark at 150000. "
            "The heat of an Earth in the band of CO2 at 4.3 um is off by 6 percent at "
            "300000 and by 57 at 50000. See https://skyscapes.readthedocs.io/en/latest/"
            "explanation/physical_models.html#spectral-grid-notes",
            UserWarning,
            stacklevel=3,
        )
    return nu_grid


def default_molmass(name: str) -> float:
    """Molar mass [g/mol] that the opacity of a molecule carries.

    It is that of its recipe, or else the mean over the isotopologues of HITRAN in their
    terrestrial shares, which the list of lines gives too.

    Args:
        name: Molecule name known to HITRAN or to ExoJAX's ``molinfo``.

    Returns:
        Molar mass [g/mol].
    """
    recipe = MOLECULE_RECIPES.get(name)
    stated = None if recipe is None else recipe.molmass or recipe.psg_xs_molmass
    if stated is not None:
        return stated
    masses, _ = molmass_hitran()
    if name in masses:
        return float(masses[name][0])
    try:
        return float(molinfo.molmass(name))
    except KeyError:
        raise KeyError(f"{name!r} is no molecule that ExoJAX knows") from None
