"""Atmospheric-gas components.

Each :class:`MolecularSpecies` holds what one spectral range needs of one
molecule: the data for line absorption and Rayleigh scattering. How much of
the gas there is lives on the :class:`~..atmosphere.Atmosphere` and is joined
to it by name. A model holds a tuple of these plus an optional
:class:`BulkGasResidual` for the implicit residual gas (N2 for
terrestrial atmospheres, H2 for gas giants).

To mix and match molecules: change the atmosphere's gases. To add a new
molecule supported by HITRAN, register its recipe in
:data:`MOLECULE_RECIPES`. H2O, O2, O3, CH4, CO2, CO, N2O and SO2 are
preregistered.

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

Every other gas takes one polarizability for all light from ExoJAX, which warns if it
knows no King factor and takes 1, as for H2, He and H2O.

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

import equinox as eqx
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
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import require_float64
from jaxtyping import Array

from ..line_list import LineListOpacity, wavenumber_range
from ..psg_xs import PsgCrossSectionOpacity
from .mmr_profile import AbstractMmrProfile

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
        """The object that ``make`` returns."""
        # The first read may be inside jit, and what is kept must hold no tracer.
        with jax.ensure_compile_time_eval():
            return self.make(**self.arguments)

    def __getattr__(self, name: str) -> Any:
        """Read ``name`` from the object."""
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.built, name)


# ---------------------------------------------------------------------------
# PyTree records
# ---------------------------------------------------------------------------


class MolecularSpecies(eqx.Module):
    """One atmospheric molecule with an altitude-resolved mixing ratio.

    The mixing ratio is encoded as a profile component (e.g.
    :class:`~skyscapes.physical_model.exojax.components.mmr_profile.ConstantMmr`
    for well-mixed gases, ``StratosphericPeakMmr`` for O3, ``TroposphericMmr``
    for H2O) rather than a single scalar, so altitude variation is
    represented explicitly.

    Attributes:
        profile: Mixing-ratio profile of one planet. None on the opacity
            record a model keeps; it is filled from the model's atmosphere
            at read time.
        name: Molecule name, e.g. ``"H2O"``.
        molmass: Molar mass [g/mol], the mean over the isotopologues of the gas.
        opa: Opacity engine, with ``xsmatrix(temperature, pressure, share)``, which
            the model asks for one layer at a time. Either
            :class:`~skyscapes.physical_model.exojax.line_list.LineListOpacity`
            (for HITRAN-backed line-list molecules; a file keeps how to make it, so
            reading one needs the line list) or
            :class:`~skyscapes.physical_model.exojax.psg_xs.PsgCrossSectionOpacity`
            (for visible cross-section absorbers like O3). May be
            ``None`` if the species contributes only Rayleigh scattering.
        rayleigh_xs: Pre-computed Rayleigh cross-section
            [cm^2/molecule] on the atmosphere's wavenumber grid, shape
            ``(n_nu,)``. Set to all-zeros to disable per-species
            Rayleigh contribution.
    """

    profile: AbstractMmrProfile | None
    name: str = eqx.field(static=True)
    molmass: float = eqx.field(static=True)
    opa: Any = eqx.field(static=True)
    rayleigh_xs: Array = eqx.field(converter=as_float_leaf)


class BulkGasResidual(eqx.Module):
    """Implicit residual gas filling the unallocated mass fraction.

    The mass-mixing ratio is computed dynamically as
    ``max(0, 1 - sum(tracked species mmrs))``. Contributes only to
    Rayleigh scattering (no line-list absorption is associated with
    the bulk gas in this model -- N2 is essentially transparent across
    300--1100 nm, H2/He likewise).

    Attributes:
        name: Gas name, e.g. ``"N2"`` for Earth or ``"H2"`` for gas giants.
        molmass: Molar mass [g/mol].
        rayleigh_xs: Rayleigh cross-section [cm^2/molecule] on the
            atmosphere's wavenumber grid, shape ``(n_nu,)``.
    """

    name: str = eqx.field(static=True)
    molmass: float = eqx.field(static=True)
    rayleigh_xs: Array = eqx.field(converter=as_float_leaf)


# ---------------------------------------------------------------------------
# Recipe registry (construction-time)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoleculeRecipe:
    """Build instructions for one molecule.

    Attributes:
        name: Molecule name (must match ExoJAX's HITRAN / polarizability
            keys when those tables apply).
        psg_xs_url: If set, use a PSG cross-section file at this URL
            (:class:`~skyscapes.physical_model.exojax.psg_xs.PsgCrossSectionOpacity`)
            instead of an ExoJAX line-list opa. Required for species
            whose absorption is dominated by electronic transitions in
            the visible/NIR (e.g. O3 Chappuis, SO2 UV).
        psg_xs_molmass: Molar mass [g/mol]; required when ``psg_xs_url``
            is set since we can't extract it from HITRAN in that case.
        polarizability_override: Explicit polarizability [cm^3] for the
            Rayleigh cross-section, with a King factor of ExoJAX. ``None``
            takes the refractive index of the gas if it is known here
            (N2, O2, CO2, N2O, CH4), and else ExoJAX's polarizability.
    """

    name: str
    psg_xs_url: str | None = None
    psg_xs_molmass: float | None = None
    polarizability_override: float | None = None


# PSG cross-section URLs for molecules where the visible/NIR absorption
# is dominated by electronic transitions (HITRAN line lists are sparse
# or absent in this range). See https://psg.gsfc.nasa.gov/helpatm.php
# for the full catalog.
PSG_O3_URL = "https://psg.gsfc.nasa.gov/data/linelists/xuv/data/o3.txt"
PSG_SO2_URL = "https://psg.gsfc.nasa.gov/data/linelists/xuv/data/so2.txt"

# The 8-molecule terrestrial-biosignature set. Order is not load-bearing:
# callers pick whichever subset they want via the ``molecules`` argument
# of ``build_exojax_engines``.
MOLECULE_RECIPES: dict[str, MoleculeRecipe] = {
    "H2O": MoleculeRecipe("H2O"),
    "CO2": MoleculeRecipe("CO2"),
    "CH4": MoleculeRecipe("CH4"),
    "O2": MoleculeRecipe("O2"),
    "O3": MoleculeRecipe("O3", psg_xs_url=PSG_O3_URL, psg_xs_molmass=47.99820),
    "CO": MoleculeRecipe("CO"),
    "N2O": MoleculeRecipe("N2O"),
    "SO2": MoleculeRecipe("SO2", psg_xs_url=PSG_SO2_URL, psg_xs_molmass=64.063),
}


@dataclass(frozen=True)
class BulkGasRecipe:
    """Build instructions for the implicit residual gas.

    Attributes:
        name: Gas name; must match an ExoJAX polarizability key (or
            provide ``polarizability_override``).
        molmass: Molar mass [g/mol].
        polarizability_override: Override polarizability if missing
            from ExoJAX's table.
    """

    name: str
    molmass: float
    polarizability_override: float | None = None


BULK_GAS_RECIPES: dict[str, BulkGasRecipe] = {
    "N2": BulkGasRecipe("N2", 28.0134),
    "H2": BulkGasRecipe("H2", 2.01588),
    "He": BulkGasRecipe("He", 4.002602),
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
        """Rayleigh cross-section [cm^2] at wavenumbers [cm^-1]."""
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

    A gas that is not in ``_REFRACTION`` has one polarizability for all light, and
    ExoJAX warns if it knows no King factor for it and takes 1.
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


def build_species_prebuilt(
    *,
    name: str,
    nu_grid: Array,
    databases_dir: str,
    crit: float,
    use_line_lists: bool = False,
    rayleigh: bool = True,
) -> tuple[float, Any, Array]:
    """Construct (molmass, opa, rayleigh_xs) for one molecule.

    Used by ``build_exojax_engines``; not typically called by users
    directly. Returns what a :class:`MolecularSpecies` holds besides its
    name and ``profile``.

    Args:
        name: Molecule name, a key of :data:`MOLECULE_RECIPES`.
        nu_grid: Wavenumber grid [cm^-1].
        databases_dir: Line-list and cross-section cache directory.
        crit: Weakest line that is read, by its strength at 296 K [cm].
        use_line_lists: If True, always build the opacity from HITRAN
            lines, ignoring a recipe's PSG cross-section table. The PSG
            tables for O3 and SO2 cover the ultraviolet and visible only,
            so mid-infrared work must set this.
        rayleigh: If False, skip the Rayleigh cross-section and return
            zeros (negligible in the thermal infrared).

    Returns:
        Tuple ``(molmass, opa, rayleigh_xs)``: mean molar mass [g/mol], the
        opacity engine (``None`` when HITRAN has no lines in the range), and
        the Rayleigh cross-section [cm^2/molecule] on ``nu_grid``.

    Raises:
        PrecisionError: HITRAN line opacity needs float64 on its wavenumber grid.
    """
    if name not in MOLECULE_RECIPES:
        raise KeyError(
            f"Unknown molecule {name!r}. Known: "
            f"{sorted(MOLECULE_RECIPES.keys())}. "
            f"Add a MoleculeRecipe entry to register new species."
        )
    recipe = MOLECULE_RECIPES[name]

    def _rayleigh() -> Array:
        if not rayleigh:
            return jnp.zeros_like(nu_grid)
        return _build_rayleigh_xs(nu_grid, recipe.name, recipe.polarizability_override)

    if recipe.psg_xs_url is not None and not use_line_lists:
        if recipe.psg_xs_molmass is None:
            raise ValueError(
                f"MoleculeRecipe for {name!r} has psg_xs_url but no "
                f"psg_xs_molmass; PSG xs path can't derive molmass from"
                f" the file alone."
            )
        opa = PsgCrossSectionOpacity(
            name=recipe.name,
            url=recipe.psg_xs_url,
            molmass=recipe.psg_xs_molmass,
            nu_grid=nu_grid,
            cache_dir=databases_dir,
        )
        molmass = recipe.psg_xs_molmass
    else:
        require_float64("ExoJAX line opacity", jnp.asarray(nu_grid))
        home = Path.home() / ".cache" / "skyscapes" / "exojax"
        lines = {
            "name": name,
            # None is the reader's own cache, wherever the file is read.
            "databases_dir": None if Path(databases_dir) == home else databases_dir,
            "nu_grid": nu_grid,
            "crit": crit,
        }
        try:
            engine = _read_lines(**lines)
        except ValueError as e:
            # HITRAN has no lines for this molecule in the requested
            # range (e.g. SO2 in the visible -- its strong bands are
            # UV/mid-IR; the visible overtones don't make HITRAN's
            # catalog). The species still contributes Rayleigh
            # scattering; absorption simply contributes zero.
            if "No line found" in str(e):
                low, high = wavenumber_range(nu_grid)
                warnings.warn(
                    f"{name!r} has no HITRAN lines in "
                    f"[{low:.0f}, {high:.0f}] cm^-1; "
                    f"using opa=None (zero absorption; Rayleigh "
                    f"contribution preserved).",
                    UserWarning,
                    stacklevel=2,
                )
                molmass = recipe_default_molmass(name)
                return molmass, None, _rayleigh()
            raise
        opa = _WhenNeeded(_read_lines, lines)
        opa.__dict__["built"] = engine  # made already, to read the molar mass
        molmass = engine.molmass

    return molmass, opa, _rayleigh()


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


def _spectral_grid(
    low_nm: float,
    high_nm: float,
    n_wavenumbers: int | None,
    resolving_power: float | None,
    *,
    coarsest: float,
    harm: str,
    page: str,
) -> np.ndarray:
    """Wavenumber grid [cm^-1] of a model, from a resolving power or a count.

    Args:
        low_nm: Short-wavelength end of the range [nm].
        high_nm: Long-wavelength end of the range [nm].
        n_wavenumbers: Number of points, or None for ``resolving_power``.
        resolving_power: Sampling resolving power, read if there is no count.
        coarsest: Resolving power below which the grid harms the spectrum. Zero for
            opacities that are no lines.
        harm: What a coarser grid does, for the warning.
        page: Where the documentation says more.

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
    R_grid = grid_resolving_power(nu_grid)
    if R_grid < coarsest:
        warnings.warn(
            f"R_grid={R_grid:.0f} is below {coarsest:.0f}: {harm}. See "
            f"https://skyscapes.readthedocs.io/en/latest/{page}",
            UserWarning,
            stacklevel=3,
        )
    return nu_grid


def _prepare_species(names, **options) -> dict[str, dict[str, Any]]:
    """Build the shared opacity data for each requested molecule."""
    prepared = {}
    for name in names:
        molmass, opa, rayleigh_xs = build_species_prebuilt(name=name, **options)
        prepared[name] = {
            "molmass": molmass,
            "opa": opa,
            "rayleigh_xs": rayleigh_xs,
        }
    return prepared


def volume_shares(
    species: tuple[MolecularSpecies, ...], pressure: Array, bulk: str | None
) -> tuple[Array, ...]:
    """Part of the molecules in every layer that each gas makes up.

    Args:
        species: Gases of one planet, with their mass-mixing-ratio profiles.
        pressure: Layer pressures [bar], shape ``(n_layers,)``.
        bulk: Name of the gas that fills the rest of the mass, a key of
            :data:`BULK_GAS_RECIPES`, or None for no other gas.

    Returns:
        One array of shape ``(n_layers,)``, 0 to 1, for each gas.
    """
    mass = [s.profile.evaluate(pressure) for s in species]
    moles = [m / s.molmass for s, m in zip(species, mass, strict=True)]
    total = sum(moles)
    if bulk is not None:
        rest = jnp.maximum(1.0 - sum(mass), 0.0)
        total = total + rest / BULK_GAS_RECIPES[bulk].molmass
    total = jnp.where(total > 0, total, 1.0)
    return tuple(m / total for m in moles)


def _check_species_planet_axis(gases, n_planets: int, rt_engine) -> None:
    """Refuse a gas profile leaf whose leading axis is not the planet axis.

    A shared array (one value per atmospheric layer, say) stored where a
    per-planet array is required would be sliced as if its layers were
    planets, so it is refused here, naming the layer count when it matches.

    Args:
        gases: Gases, each with a ``name`` and a ``profile``.
        n_planets: Number of planets.
        rt_engine: Radiative-transfer engine with the layer pressures.

    Raises:
        ValueError: If a profile leaf has a leading length other than the
            planet count.
    """
    pressure = getattr(rt_engine, "pressure", None)
    n_layers = None if pressure is None else jnp.shape(pressure)[0]
    for gas in gases:
        for leaf in jax.tree.leaves(gas.profile):
            leaf_shape = jnp.shape(leaf)
            if leaf_shape and leaf_shape[0] != n_planets:
                cause = (
                    f" (its length is the layer count, {n_layers})"
                    if leaf_shape[0] == n_layers
                    else ""
                )
                raise ValueError(
                    f"the {gas.name} profile has an array of shape "
                    f"{leaf_shape}{cause}, but a per-planet array of "
                    f"length {n_planets} is required"
                )


def recipe_default_molmass(name: str) -> float:
    """Molar mass [g/mol] that the opacity of a molecule carries.

    It is that of the recipe for tabulated cross sections, and otherwise the
    mean over the isotopologues of HITRAN in their terrestrial shares, which
    the line list gives too. So it also serves where a molecule has no HITRAN
    lines in the configured wavenumber range.

    Args:
        name: Molecule name known to HITRAN or to ExoJAX's ``molinfo``.

    Returns:
        Molar mass [g/mol].
    """
    recipe = MOLECULE_RECIPES.get(name)
    if recipe is not None and recipe.psg_xs_molmass is not None:
        return recipe.psg_xs_molmass
    masses, _ = molmass_hitran()
    if name in masses:
        return float(masses[name][0])
    try:
        return float(molinfo.molmass(name))
    except KeyError:
        raise KeyError(f"{name!r} is no molecule that ExoJAX knows") from None


def build_bulk_prebuilt(*, name: str, nu_grid: Array) -> tuple[float, Array]:
    """Construct (molmass, rayleigh_xs) for the implicit residual gas.

    Args:
        name: Gas name, a key of :data:`BULK_GAS_RECIPES`.
        nu_grid: Wavenumber grid [cm^-1].

    Returns:
        Tuple ``(molmass, rayleigh_xs)``: molar mass [g/mol] and Rayleigh
        cross-section [cm^2/molecule] on ``nu_grid``.
    """
    if name not in BULK_GAS_RECIPES:
        raise KeyError(
            f"Unknown bulk gas {name!r}. Known: "
            f"{sorted(BULK_GAS_RECIPES.keys())}. "
            f"Add a BulkGasRecipe entry to register a new bulk gas."
        )
    recipe = BULK_GAS_RECIPES[name]
    rayleigh_xs = _build_rayleigh_xs(
        nu_grid, recipe.name, recipe.polarizability_override
    )
    return recipe.molmass, rayleigh_xs
