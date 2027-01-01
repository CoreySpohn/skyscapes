"""ExoJaxPhysicalModel: composition-based reflected-light planet model.

The planet is an :class:`~.atmosphere.Atmosphere`, which the thermal model
reads too. The model itself keeps what belongs to reflected light: opacities,
scattering, the radiative-transfer engine and the wavenumber grid.

What's currently included:

  - **Species** (:class:`MolecularSpecies` tuple): one record for each
    gas of the atmosphere, with its molar mass, opacity engine and
    Rayleigh cross-section. H2O, CO2, CH4, O2, O3, CO, N2O and SO2 are
    registered.
  - **Bulk gas** (:class:`BulkGasResidual`): implicit residual gas
    (N2 default, H2/He available) filling 1 - sum(tracked mmrs).
    Contributes only Rayleigh scattering.
  - **Absorption** (:class:`Absorption` component): iterates species,
    sums line-list / cross-section contributions.
  - **Scattering** (:class:`RayleighScattering` or :class:`NullScattering`):
    Rayleigh from tracked species + bulk.
  - **Clouds** (:class:`GrayCloud` / :class:`~.components.mie_cloud.MieCloud` /
    :class:`NoCloud`): one deck, a Gaussian in log pressure.
  - **Surface** (:class:`WavelengthDependentSurface` / :class:`FlatSurface`):
    per-planet albedo scalar x wavelength-dependent reflectivity profile.
  - **T-P profile** (:class:`PowerLawTPProfile`, ``T(P) = T_eq * P^alpha``, or
    :class:`PolynomialTPProfile`).

Construction patterns:

- **One-shot**: ``ExoJaxPhysicalModel.from_default_setup(atmosphere, ...)``
  builds the engines for the atmosphere's gases and the model in one call.
- **Build-once, fit-many** (retrieval-friendly): call
  :func:`build_exojax_engines(molecules=...)` once for the heavy
  per-molecule construction (HITRAN downloads + opacity precompute),
  then ``from_engines(engines, atmosphere, ...)`` for each atmosphere.

References:
    Kawahara et al. 2022, ApJS 258, 31 (ExoJAX Paper I)
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from exojax.rt import ArtReflectPure
from exojax.rt.toon import params_hemispheric_mean
from exojax.rt.twostream import solve_fluxadding_twostream
from hwoutils.leaves import HostGrid
from hwoutils.precision import require_float64
from hwoutils.provenance import stamp_tree
from jaxtyping import Array

from ... import __version__
from ..._tables import covered_wavelength
from .._layers import Response, respond_spectrum
from ..cached import PrecomputedPhysicalModel
from ..lambertian import project_reflected
from .atmosphere import AbstractExoJaxModel, Atmosphere, _opacities
from .cia import TabulatedCIA, load_cia, prepare_pairs
from .components import (
    MOLECULE_RECIPES,
    Absorption,
    AbstractAbsorption,
    AbstractScattering,
    BulkGasResidual,
    MolecularSpecies,
    PrecomputedAbsorption,
    RayleighScattering,
    build_bulk_prebuilt,
)
from .components.base import of_planet
from .components.species import (
    DEFAULT_RESOLVING_POWER,
    _prepare_species,
    _spectral_grid,
    _WhenNeeded,
    volume_shares,
)

# Default molecule set. Replace via ``molecules=...``.
DEFAULT_MOLECULES: tuple[str, ...] = ("H2O", "CO2", "CH4", "O2", "O3")

# Below this the light at a resolution of 140 is off by more than 3 parts per thousand.
_COARSE_RESOLVING_POWER = 3.0e5


class _ReflectPure(ArtReflectPure):
    """ExoJAX flux adding with layer coefficients regular at unit albedo."""

    def run(
        self,
        dtau,
        single_scattering_albedo,
        asymmetric_parameter,
        reflectivity_surface,
        incoming_flux,
    ):
        """Sum reflected light with no thermal sources in the column."""
        albedo, g = single_scattering_albedo, asymmetric_parameter
        a, b, _ = params_hemispheric_mean(albedo, g)
        # The hemispheric transfer matrix squares to (a^2 - b^2) I.
        # Divide its exponential by cosh(x), x = depth * sqrt(a^2 - b^2).
        # Both tanh(x)/x and sech(x) are smooth functions of x^2.
        square = 4 * (1 - albedo) * (1 - albedo * g) * dtau**2
        small = square < jnp.finfo(dtau.dtype).eps ** (1 / 3)
        x = jnp.sqrt(jnp.where(small, 1.0, square))
        t = jnp.where(small, 1 + square * (-1 / 3 + 2 * square / 15), jnp.tanh(x) / x)
        decay = jnp.exp(-x)
        sech = jnp.where(
            small, 1 + square * (-0.5 + 5 * square / 24), 2 * decay / (1 + decay**2)
        )
        denominator = 1 + a * dtau * t
        reflected, _ = solve_fluxadding_twostream(
            sech / denominator,
            b * dtau * t / denominator,
            jnp.zeros_like(dtau),
            reflectivity_surface,
            jnp.zeros_like(incoming_flux),
        )
        return reflected * incoming_flux


def _reflection_rt(**arguments) -> ArtReflectPure:
    """ExoJAX's two-stream solver, made by a name that a file can hold."""
    # ExoJAX takes center pressures. Set the boundaries of the gas column
    # at the two requested pressures, as in the thermal calculation.
    top, bottom = arguments["pressure_top"], arguments["pressure_btm"]
    half_step = (bottom / top) ** (0.5 / arguments["nlayer"])
    arguments.update(pressure_top=top * half_step, pressure_btm=bottom / half_step)
    return _ReflectPure(**arguments)


def build_exojax_engines(
    *,
    molecules: tuple[str, ...] = DEFAULT_MOLECULES,
    bulk_gas: str | None = "N2",
    low_nm: float = 400.0,
    high_nm: float = 1000.0,
    n_wavenumbers: int | None = None,
    resolving_power: float | None = DEFAULT_RESOLVING_POWER,
    n_layers: int = 100,
    pressure_top_bar: float = 1.0e-5,
    pressure_btm_bar: float = 1.0e0,
    databases_dir: str | None = None,
    crit: float = 0.0,
    cia_pairs: tuple[str, ...] = (),
    cia_dir: str | Path | None = None,
) -> dict:
    """Build the heavy shared engines and pre-built per-species data.

    HITRAN line opacity requires float64.
    Each molecule's opacity engine (line-list LSD tables or cross-
    section interpolant) is built once here and reused across many
    models. The retrieval-friendly construction pattern is::

        engines = build_exojax_engines(molecules=("H2O", "CO", "O2"))
        model = ExoJaxPhysicalModel.from_engines(
            engines, atmosphere, directions="column"
        )

    Args:
        molecules: Tuple of molecule names to include. Must all appear
            in :data:`MOLECULE_RECIPES`. Default is H2O, CO2, CH4, O2 and O3.
        bulk_gas: Implicit residual gas name (``"N2"``, ``"H2"``,
            ``"He"``), or ``None`` to disable the bulk-gas Rayleigh
            contribution. Default ``"N2"`` for terrestrial atmospheres.
        low_nm: Short-wavelength end of the spectral range [nm].
        high_nm: Long-wavelength end of the spectral range [nm].
        n_wavenumbers: Explicit grid point count, overriding
            ``resolving_power``. Rounded up to even.
        resolving_power: Grid sampling resolving power, default 600000.
            When ``n_wavenumbers`` is None, use
            ``ceil(resolving_power * ln(nu_max / nu_min))``, rounded up
            to even. See :func:`grid_resolving_power`. Bands of lines come
            out too dark on a coarse grid, by 2 percent at 150000 for water at
            940 nm, so line-list grids below 300000 warn.
        n_layers: Number of layers in the plane-parallel RT solver.
        pressure_top_bar: Pressure at the top of the model [bar].
        pressure_btm_bar: Pressure at the bottom of the model [bar].
        databases_dir: ExoJAX line-list cache.
        crit: Weakest line that is read, by its strength at 296 K
            [cm^-1/(molecule cm^-2)]. The default takes all.
        cia_pairs: Pairs of molecules that absorb while they collide, keys of
            :data:`~skyscapes.physical_model.exojax.cia.CIA_FILES` such as
            ``"O2-O2"``. None by default: the files of HITRAN are not downloaded
            for you. ``left_out()`` of the model names those that its air lacks.
        cia_dir: Folder of these files, default ``~/.cache/skyscapes/cia``.

    Returns:
        Dict for :meth:`ExoJaxPhysicalModel.from_engines`.
        Keys: ``rt_engine``, ``nu_grid``,
        ``n_nu``, ``species_prebuilt`` (dict mapping name to
        ``{molmass, opa, rayleigh_xs}``), ``bulk_prebuilt``
        (dict with ``{name, molmass, rayleigh_xs}`` or ``None``) and
        ``cia_prebuilt`` (tuple of the tables of the pairs).
    """
    prepare_pairs(cia_pairs, cia_dir)
    uses_line_lists = any(
        name in MOLECULE_RECIPES and MOLECULE_RECIPES[name].psg_xs_url is None
        for name in molecules
    )
    if uses_line_lists:
        require_float64("ExoJAX line opacity")
    if databases_dir is None:
        databases_dir = str(Path.home() / ".cache" / "skyscapes" / "exojax")
    Path(databases_dir).mkdir(parents=True, exist_ok=True)

    nu_grid = _spectral_grid(
        low_nm,
        high_nm,
        n_wavenumbers,
        resolving_power,
        coarsest=_COARSE_RESOLVING_POWER if uses_line_lists else 0.0,
        harm="line-resolved band depths are biased deep, by 2 percent at 150000 "
        "for water at 940 nm",
        page="explanation/physical_models.html#exojax-spectral-grid-notes",
    )

    rt_engine = _WhenNeeded(
        _reflection_rt,
        {
            "nu_grid": nu_grid,
            "pressure_top": pressure_top_bar,
            "pressure_btm": pressure_btm_bar,
            "nlayer": n_layers,
        },
    )

    species_prebuilt = _prepare_species(
        molecules,
        nu_grid=nu_grid,
        databases_dir=databases_dir,
        crit=crit,
    )

    if bulk_gas is None:
        bulk_prebuilt = None
    else:
        bulk_molmass, bulk_rayleigh_xs = build_bulk_prebuilt(
            name=bulk_gas, nu_grid=nu_grid
        )
        bulk_prebuilt = {
            "name": bulk_gas,
            "molmass": bulk_molmass,
            "rayleigh_xs": bulk_rayleigh_xs,
        }

    return {
        "rt_engine": rt_engine,
        "nu_grid": nu_grid,
        "n_nu": int(nu_grid.shape[0]),
        "species_prebuilt": species_prebuilt,
        "bulk_prebuilt": bulk_prebuilt,
        "cia_prebuilt": tuple(load_cia(pair, cia_dir, nu_grid) for pair in cia_pairs),
    }


def _assemble_bulk(
    bulk_prebuilt: dict[str, Any] | None,
) -> BulkGasResidual | None:
    """Construct the bulk-gas residual from prebuilt data, or return None."""
    if bulk_prebuilt is None:
        return None
    return BulkGasResidual(
        name=bulk_prebuilt["name"],
        molmass=bulk_prebuilt["molmass"],
        rayleigh_xs=bulk_prebuilt["rayleigh_xs"],
    )


# Raise it when a setting of from_default_setup changes its meaning, so that no older
# file is read again.
_CACHE_KEY_VERSION = 9


def _cache_key(**settings: Any) -> str:
    """Name the file of a model by its settings and by the version that made it."""
    facts = (__version__, _CACHE_KEY_VERSION, settings)
    return stamp_tree(facts, label="settings").rpartition(":")[2][:16]


def _precompute_absorption_model(model: ExoJaxPhysicalModel) -> ExoJaxPhysicalModel:
    """Swap a model's Absorption for a PrecomputedAbsorption (fixed-TP opacity).

    Computes each absorbing species' ``xsmatrix`` at the model's fixed
    temperature-pressure structure and replaces the ``Absorption`` component with a
    ``PrecomputedAbsorption``. Single planet only (``K == 1``): the precomputed
    cross-sections are planet-specific.
    """
    air = model._atmosphere()
    if air.planets != 1:
        raise ValueError(
            f"for_retrieval supports a single planet (K=1); got K={air.planets}. "
            "Multi-planet precompute is not yet implemented."
        )
    kept = PrecomputedAbsorption.at_state(
        model.opacities,
        air.tp_profile.compute_Tarr(model.rt_engine, 0),
        model.rt_engine.pressure,
    )
    return eqx.tree_at(lambda m: m.absorption, model, kept)


def _first_moment(part):
    """``g`` times the scattering depth of one contribution."""
    if part.moments.shape[0] < 2:
        return jnp.zeros_like(part.dtau_scatter)
    return part.moments[1] * part.dtau_scatter


class ExoJaxPhysicalModel(AbstractExoJaxModel):
    """Composition-based reflected-light planet model of one plane-parallel column.

    ``directions`` says how the atmosphere is lit, and has no default.

    A number (6 is a good one) lights each place of the disk from the direction
    of the star and reads it from the direction of the observer: a solve with
    that many Gauss directions per hemisphere (``respond``), then an integral
    over the lit disk. Colors and band depths change with the phase angle.
    Needs float64. One solve serves all phase angles, and its cost grows with
    the number of points of ``nu_grid``: build a grid no finer than needed.

    ``"column"`` computes one column in light that comes evenly from all sides
    (ExoJAX's two-stream solver), and multiplies the share that comes back by
    2/3, Lambert's phase function and ``(Rp/a)^2``. A planet then has the same
    colors and band depths at every phase. It is thousands of times faster, for
    searches and first fits. For an Earth under a water cloud over half the
    planet (ground albedo 0.15; synthetic absorption), ``"column"`` over the
    solve with angles is:

    =========================  ====  ====  ====  ====  ====  ====
    Phase angle [deg]            30    60    90   105   120   135
    =========================  ====  ====  ====  ====  ====  ====
    Brightness at 550 nm       1.18  1.18  1.03  0.87  0.67  0.44
    Brightness at 850 nm       1.24  1.18  1.00  0.84  0.64  0.40
    =========================  ====  ====  ====  ====  ====  ====

    and the solve with angles gives, where ``"column"`` has one value for all:

    =========================  =====  =====  =====  =====  =====  =====
    Color 450 / 850 nm (1.18)   1.29   1.20   1.13   1.10   1.06   0.94
    Oxygen in 5.4 nm (0.700)   0.657  0.675  0.706  0.728  0.756  0.794
    Water at 940 nm (0.534)    0.622  0.601  0.545  0.501  0.447  0.389
    =========================  =====  =====  =====  =====  =====  =====

    Pairs of colliding molecules absorb only if ``cia_pairs`` names them.
    :meth:`left_out` lists what a model lacks, with sizes.

    Neither treats polarization (for deep clear gas the geometric albedo is 6
    percent higher with it), the round shape of the air near the limb (do not
    trust phase angles beyond 150 degrees), the glint of an ocean, or weather
    and spots that turn with the planet. Clouds over a part of the planet are
    the atmosphere's ``cloud_cover``.

    What the planet is, and every fittable leaf of it, lives on
    ``atmosphere``. The RT engine and spectral grid are shared across planets.

    Attributes:
        atmosphere: The planets' :class:`~.atmosphere.Atmosphere`.
        opacities: One :class:`MolecularSpecies` per gas, built by
            :func:`build_exojax_engines`.
        bulk: Optional :class:`BulkGasResidual`, the data of the atmosphere's
            bulk gas.
        absorption: Absorption orchestrator (e.g. ``Absorption``).
        scattering: Scattering component (e.g. ``RayleighScattering``,
            ``NullScattering``).
        rt_engine: ExoJAX ``ArtReflectPure`` instance.
        nu_grid: Wavenumber grid [cm^-1]: static float64 host data, the exact
            values the opacity engine was built on.
        n_nu: Length of ``nu_grid`` (static for JIT).
        directions: Gauss directions per hemisphere (at least 2), or
            ``"column"``. Static.
        cia: Tables of the pairs of molecules that absorb while they collide.
    """

    atmosphere: Atmosphere | None
    opacities: tuple[MolecularSpecies, ...]
    bulk: BulkGasResidual | None
    absorption: AbstractAbsorption
    scattering: AbstractScattering

    # Static / shared
    rt_engine: Any = eqx.field(static=True)
    nu_grid: HostGrid = eqx.field(static=True, converter=HostGrid)
    n_nu: int = eqx.field(static=True)
    directions: int | str = eqx.field(static=True)
    cia: tuple[TabulatedCIA, ...]

    def __check_init__(self):
        """Refuse a number of directions that is neither a count nor "column"."""
        if self.directions != "column" and (
            not isinstance(self.directions, int) or self.directions < 2
        ):
            raise ValueError(
                f'directions must be "column" or an int >= 2; got {self.directions!r}'
            )

    def _check_atmosphere(self, atmosphere: Atmosphere) -> None:
        """Also require the engines' bulk gas to be the atmosphere's."""
        super()._check_atmosphere(atmosphere)
        have = None if self.bulk is None else self.bulk.name
        if atmosphere.bulk != have:
            raise ValueError(
                f"the atmosphere's bulk gas is {atmosphere.bulk!r}, but the "
                f"model was built for {have!r}"
            )

    @classmethod
    def from_default_setup(
        cls,
        atmosphere: Atmosphere,
        *,
        directions: int | str,
        low_nm: float = 400.0,
        high_nm: float = 1000.0,
        n_wavenumbers: int | None = None,
        resolving_power: float | None = DEFAULT_RESOLVING_POWER,
        n_layers: int = 100,
        pressure_top_bar: float = 1.0e-5,
        pressure_btm_bar: float = 1.0e0,
        databases_dir: str | None = None,
        crit: float = 0.0,
        cia_pairs: tuple[str, ...] = (),
        cia_dir: str | Path | None = None,
    ) -> ExoJaxPhysicalModel:
        """Build the engines for an atmosphere's gases and the model, in one call.

        Absorption and Rayleigh scattering are on; clouds and ground are what
        the atmosphere says.

        Args:
            atmosphere: The planets' :class:`~.atmosphere.Atmosphere`.
            directions: How the atmosphere is lit: directions per hemisphere,
                or ``"column"``. See the class.
            low_nm: See :func:`build_exojax_engines`.
            high_nm: See :func:`build_exojax_engines`.
            n_wavenumbers: See :func:`build_exojax_engines`.
            resolving_power: See :func:`build_exojax_engines`.
            n_layers: See :func:`build_exojax_engines`.
            pressure_top_bar: See :func:`build_exojax_engines`.
            pressure_btm_bar: See :func:`build_exojax_engines`.
            databases_dir: See :func:`build_exojax_engines`.
            crit: See :func:`build_exojax_engines`.
            cia_pairs: See :func:`build_exojax_engines`.
            cia_dir: See :func:`build_exojax_engines`.

        Returns:
            An :class:`ExoJaxPhysicalModel`.
        """
        engines = build_exojax_engines(
            molecules=tuple(gas.name for gas in atmosphere.species),
            bulk_gas=atmosphere.bulk,
            low_nm=low_nm,
            high_nm=high_nm,
            n_wavenumbers=n_wavenumbers,
            resolving_power=resolving_power,
            n_layers=n_layers,
            pressure_top_bar=pressure_top_bar,
            pressure_btm_bar=pressure_btm_bar,
            databases_dir=databases_dir,
            crit=crit,
            cia_pairs=cia_pairs,
            cia_dir=cia_dir,
        )
        return cls.from_engines(engines, atmosphere, directions=directions)

    @classmethod
    def from_engines(
        cls, engines: dict, atmosphere: Atmosphere, *, directions: int | str
    ) -> ExoJaxPhysicalModel:
        """Assemble a model from prebuilt engines (build once, fit many).

        Args:
            engines: Dict returned by :func:`build_exojax_engines`, built for
                at least the atmosphere's gases and for its bulk gas.
            atmosphere: The planets' :class:`~.atmosphere.Atmosphere`.
            directions: See :meth:`from_default_setup`.

        Returns:
            An :class:`ExoJaxPhysicalModel`.
        """
        return cls(
            atmosphere=atmosphere,
            opacities=_opacities(
                atmosphere,
                engines["species_prebuilt"],
                builder="build_exojax_engines",
            ),
            bulk=_assemble_bulk(engines["bulk_prebuilt"]),
            absorption=Absorption(),
            scattering=RayleighScattering(),
            rt_engine=engines["rt_engine"],
            nu_grid=engines["nu_grid"],
            n_nu=engines["n_nu"],
            directions=directions,
            cia=engines.get("cia_prebuilt", ()),
        )

    @classmethod
    def for_retrieval(cls, atmosphere: Atmosphere, **kwargs) -> ExoJaxPhysicalModel:
        """Build a retrieval-ready model: opacity precomputed at the fixed TP.

        Same arguments as :meth:`from_default_setup`. The returned model's
        ``contrast`` / ``contrast_cube`` are differentiable in ABUNDANCE (per-species
        ``log_mmr``, which also widens the lines of the gas), surface albedo, and
        clouds, but **INERT IN TEMPERATURE** -- the
        ``xsmatrix`` is precomputed at the atmosphere's temperatures, so changing
        ``tp_profile`` no longer changes what the gases absorb. Pairs of colliding
        molecules do follow it. To fit temperature, use
        :meth:`from_default_setup` (the full per-eval recompute) instead. Single
        planet only (``K == 1``).

        Args:
            atmosphere: The planet's :class:`~.atmosphere.Atmosphere`.
            **kwargs: Keyword arguments of :meth:`from_default_setup`.

        Returns:
            An :class:`ExoJaxPhysicalModel` whose absorption component is a
            :class:`PrecomputedAbsorption`.
        """
        return _precompute_absorption_model(
            cls.from_default_setup(atmosphere, **kwargs)
        )

    @classmethod
    def from_default_setup_cached(
        cls,
        atmosphere: Atmosphere,
        *,
        cache_dir: str | Path | None = None,
        databases_dir: str | None = None,
        **setup,
    ) -> PrecomputedPhysicalModel:
        """Cached one-shot factory: returns a fast :class:`PrecomputedPhysicalModel`.

        Hashes every input and looks up a cached spectrum on disk. On a
        cache miss, builds the full :class:`ExoJaxPhysicalModel` via
        :meth:`from_default_setup`, runs the RT once, saves to disk, and
        returns the :class:`PrecomputedPhysicalModel`.

        Use this when the physical-model parameters are fixed across
        many evaluations (coronagraphoto sims, ETC studies). For HMC
        retrievals where parameters vary, use :meth:`from_default_setup`
        directly.

        The key holds the settings and the directory of the opacity data, not what the
        files there hold: after new data arrive under old names, clear ``cache_dir``.

        Args:
            atmosphere: The planets' :class:`~.atmosphere.Atmosphere`, with
                ``log_gravity_cgs`` stated: there is no planet to take it from.
            cache_dir: Override the cache directory. Defaults to
                ``~/.cache/skyscapes/physical_models/``.
            databases_dir: See :func:`build_exojax_engines`.
            **setup: The other keyword arguments of :meth:`from_default_setup`.

        Returns:
            A :class:`PrecomputedPhysicalModel` with no RT cost at
            evaluation time.
        """
        bound = inspect.signature(cls.from_default_setup).bind(atmosphere, **setup)
        bound.apply_defaults()
        key = dict(bound.arguments)
        del key["databases_dir"]
        if databases_dir is not None:  # other line lists, other spectra
            key["databases_dir"] = str(Path(databases_dir).resolve())
        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "skyscapes" / "physical_models"
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{_cache_key(**key)}.npz"

        if cache_path.exists():
            return PrecomputedPhysicalModel.load(cache_path)

        model = cls.from_default_setup(atmosphere, databases_dir=databases_dir, **setup)
        cached = PrecomputedPhysicalModel.from_physical_model(model)
        cached.save(cache_path)
        return cached

    def _layers_of(self, k: int):
        """Gas absorption and scattering of planet ``k``'s layers, and its ground.

        A Python loop over planets indexes every per-planet leaf at ``k``, so
        profiles of different types need no common shape; JIT unrolls it.
        """
        air = self._atmosphere()
        pressure = self.rt_engine.pressure
        n_layers = pressure.shape[0]
        gravity = self._gravity(k)
        Tarr = air.tp_profile.compute_Tarr(self.rt_engine, k)
        gases = self._gases_at(k)

        shares = volume_shares(gases, pressure, air.bulk)
        abs_c = self.absorption.compute(
            gases, shares, Tarr, pressure, gravity, self.rt_engine
        )
        if self.cia:
            abs_c = abs_c._replace(
                dtau_total=abs_c.dtau_total + self._pair_depth(k, self.cia)
            )
        scat_c = self.scattering.compute(
            gases, self.bulk, gravity, self.rt_engine, n_layers, self.n_nu
        )
        ground = air.surface.compute_refl(k, self.knots.nm[::-1])
        return (abs_c, scat_c), ground

    def _omissions(self) -> dict[str, str]:
        """What no setting of the model adds, by name."""
        missing = {
            "own heat": "of an Earth, more than the reflected light beyond 4 micron",
            "polarization": "deep clear gas is 6 percent brighter with it",
            "round shape of the air": "do not trust phase angles beyond 150 deg",
            "glint of an ocean": "at crescent phases, no size known here",
            "continuum of water": "no size known here",
        }
        if self.directions == "column":
            missing["angles"] = (
                "over the solve with directions, an Earth is 1.2 times as bright at "
                "phase angles of 30 and 60 deg and 0.4 at 135"
            )
        return missing

    def _decks(self, k: int):
        """The cloud layers of planet ``k``: one, or two parts of its disk."""
        air = self._atmosphere()
        pressure = self.rt_engine.pressure
        decks = (air.clouds,)
        if air.cloud_cover is not None:
            decks += (air.other_clouds,)
        return [deck.compute(k, pressure, self.n_nu) for deck in decks]

    def _column(self, gas, deck, ground) -> Array:
        """Two-stream reflectivity of one column, shape ``(n_nu,)``."""
        abs_c, scat_c = gas
        dtau_total = abs_c.dtau_total + scat_c.dtau_total + deck.dtau_total
        dtau_scatter = abs_c.dtau_scatter + scat_c.dtau_scatter + deck.dtau_scatter
        g_num = _first_moment(abs_c) + _first_moment(scat_c) + _first_moment(deck)

        # A layer without opacity divides by one, or its reverse slope is NaN.
        absorbs, scatters = dtau_total > 0, dtau_scatter > 0
        ssa = jnp.where(absorbs, dtau_scatter / jnp.where(absorbs, dtau_total, 1), 0)
        g_asym = jnp.where(scatters, g_num / jnp.where(scatters, dtau_scatter, 1), 0)

        F_unit = jnp.ones(self.n_nu)
        return self.rt_engine.run(dtau_total, ssa, g_asym, ground, F_unit)

    def _reflectivity_one_planet(self, k: int) -> Array:
        """Plane-parallel reflectivity for the k-th planet, shape ``(n_nu,)``."""
        gas, ground = self._layers_of(k)
        columns = [self._column(gas, deck, ground) for deck in self._decks(k)]
        if len(columns) == 1:
            return columns[0]
        cover = of_planet(self._atmosphere().cloud_cover, k)
        return cover * columns[0] + (1 - cover) * columns[1]

    def _reflection_one_planet(self, k: int) -> Response:
        """Solve the k-th planet's atmosphere for every pair of directions."""
        gas, ground = self._layers_of(k)
        columns = [(*gas, deck) for deck in self._decks(k)]
        moments = [
            [
                part.moments[:, None] if part.moments.ndim == 1 else part.moments
                for part in parts
            ]
            for parts in columns
        ]
        # One shape for every kind of every column, so two solves can be stacked.
        order = max(m.shape[0] for column in moments for m in column)
        waves = max(m.shape[1] for column in moments for m in column)

        def layers(parts, column):
            total = sum(part.dtau_total for part in parts)
            safe = jnp.where(total > 0, total, 1.0)
            share = jnp.stack([part.dtau_scatter / safe for part in parts])
            padded = [
                jnp.broadcast_to(
                    jnp.pad(m, ((0, order - m.shape[0]), (0, 0))), (order, waves)
                )
                for m in column
            ]
            return total, share, jnp.stack(padded, axis=1), ground

        each = [layers(*pair) for pair in zip(columns, moments, strict=True)]
        solved = respond_spectrum(
            *(jnp.stack(x) for x in zip(*each, strict=True)), directions=self.directions
        )
        cover = jnp.ones(1)
        if len(each) == 2:
            share = of_planet(self._atmosphere().cloud_cover, k)
            cover = jnp.stack([share, 1 - share])
        return eqx.tree_at(
            lambda r: r.cover, solved, cover, is_leaf=lambda x: x is None
        )

    def reflection(self) -> Response:
        """Solve every planet's atmosphere with ``directions``, once for all phases.

        Returns:
            A ``Response`` whose arrays have a leading ``K`` axis, on
            ``nu_grid``.

        Raises:
            ValueError: For ``directions="column"``.
        """
        if self.directions == "column":
            raise ValueError('a model with directions="column" has a reflectivity()')
        solved = [
            self._reflection_one_planet(k) for k in range(self._atmosphere().planets)
        ]
        return jax.tree.map(lambda *x: jnp.stack(x), *solved)

    def reflectivity(self) -> Array:
        """Plane-parallel reflectivity for every planet, shape ``(K, n_nu)``.

        Loops over K planets in Python. JIT unrolls the loop; for the
        common K=1 case this is a single iteration with no overhead.
        For HMC retrievals (K=1 per sample), the JIT cache is reused
        across MCMC steps.

        Returns:
            Reflectivity (dimensionless), shape ``(K, n_nu)``, on ``nu_grid``.

        Raises:
            ValueError: For a model with a number of ``directions``: what it
                sends back depends on the angles.
        """
        if self.directions != "column":
            raise ValueError(
                "with directions, what comes back depends on the angles; "
                "use contrast_cube or reflection()"
            )
        planets = self._atmosphere().planets
        return jnp.stack(
            [self._reflectivity_one_planet(k) for k in range(planets)], axis=0
        )

    def contrast(
        self,
        phase_angle_rad: Array,
        star_planet_distance_AU: Array,
        wavelength_nm: Array,
        Rp_Rearth: Array,
    ) -> Array:
        """Per-planet, per-time reflected-light contrast at one wavelength.

        The single-wavelength case of :meth:`contrast_cube`; shape ``(K, T)``.
        Solves the atmosphere once per call.

        Args:
            phase_angle_rad: Star-planet-observer phase angle [rad], shape
                ``(K, T)``.
            star_planet_distance_AU: Star-planet distance [AU], shape
                ``(K, T)``.
            wavelength_nm: Scalar wavelength [nm].
            Rp_Rearth: Planet radius [Earth radii], shape ``(K,)``.

        Returns:
            Planet-to-star flux-ratio contrast, shape ``(K, T)``.
        """
        return self.contrast_cube(
            phase_angle_rad,
            star_planet_distance_AU,
            jnp.reshape(wavelength_nm, (1,)),
            Rp_Rearth,
        )[0]

    def contrast_cube(
        self,
        phase_angle_rad: Array,
        star_planet_distance_AU: Array,
        wavelengths_nm: Array,
        Rp_Rearth: Array,
    ) -> Array:
        """Per-planet, per-time reflected-light contrast across wavelengths.

        Solves the atmosphere once per planet rather than once per wavelength
        or phase, and reads the result linearly in wavenumber. A wavelength
        beside the grid is refused. With ``directions`` the disk is integrated
        at each phase angle. With ``"column"`` the Lambertian-sphere conversion
        to geometric albedo (Seager 2010, eq 3.36), Lambert phase and
        ``(Rp/d)^2`` follow.

        Args:
            phase_angle_rad: Star-planet-observer phase angle [rad], shape
                ``(K, T)``.
            star_planet_distance_AU: Star-planet distance [AU], shape
                ``(K, T)``.
            wavelengths_nm: Wavelengths [nm], shape ``(W,)``.
            Rp_Rearth: Planet radius [Earth radii], shape ``(K,)``.

        Returns:
            Planet-to-star flux-ratio contrast, shape ``(W, K, T)``.
        """
        column = self.directions == "column"
        wavelengths_nm = covered_wavelength(
            wavelengths_nm, self.nu_grid, type(self).__name__
        )
        return project_reflected(
            self.reflectivity() if column else self.reflection(),
            self.nu_grid.array(),
            phase_angle_rad=phase_angle_rad,
            star_planet_distance_AU=star_planet_distance_AU,
            wavelength_nm=wavelengths_nm,
            radius_Rearth=Rp_Rearth,
        )

    def __repr__(self) -> str:
        """Human-readable summary of the grid and the atmosphere.

        Returns:
            Multi-line summary string.
        """
        air = self.atmosphere
        planets = "?" if air is None else air.planets
        n_layers = int(self.rt_engine.pressure.shape[0])
        lines = [
            f"ExoJaxPhysicalModel(K={planets})",
            (
                f"  Wavelength: {self.knots.nm[0]:.0f}-{self.knots.nm[-1]:.0f} nm "
                f"(n_nu={self.n_nu}, n_layers={n_layers})"
            ),
            f"  Directions: {self.directions}",
        ]
        if air is None:
            return "\n".join(lines)
        species = ", ".join(gas.name for gas in air.species)
        lines += [
            f"  Composition: [{species}] + bulk={air.bulk}",
            f"  Components: tp={type(air.tp_profile).__name__}, "
            f"absorption={type(self.absorption).__name__}, "
            f"scattering={type(self.scattering).__name__}, "
            f"clouds={type(air.clouds).__name__}, "
            f"surface={type(air.surface).__name__}",
        ]
        if self.pairs_left_out():
            lines.append(f"  Pairs left out: {', '.join(self.pairs_left_out())}")
        max_show = 3
        pressure = self.rt_engine.pressure
        # The mixing ratios shown are those of the bottom layer.
        bottom = int(jnp.argmax(pressure))
        for k in range(min(air.planets, max_show)):
            gases = self._gases_at(k)
            mmrs = [float(g.profile.evaluate(pressure)[bottom]) for g in gases]
            mmr_bulk = max(0.0, 1.0 - sum(mmrs))
            inverse = sum(m / g.molmass for g, m in zip(gases, mmrs, strict=True))
            if self.bulk is not None:
                inverse += mmr_bulk / self.bulk.molmass
            mean = 1.0 / inverse if inverse > 0 else 28.0
            gravity = (
                "from mass and radius"
                if air.log_gravity_cgs is None
                else f"{10.0 ** float(air.log_gravity_cgs[k]):.0f} cm/s^2"
            )
            lines += [
                f"  Planet {k}:",
                f"    g = {gravity}",
                f"    T(P=1bar) = {float(air.tp_profile.temperature(1.0, k)):.1f} K",
            ]
            if air.cloud_cover is not None:
                lines.append(f"    Cloud cover = {float(air.cloud_cover[k]):.2f}")
            lines.append(
                f"    Mixing ratios at bottom layer "
                f"(MMR / VMR, M_mean = {mean:.2f} g/mol):"
            )
            for g, mmr in zip(gases, mmrs, strict=True):
                lines.append(
                    f"      {g.name:<5s} {mmr:.3e} / {mmr * mean / g.molmass:.3e}"
                    f"  [{type(g.profile).__name__}]"
                )
            if self.bulk is not None:
                lines.append(
                    f"      {self.bulk.name}*  {mmr_bulk:.3e} / "
                    f"{mmr_bulk * mean / self.bulk.molmass:.3e}"
                    "  (* implicit residual)"
                )
        if air.planets > max_show:
            lines.append(f"  ... and {air.planets - max_show} more planets")
        return "\n".join(lines)
