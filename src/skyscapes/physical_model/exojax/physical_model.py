"""ExoJaxPhysicalModel: composition-based reflected-light planet model.

Each piece of physics is a swappable component; each molecule is a
self-contained :class:`MolecularSpecies` record. To explore different
atmospheres, swap a component or a species and rebuild.

What's currently included:

  - **Species** (:class:`MolecularSpecies` tuple): variable-length set
    of molecules, each carrying its own per-planet log mass-mixing
    ratio + the shared static data (molar mass, opacity engine,
    Rayleigh cross-section). The biosignature five (H2O, CO2, CH4, O2,
    O3) is preregistered, plus CO, N2O, SO2 for richer atmospheres
    (e.g. the Star+ "Earth through time" set).
  - **Bulk gas** (:class:`BulkGasResidual`): implicit residual gas
    (N2 default, H2/He available) filling 1 - sum(tracked mmrs).
    Contributes only Rayleigh scattering.
  - **Absorption** (:class:`Absorption` component): iterates species,
    sums line-list / cross-section contributions.
  - **Scattering** (:class:`RayleighScattering` or :class:`NullScattering`):
    Rayleigh from tracked species + bulk.
  - **Clouds** (:class:`GrayCloud` / :class:`NoCloud`): single-layer
    gray cloud with softmax-Gaussian vertical distribution.
  - **Surface** (:class:`WavelengthDependentSurface` / :class:`FlatSurface`):
    per-planet albedo scalar x wavelength-dependent reflectivity profile.
  - **T-P profile** (:class:`PowerLawTPProfile`): ``T(P) = T_eq * P^alpha``.

Construction patterns:

- **One-shot**: ``ExoJaxPhysicalModel.from_default_setup(...)`` accepts
  ``log_mmrs`` as a dict mapping molecule name to ``(K,)`` array and
  builds engines + default components in one call.
- **Build-once, fit-many** (retrieval-friendly): call
  :func:`build_exojax_engines(molecules=...)` once for the heavy
  per-molecule construction (HITRAN downloads + opacity precompute),
  then assemble many atmospheres per sample.

References:
    Kawahara et al. 2022, ApJS 258, 31 (ExoJAX Paper I)
"""

from __future__ import annotations

import hashlib
import warnings
from math import ceil, log
from pathlib import Path
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from exojax.rt import ArtReflectPure
from exojax.utils.grids import wavenumber_grid
from hwoutils.conversions import (
    nm_to_wavenumber_cm,
)
from hwoutils.leaves import HostGrid
from hwoutils.precision import require_float64
from jaxtyping import Array
from optixstuff.spectral import Knots

from ..._repr import indent
from ..._tables import as_host_grid, wavenumber_knots
from ..base import AbstractPhysicalModel
from ..cached import PrecomputedPhysicalModel
from ..lambertian import project_reflected
from .components import (
    MOLECULE_RECIPES,
    Absorption,
    AbstractAbsorption,
    AbstractClouds,
    AbstractMmrProfile,
    AbstractScattering,
    AbstractSurface,
    AbstractTPProfile,
    BulkGasResidual,
    ConstantMmr,
    GrayCloud,
    MolecularSpecies,
    PowerLawTPProfile,
    PrecomputedAbsorption,
    RayleighScattering,
    WavelengthDependentSurface,
    build_bulk_prebuilt,
    build_species_prebuilt,
)

# Default molecule set: the five-molecule biosignature set used in
# most HWO reflected-light studies. Replace via ``molecules=...`` to
# build engines for a different set (e.g. the 8-molecule Star+ "Earth
# through time" composition).
DEFAULT_MOLECULES: tuple[str, ...] = ("H2O", "CO2", "CH4", "O2", "O3")


def grid_resolving_power(nu_grid: Array) -> float:
    """Sampling resolving power of an ascending logarithmic wavenumber grid.

    Returns ``N / ln(nu_max / nu_min)`` for the ESLOG grid used by
    premodit (Kawahara et al. 2022, ApJS 258, 31, Sec. 2.1.2). This uses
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


def build_exojax_engines(
    *,
    molecules: tuple[str, ...] = DEFAULT_MOLECULES,
    bulk_gas: str | None = "N2",
    low_nm: float = 400.0,
    high_nm: float = 1000.0,
    n_wavenumbers: int | None = None,
    resolving_power: float | None = 1.5e5,
    n_layers: int = 100,
    pressure_top_bar: float = 1.0e-5,
    pressure_btm_bar: float = 1.0e0,
    databases_dir: str | None = None,
    crit: float = 0.0,
) -> dict:
    """Build the heavy shared engines and pre-built per-species data.

    HITRAN line opacity requires float64.
    Each molecule's opacity engine (line-list LSD tables or cross-
    section interpolant) is built once here and reused across many
    atmosphere instantiations that vary only the per-planet
    ``log_mmrs``. The retrieval-friendly construction pattern is::

        engines = build_exojax_engines(molecules=("H2O", "CO", "O2"))

        def make_atmosphere(per_planet_log_mmrs):
            return ExoJaxPhysicalModel.from_default_setup(
                log_mmrs=per_planet_log_mmrs, ..., **engines
            )

    Args:
        molecules: Tuple of molecule names to include. Must all appear
            in :data:`MOLECULE_RECIPES`. Default is the 5-molecule
            biosignature set.
        bulk_gas: Implicit residual gas name (``"N2"``, ``"H2"``,
            ``"He"``), or ``None`` to disable the bulk-gas Rayleigh
            contribution. Default ``"N2"`` for terrestrial atmospheres.
        low_nm: Short-wavelength end of the spectral range [nm].
        high_nm: Long-wavelength end of the spectral range [nm].
        n_wavenumbers: Explicit grid point count, overriding
            ``resolving_power``. Rounded up to even for ExoJAX premodit.
        resolving_power: Grid sampling resolving power, default 150000.
            When ``n_wavenumbers`` is None, use
            ``ceil(resolving_power * ln(nu_max / nu_min))``, rounded up
            to even. See :func:`grid_resolving_power`. Coarse line-list
            grids (R_grid < 100000) warn about biased band depths.
        n_layers: Number of layers in the plane-parallel RT solver.
        pressure_top_bar: Pressure at the top of the model [bar].
        pressure_btm_bar: Pressure at the bottom of the model [bar].
        databases_dir: ExoJAX line-list cache.
        crit: Line-strength cutoff [cm/(molecule.cm^-2)] passed to
            ``MdbHitran`` (default ``0.0`` = no filtering). Set
            ``crit=1e-26`` for ~25% speedup at HWO contrast levels.

    Returns:
        Dict ready to be ``**``-unpacked into
        :class:`ExoJaxPhysicalModel`. Keys: ``rt_engine``, ``nu_grid``,
        ``n_nu``, ``species_prebuilt`` (dict mapping name to
        ``{molmass, opa, rayleigh_xs}``), ``bulk_prebuilt``
        (dict with ``{name, molmass, rayleigh_xs}`` or ``None``).
    """
    uses_line_lists = any(
        name in MOLECULE_RECIPES and MOLECULE_RECIPES[name].psg_xs_url is None
        for name in molecules
    )
    if uses_line_lists:
        require_float64("ExoJAX PreMODIT line opacity")
    if databases_dir is None:
        databases_dir = str(Path.home() / ".cache" / "skyscapes" / "exojax")
    Path(databases_dir).mkdir(parents=True, exist_ok=True)

    nu_max = nm_to_wavenumber_cm(low_nm)
    nu_min = nm_to_wavenumber_cm(high_nm)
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
        n_wavenumbers = ceil(resolving_power * log(float(nu_max / nu_min)))
    # ExoJAX premodit requires an even grid size.
    n_wavenumbers += n_wavenumbers % 2
    # Replace ExoJAX's generic R < 700000 warning with the reflected-band
    # criterion below, which also distinguishes line lists from PSG tables.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Resolution may be too small\. R=",
            category=UserWarning,
            module=r"exojax\.utils\.grids",
        )
        nu_grid, _, _ = wavenumber_grid(
            nu_min, nu_max, n_wavenumbers, xsmode="premodit", unit="cm-1"
        )
    R_grid = grid_resolving_power(nu_grid)
    if R_grid < 1.0e5 and uses_line_lists:
        warnings.warn(
            f"R_grid={R_grid:.0f}: line-resolved band depths are biased deep "
            "at coarse grids (R_grid < 100000). See Spectral grid resolution: "
            "https://skyscapes.readthedocs.io/en/latest/explanation/"
            "physical_models.html#spectral-grid-resolution",
            UserWarning,
            stacklevel=2,
        )

    # ExoJAX takes the pressures at the middles of the first and the last layer. These
    # are half a step inside, so that the gas ends at the two pressures asked for.
    half_step = (pressure_btm_bar / pressure_top_bar) ** (0.5 / n_layers)
    rt_engine = ArtReflectPure(
        nu_grid=nu_grid,
        pressure_top=pressure_top_bar * half_step,
        pressure_btm=pressure_btm_bar / half_step,
        nlayer=n_layers,
    )

    species_prebuilt: dict[str, dict[str, Any]] = {}
    for name in molecules:
        molmass, opa, rayleigh_xs = build_species_prebuilt(
            name=name,
            nu_grid=nu_grid,
            nu_min=float(nu_min),
            nu_max=float(nu_max),
            databases_dir=databases_dir,
            crit=crit,
        )
        species_prebuilt[name] = {
            "molmass": molmass,
            "opa": opa,
            "rayleigh_xs": rayleigh_xs,
        }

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
    }


def _assemble_species(
    log_mmrs: dict[str, Array | AbstractMmrProfile],
    species_prebuilt: dict[str, dict[str, Any]],
) -> tuple[MolecularSpecies, ...]:
    """Combine per-planet log_mmrs with prebuilt opacity data into species.

    Each dict entry can be either a per-planet ``(K,)`` array (treated
    as a constant-mmr profile, the back-compat path) or an
    :class:`AbstractMmrProfile` instance (use as-is for altitude-
    resolved profiles like O3 stratospheric peak or H2O cold trap).
    """
    species = []
    for name, value in log_mmrs.items():
        if name not in species_prebuilt:
            raise KeyError(
                f"Species {name!r} not in prebuilt set "
                f"{sorted(species_prebuilt.keys())}. "
                f"Pass molecules=(...) to build_exojax_engines to include it."
            )
        pre = species_prebuilt[name]
        if isinstance(value, AbstractMmrProfile):
            profile = value
        else:
            profile = ConstantMmr(log_mmr=value)
        species.append(
            MolecularSpecies(
                profile=profile,
                name=name,
                molmass=pre["molmass"],
                opa=pre["opa"],
                rayleigh_xs=pre["rayleigh_xs"],
            )
        )
    return tuple(species)


def _check_species_planet_axis(model) -> None:
    """Refuse a species profile leaf whose leading axis is not the planet axis.

    A shared array (one value per atmospheric layer, say) stored where a
    per-planet array is required would be sliced as if its layers were
    planets, so it is refused here, naming the layer count when it matches.

    Args:
        model: A model with ``log_gravity_cgs``, ``rt_engine`` and ``species``.

    Raises:
        ValueError: If a profile leaf has a leading length other than the
            planet count.
    """
    shape = jnp.shape(model.log_gravity_cgs)
    n_planets = shape[0] if shape else None
    pressure = getattr(model.rt_engine, "pressure", None)
    n_layers = None if pressure is None else jnp.shape(pressure)[0]
    profiles = [] if n_planets is None else [s.profile for s in model.species]
    for species, profile in zip(model.species, profiles, strict=False):
        for leaf in jax.tree.leaves(profile):
            leaf_shape = jnp.shape(leaf)
            if leaf_shape and leaf_shape[0] != n_planets:
                cause = (
                    f" (its length is the layer count, {n_layers})"
                    if leaf_shape[0] == n_layers
                    else ""
                )
                raise ValueError(
                    f"the {species.name} profile has an array of shape "
                    f"{leaf_shape}{cause}, but a per-planet array of "
                    f"length {n_planets} is required"
                )


def _species_at_planet(
    species: tuple[MolecularSpecies, ...], k: int
) -> tuple[MolecularSpecies, ...]:
    """Index every species' profile at planet ``k``.

    Tree-map replaces K-shaped array leaves with their k-th slice while
    leaving static fields (name, molmass, opa) untouched.
    """

    def _index_at_k(tree):
        return jax.tree.map(
            lambda x: x[k] if eqx.is_array(x) and x.ndim > 0 else x,
            tree,
        )

    return tuple(
        eqx.tree_at(lambda s: s.profile, s, replace=_index_at_k(s.profile))
        for s in species
    )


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


# Bump when the set of from_default_setup kwargs changes meaning in a
# way that would silently invalidate previously-saved caches.
_CACHE_KEY_VERSION = 2


def _hash_value(value: Any) -> bytes:
    """Stable byte representation of an arbitrary kwarg value.

    Handles JAX/NumPy arrays, dicts (sorted keys), tuples/lists,
    :class:`equinox.Module` instances (via the PyTree protocol), and
    plain scalars. Used by :func:`_cache_key` to build a deterministic
    hash of ``from_default_setup_cached``'s arguments.
    """
    if isinstance(value, (jnp.ndarray, np.ndarray)):
        arr = np.asarray(value)
        return arr.tobytes() + str(arr.shape).encode() + str(arr.dtype).encode()
    if isinstance(value, dict):
        return b"||".join(
            k.encode() + b":" + _hash_value(value[k]) for k in sorted(value.keys())
        )
    if isinstance(value, (tuple, list)):
        return b"||".join(_hash_value(item) for item in value)
    if isinstance(value, eqx.Module):
        leaves, treedef = jax.tree.flatten(value)
        pieces = [
            type(value).__name__.encode(),
            repr(treedef).encode(),
        ]
        for leaf in leaves:
            pieces.append(_hash_value(leaf))
        return b"||".join(pieces)
    if value is None:
        return b"None"
    return repr(value).encode()


def _cache_key(**kwargs: Any) -> str:
    """SHA256 hex digest of the cached factory's kwargs + version."""
    h = hashlib.sha256()
    h.update(f"v{_CACHE_KEY_VERSION}".encode())
    for name in sorted(kwargs.keys()):
        h.update(name.encode())
        h.update(_hash_value(kwargs[name]))
    return h.hexdigest()[:16]


def _precompute_absorption_model(model: ExoJaxPhysicalModel) -> ExoJaxPhysicalModel:
    """Swap a model's Absorption for a PrecomputedAbsorption (fixed-TP opacity).

    Computes each absorbing species' ``xsmatrix`` once at the model's fixed
    temperature-pressure structure and replaces the ``Absorption`` component with a
    ``PrecomputedAbsorption``. Single planet only (``K == 1``): the precomputed
    cross-sections are planet-specific.
    """
    K = model.log_gravity_cgs.shape[0]
    if K != 1:
        raise ValueError(
            f"for_retrieval supports a single planet (K=1); got K={K}. "
            "Multi-planet precompute is not yet implemented."
        )
    pressure = model.rt_engine.pressure
    Tarr = model.tp_profile.compute_Tarr(
        model.rt_engine, model.tp_profile.T_eq_K[0], model.tp_profile.T_alpha[0]
    )
    xsm = tuple(
        s.opa.xsmatrix(Tarr, pressure) for s in model.species if s.opa is not None
    )
    return eqx.tree_at(
        lambda m: m.absorption, model, PrecomputedAbsorption(xsmatrix_per_species=xsm)
    )


class ExoJaxPhysicalModel(AbstractPhysicalModel):
    """Composition-based reflected-light planet model over ExoJAX's 2-stream RT.

    Gravity and composition are fittable per-planet PyTree leaves. Each
    physics component owns its per-planet leaves. The RT engine and spectral
    grid are shared across planets.

    Attributes:
        log_gravity_cgs: Log10 surface gravity [cm/s^2], shape ``(K,)``.
        species: Tuple of :class:`MolecularSpecies`. Each species owns
            its own ``log_mmr`` (per-planet, shape ``(K,)``). The
            number and identity of species is configurable via
            :func:`build_exojax_engines`.
        bulk: Optional :class:`BulkGasResidual` (implicit residual gas).

        tp_profile: T-P profile component (e.g. ``PowerLawTPProfile``).
        absorption: Absorption orchestrator (e.g. ``Absorption``).
        scattering: Scattering component (e.g. ``RayleighScattering``,
            ``NullScattering``).
        clouds: Cloud component (e.g. ``GrayCloud``, ``NoCloud``).
        surface: Surface component (e.g. ``WavelengthDependentSurface``).

        rt_engine: ExoJAX ``ArtReflectPure`` instance.
        nu_grid: Wavenumber grid [cm^-1]: static float64 host data, the exact
            values the opacity engine was built on.
        n_nu: Length of ``nu_grid`` (static for JIT).
    """

    # Top-level per-planet state
    log_gravity_cgs: Array

    # Atmospheric composition
    species: tuple[MolecularSpecies, ...]
    bulk: BulkGasResidual | None

    # Components
    tp_profile: AbstractTPProfile
    absorption: AbstractAbsorption
    scattering: AbstractScattering
    clouds: AbstractClouds
    surface: AbstractSurface

    # Static / shared
    rt_engine: Any = eqx.field(static=True)
    nu_grid: HostGrid = eqx.field(static=True, converter=as_host_grid)
    n_nu: int = eqx.field(static=True)

    # The spectrum is linear in wavenumber between grid points.
    _knot_method: ClassVar[str] = "linear-in-wavenumber"

    def __check_init__(self):
        """Refuse a species profile leaf whose leading axis is not the planet axis."""
        _check_species_planet_axis(self)

    @property
    def knots(self) -> Knots:
        """Knots [nm]: the native wavenumber grid converted in float64, sorted."""
        return wavenumber_knots(self.nu_grid)

    @classmethod
    def from_default_setup(
        cls,
        *,
        log_mmrs: dict[str, Array],
        T_eq_K: Array,
        T_alpha: Array,
        log_surface_albedo: Array,
        log_gravity_cgs: Array,
        log_cloud_pressure_bar: Array | None = None,
        log_cloud_opt_depth: Array | None = None,
        surface_albedo_spectrum: Array | None = None,
        molecules: tuple[str, ...] | None = None,
        bulk_gas: str | None = "N2",
        low_nm: float = 400.0,
        high_nm: float = 1000.0,
        n_wavenumbers: int | None = None,
        resolving_power: float | None = 1.5e5,
        n_layers: int = 100,
        pressure_top_bar: float = 1.0e-5,
        pressure_btm_bar: float = 1.0e0,
        databases_dir: str | None = None,
        crit: float = 0.0,
    ) -> ExoJaxPhysicalModel:
        """One-shot convenience: build engines + default components in one call.

        Defaults to Earth-like physics: ``PowerLawTPProfile``,
        ``Absorption``, ``RayleighScattering`` with N2 bulk,
        ``GrayCloud`` (Earth water clouds), and a flat
        ``WavelengthDependentSurface``.

        Args:
            log_mmrs: Dict mapping molecule name to per-planet log10
                mass-mixing ratio, shape ``(K,)`` each. The dict's
                molecules determine which species are built.
            T_eq_K: Per-planet equatorial T [K], ``(K,)``.
            T_alpha: Per-planet T-P power-law exponent, ``(K,)``.
            log_surface_albedo: Per-planet surface scaling, ``(K,)``.
            log_gravity_cgs: Per-planet log10 gravity, ``(K,)``.
            log_cloud_pressure_bar: Per-planet cloud-deck pressure, ``(K,)``.
            log_cloud_opt_depth: Per-planet cloud optical depth, ``(K,)``.
            surface_albedo_spectrum: ``(n_nu,)`` spectral profile.
                Defaults to flat ones.
            molecules: Override molecule list (default: derived from
                ``log_mmrs.keys()``).
            bulk_gas: Implicit residual gas (default ``"N2"``).
            low_nm: See :func:`build_exojax_engines`.
            high_nm: See :func:`build_exojax_engines`.
            n_wavenumbers: See :func:`build_exojax_engines`.
            resolving_power: See :func:`build_exojax_engines`.
            n_layers: See :func:`build_exojax_engines`.
            pressure_top_bar: See :func:`build_exojax_engines`.
            pressure_btm_bar: See :func:`build_exojax_engines`.
            databases_dir: See :func:`build_exojax_engines`.
            crit: See :func:`build_exojax_engines`.

        Returns:
            An :class:`ExoJaxPhysicalModel` with ``K`` planets, where ``K`` is
            the leading length of ``log_gravity_cgs``.
        """
        if molecules is None:
            molecules = tuple(log_mmrs.keys())
        engines = build_exojax_engines(
            molecules=molecules,
            bulk_gas=bulk_gas,
            low_nm=low_nm,
            high_nm=high_nm,
            n_wavenumbers=n_wavenumbers,
            resolving_power=resolving_power,
            n_layers=n_layers,
            pressure_top_bar=pressure_top_bar,
            pressure_btm_bar=pressure_btm_bar,
            databases_dir=databases_dir,
            crit=crit,
        )
        K = log_gravity_cgs.shape[0]
        if log_cloud_pressure_bar is None:
            log_cloud_pressure_bar = jnp.full((K,), jnp.log10(0.5))
        if log_cloud_opt_depth is None:
            log_cloud_opt_depth = jnp.full((K,), jnp.log10(5.0))
        if surface_albedo_spectrum is None:
            surface_albedo_spectrum = jnp.ones(engines["n_nu"])

        species = _assemble_species(log_mmrs, engines["species_prebuilt"])
        bulk = _assemble_bulk(engines["bulk_prebuilt"])

        return cls(
            log_gravity_cgs=log_gravity_cgs,
            species=species,
            bulk=bulk,
            tp_profile=PowerLawTPProfile(T_eq_K=T_eq_K, T_alpha=T_alpha),
            absorption=Absorption(),
            scattering=RayleighScattering(),
            clouds=GrayCloud(
                log_pressure_bar=log_cloud_pressure_bar,
                log_opt_depth=log_cloud_opt_depth,
            ),
            surface=WavelengthDependentSurface(
                log_albedo=log_surface_albedo,
                spectrum=surface_albedo_spectrum,
            ),
            rt_engine=engines["rt_engine"],
            nu_grid=engines["nu_grid"],
            n_nu=engines["n_nu"],
        )

    @classmethod
    def for_retrieval(cls, **kwargs) -> ExoJaxPhysicalModel:
        """Build a retrieval-ready model: opacity precomputed at the fixed TP.

        Same arguments as :meth:`from_default_setup`. The returned model's
        ``contrast`` / ``contrast_cube`` are differentiable in ABUNDANCE (per-species
        ``log_mmr``), surface albedo, and clouds, but **INERT IN TEMPERATURE** -- the
        ``xsmatrix`` is precomputed at ``T_eq_K`` / ``T_alpha``, so changing those
        leaves no longer changes the spectrum. To fit temperature, use
        :meth:`from_default_setup` (the full per-eval recompute) instead. Single
        planet only (``K == 1``).

        Args:
            **kwargs: Keyword arguments of :meth:`from_default_setup`.

        Returns:
            An :class:`ExoJaxPhysicalModel` whose absorption component is a
            :class:`PrecomputedAbsorption`.
        """
        return _precompute_absorption_model(cls.from_default_setup(**kwargs))

    @classmethod
    def from_default_setup_cached(
        cls,
        *,
        log_mmrs: dict[str, Array | AbstractMmrProfile],
        T_eq_K: Array,
        T_alpha: Array,
        log_surface_albedo: Array,
        log_gravity_cgs: Array,
        log_cloud_pressure_bar: Array | None = None,
        log_cloud_opt_depth: Array | None = None,
        surface_albedo_spectrum: Array | None = None,
        molecules: tuple[str, ...] | None = None,
        bulk_gas: str | None = "N2",
        low_nm: float = 400.0,
        high_nm: float = 1000.0,
        n_wavenumbers: int | None = None,
        resolving_power: float | None = 1.5e5,
        n_layers: int = 100,
        pressure_top_bar: float = 1.0e-5,
        pressure_btm_bar: float = 1.0e0,
        databases_dir: str | None = None,
        crit: float = 0.0,
        cache_dir: str | Path | None = None,
    ) -> PrecomputedPhysicalModel:
        """Cached one-shot factory: returns a fast :class:`PrecomputedPhysicalModel`.

        Hashes every input and looks up a cached spectrum on disk. On
        cache hit, returns the cached spectrum in ~10 ms. On cache
        miss, builds the full :class:`ExoJaxPhysicalModel` via
        :meth:`from_default_setup`, runs the 2-stream RT once,
        precomputes the reflectivity, saves to disk, and returns the
        :class:`PrecomputedPhysicalModel`.

        Use this when the physical-model parameters are fixed across
        many evaluations (coronagraphoto sims, ETC studies). For HMC
        retrievals where parameters vary, use :meth:`from_default_setup`
        directly.

        Args:
            log_mmrs: See :meth:`from_default_setup`.
            T_eq_K: See :meth:`from_default_setup`.
            T_alpha: See :meth:`from_default_setup`.
            log_surface_albedo: See :meth:`from_default_setup`.
            log_gravity_cgs: See :meth:`from_default_setup`.
            log_cloud_pressure_bar: See :meth:`from_default_setup`.
            log_cloud_opt_depth: See :meth:`from_default_setup`.
            surface_albedo_spectrum: See :meth:`from_default_setup`.
            molecules: See :meth:`from_default_setup`.
            bulk_gas: See :meth:`from_default_setup`.
            low_nm: See :meth:`from_default_setup`.
            high_nm: See :meth:`from_default_setup`.
            n_wavenumbers: See :meth:`from_default_setup`.
            resolving_power: See :meth:`from_default_setup`.
            n_layers: See :meth:`from_default_setup`.
            pressure_top_bar: See :meth:`from_default_setup`.
            pressure_btm_bar: See :meth:`from_default_setup`.
            databases_dir: See :meth:`from_default_setup`.
            crit: See :meth:`from_default_setup`.
            cache_dir: Override the cache directory. Defaults to
                ``~/.cache/skyscapes/physical_models/``.

        Returns:
            A :class:`PrecomputedPhysicalModel` with no RT cost at
            evaluation time.
        """
        kwargs = {
            "log_mmrs": log_mmrs,
            "T_eq_K": T_eq_K,
            "T_alpha": T_alpha,
            "log_surface_albedo": log_surface_albedo,
            "log_gravity_cgs": log_gravity_cgs,
            "log_cloud_pressure_bar": log_cloud_pressure_bar,
            "log_cloud_opt_depth": log_cloud_opt_depth,
            "surface_albedo_spectrum": surface_albedo_spectrum,
            "molecules": molecules,
            "bulk_gas": bulk_gas,
            "low_nm": low_nm,
            "high_nm": high_nm,
            "n_wavenumbers": n_wavenumbers,
            "resolving_power": resolving_power,
            "n_layers": n_layers,
            "pressure_top_bar": pressure_top_bar,
            "pressure_btm_bar": pressure_btm_bar,
            "crit": crit,
        }
        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "skyscapes" / "physical_models"
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{_cache_key(**kwargs)}.npz"

        if cache_path.exists():
            return PrecomputedPhysicalModel.load(cache_path)

        model = cls.from_default_setup(databases_dir=databases_dir, **kwargs)
        cached = PrecomputedPhysicalModel.from_physical_model(model)
        cached.save(cache_path)
        return cached

    def _reflectivity_one_planet(self, k: int) -> Array:
        """Plane-parallel reflectivity for the k-th planet, shape ``(n_nu,)``.

        Indexes every K-shaped leaf at position ``k`` (cheap; JIT
        traces this as plain array indexing). With per-species mmr
        profiles the previous "vmap over an extracted log_mmrs array"
        pattern broke because different profile types have different
        K-shaped fields -- a Python loop over K avoids that issue
        without losing JIT efficiency at K=1 (the common case).
        """
        pressure = self.rt_engine.pressure
        n_layers = pressure.shape[0]
        log_gravity_cgs_scalar = self.log_gravity_cgs[k]
        gravity = 10.0**log_gravity_cgs_scalar

        Tarr = self.tp_profile.compute_Tarr(
            self.rt_engine,
            self.tp_profile.T_eq_K[k],
            self.tp_profile.T_alpha[k],
        )

        species_one = _species_at_planet(self.species, k)

        abs_c = self.absorption.compute(
            species_one, Tarr, pressure, gravity, self.rt_engine
        )
        scat_c = self.scattering.compute(
            species_one, self.bulk, gravity, self.rt_engine, n_layers, self.n_nu
        )
        cloud_c = self.clouds.compute(
            self.clouds.log_pressure_bar[k],
            self.clouds.log_opt_depth[k],
            pressure,
            self.n_nu,
        )

        dtau_total = abs_c.dtau_total + scat_c.dtau_total + cloud_c.dtau_total
        dtau_scatter = abs_c.dtau_scatter + scat_c.dtau_scatter + cloud_c.dtau_scatter
        g_num = abs_c.g_weighted_num + scat_c.g_weighted_num + cloud_c.g_weighted_num

        ssa = jnp.where(dtau_total > 0, dtau_scatter / dtau_total, 0.0)
        g_asym = jnp.where(dtau_scatter > 0, g_num / dtau_scatter, 0.0)

        refl_surface = self.surface.compute_refl(self.surface.log_albedo[k], self.n_nu)
        F_unit = jnp.ones(self.n_nu)
        return self.rt_engine.run(dtau_total, ssa, g_asym, refl_surface, F_unit)

    def reflectivity(self) -> Array:
        """Plane-parallel reflectivity for every planet, shape ``(K, n_nu)``.

        Loops over K planets in Python. JIT unrolls the loop; for the
        common K=1 case this is a single iteration with no overhead.
        For HMC retrievals (K=1 per sample), the JIT cache is reused
        across MCMC steps.

        Returns:
            Reflectivity (dimensionless), shape ``(K, n_nu)``, on ``nu_grid``.
        """
        K = int(self.log_gravity_cgs.shape[0])
        return jnp.stack([self._reflectivity_one_planet(k) for k in range(K)], axis=0)

    def contrast(
        self,
        phase_angle_rad: Array,
        star_planet_distance_AU: Array,
        wavelength_nm: Array,
        Rp_Rearth: Array,
    ) -> Array:
        """Per-planet, per-time geometric-albedo contrast at one wavelength.

        The single-wavelength case of :meth:`contrast_cube`; shape ``(K, T)``.
        Runs the 2-stream RT once per call.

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
        """Per-planet, per-time geometric-albedo contrast across wavelengths.

        Runs the 2-stream RT once per planet rather than once per
        wavelength. Returns shape ``(W, K, T)`` via :func:`project_reflected`: linear
        interpolation (extrapolating linearly outside the grid, where values
        can be negative), then the Lambertian-sphere conversion to geometric
        albedo (Seager 2010, eq 3.36), Lambert phase and ``(Rp/d)^2``.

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
        return project_reflected(
            self.reflectivity(),
            self.nu_grid.array(),
            phase_angle_rad=phase_angle_rad,
            star_planet_distance_AU=star_planet_distance_AU,
            wavelength_nm=wavelengths_nm,
            radius_Rearth=Rp_Rearth,
        )

    def __repr__(self) -> str:
        """Human-readable summary of components + species + per-planet state.

        Returns:
            Multi-line summary string.
        """
        K = int(self.log_gravity_cgs.shape[0])
        n_layers = int(self.rt_engine.pressure.shape[0])
        wl_min_nm = float(self.knots.nm[0])
        wl_max_nm = float(self.knots.nm[-1])
        bulk_label = self.bulk.name if self.bulk is not None else "None"
        species_label = ", ".join(s.name for s in self.species)

        lines = [
            f"ExoJaxPhysicalModel(K={K})",
            (
                f"  Wavelength: {wl_min_nm:.0f}-{wl_max_nm:.0f} nm "
                f"(n_nu={self.n_nu}, n_layers={n_layers})"
            ),
            f"  Composition: [{species_label}] + bulk={bulk_label}",
            "  Components:",
            indent(f"tp: {type(self.tp_profile).__name__}", prefix="    "),
            indent(
                f"absorption: {type(self.absorption).__name__}",
                prefix="    ",
            ),
            indent(
                f"scattering: {type(self.scattering).__name__}",
                prefix="    ",
            ),
            indent(f"clouds: {type(self.clouds).__name__}", prefix="    "),
            indent(f"surface: {type(self.surface).__name__}", prefix="    "),
        ]

        max_show = 3
        pressure = self.rt_engine.pressure
        # Display MMR at the bottom-of-atmosphere layer (typically 1 bar)
        # as the "headline" value -- this matches the surface/tropospheric
        # value most readers expect when they see "Earth H2O ~ 3e-3".
        botm_layer_idx = int(jnp.argmax(pressure))
        for k in range(min(K, max_show)):
            # Index each species' profile at planet k, then evaluate
            # at the bottom-of-atmosphere pressure for the display.
            mmrs_k = []
            profile_labels = []

            def _index_k(x, k=k):
                return x[k] if eqx.is_array(x) and x.ndim > 0 else x

            for s in self.species:
                profile_k = jax.tree.map(_index_k, s.profile)
                mmr_at_botm = float(profile_k.evaluate(pressure)[botm_layer_idx])
                mmrs_k.append(mmr_at_botm)
                profile_labels.append(type(s.profile).__name__)
            mmr_bulk_k = max(0.0, 1.0 - sum(mmrs_k))
            inv_m_mean = sum(
                mmr / s.molmass for s, mmr in zip(self.species, mmrs_k, strict=True)
            )
            if self.bulk is not None:
                inv_m_mean += mmr_bulk_k / self.bulk.molmass
            m_mean = 1.0 / inv_m_mean if inv_m_mean > 0 else 28.0

            g = 10.0 ** float(self.log_gravity_cgs[k])
            t_eq = float(self.tp_profile.T_eq_K[k])
            alpha = float(self.tp_profile.T_alpha[k])
            ag = 10.0 ** float(self.surface.log_albedo[k])
            p_cl = 10.0 ** float(self.clouds.log_pressure_bar[k])
            tau_cl = 10.0 ** float(self.clouds.log_opt_depth[k])

            lines += [
                f"  Planet {k}:",
                f"    g = {g:.0f} cm/s^2",
                f"    T(P=1bar) = {t_eq:.1f} K, alpha = {alpha:.3f}",
                f"    Cloud: P = {p_cl:.2g} bar, tau = {tau_cl:.2g}",
                f"    Surface albedo (scalar) = {ag:.3f}",
                (
                    f"    Mixing ratios at bottom layer "
                    f"(MMR / VMR, M_mean = {m_mean:.2f} g/mol):"
                ),
            ]
            for s, mmr, lbl in zip(self.species, mmrs_k, profile_labels, strict=True):
                vmr = mmr * m_mean / s.molmass
                lines.append(f"      {s.name:<5s} {mmr:.3e} / {vmr:.3e}  [{lbl}]")
            if self.bulk is not None:
                vmr_bulk = mmr_bulk_k * m_mean / self.bulk.molmass
                lines.append(
                    f"      {self.bulk.name}*  {mmr_bulk_k:.3e} / "
                    f"{vmr_bulk:.3e}  (* implicit residual)"
                )

        if K > max_show:
            lines.append(f"  ... and {K - max_show} more planets")

        return "\n".join(lines)
