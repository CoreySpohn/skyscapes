"""ExoJaxEmissionModel: composition-based thermal-emission planet model.

The thermal-infrared counterpart of
:class:`~skyscapes.physical_model.exojax.physical_model.ExoJaxPhysicalModel`.
It shares that model's species records, opacity engines, mixing-ratio
profiles and :class:`~.components.absorption.Absorption` component, and
integrates pure-absorption transfer locally using ExoJAX's ``ArtEmisPure``
pressure grid, opacity and angular quadrature plus an opaque emitting ground.
Optional cached HITRAN collision-induced absorption adds molecular-pair continua.

Known omissions:

- Scattering (Rayleigh and clouds) is not included: the atmosphere is a
  cloud-free, purely absorbing, plane-parallel column.
- The planet is treated as a uniformly emitting disk, with no day-night
  contrast and no phase dependence.
- Downwelling radiation reflected by a ground with emissivity below one
  is neglected.

Example::

    import jax.numpy as jnp
    from skyscapes.physical_model.exojax import ExoJaxEmissionModel

    model = ExoJaxEmissionModel.from_default_setup(
        log_mmrs={"H2O": jnp.array([-3.0]), "CO2": jnp.array([-3.4])},
        temperature_coefficients=jnp.array([[285.2, 146.6, 99.7, 23.1, 1.7]]),
        log_gravity_cgs=jnp.array([2.99]),
    )
    flux_jy = model.flux_density_jy(
        wavelength_nm=jnp.linspace(4000.0, 18500.0, 500),
        Rp_Rearth=jnp.array([1.0]),
        distance_pc=10.0,
    )  # shape (500, 1)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import equinox as eqx
import interpax
import jax.numpy as jnp
import numpy as np
from exojax.rt import ArtEmisPure
from exojax.utils.constants import m_u
from exojax.utils.grids import wavenumber_grid
from hwoutils import constants as const
from hwoutils.constants import G_si, Mearth2kg, Rearth2AU, Rearth2m
from hwoutils.conversions import (
    cgs_per_wavenumber_to_w_per_nm_per_m2,
    jy_to_photons_per_nm_per_m2,
    nm_to_wavenumber_cm,
    photons_per_nm_per_m2_to_jy,
    photons_per_nm_per_m2_to_w_per_nm_per_m2,
    w_per_nm_per_m2_to_cgs_per_wavenumber,
    w_per_nm_per_m2_to_photons_per_nm_per_m2,
    wavenumber_cm_to_nm,
)
from hwoutils.leaves import HostGrid, as_float_leaf
from hwoutils.planck import brightness_temperature, planck_photon_radiance
from hwoutils.precision import require_float64
from jaxtyping import Array
from optixstuff.spectral import Knots

from ..._dtype import _working_dtype
from ..._tables import as_host_grid, wavenumber_knots
from ..base import AbstractPhysicalModel
from .cia import TabulatedCIA, cia_path, load_cia
from .components import (
    Absorption,
    ConstantMmr,
    EmittingSurface,
    MolecularSpecies,
    PolynomialTPProfile,
    build_species_prebuilt,
)
from .components.mmr_profile import AbstractMmrProfile
from .physical_model import _check_species_planet_axis, _species_at_planet

# Optical depth of the opaque ground layer; exp(-tau / mu) underflows to
# exactly zero for every quadrature angle.
_GROUND_OPTICAL_DEPTH = 1.0e3

DEFAULT_EMISSION_MOLECULES: tuple[str, ...] = ("H2O", "CO2", "O3", "CH4", "N2O")


def _top_of_atmosphere_flux(
    dtau: Array, source: Array, mus: Array, weights: Array
) -> Array:
    """Emergent flux from layer optical depths and Planck sources.

    The intensity at each quadrature angle is the sum over layers of the
    layer source weighted by the layer's share of the slant transmission
    (``exp(-tau_top / mu) - exp(-tau_bottom / mu)``), then integrated over
    the hemisphere with weights ``2 mu w``. Layers are ordered top to
    bottom; the last layer may be an opaque ground.

    Reference: Rybicki & Lightman (1979), Radiative Processes in
    Astrophysics, Sec. 1.4 (formal solution and angular flux integral).
    """
    tau = jnp.cumsum(dtau, axis=0)  # (L, n_nu)
    trans = jnp.exp(-tau[None] / mus[:, None, None])  # (M, L, n_nu)
    above = jnp.concatenate([jnp.ones_like(trans[:, :1]), trans[:, :-1]], axis=1)
    intensity = jnp.sum(source[None] * (above - trans), axis=1)  # (M, n_nu)
    return jnp.einsum("m,m,mn->n", 2.0 * mus, weights, intensity)


def log_gravity_cgs_from_mass_radius(mass_Mearth: Array, radius_Rearth: Array) -> Array:
    """Log10 surface gravity [cm/s^2] from mass and radius in Earth units.

    Args:
        mass_Mearth: Planet mass [Earth masses].
        radius_Rearth: Planet radius [Earth radii].

    Returns:
        Log10 of the surface gravity in cm/s^2, same shape as the inputs.
    """
    g_si = G_si * mass_Mearth * Mearth2kg / (radius_Rearth * Rearth2m) ** 2
    return jnp.log10(g_si * (const.nm2cm / const.nm2m))


def build_exojax_emission_engines(
    *,
    molecules: tuple[str, ...] = DEFAULT_EMISSION_MOLECULES,
    low_nm: float = 4000.0,
    high_nm: float = 18500.0,
    n_wavenumbers: int = 6000,
    n_layers: int = 100,
    pressure_top_bar: float = 1.0e-4,
    surface_pressure_bar: float = 1.0,
    temperature_range_K: tuple[float, float] = (150.0, 350.0),
    databases_dir: str | None = None,
    crit: float = 0.0,
    cia_pairs: tuple[str, ...] = (),
    cia_dir: str | Path | None = None,
) -> dict:
    """Build the heavy shared engines for thermal emission.

    Same construction pattern as
    :func:`~skyscapes.physical_model.exojax.physical_model.build_exojax_engines`,
    with an ``ArtEmisPure`` engine and HITRAN line lists for every
    molecule (including O3 and SO2, whose reflected-light recipes use
    ultraviolet/visible cross-section tables that do not extend to the
    infrared). Line opacity requires float64. Log-spaced layer boundaries end at
    ``surface_pressure_bar``. Opacity and temperature are evaluated at the
    geometric layer centers.

    Args:
        molecules: Molecule names, keys of ``MOLECULE_RECIPES``.
        low_nm: Short-wavelength end of the range [nm].
        high_nm: Long-wavelength end of the range [nm].
        n_wavenumbers: Points in the wavenumber grid, rounded up to even
            as required by ExoJAX premodit.
        n_layers: Number of atmospheric layers.
        pressure_top_bar: Pressure at the top of the model [bar].
        surface_pressure_bar: Surface pressure, the bottom of the model [bar].
        temperature_range_K: Range over which line opacities are tabulated;
            must bracket the T-P profile.
        databases_dir: HITRAN line-list cache (never downloaded here unless
            the cache is empty).
        crit: Line-strength cutoff passed to ``MdbHitran``.
        cia_pairs: Optional HITRAN CIA pairs: N2-N2, O2-O2, O2-N2,
            CO2-CO2, N2-H2O. Empty by default, preserving line-only results.
        cia_dir: Local CIA cache, default ``~/.cache/skyscapes/cia``.
            Missing files raise FileNotFoundError; CIA is never downloaded.

    Returns:
        Dict with keys ``rt_engine``, ``nu_grid``, ``n_nu``, the static
        Python float ``surface_pressure_bar`` and
        ``species_prebuilt`` (name to ``{molmass, opa, rayleigh_xs}``),
        and ``cia_prebuilt`` (tuple of tabulated continua).
    """
    if molecules:
        require_float64("ExoJAX PreMODIT line opacity")
    if len(set(cia_pairs)) != len(cia_pairs):
        raise ValueError("cia_pairs must not contain duplicates")
    # Fail before building line engines, which may otherwise fetch line lists.
    for pair in cia_pairs:
        cia_path(pair, cia_dir)
    if databases_dir is None:
        databases_dir = str(Path.home() / ".cache" / "skyscapes" / "exojax")
    Path(databases_dir).mkdir(parents=True, exist_ok=True)

    nu_max = nm_to_wavenumber_cm(low_nm)
    nu_min = nm_to_wavenumber_cm(high_nm)
    n_wavenumbers += n_wavenumbers % 2
    nu_grid, _, _ = wavenumber_grid(
        nu_min, nu_max, n_wavenumbers, xsmode="premodit", unit="cm-1"
    )
    # Roundoff in logspace must not exclude the declared wavelength limits.
    nu_grid[[0, -1]] = (nu_min, nu_max)
    pressure_boundary = np.geomspace(
        pressure_top_bar, surface_pressure_bar, n_layers + 1
    )
    pressure = np.sqrt(pressure_boundary[:-1] * pressure_boundary[1:])
    rt_engine = ArtEmisPure(
        nu_grid=nu_grid,
        pressure_top=float(pressure[0]),
        pressure_btm=float(pressure[-1]),
        nlayer=n_layers,
    )
    # ArtEmisPure takes center pressures. Derive widths directly from the
    # declared boundaries so hydrostatic column mass is exactly Delta P / g
    # (Pierrehumbert 2010, Principles of Planetary Climate, Ch. 4).
    rt_engine.pressure = pressure
    rt_engine.pressure_boundary = pressure_boundary
    rt_engine.dParr = np.diff(pressure_boundary)
    rt_engine.pressure_decrease_rate = float(
        pressure_boundary[0] / pressure_boundary[1]
    )

    cia_prebuilt = tuple(load_cia(pair, cia_dir, nu_grid) for pair in cia_pairs)
    species_prebuilt: dict[str, dict[str, Any]] = {}
    for name in molecules:
        molmass, opa, rayleigh_xs = build_species_prebuilt(
            name=name,
            nu_grid=nu_grid,
            nu_min=float(nu_min),
            nu_max=float(nu_max),
            databases_dir=databases_dir,
            crit=crit,
            use_line_lists=True,
            temperature_range_K=temperature_range_K,
            rayleigh=False,
        )
        species_prebuilt[name] = {
            "molmass": molmass,
            "opa": opa,
            "rayleigh_xs": rayleigh_xs,
        }
    return {
        "rt_engine": rt_engine,
        "nu_grid": nu_grid,
        "n_nu": int(nu_grid.shape[0]),
        "surface_pressure_bar": float(surface_pressure_bar),
        "species_prebuilt": species_prebuilt,
        "cia_prebuilt": cia_prebuilt,
    }


def _leaf_dict(values):
    """Convert each value of a mapping to a working-precision leaf."""
    return {key: as_float_leaf(value) for key, value in values.items()}


class ExoJaxEmissionModel(AbstractPhysicalModel):
    """Thermal-emission planet model over ExoJAX's ``ArtEmisPure``.

    Per-planet state (PyTree leaves, shape ``(K, ...)``): gravity, the
    species mixing-ratio profiles, the polynomial T-P coefficients and the
    ground temperature and emissivity. The spectrum is the disk-integrated
    flux of a uniformly emitting planet; see the module docstring for the
    omissions.

    Attributes:
        log_gravity_cgs: Log10 surface gravity [cm/s^2], shape ``(K,)``.
        species: Tuple of :class:`MolecularSpecies`. Each holds an HITRAN
            opacity engine built by :func:`build_exojax_emission_engines`.
        tp_profile: :class:`PolynomialTPProfile`.
        surface: :class:`EmittingSurface`.
        absorption: :class:`Absorption` component (shared with the
            reflected-light model).
        rt_engine: ExoJAX ``ArtEmisPure`` instance. Its bottom pressure
            boundary is the surface pressure; ``pressure`` holds centers.
        nu_grid: Wavenumber grid [cm^-1]: static float64 host data, the exact
            values the opacity engine was built on.
        n_nu: Length of ``nu_grid``.
        cia: Optional tabulated collision-induced absorption continua.
        cia_vmr: Constant volume fractions for unmodeled CIA partners.
        mean_molecular_weight: Mean atmospheric molecular mass [u] for CIA.
    """

    log_gravity_cgs: Array
    species: tuple[MolecularSpecies, ...]
    tp_profile: PolynomialTPProfile
    surface: EmittingSurface
    absorption: Absorption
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

    cia: tuple[TabulatedCIA, ...] = ()
    cia_vmr: dict[str, Array] = eqx.field(default_factory=dict, converter=_leaf_dict)
    mean_molecular_weight: Array = eqx.field(default=28.97, converter=as_float_leaf)

    @classmethod
    def from_default_setup(
        cls,
        *,
        log_mmrs: dict[str, Array | AbstractMmrProfile],
        temperature_coefficients: Array,
        log_gravity_cgs: Array,
        surface_temperature_K: Array | None = None,
        surface_emissivity: Array | None = None,
        surface_emissivity_spectrum: Array | None = None,
        molecules: tuple[str, ...] | None = None,
        low_nm: float = 4000.0,
        high_nm: float = 18500.0,
        n_wavenumbers: int = 6000,
        n_layers: int = 100,
        pressure_top_bar: float = 1.0e-4,
        surface_pressure_bar: float = 1.0,
        temperature_range_K: tuple[float, float] = (150.0, 350.0),
        databases_dir: str | None = None,
        crit: float = 0.0,
        cia_pairs: tuple[str, ...] = (),
        cia_dir: str | Path | None = None,
        cia_vmr: dict[str, float] | None = None,
        mean_molecular_weight: float = 28.97,
    ) -> ExoJaxEmissionModel:
        """Build engines and default components in one call.

        Args:
            log_mmrs: Molecule name to per-planet log10 mass-mixing ratio,
                shape ``(K,)`` (constant profile), or to an
                :class:`AbstractMmrProfile`.
            temperature_coefficients: Polynomial T-P coefficients
                ``a_0 ... a_n`` [K] in ``log10 P[bar]``, shape ``(K, n + 1)``.
            log_gravity_cgs: Log10 surface gravity [cm/s^2], ``(K,)``; see
                :func:`log_gravity_cgs_from_mass_radius`.
            surface_temperature_K: Ground temperature [K], ``(K,)``. Defaults
                to the T-P profile evaluated at the surface pressure.
            surface_emissivity: Ground emissivity, ``(K,)``. Defaults to 1.
            surface_emissivity_spectrum: ``(n_nu,)`` emissivity shape.
                Defaults to flat ones.
            molecules: Override the molecule list (default: the keys of
                ``log_mmrs``).
            low_nm: See :func:`build_exojax_emission_engines`.
            high_nm: See :func:`build_exojax_emission_engines`.
            n_wavenumbers: See :func:`build_exojax_emission_engines`.
            n_layers: See :func:`build_exojax_emission_engines`.
            pressure_top_bar: See :func:`build_exojax_emission_engines`.
            surface_pressure_bar: See :func:`build_exojax_emission_engines`.
            temperature_range_K: See :func:`build_exojax_emission_engines`.
            databases_dir: See :func:`build_exojax_emission_engines`.
            crit: See :func:`build_exojax_emission_engines`.
            cia_pairs: See :func:`build_exojax_emission_engines`.
            cia_dir: See :func:`build_exojax_emission_engines`.
            cia_vmr: Constant volume fractions for CIA partners absent from
                ``log_mmrs``, e.g. ``{"N2": 0.78, "O2": 0.21}``. Modeled
                partners always use their mass profiles converted to VMR.
            mean_molecular_weight: Atmospheric mean molecular mass [u],
                constant with altitude and across planets. Used only for
                CIA: MMR-to-VMR conversion and hydrostatic layer thickness.
                The default 28.97 is appropriate for air; set it explicitly
                for other bulk compositions.

        Returns:
            An :class:`ExoJaxEmissionModel` with ``K`` planets, where ``K`` is
            the leading length of ``log_gravity_cgs``.
        """
        if molecules is None:
            molecules = tuple(log_mmrs.keys())
        engines = build_exojax_emission_engines(
            molecules=molecules,
            low_nm=low_nm,
            high_nm=high_nm,
            n_wavenumbers=n_wavenumbers,
            n_layers=n_layers,
            pressure_top_bar=pressure_top_bar,
            surface_pressure_bar=surface_pressure_bar,
            temperature_range_K=temperature_range_K,
            databases_dir=databases_dir,
            crit=crit,
            cia_pairs=cia_pairs,
            cia_dir=cia_dir,
        )
        species = []
        for name, value in log_mmrs.items():
            pre = engines["species_prebuilt"][name]
            profile = (
                value if isinstance(value, AbstractMmrProfile) else ConstantMmr(value)
            )
            species.append(
                MolecularSpecies(
                    profile=profile,
                    name=name,
                    molmass=pre["molmass"],
                    opa=pre["opa"],
                    rayleigh_xs=pre["rayleigh_xs"],
                )
            )
        return cls.from_engines(
            engines=engines,
            species=tuple(species),
            temperature_coefficients=temperature_coefficients,
            log_gravity_cgs=log_gravity_cgs,
            surface_temperature_K=surface_temperature_K,
            surface_emissivity=surface_emissivity,
            surface_emissivity_spectrum=surface_emissivity_spectrum,
            surface_pressure_bar=surface_pressure_bar,
            cia_vmr=cia_vmr,
            mean_molecular_weight=mean_molecular_weight,
        )

    @classmethod
    def from_engines(
        cls,
        *,
        engines: dict,
        species: tuple[MolecularSpecies, ...],
        temperature_coefficients: Array,
        log_gravity_cgs: Array,
        surface_temperature_K: Array | None = None,
        surface_emissivity: Array | None = None,
        surface_emissivity_spectrum: Array | None = None,
        surface_pressure_bar: float | None = None,
        cia_vmr: dict[str, float] | None = None,
        mean_molecular_weight: float = 28.97,
    ) -> ExoJaxEmissionModel:
        """Assemble a model from prebuilt engines (build once, fit many).

        ``engines`` is the dict returned by
        :func:`build_exojax_emission_engines`. ``surface_pressure_bar``
        defaults to the static surface boundary stored in ``engines``.
        ``cia_vmr`` supplies constant volume fractions for unmodeled CIA
        partners. Modeled species use their live MMR profiles instead.
        ``mean_molecular_weight`` [u] defaults to air (28.97); it sets CIA
        layer thickness and converts modeled MMRs to VMRs.

        Args:
            engines: Dict returned by :func:`build_exojax_emission_engines`.
            species: Species of the atmosphere, each holding its opacity
                engine and mass-mixing-ratio profile.
            temperature_coefficients: Polynomial T-P coefficients
                ``a_0 ... a_n`` [K] in ``log10 P[bar]``, shape ``(K, n + 1)``
                (a 1-D input is treated as one planet).
            log_gravity_cgs: Log10 surface gravity [cm/s^2], shape ``(K,)``.
            surface_temperature_K: Ground temperature [K], shape ``(K,)``.
                Defaults to the T-P profile evaluated at the surface pressure.
            surface_emissivity: Ground emissivity, shape ``(K,)``. Defaults
                to 1.
            surface_emissivity_spectrum: Emissivity shape on the wavenumber
                grid, shape ``(n_nu,)``. Defaults to flat ones.
            surface_pressure_bar: Surface pressure [bar] used to evaluate the
                default ground temperature. Defaults to the value stored in
                ``engines``.
            cia_vmr: Constant volume fractions for CIA partners absent from
                ``species``. Defaults to none.
            mean_molecular_weight: Mean atmospheric molecular mass [u].

        Returns:
            An :class:`ExoJaxEmissionModel` with ``K`` planets.
        """
        cia = engines.get("cia_prebuilt", ())
        cia_vmr = {} if cia_vmr is None else cia_vmr
        names = {s.name for s in species}
        missing = {p for c in cia for p in c.partners} - names - cia_vmr.keys()
        if missing:
            raise ValueError(
                f"Supply cia_vmr for unmodeled CIA partners: {sorted(missing)}"
            )
        tp_profile = PolynomialTPProfile(
            coefficients=jnp.atleast_2d(jnp.asarray(temperature_coefficients))
        )
        K = log_gravity_cgs.shape[0]
        rt_engine = engines["rt_engine"]
        n_nu = engines["n_nu"]
        if surface_pressure_bar is None:
            surface_pressure_bar = engines["surface_pressure_bar"]
        if surface_temperature_K is None:
            surface_temperature_K = jnp.stack(
                [
                    tp_profile.temperature(jnp.asarray(surface_pressure_bar), k)
                    for k in range(K)
                ]
            )
        if surface_emissivity is None:
            surface_emissivity = jnp.ones(K)
        if surface_emissivity_spectrum is None:
            surface_emissivity_spectrum = jnp.ones(n_nu)
        return cls(
            log_gravity_cgs=log_gravity_cgs,
            species=species,
            tp_profile=tp_profile,
            surface=EmittingSurface(
                temperature_K=surface_temperature_K,
                emissivity=surface_emissivity,
                spectrum=surface_emissivity_spectrum,
            ),
            absorption=Absorption(),
            rt_engine=rt_engine,
            nu_grid=engines["nu_grid"],
            n_nu=n_nu,
            cia=cia,
            cia_vmr={name: jnp.asarray(value) for name, value in cia_vmr.items()},
            mean_molecular_weight=mean_molecular_weight,
        )

    def _cia_optical_depth(self, k: int) -> Array:
        """CIA layer depth: k_CIA n_a n_b dz, with lengths in nanometers.

        Hydrostatic dz = k_B T / (mean_mass m_u g) * Delta P / P.
        Identical partners use n_a squared, without an extra factor of two.
        Reference: Karman et al. (2019), Icarus 328, 160.
        """
        temperature = self.layer_temperature(k)
        dtype = _working_dtype(temperature, self.log_gravity_cgs)
        pressure = jnp.asarray(np.asarray(self.rt_engine.pressure), dtype=dtype)
        pressure_widths = jnp.asarray(np.asarray(self.rt_engine.dParr), dtype=dtype)
        gravity = 10.0 ** self.log_gravity_cgs[k]
        k_cgs = const.k_B * const.J2erg
        density_per_nm3 = pressure * (1.0e6 * const.nm2cm**3 / k_cgs) / temperature
        dz_nm = (
            (k_cgs * const.cm2nm / m_u)
            * temperature
            / (self.mean_molecular_weight * gravity)
            * pressure_widths
            / pressure
        )
        vmrs = dict(self.cia_vmr)
        for species in _species_at_planet(self.species, k):
            vmrs[species.name] = (
                species.profile.evaluate(pressure)
                * self.mean_molecular_weight
                / species.molmass
            )
        dtau = jnp.zeros((pressure.shape[0], self.n_nu), dtype=dtype)
        for continuum in self.cia:
            a, b = continuum.partners
            column = vmrs[a] * vmrs[b] * density_per_nm3**2 * dz_nm
            dtau = (
                dtau + continuum.coefficient_matrix_nm5(temperature) * column[:, None]
            )
        return dtau

    def layer_temperature(self, k: int = 0) -> Array:
        """Layer temperatures [K] of planet ``k``, shape ``(n_layers,)``.

        Args:
            k: Planet index along the ``K`` axis.

        Returns:
            Layer temperatures [K], shape ``(n_layers,)``.
        """
        return self.tp_profile.compute_Tarr(
            self.rt_engine, self.tp_profile.coefficients[k]
        )

    def _emergent_flux_one_planet(self, k: int) -> Array:
        """Emergent flux of planet ``k`` [erg/s/cm^2/cm^-1], shape ``(n_nu,)``."""
        gravity = 10.0 ** self.log_gravity_cgs[k]
        temperature = self.layer_temperature(k)
        dtype = _working_dtype(
            temperature,
            gravity,
            self.surface.temperature_K,
            self.surface.emissivity,
            self.surface.spectrum,
        )
        pressure = jnp.asarray(np.asarray(self.rt_engine.pressure), dtype=dtype)
        dtau = self.absorption.compute(
            _species_at_planet(self.species, k),
            temperature,
            pressure,
            gravity,
            self.rt_engine,
        ).dtau_total

        if self.cia:
            dtau = dtau + self._cia_optical_depth(k)

        wavelength_nm = wavenumber_cm_to_nm(self.nu_grid.array(dtype))
        # The ground is an extra optically thick emitting bottom layer.
        temperatures = jnp.concatenate(
            [temperature, jnp.atleast_1d(self.surface.temperature_K[k])]
        )
        photons = planck_photon_radiance(wavelength_nm, temperatures[..., None])
        source = jnp.pi * w_per_nm_per_m2_to_cgs_per_wavenumber(
            photons_per_nm_per_m2_to_w_per_nm_per_m2(photons, wavelength_nm),
            wavelength_nm,
        )
        source = source.at[-1].multiply(self.surface.compute_emissivity(k))
        ground = jnp.full((1, self.n_nu), _GROUND_OPTICAL_DEPTH, dtype=dtau.dtype)
        dtau = jnp.concatenate([dtau, ground])
        mus = jnp.asarray(np.asarray(self.rt_engine.mus), dtype=source.dtype)
        weights = jnp.asarray(np.asarray(self.rt_engine.weights), dtype=source.dtype)
        return _top_of_atmosphere_flux(dtau, source, mus, weights)

    def emergent_flux(self) -> Array:
        """Flux leaving the top of the atmosphere, shape ``(K, n_nu)``.

        Units are erg/s/cm^2/cm^-1 per unit planet surface area, on
        ``nu_grid``. A blackbody at ``T`` gives ``pi B_nu(T)``.

        Returns:
            Emergent flux [erg/s/cm^2/cm^-1], shape ``(K, n_nu)``.
        """
        K = int(self.log_gravity_cgs.shape[0])
        return jnp.stack([self._emergent_flux_one_planet(k) for k in range(K)])

    def brightness_temperature(self) -> Array:
        """Brightness temperature [K] on ``nu_grid``, shape ``(K, n_nu)``.

        Returns:
            Brightness temperature [K] of the emergent flux, shape
            ``(K, n_nu)``.
        """
        flux = self.emergent_flux()
        wavelength_nm = wavenumber_cm_to_nm(self.nu_grid.array(flux.dtype))
        radiance_w = cgs_per_wavenumber_to_w_per_nm_per_m2(flux / jnp.pi, wavelength_nm)
        return brightness_temperature(
            wavelength_nm,
            w_per_nm_per_m2_to_photons_per_nm_per_m2(radiance_w, wavelength_nm),
        )

    def flux_density_jy(
        self, wavelength_nm: Array, Rp_Rearth: Array, distance_pc: Array
    ) -> Array:
        """Planet flux density at the observer [Jy], shape ``(W, K)``.

        ``F_nu = F_emergent * (Rp / d)^2``, converted from per wavenumber
        to per frequency. The axis order matches
        :meth:`~skyscapes.physical_model.exojax.physical_model.ExoJaxPhysicalModel.contrast_cube`
        (wavelength first); multiplying that cube's contrast by a stellar
        flux in Jy gives the reflected-light flux on the same axis.
        Linear interpolation in wavenumber preserves nonnegative flux.
        Wavelengths outside the engine's spectral grid return NaN.

        Args:
            wavelength_nm: Wavelengths [nm], shape ``(W,)``.
            Rp_Rearth: Planet radius [Earth radii], shape ``(K,)``.
            distance_pc: Distance to the system [pc], scalar or ``(K,)``.

        Returns:
            Flux density at the observer [Jy], shape ``(W, K)``; NaN outside
            the spectral grid.
        """
        flux = self.emergent_flux()
        dtype = _working_dtype(flux, wavelength_nm, Rp_Rearth, distance_pc)
        waves = jnp.atleast_1d(jnp.asarray(wavelength_nm, dtype=dtype))
        target_nu = nm_to_wavenumber_cm(waves)
        knots = self.nu_grid.array(dtype)
        outside = jnp.asarray(jnp.nan, dtype=dtype)
        at_wl = jnp.stack(
            [
                interpax.interp1d(
                    target_nu,
                    knots,
                    jnp.asarray(f, dtype=dtype),
                    method="linear",
                    extrap=outside,
                )
                for f in flux
            ],
            axis=1,
        )  # (W, K)
        wavelength = waves[:, None]
        photons = w_per_nm_per_m2_to_photons_per_nm_per_m2(
            cgs_per_wavenumber_to_w_per_nm_per_m2(at_wl, wavelength), wavelength
        )
        radius = jnp.asarray(Rp_Rearth, dtype=dtype)
        distance = jnp.asarray(distance_pc, dtype=dtype)
        rp_over_d = (radius * Rearth2AU) / (distance * const.pc2AU)
        return photons_per_nm_per_m2_to_jy(photons, wavelength) * rp_over_d**2

    def _photon_flux_density(
        self,
        wavelength_nm: Array,
        *,
        phase_angle_rad: Array,
        star_planet_distance_AU: Array,
        Rp_Rearth: Array,
        time_d: Array,
        star,
        dist_pc: Array,
    ) -> Array:
        """Observer photon flux [ph/s/m^2/nm], shape ``(K, T)``.

        ``time_d`` is days from the scene epoch.

        Wavelength is scalar. The emission is steady and independent of
        phase; ``phase_angle_rad`` supplies the ``(K, T)`` output shape.
        Radius comes from the planet and observer distance from the system.
        """
        flux_jy = self.flux_density_jy(wavelength_nm, Rp_Rearth, dist_pc)[0]
        wavelength = jnp.asarray(wavelength_nm, dtype=flux_jy.dtype)
        flux = jy_to_photons_per_nm_per_m2(flux_jy, wavelength)
        return flux[:, None] * jnp.ones_like(phase_angle_rad)

    def contrast(
        self,
        phase_angle_rad: Array,
        star_planet_distance_AU: Array,
        wavelength_nm: Array,
        Rp_Rearth: Array,
    ) -> Array:
        """Require the host star to normalize thermal emission.

        Args:
            phase_angle_rad: Phase angle [rad], shape ``(K, T)``; unused.
            star_planet_distance_AU: Star-planet distance [AU], shape
                ``(K, T)``; unused.
            wavelength_nm: Scalar wavelength [nm]; unused.
            Rp_Rearth: Planet radius [Earth radii], shape ``(K,)``; unused.

        Returns:
            Nothing; always raises ``ValueError`` and directs the caller to
            :meth:`contrast_at_time`.
        """
        raise ValueError(
            "Use contrast_at_time(..., time_d=..., star=...) for thermal emission"
        )

    def contrast_at_time(
        self,
        phase_angle_rad: Array,
        star_planet_distance_AU: Array,
        wavelength_nm: Array,
        Rp_Rearth: Array,
        *,
        time_d: Array,
        star=None,
        dist_pc: Array | None = None,
    ) -> Array:
        """Thermal photon flux over stellar flux, shape ``(K, T)``.

        ``time_d`` is days from the scene epoch.

        Args:
            phase_angle_rad: Phase angle [rad], shape ``(K, T)``; used only
                for the output shape because thermal emission is phase
                independent.
            star_planet_distance_AU: Star-planet distance [AU], shape
                ``(K, T)``.
            wavelength_nm: Scalar wavelength [nm].
            Rp_Rearth: Planet radius [Earth radii], shape ``(K,)``.
            time_d: Observation times in days from the scene epoch, shape
                ``(T,)``.
            star: Host star supplying the stellar photon flux density;
                required.
            dist_pc: Observer distance [pc]. ``None`` lets the star supply its
                own distance.

        Returns:
            Planet-to-star photon flux ratio, shape ``(K, T)``.
        """
        if star is None:
            raise ValueError("ExoJaxEmissionModel needs the host star")
        flux = self._photon_flux_density(
            wavelength_nm,
            phase_angle_rad=phase_angle_rad,
            star_planet_distance_AU=star_planet_distance_AU,
            Rp_Rearth=Rp_Rearth,
            time_d=time_d,
            star=star,
            dist_pc=dist_pc,
        )
        return flux / star.photon_flux_density(wavelength_nm, time_d, dist_pc=dist_pc)

    def __repr__(self) -> str:
        """One-line summary of species, grid and planet count.

        Returns:
            Summary string.
        """
        species_label = ", ".join(s.name for s in self.species)
        return (
            f"ExoJaxEmissionModel(K={int(self.log_gravity_cgs.shape[0])}, "
            f"species=[{species_label}], n_nu={self.n_nu}, "
            f"n_layers={int(self.rt_engine.pressure.shape[0])})"
        )
