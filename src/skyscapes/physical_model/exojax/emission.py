"""ExoJaxEmissionModel: composition-based thermal-emission planet model.

The thermal-infrared counterpart of
:class:`~skyscapes.physical_model.exojax.physical_model.ExoJaxPhysicalModel`.
It reads the same :class:`~.atmosphere.Atmosphere` and shares that model's
:class:`~.components.absorption.Absorption` component, and
integrates pure-absorption transfer locally using ExoJAX's ``ArtEmisPure``
pressure grid, opacity and angular quadrature plus an opaque emitting ground.
Optional cached HITRAN collision-induced absorption adds molecular-pair continua.

Known omissions:

- Scattering (Rayleigh and clouds) is not included: the atmosphere is a
  cloud-free, purely absorbing, plane-parallel column.
- The planet is treated as a uniformly emitting disk, with no day-night
  contrast and no phase dependence.

Example::

    import jax.numpy as jnp
    from skyscapes.physical_model.exojax import (
        Atmosphere, ExoJaxEmissionModel, FlatSurface, PolynomialTPProfile,
    )

    air = Atmosphere(
        species={"H2O": jnp.array([-3.0]), "CO2": jnp.array([-3.4])},
        tp_profile=PolynomialTPProfile(
            coefficients=jnp.array([[285.2, 146.6, 99.7, 23.1, 1.7]])
        ),
        surface=FlatSurface(log_albedo=jnp.array([-jnp.inf])),  # black ground
        log_gravity_cgs=jnp.array([2.99]),
    )
    model = ExoJaxEmissionModel.from_default_setup(air)
    flux_jy = model.flux_density_jy(
        wavelength_nm=jnp.linspace(4000.0, 18500.0, 500),
        Rp_Rearth=jnp.array([1.0]),
        distance_pc=10.0,
    )  # shape (500, 1)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import equinox as eqx
import interpax
import jax.numpy as jnp
import numpy as np
from exojax.rt import ArtEmisPure
from exojax.utils.constants import m_u
from exojax.utils.grids import wavenumber_grid
from hwoutils import constants as const
from hwoutils.constants import Rearth2AU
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
from hwoutils.leaves import HostGrid
from hwoutils.planck import brightness_temperature, planck_photon_radiance
from hwoutils.precision import require_float64
from jaxtyping import Array

from ..._dtype import _working_dtype
from .atmosphere import AbstractExoJaxModel, Atmosphere, _opacities
from .cia import TabulatedCIA, cia_path, load_cia
from .components import Absorption, MolecularSpecies
from .components.species import _prepare_species, _WhenNeeded

# Optical depth of the opaque ground layer; exp(-tau / mu) underflows to
# exactly zero for every quadrature angle.
_GROUND_OPTICAL_DEPTH = 1.0e3

DEFAULT_EMISSION_MOLECULES: tuple[str, ...] = ("H2O", "CO2", "O3", "CH4", "N2O")


def _escaping_flux(dtau: Array, source: Array, mus: Array, weights: Array) -> Array:
    """Flux that leaves the first of some layers, from their depths and Planck sources.

    The intensity at each quadrature angle is the sum over layers of the
    layer source weighted by the layer's share of the slant transmission
    (``exp(-tau_top / mu) - exp(-tau_bottom / mu)``), then integrated over
    the hemisphere with weights ``2 mu w``. The layers start at the side that the
    light leaves; the last one may be an opaque ground.

    Reference: Rybicki & Lightman (1979), Radiative Processes in
    Astrophysics, Sec. 1.4 (formal solution and angular flux integral).
    """
    tau = jnp.cumsum(dtau, axis=0)  # (L, n_nu)
    trans = jnp.exp(-tau[None] / mus[:, None, None])  # (M, L, n_nu)
    above = jnp.concatenate([jnp.ones_like(trans[:, :1]), trans[:, :-1]], axis=1)
    intensity = jnp.sum(source[None] * (above - trans), axis=1)  # (M, n_nu)
    return jnp.einsum("m,m,mn->n", 2.0 * mus, weights, intensity)


def _emission_rt(
    *,
    nu_grid: np.ndarray,
    n_layers: int,
    pressure_top_bar: float,
    surface_pressure_bar: float,
) -> ArtEmisPure:
    """``ArtEmisPure`` whose layers end at the surface pressure."""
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
    return rt_engine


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
    rt_engine = _WhenNeeded(
        _emission_rt,
        {
            "nu_grid": nu_grid,
            "n_layers": n_layers,
            "pressure_top_bar": pressure_top_bar,
            "surface_pressure_bar": surface_pressure_bar,
        },
    )

    cia_prebuilt = tuple(load_cia(pair, cia_dir, nu_grid) for pair in cia_pairs)
    species_prebuilt = _prepare_species(
        molecules,
        nu_grid=nu_grid,
        nu_min=float(nu_min),
        nu_max=float(nu_max),
        databases_dir=databases_dir,
        crit=crit,
        use_line_lists=True,
        temperature_range_K=temperature_range_K,
        rayleigh=False,
    )
    return {
        "rt_engine": rt_engine,
        "nu_grid": nu_grid,
        "n_nu": int(nu_grid.shape[0]),
        "surface_pressure_bar": float(surface_pressure_bar),
        "species_prebuilt": species_prebuilt,
        "cia_prebuilt": cia_prebuilt,
    }


class ExoJaxEmissionModel(AbstractExoJaxModel):
    """Thermal-emission planet model over ExoJAX's ``ArtEmisPure``.

    It reads an :class:`Atmosphere`: gravity, gases, temperatures and ground.
    Clouds and the bulk gas do not enter. The ground emits by one less than its
    albedo. The spectrum is the disk-integrated flux of a uniformly emitting
    planet; see the module docstring for the omissions.

    Attributes:
        atmosphere: The planets' :class:`Atmosphere`.
        opacities: One :class:`MolecularSpecies` per gas, with the HITRAN
            opacity engines of :func:`build_exojax_emission_engines`.
        absorption: :class:`Absorption` component (shared with the
            reflected-light model).
        rt_engine: ExoJAX ``ArtEmisPure`` instance. Its bottom pressure
            boundary is the surface pressure; ``pressure`` holds centers.
        nu_grid: Wavenumber grid [cm^-1]: static float64 host data, the exact
            values the opacity engine was built on.
        n_nu: Length of ``nu_grid``.
        surface_pressure_bar: Pressure at the ground [bar].
        cia: Optional tabulated collision-induced absorption continua.
    """

    atmosphere: Atmosphere | None
    opacities: tuple[MolecularSpecies, ...]
    absorption: Absorption
    rt_engine: Any = eqx.field(static=True)
    nu_grid: HostGrid = eqx.field(static=True, converter=HostGrid)
    n_nu: int = eqx.field(static=True)
    surface_pressure_bar: float = eqx.field(static=True)
    cia: tuple[TabulatedCIA, ...] = ()

    def _check_atmosphere(self, atmosphere: Atmosphere) -> None:
        """Also require a volume fraction for every other collision partner."""
        super()._check_atmosphere(atmosphere)
        names = {gas.name for gas in atmosphere.species}
        partners = {p for c in self.cia for p in c.partners}
        missing = partners - names - atmosphere.cia_vmr.keys()
        if missing:
            raise ValueError(
                f"Supply cia_vmr for unmodeled CIA partners: {sorted(missing)}"
            )

    @classmethod
    def from_default_setup(
        cls,
        atmosphere: Atmosphere,
        *,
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
    ) -> ExoJaxEmissionModel:
        """Build the engines for an atmosphere's gases and the model, in one call.

        Args:
            atmosphere: The planets' :class:`Atmosphere`.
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

        Returns:
            An :class:`ExoJaxEmissionModel`.
        """
        engines = build_exojax_emission_engines(
            molecules=tuple(gas.name for gas in atmosphere.species),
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
        return cls.from_engines(engines, atmosphere)

    @classmethod
    def from_engines(cls, engines: dict, atmosphere: Atmosphere) -> ExoJaxEmissionModel:
        """Assemble a model from prebuilt engines (build once, fit many).

        Args:
            engines: Dict returned by :func:`build_exojax_emission_engines`,
                built for at least the atmosphere's gases.
            atmosphere: The planets' :class:`Atmosphere`.

        Returns:
            An :class:`ExoJaxEmissionModel`.
        """
        return cls(
            atmosphere=atmosphere,
            opacities=_opacities(
                atmosphere,
                engines["species_prebuilt"],
                builder="build_exojax_emission_engines",
            ),
            absorption=Absorption(),
            rt_engine=engines["rt_engine"],
            nu_grid=engines["nu_grid"],
            n_nu=engines["n_nu"],
            surface_pressure_bar=engines["surface_pressure_bar"],
            cia=engines.get("cia_prebuilt", ()),
        )

    def _cia_optical_depth(self, k: int) -> Array:
        """CIA layer depth: k_CIA n_a n_b dz, with lengths in nanometers.

        Hydrostatic dz = k_B T / (mean_mass m_u g) * Delta P / P.
        Identical partners use n_a squared, without an extra factor of two.
        Reference: Karman et al. (2019), Icarus 328, 160.
        """
        temperature = self.layer_temperature(k)
        air = self._atmosphere()
        dtype = _working_dtype(temperature, air.log_gravity_cgs)
        pressure = jnp.asarray(np.asarray(self.rt_engine.pressure), dtype=dtype)
        pressure_widths = jnp.asarray(np.asarray(self.rt_engine.dParr), dtype=dtype)
        gravity = self._gravity(k)
        k_cgs = const.k_B * const.J2erg
        density_per_nm3 = pressure * (1.0e6 * const.nm2cm**3 / k_cgs) / temperature
        dz_nm = (
            (k_cgs * const.cm2nm / m_u)
            * temperature
            / (air.mean_molecular_weight * gravity)
            * pressure_widths
            / pressure
        )
        vmrs = dict(air.cia_vmr)
        for species in self._gases_at(k):
            vmrs[species.name] = (
                species.profile.evaluate(pressure)
                * air.mean_molecular_weight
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
        return self._atmosphere().tp_profile.compute_Tarr(self.rt_engine, k)

    def _emergent_flux_one_planet(self, k: int) -> Array:
        """Emergent flux of planet ``k`` [erg/s/cm^2/cm^-1], shape ``(n_nu,)``."""
        air = self._atmosphere()
        gravity = self._gravity(k)
        temperature = self.layer_temperature(k)
        albedo = air.surface.compute_refl(k, self.knots.nm[::-1])
        if air.surface_temperature_K is None:
            ground_K = air.tp_profile.temperature(
                jnp.asarray(self.surface_pressure_bar), k
            )
        else:
            ground_K = air.surface_temperature_K[k]
        dtype = _working_dtype(temperature, gravity, ground_K, albedo)
        pressure = jnp.asarray(np.asarray(self.rt_engine.pressure), dtype=dtype)
        dtau = self.absorption.compute(
            self._gases_at(k),
            temperature,
            pressure,
            gravity,
            self.rt_engine,
        ).dtau_total

        if self.cia:
            dtau = dtau + self._cia_optical_depth(k)

        wavelength_nm = wavenumber_cm_to_nm(self.nu_grid.array(dtype))
        # The ground is an extra optically thick emitting bottom layer.
        temperatures = jnp.concatenate([temperature, jnp.atleast_1d(ground_K)])
        photons = planck_photon_radiance(wavelength_nm, temperatures[..., None])
        source = jnp.pi * w_per_nm_per_m2_to_cgs_per_wavenumber(
            photons_per_nm_per_m2_to_w_per_nm_per_m2(photons, wavelength_nm),
            wavelength_nm,
        )
        mus = jnp.asarray(np.asarray(self.rt_engine.mus), dtype=source.dtype)
        weights = jnp.asarray(np.asarray(self.rt_engine.weights), dtype=source.dtype)
        # What the air sends down is what it would send up if it stood on its head.
        # Kirchhoff: the ground reflects its share of that, and emits the rest.
        down = _escaping_flux(dtau[::-1], source[-2::-1], mus, weights)
        source = source.at[-1].set((1.0 - albedo) * source[-1] + albedo * down)
        ground = jnp.full((1, self.n_nu), _GROUND_OPTICAL_DEPTH, dtype=dtau.dtype)
        dtau = jnp.concatenate([dtau, ground])
        return _escaping_flux(dtau, source, mus, weights)

    def emergent_flux(self) -> Array:
        """Flux leaving the top of the atmosphere, shape ``(K, n_nu)``.

        Units are erg/s/cm^2/cm^-1 per unit planet surface area, on
        ``nu_grid``. A blackbody at ``T`` gives ``pi B_nu(T)``.

        Returns:
            Emergent flux [erg/s/cm^2/cm^-1], shape ``(K, n_nu)``.
        """
        planets = self._atmosphere().planets
        return jnp.stack([self._emergent_flux_one_planet(k) for k in range(planets)])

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
            dist_pc: Required observer distance [pc].

        Returns:
            Planet-to-star photon flux ratio, shape ``(K, T)``.
        """
        if star is None:
            raise ValueError("ExoJaxEmissionModel needs the host star")
        if dist_pc is None:
            raise ValueError("ExoJaxEmissionModel needs dist_pc")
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
        species_label = ", ".join(s.name for s in self.opacities)
        planets = "?" if self.atmosphere is None else self.atmosphere.planets
        return (
            f"ExoJaxEmissionModel(K={planets}, "
            f"species=[{species_label}], n_nu={self.n_nu}, "
            f"n_layers={int(self.rt_engine.pressure.shape[0])})"
        )
