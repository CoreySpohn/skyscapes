"""skyscapes.physical_model.ExoJaxPhysicalModel -- adapter for ExoJAX's 2-stream RT.

The real ExoJAX engines require database downloads (POKAZATEL, UCL-4000,
etc.) on first use, which is too heavy for CI. These tests instead
construct ExoJaxPhysicalModel with fake RT/opa engines that mimic the
ExoJAX API shapes, so we exercise the adapter's vmap/interp/Lambert
math without touching ExoJAX's internals.
"""

from __future__ import annotations

import subprocess
import sys
import warnings
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exojax.database.multimol import database_path_hitran12
from hwoutils.files import difference, load, save
from hwoutils.precision import PrecisionError

import skyscapes.physical_model.exojax.components.species as species_pm
import skyscapes.physical_model.exojax.physical_model as exojax_pm
from skyscapes.physical_model import (
    AbstractPhysicalModel,
    ExoJaxPhysicalModel,
    LambertianPhysicalModel,
    PrecomputedPhysicalModel,
)
from skyscapes.physical_model.exojax import (
    EARTH_MODERN_VMRS,
    MOLECULE_RECIPES,
    Atmosphere,
    ExoJaxEmissionModel,
    Gas,
    build_exojax_engines,
    vmr_dict_to_log_mmr_dict,
)
from skyscapes.physical_model.exojax.components import (
    Absorption,
    BulkGasResidual,
    ConstantMmr,
    FlatSurface,
    GrayCloud,
    MieCloud,
    MolecularSpecies,
    PowerLawTPProfile,
    PrecomputedAbsorption,
    RayleighScattering,
    WavelengthDependentSurface,
)
from skyscapes.physical_model.exojax.physical_model import _precompute_absorption_model

# ---------------------------------------------------------------------------
# Fake ExoJAX engines with the same call signature shape contracts.
# ---------------------------------------------------------------------------


class _FakeRT:
    """Mimics exojax.rt.ArtReflectPure's interface used by ExoJaxPhysicalModel.

    All quantities are JAX-compatible and return arrays of the expected
    shape so the adapter math can run end-to-end inside JIT.
    """

    def __init__(self, nu_grid, n_layers):
        self.nu_grid = nu_grid
        self.n_layers = n_layers
        # Isobaric grid spanning 1e-5 -- 1 bar (log-spaced).
        self.pressure = jnp.logspace(-5.0, 0.0, n_layers)

    def powerlaw_temperature(self, T_eq, alpha):
        return T_eq * self.pressure**alpha

    def constant_mmr_profile(self, value):
        return value * jnp.ones(self.n_layers)

    def opacity_profile_xs(self, xsmatrix, mmr_profile, molmass, gravity):
        # Real ExoJAX returns layer-wise tau; for the fake, just scale
        # xsmatrix by mmr * molmass / gravity (dimensionally similar).
        return xsmatrix * mmr_profile[:, None] * (molmass / gravity)

    def run(self, dtau, ssa, g, refl_surface, incoming_flux):
        # Fake "reflectivity": surface albedo attenuated by total tau.
        # Mirrors the structure of the real 2-stream output -- shape
        # (n_nu,) -- without doing the actual flux-adding math.
        total_tau = jnp.sum(dtau, axis=0)
        attenuation = jnp.exp(-total_tau)
        return refl_surface * attenuation * jnp.mean(incoming_flux)


class _FakeOpa:
    """Mimics exojax.opacity.OpaPremodit's xsmatrix method."""

    def __init__(self, nu_grid, n_layers, peak_xs: float = 1e-22):
        self.nu_grid = nu_grid
        self.n_layers = n_layers
        self.peak_xs = peak_xs

    def xsmatrix(self, Tarr, pressure):
        # Returns (n_layers, n_nu) cross-section matrix. We just emit
        # a flat baseline so the adapter math is exercised; the
        # absolute value doesn't matter for shape tests.
        return self.peak_xs * jnp.ones((self.n_layers, len(self.nu_grid)))


_FAKE_MOL_NAMES = ("H2O", "CO2", "CH4", "O2", "O3")
_FAKE_MOL_MASSES = (18.0, 44.0, 16.0, 32.0, 48.0)
_FAKE_LOG_MMRS = (-3.0, -4.0, -6.0, -1.0, -7.0)


def make_physical_model(
    K: int = 2, n_nu: int = 100, n_layers: int = 20, directions="column"
):
    """Build an ExoJaxPhysicalModel with fake engines + default components.

    Constructs a five-molecule species tuple (H2O, CO2, CH4, O2, O3)
    + an N2 bulk residual to exercise the new composition-based
    structure without requiring real ExoJAX engines.
    """
    nu_grid = jnp.linspace(1.0e4, 2.5e4, n_nu)  # 400 -- 1000 nm range
    rt = _FakeRT(nu_grid, n_layers)
    # Tiny Rayleigh cross-sections keep scattering small relative to
    # absorption -- exercises the contract without re-running ExoJAX's
    # polarizability code path.
    ray_xs_per_mol = jnp.full((n_nu,), 1.0e-27)

    opacities = tuple(
        MolecularSpecies(
            profile=None,
            name=name,
            molmass=mass,
            opa=_FakeOpa(nu_grid, n_layers),
            rayleigh_xs=ray_xs_per_mol,
        )
        for name, mass in zip(_FAKE_MOL_NAMES, _FAKE_MOL_MASSES, strict=True)
    )
    bulk = BulkGasResidual(
        name="N2",
        molmass=28.0134,
        rayleigh_xs=jnp.full((n_nu,), 1.0e-27),
    )
    air = Atmosphere(
        species={
            name: jnp.full((K,), log_mmr)
            for name, log_mmr in zip(_FAKE_MOL_NAMES, _FAKE_LOG_MMRS, strict=True)
        },
        tp_profile=PowerLawTPProfile(
            T_eq_K=jnp.full((K,), 288.0),
            T_alpha=jnp.full((K,), 0.07),
        ),
        clouds=GrayCloud(
            log_pressure_bar=jnp.full((K,), -10.0),  # cloud essentially off
            log_opt_depth=jnp.full((K,), -10.0),  # tau ~ 0
        ),
        surface=WavelengthDependentSurface(
            log_albedo=jnp.full((K,), jnp.log10(0.3)),
            wavelength_nm=np.sort(1.0e7 / np.asarray(nu_grid, np.float64)),
            spectrum=jnp.ones((n_nu,)),
        ),
        log_gravity_cgs=jnp.full((K,), jnp.log10(981.0)),
    )

    return ExoJaxPhysicalModel(
        atmosphere=air,
        opacities=opacities,
        bulk=bulk,
        absorption=Absorption(),
        scattering=RayleighScattering(),
        rt_engine=rt,
        nu_grid=nu_grid,
        n_nu=n_nu,
        directions=directions,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_line_opacity_rejects_a_narrow_grid(tmp_path):
    """A direct species build rejects a float32 grid before opening HITRAN."""
    with (
        patch.object(
            species_pm,
            "MdbHitran",
            side_effect=AssertionError("opened HITRAN with a float32 grid"),
        ) as reader,
        pytest.raises(PrecisionError, match="canonical"),
    ):
        species_pm.build_species_prebuilt(
            name="O2",
            nu_grid=np.array([13000.0, 13100.0], dtype=np.float32),
            nu_min=13000.0,
            nu_max=13100.0,
            databases_dir=str(tmp_path),
            crit=0.0,
        )
    reader.assert_not_called()


@pytest.mark.parametrize("failure", [None, "no-lines", "activation", "opacity"])
def test_hitran_reader_closes_after_extraction(monkeypatch, failure):
    """The lazy reader closes on success, empty selections, and build failures."""
    events = []
    opacity = object()

    class Frame:
        def close(self):
            events.append("close")

    class Database:
        engine = "vaex"
        molmass = 32.0

        def __init__(self, *args, activation, **kwargs):
            assert activation is False
            self.df = Frame()

        def activate(self, frame):
            assert frame is self.df
            events.append("extract")
            if failure == "no-lines":
                raise ValueError("No line found")
            if failure == "activation":
                raise RuntimeError("activation failed")

    def build_opacity(*, mdb, **kwargs):
        assert events == ["extract", "close"]
        assert not hasattr(mdb, "df")
        if failure == "opacity":
            raise RuntimeError("opacity failed")
        return opacity

    monkeypatch.setattr(species_pm, "MdbHitran", Database)
    monkeypatch.setattr(species_pm, "OpaPremodit", build_opacity)

    def build():
        return species_pm.build_species_prebuilt(
            name="O2",
            nu_grid=jnp.array([13000.0, 13100.0]),
            nu_min=13000.0,
            nu_max=13100.0,
            databases_dir=".",
            crit=0.0,
            rayleigh=False,
        )

    if failure == "no-lines":
        with pytest.warns(UserWarning, match="has no HITRAN lines"):
            _, opa, _ = build()
        assert opa is None
    elif failure is not None:
        with pytest.raises(RuntimeError, match=f"{failure} failed"):
            build()
    else:
        molmass, opa, _ = build()
        assert molmass == 32.0
        assert opa.built is opacity
    assert events == ["extract", "close"]


def test_default_grid_resolving_power():
    """The default 400-1000 nm grid resolves lines at R_grid = 150000."""
    engines = build_exojax_engines(molecules=(), bulk_gas=None, n_layers=2)
    rt = engines["rt_engine"]
    # Fails if the two end pressures are used as centers, adding gas.
    np.testing.assert_allclose(np.sum(rt.dParr), 1.0 - 1e-5, rtol=1e-6)
    grid = engines["nu_grid"]
    expected_n = int(np.ceil(1.5e5 * np.log(1000.0 / 400.0)))
    expected_n += expected_n % 2
    assert engines["n_nu"] == expected_n
    assert len(grid) % 2 == 0
    assert exojax_pm.grid_resolving_power(grid) == pytest.approx(1.5e5, rel=0.01)


@pytest.mark.parametrize("resolving_power", [None, 3.0e5, -1.0])
def test_explicit_grid_size_wins_and_rounds_up(resolving_power):
    """An explicit point count overrides resolving power and rounds to even."""
    engines = build_exojax_engines(
        molecules=(),
        bulk_gas=None,
        n_wavenumbers=101,
        resolving_power=resolving_power,
        n_layers=2,
    )
    assert engines["n_nu"] == 102


@pytest.mark.parametrize("resolving_power", [None, 0.0, -1.0, np.inf, np.nan])
def test_grid_requires_positive_finite_resolving_power(resolving_power):
    """Without an explicit count, resolving power must define a finite grid."""
    with pytest.raises(ValueError, match="resolving_power"):
        build_exojax_engines(molecules=(), resolving_power=resolving_power)


@pytest.mark.parametrize(
    ("molecules", "resolving_power", "n_wavenumbers", "warns"),
    [
        pytest.param(("O2",), 2000.0, None, True),
        pytest.param(("O3", "O2"), 2000.0, None, True),
        (("O3", "SO2"), 2000.0, None, False),
        pytest.param(("O2",), 1.0e5, None, False),
        pytest.param(("O2",), 3.0e5, None, False),
        pytest.param(("O2",), 3.0e5, 2001, True),
    ],
)
def test_coarse_grid_warning_only_for_line_lists(
    monkeypatch, molecules, resolving_power, n_wavenumbers, warns
):
    """Coarse line-list grids warn, while PSG-only or resolved grids do not."""
    # Opacity data are irrelevant to this grid contract; never access a database.
    monkeypatch.setattr(
        species_pm,
        "build_species_prebuilt",
        lambda **kw: (32.0, None, jnp.zeros_like(kw["nu_grid"])),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        engines = build_exojax_engines(
            molecules=molecules,
            bulk_gas=None,
            resolving_power=resolving_power,
            n_wavenumbers=n_wavenumbers,
            n_layers=2,
        )
    grid_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(grid_warnings) == int(warns)
    if warns:
        message = str(grid_warnings[0].message)
        assert grid_warnings[0].category is UserWarning
        assert "biased deep" in message
        assert f"{exojax_pm.grid_resolving_power(engines['nu_grid']):.0f}" in message
        assert "physical_models" in message


@pytest.mark.parametrize("cached", [False, True])
def test_saturated_band_contrast_nonnegative(cached):
    """Scalar and cube interpolation preserve a saturated band's zero floor."""
    model = make_physical_model(K=1, n_nu=8)
    model = eqx.tree_at(
        lambda m: m.atmosphere.surface.spectrum,
        model,
        jnp.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]),
    )
    if cached:
        model = PrecomputedPhysicalModel.from_physical_model(model)
    np.testing.assert_allclose(
        model.spectral_breaks_nm(),
        np.sort(1.0e7 / np.asarray(model.nu_grid)),
        rtol=1e-15,
    )
    wavelengths_nm = 1.0e7 / jnp.linspace(1.0e4, 2.5e4, 301)
    phase, dist, radius = jnp.zeros((1, 1)), jnp.ones((1, 1)), jnp.ones(1)
    cube = model.contrast_cube(phase, dist, wavelengths_nm, radius)
    scalar = jax.vmap(lambda wl: model.contrast(phase, dist, wl, radius))(
        wavelengths_nm
    )
    assert np.all(np.isfinite(cube))
    assert np.all(np.asarray(cube) >= 0.0)
    assert np.all(np.asarray(scalar) >= 0.0)
    np.testing.assert_allclose(cube, scalar, rtol=1e-12)


def _a_band_ratio(model):
    """R=140 wavelength-bin means of emergent reflectivity, then min/continuum.

    Constant resolving power uses logarithmic wavelength bins (Kawahara et al.
    2022, ApJS 258, 31, Sec. 2.1.2). Integrate the piecewise-linear spectrum over
    each bin, including its edges; the first and last bins define continuum.
    """
    wavelength_nm = (1.0e7 / np.asarray(model.nu_grid))[::-1]
    reflectivity = np.asarray(model.reflectivity()[0])[::-1]
    edges = 750.0 * np.exp(np.arange(6) / 140.0)
    means = []
    for lo, hi in pairwise(edges):
        interior = wavelength_nm[(wavelength_nm > lo) & (wavelength_nm < hi)]
        samples = np.concatenate(([lo], interior, [hi]))
        values = np.interp(samples, wavelength_nm, reflectivity)
        means.append(np.trapezoid(values, samples) / (hi - lo))
    return min(means[1:-1]) / np.mean([means[0], means[-1]])


# Some trace gases have no lines in this narrow window; they retain Rayleigh.
@pytest.mark.filterwarnings("ignore:.*has no HITRAN lines:UserWarning")
@pytest.mark.slow
def test_earth_modern_a_band_resolution_converges():
    """Default sampling gives an R=140 A-band ratio within 0.02 of R=300000."""
    databases_dir = Path.home() / ".cache" / "skyscapes" / "exojax"
    missing = []
    for name in EARTH_MODERN_VMRS:
        if MOLECULE_RECIPES[name].psg_xs_url is not None:
            cached = databases_dir / f"psg_{name.lower()}_xs.txt"
            present = cached.exists()
        else:
            present = (databases_dir / database_path_hitran12(name)).exists() or (
                databases_dir / name / f"{name}.hdf5"
            ).exists()
        if not present:
            missing.append(name)
    if missing:
        pytest.skip(
            f"data-absent: opacity data for {missing} not cached in {databases_dir}"
        )
    air = Atmosphere(
        species=vmr_dict_to_log_mmr_dict(EARTH_MODERN_VMRS),
        tp_profile=PowerLawTPProfile(
            T_eq_K=jnp.array([288.0]), T_alpha=jnp.array([0.07])
        ),
        surface=FlatSurface(log_albedo=jnp.array([np.log10(0.1)])),
        clouds=GrayCloud(
            log_pressure_bar=jnp.array([np.log10(0.5)]),
            log_opt_depth=jnp.array([np.log10(5.0)]),
        ),
        log_gravity_cgs=jnp.array([np.log10(981.0)]),
    )
    kwargs = dict(
        atmosphere=air,
        low_nm=750.0,
        high_nm=780.0,
        n_layers=30,
        databases_dir=str(databases_dir),
        directions="column",
    )
    default_ratio = _a_band_ratio(ExoJaxPhysicalModel.from_default_setup(**kwargs))
    fine_ratio = _a_band_ratio(
        ExoJaxPhysicalModel.from_default_setup(**kwargs, resolving_power=3.0e5)
    )
    print(
        f"O2 A-band R=140 min/continuum: default={default_ratio:.8f}, "
        f"R_grid=300000={fine_ratio:.8f}"
    )
    assert 0.0 < fine_ratio < 0.9  # A resolved absorption band, not empty opacity.
    assert default_ratio == pytest.approx(fine_ratio, abs=0.02)


def test_is_abstract_physical_model():
    """ExoJaxPhysicalModel satisfies the AbstractPhysicalModel interface."""
    model = make_physical_model()
    assert isinstance(model, AbstractPhysicalModel)


def test_contrast_shape():
    """Output has shape (K, T) matching the AbstractPhysicalModel contract."""
    K = 3
    T = 5
    model = make_physical_model(K=K)
    phase = jnp.full((K, T), 0.5)
    dist = jnp.full((K, T), 1.0)
    wl = jnp.array(550.0)
    Rp = jnp.ones(K)
    out = model.contrast(phase, dist, wl, Rp)
    assert out.shape == (K, T)
    assert bool(jnp.all(jnp.isfinite(out)))
    assert bool(jnp.all(out >= 0.0))


def test_contrast_jit():
    """Output is JIT-stable; subsequent calls reuse the cached trace."""
    K, T = 2, 3
    model = make_physical_model(K=K)
    phase = jnp.full((K, T), 0.7)
    dist = jnp.full((K, T), 1.2)
    wl = jnp.array(600.0)
    Rp = jnp.ones(K)

    f = jax.jit(lambda m: m.contrast(phase, dist, wl, Rp))
    out_jit = f(model)
    out_eager = model.contrast(phase, dist, wl, Rp)
    assert jnp.allclose(out_jit, out_eager, rtol=1e-5)


def test_lambert_geometry_dominates_when_surface_albedo_drives_signal():
    """High surface albedo + low absorption => Ag * Lambert_phase * (Rp/d)^2.

    Verifies that the per-planet contrast collapses to the closed-form
    Lambertian result in the limit where the atmosphere is transparent.
    The fake RT returns plane-parallel (spherical) reflectivity equal
    to surface_albedo=0.3; contrast then applies the 2/3 Lambertian-
    sphere conversion (Seager 2010 eq 3.36), so the equivalent
    geometric-albedo Lambertian comparator has Ag = (2/3) * 0.3 = 0.2.
    """
    K = 2
    T = 4
    surface_albedo = 0.3
    # Use very low MMRs so the fake exp(-tau) attenuation is ~1.
    model = make_physical_model(K=K)
    # Override every species' profile log_mmr to be tiny so tau ~ 0
    # and reflectivity ~ albedo. Assumes ConstantMmr profiles (the
    # default in make_physical_model).
    model = eqx.tree_at(
        lambda m: tuple(g.profile.log_mmr for g in m.atmosphere.species),
        model,
        replace=tuple(jnp.full((K,), -30.0) for _ in model.opacities),
    )

    phase = jnp.full((K, T), 0.5)
    dist = jnp.full((K, T), 1.0)
    wl = jnp.array(550.0)
    Rp = jnp.ones(K)
    out = model.contrast(phase, dist, wl, Rp)

    # Compare to the LambertianPhysicalModel closed-form contrast, with
    # Ag set to the geometric-albedo equivalent of the plane-parallel
    # spherical albedo coming out of the fake RT.
    lam = LambertianPhysicalModel(
        Ag=jnp.full((K,), (2.0 / 3.0) * surface_albedo),
    )
    out_lam = lam.contrast(phase, dist, wl, Rp)
    # Use a tight relative tolerance with a small atol that does not
    # swamp the ~1e-10 contrasts (default jnp.allclose atol=1e-8 would).
    assert jnp.allclose(out, out_lam, rtol=0.01, atol=1.0e-15)


# ---------------------------------------------------------------------------
# Retrieval factory: PrecomputedAbsorption + for_retrieval (fixed-TP opacity)
# ---------------------------------------------------------------------------


def test_precomputed_absorption_matches_stock():
    """PrecomputedAbsorption with stored xsmatrix == Absorption recompute."""
    m = make_physical_model(K=1)
    pressure = m.rt_engine.pressure
    gravity = m._gravity(0)
    Tarr = m.atmosphere.tp_profile.compute_Tarr(m.rt_engine, 0)
    species_one = m._gases_at(0)
    xsm = tuple(
        s.opa.xsmatrix(Tarr, pressure) for s in species_one if s.opa is not None
    )
    pre = PrecomputedAbsorption(xsmatrix_per_species=xsm)
    a = Absorption().compute(species_one, Tarr, pressure, gravity, m.rt_engine)
    b = pre.compute(species_one, Tarr, pressure, gravity, m.rt_engine)
    assert jnp.allclose(a.dtau_total, b.dtau_total)


def test_precompute_swaps_absorption():
    """The retrieval core swaps in a PrecomputedAbsorption."""
    m_ret = _precompute_absorption_model(make_physical_model(K=1))
    assert isinstance(m_ret.absorption, PrecomputedAbsorption)


def test_precompute_requires_single_planet():
    """K != 1 is rejected (v1 scope)."""
    with pytest.raises(ValueError, match="single planet"):
        _precompute_absorption_model(make_physical_model(K=2))


class _FakeOpaAbsorbing(_FakeOpa):
    """Fake opa with non-negligible, optionally T-sensitive cross-sections.

    ``make_physical_model``'s default ``peak_xs=1e-22`` makes the optical depth
    negligible, so its spectrum is insensitive to abundance/temperature. These
    retrieval tests need real sensitivity, and the inert-T test needs the full model
    to actually depend on T (the default fake ignores ``Tarr``).
    """

    def __init__(self, nu_grid, n_layers, t_sensitive: bool = False):
        super().__init__(nu_grid, n_layers, peak_xs=50.0)
        self.t_sensitive = t_sensitive

    def xsmatrix(self, Tarr, pressure):
        scale = jnp.mean(Tarr) / 288.0 if self.t_sensitive else 1.0
        return self.peak_xs * scale * jnp.ones((self.n_layers, len(self.nu_grid)))


def _absorbing_model(t_sensitive: bool = False):
    """K=1 fake model with non-negligible (optionally T-sensitive) absorption."""
    m = make_physical_model(K=1, n_nu=30, n_layers=20)
    n_layers = m.rt_engine.n_layers
    species = tuple(
        MolecularSpecies(
            profile=None,
            name=s.name,
            molmass=s.molmass,
            opa=_FakeOpaAbsorbing(m.nu_grid, n_layers, t_sensitive),
            rayleigh_xs=s.rayleigh_xs,
        )
        for s in m.opacities
    )
    return eqx.tree_at(lambda x: x.opacities, m, species)


def _render_cube(model, K=1):
    phase = jnp.zeros((K, 1))
    dist = jnp.ones((K, 1))
    wl = jnp.linspace(500.0, 1000.0, 40)
    Rp = jnp.ones((K,))
    return model.contrast_cube(phase, dist, wl, Rp)


def _spectra_differ(a, b):
    """True if spectra differ relatively (atol=0, so tiny contrasts count)."""
    return not bool(jnp.allclose(a, b, rtol=1e-4, atol=0.0))


def test_for_retrieval_matches_full_recompute():
    """Precompute is exact: contrast_cube equals the full-recompute model's."""
    m = _absorbing_model()
    m_ret = _precompute_absorption_model(m)
    a = _render_cube(m)
    b = _render_cube(m_ret)
    atol = 1e-6 * float(jnp.max(jnp.abs(a)))
    assert jnp.allclose(a, b, rtol=1e-6, atol=atol)


def test_for_retrieval_abundance_is_live_and_differentiable():
    """Changing log_mmr changes the spectrum; grad is finite and matches recompute."""
    m = _absorbing_model()
    m_ret = _precompute_absorption_model(m)

    bumped = eqx.tree_at(
        lambda x: x.atmosphere.species[0].profile.log_mmr,
        m_ret,
        m_ret.atmosphere.species[0].profile.log_mmr + 3.0,
    )
    assert _spectra_differ(_render_cube(m_ret), _render_cube(bumped))

    def loss(model):
        return jnp.sum(_render_cube(model) ** 2)

    g_ret = eqx.filter_grad(loss)(m_ret).atmosphere.species[0].profile.log_mmr
    g_full = eqx.filter_grad(loss)(m).atmosphere.species[0].profile.log_mmr
    assert bool(jnp.all(jnp.isfinite(g_ret)))
    assert jnp.allclose(g_ret, g_full, rtol=1e-5, atol=1e-8)


def test_for_retrieval_is_inert_in_temperature():
    """T leaves do not change a for_retrieval model's spectrum (xsmatrix is frozen)."""
    m = _absorbing_model(t_sensitive=True)
    m_ret = _precompute_absorption_model(m)

    warmer_ret = eqx.tree_at(
        lambda x: x.atmosphere.tp_profile.T_eq_K,
        m_ret,
        m_ret.atmosphere.tp_profile.T_eq_K + 50.0,
    )
    warmer_full = eqx.tree_at(
        lambda x: x.atmosphere.tp_profile.T_eq_K,
        m,
        m.atmosphere.tp_profile.T_eq_K + 50.0,
    )
    # Inert for the precomputed model, live for the full recompute.
    assert jnp.allclose(_render_cube(m_ret), _render_cube(warmer_ret))
    assert _spectra_differ(_render_cube(m), _render_cube(warmer_full))


def test_vmap_over_wavelength_returns_cube():
    """Vmapping over wavelength expands the output to (n_wave, K, T)."""
    K, T = 2, 3
    model = make_physical_model(K=K)
    phase = jnp.full((K, T), 0.5)
    dist = jnp.full((K, T), 1.0)
    wls = jnp.array([450.0, 550.0, 700.0, 900.0])
    Rp = jnp.ones(K)

    cube = jax.vmap(model.contrast, in_axes=(None, None, 0, None))(phase, dist, wls, Rp)
    assert cube.shape == (4, K, T)
    assert bool(jnp.all(jnp.isfinite(cube)))


def test_contrast_cube_matches_vmap():
    """``contrast_cube`` agrees with vmapped scalar calls.

    The cube method exists to avoid re-running the 2-stream RT solver
    once per wavelength; result-wise it should equal the slow
    vmap-based path to numerical precision.
    """
    K, T = 2, 3
    model = make_physical_model(K=K)
    phase = jnp.full((K, T), 0.5)
    dist = jnp.full((K, T), 1.0)
    wls = jnp.array([450.0, 550.0, 700.0, 900.0])
    Rp = jnp.ones(K)

    cube_via_method = model.contrast_cube(phase, dist, wls, Rp)
    cube_via_vmap = jax.vmap(model.contrast, in_axes=(None, None, 0, None))(
        phase, dist, wls, Rp
    )

    assert cube_via_method.shape == cube_via_vmap.shape == (4, K, T)
    assert jnp.allclose(cube_via_method, cube_via_vmap, rtol=1e-5)


def test_rayleigh_xs_is_wired_through_to_output():
    """A large bump in Rayleigh cross-section visibly changes the spectrum.

    Through the fake RT (pure ``exp(-tau)`` attenuation, no scattered-
    flux contribution), increasing Rayleigh opacity decreases the
    output. Real-physics behavior -- Rayleigh actually *brightening*
    the blue end via scattered flux, with the canonical ``1/lambda^4``
    wavelength dependence -- is exercised against ``ArtReflectPure``
    in the dev scripts that drive a full ExoJAX setup. Here we only
    verify that the Rayleigh fields are plumbed through to
    ``opacity_profile_xs``.
    """
    K = 1
    model_low = make_physical_model(K=K)
    # Note: this xs value (1e-2) is wildly unphysical -- real Rayleigh
    # is ~1e-26. We need a value this large to push the fake RT's
    # ``exp(-total_tau)`` out of the float32 noise floor, since the
    # fake doesn't use ``opacity_profile_xs`` in a physically
    # meaningful way (it just multiplies the inputs).
    model_high = eqx.tree_at(
        lambda m: m.bulk.rayleigh_xs,
        model_low,
        replace=jnp.full(model_low.bulk.rayleigh_xs.shape, 1.0e-2),
    )

    phase = jnp.full((K, 1), 0.5)
    dist = jnp.full((K, 1), 1.0)
    wl = jnp.array(550.0)
    Rp = jnp.ones(K)

    out_low = float(model_low.contrast(phase, dist, wl, Rp)[0, 0])
    out_high = float(model_high.contrast(phase, dist, wl, Rp)[0, 0])
    assert out_low != out_high
    assert jnp.isfinite(jnp.asarray(out_high))


def test_clouds_change_the_spectrum():
    """Switching the cloud on changes the spectrum (vs cloud-free).

    The fake RT only models absorption, so it cannot test that clouds
    *brighten* a Lambertian atmosphere -- that's a scattering effect
    only ``ArtReflectPure`` captures. Here we just assert that the
    cloud machinery is wired in: the spectrum visibly changes when the
    cloud opacity is non-negligible. The stated depth is the whole one, and
    the albedo's share of it scatters.
    """
    K = 1
    deck = GrayCloud(jnp.array([-1.0]), jnp.array([0.3]), ssa=0.6)
    layers = deck.compute(0, jnp.logspace(-5.0, 0.0, 20), 1)
    np.testing.assert_allclose(layers.dtau_total.sum(), 10**0.3, rtol=1e-12)
    np.testing.assert_allclose(layers.dtau_scatter.sum(), 0.6 * 10**0.3, rtol=1e-12)
    model_no_cloud = make_physical_model(K=K)  # cloud tau effectively zero
    model_with_cloud = eqx.tree_at(
        lambda m: (
            m.atmosphere.clouds.log_pressure_bar,
            m.atmosphere.clouds.log_opt_depth,
        ),
        model_no_cloud,
        replace=(jnp.full((K,), -0.3), jnp.full((K,), 1.0)),  # tau=10 at 0.5 bar
    )

    phase = jnp.full((K, 1), 0.5)
    dist = jnp.full((K, 1), 1.0)
    wl = jnp.array(550.0)
    Rp = jnp.ones(K)

    out_no_cloud = float(model_no_cloud.contrast(phase, dist, wl, Rp)[0, 0])
    out_with_cloud = float(model_with_cloud.contrast(phase, dist, wl, Rp)[0, 0])
    assert out_no_cloud != out_with_cloud
    assert jnp.isfinite(jnp.asarray(out_with_cloud))


def test_mie_cloud_swaps_in_for_gray_cloud():
    """``MieCloud`` is a drop-in replacement for ``GrayCloud``.

    Constructs a MieCloud with synthetic ssa(lambda) and g(lambda)
    (skipping the slow real Mie-grid build) and verifies it produces
    a finite, sensible spectrum when swapped into a base physical
    model.
    """
    K = 1
    model = make_physical_model(K=K)
    n_nu = model.n_nu
    # Synthetic wavelength-dependent ssa/g (real Mie water clouds peak
    # near ssa~1, g~0.85; we use slightly varied values here just to
    # exercise the (n_nu,) broadcast path).
    ssa_grid = jnp.linspace(0.95, 1.0, n_nu)
    g_grid = jnp.linspace(0.7, 0.9, n_nu)
    mie_cloud = MieCloud(
        log_pressure_bar=jnp.full((K,), jnp.log10(0.5)),
        log_opt_depth=jnp.full((K,), jnp.log10(2.0)),
        ssa_grid=ssa_grid,
        g_grid=g_grid,
    )
    model_mie = eqx.tree_at(lambda m: m.atmosphere.clouds, model, replace=mie_cloud)

    phase = jnp.full((K, 1), 0.5)
    dist = jnp.full((K, 1), 1.0)
    wl = jnp.array(550.0)
    Rp = jnp.ones(K)
    out = model_mie.contrast(phase, dist, wl, Rp)
    assert out.shape == (K, 1)
    assert bool(jnp.all(jnp.isfinite(out)))


def test_surface_albedo_spectrum_modulates_signal():
    """A wavelength-dependent surface profile maps into the output.

    Two surfaces with the same scalar albedo but opposite spectral
    profiles should produce different reflected-spectrum values at
    the same wavelength.
    """
    K = 1
    n_nu = 100
    model_flat = make_physical_model(K=K, n_nu=n_nu)
    # The shape is given against ascending wavelength.
    red_spectrum = jnp.linspace(0.1, 2.0, n_nu)  # bright at long wavelengths
    blue_spectrum = jnp.linspace(2.0, 0.1, n_nu)  # bright at short wavelengths

    model_red = eqx.tree_at(
        lambda m: m.atmosphere.surface.spectrum, model_flat, replace=red_spectrum
    )
    model_blue = eqx.tree_at(
        lambda m: m.atmosphere.surface.spectrum, model_flat, replace=blue_spectrum
    )

    phase = jnp.full((K, 1), 0.5)
    dist = jnp.full((K, 1), 1.0)
    wl_red = jnp.array(950.0)  # low wavenumber = long wavelength
    wl_blue = jnp.array(420.0)  # high wavenumber = short wavelength
    Rp = jnp.ones(K)

    red_at_red = float(model_red.contrast(phase, dist, wl_red, Rp)[0, 0])
    blue_at_red = float(model_blue.contrast(phase, dist, wl_red, Rp)[0, 0])
    red_at_blue = float(model_red.contrast(phase, dist, wl_blue, Rp)[0, 0])
    blue_at_blue = float(model_blue.contrast(phase, dist, wl_blue, Rp)[0, 0])

    # "Red surface" should be brighter than "blue surface" at red wavelengths,
    # and vice versa.
    assert red_at_red > blue_at_red
    assert blue_at_blue > red_at_blue


def test_n2_mmr_is_clamped_when_others_oversaturate():
    """When tracked mmrs sum to > 1, N2 fraction clamps to zero (no NaN)."""
    K = 1
    model = make_physical_model(K=K)
    # Set every tracked species log_mmr to log10(0.5) -- their sum is
    # 2.5, well over 1, so the bulk-gas residual would be negative
    # without clamping. Assumes ConstantMmr profiles.
    model_saturated = eqx.tree_at(
        lambda m: tuple(g.profile.log_mmr for g in m.atmosphere.species),
        model,
        replace=tuple(jnp.full((K,), jnp.log10(0.5)) for _ in model.opacities),
    )
    phase = jnp.full((K, 1), 0.5)
    dist = jnp.full((K, 1), 1.0)
    wl = jnp.array(550.0)
    Rp = jnp.ones(K)
    out = model_saturated.contrast(phase, dist, wl, Rp)
    assert bool(jnp.all(jnp.isfinite(out)))


def test_custom_molecule_set_works_end_to_end():
    """Construct a physical model with a non-default molecule mix.

    Builds an ExoJaxPhysicalModel with three molecules (H2O, CO, SO2)
    plus an H2 bulk gas instead of the default 5-molecule + N2 setup.
    Verifies that the species tuple is honored throughout (absorption
    iterates the right opa engines; Rayleigh iterates the right
    cross-sections; repr shows the right composition).
    """
    K, n_nu, n_layers = 1, 50, 20
    nu_grid = jnp.linspace(1.0e4, 2.5e4, n_nu)
    rt = _FakeRT(nu_grid, n_layers)
    ray_xs = jnp.full((n_nu,), 1.0e-27)

    opacities = tuple(
        MolecularSpecies(
            profile=None,
            name=name,
            molmass=mass,
            opa=_FakeOpa(nu_grid, n_layers),
            rayleigh_xs=ray_xs,
        )
        for name, mass in (("H2O", 18.0), ("CO", 28.0), ("SO2", 64.0))
    )
    bulk = BulkGasResidual(name="H2", molmass=2.016, rayleigh_xs=ray_xs)
    air = Atmosphere(
        species={
            "H2O": jnp.full((K,), -3.0),
            "CO": jnp.full((K,), -5.0),
            "SO2": jnp.full((K,), -7.0),
        },
        tp_profile=PowerLawTPProfile(
            T_eq_K=jnp.full((K,), 288.0),
            T_alpha=jnp.full((K,), 0.07),
        ),
        surface=FlatSurface(log_albedo=jnp.full((K,), jnp.log10(0.3))),
        bulk="H2",
        log_gravity_cgs=jnp.full((K,), jnp.log10(981.0)),
    )

    model = ExoJaxPhysicalModel(
        atmosphere=air,
        opacities=opacities,
        bulk=bulk,
        absorption=Absorption(),
        scattering=RayleighScattering(),
        rt_engine=rt,
        nu_grid=nu_grid,
        n_nu=n_nu,
        directions="column",
    )

    # Shape + finiteness end-to-end.
    Rp = jnp.ones(K)
    out = model.contrast(
        jnp.full((K, 1), 0.5),
        jnp.full((K, 1), 1.0),
        jnp.array(550.0),
        Rp,
    )
    assert out.shape == (K, 1)
    assert bool(jnp.all(jnp.isfinite(out)))

    # Repr reflects the composition.
    s = repr(model)
    assert "[H2O, CO, SO2]" in s
    assert "bulk=H2" in s


def test_numpy_profiles_slice_per_planet_and_shared_arrays_are_refused():
    """Fails if NumPy per-planet leaves are not sliced, or a layer array is accepted.

    Truth: the same model built from NumPy and from JAX leaves is the same
    program on the same float32 values, so the contrasts agree bitwise. The
    refusal is a construction check with no tolerance.
    """
    K, n_layers = 2, 20
    reference = make_physical_model(K=K, n_layers=n_layers)
    host = jax.tree.map(
        lambda x: np.asarray(x) if eqx.is_array(x) else x, reference.atmosphere.species
    )
    model = eqx.tree_at(lambda m: m.atmosphere.species, reference, host)
    assert all(isinstance(x, np.ndarray) for x in jax.tree.leaves(host))
    args = (jnp.full((K, 1), 0.5), jnp.full((K, 1), 1.0), jnp.array(550.0), jnp.ones(K))
    np.testing.assert_array_equal(model.contrast(*args), reference.contrast(*args))
    shared = ConstantMmr(log_mmr=jnp.full((n_layers,), -3.0))
    air = eqx.tree_at(
        lambda a: a.species,
        reference.atmosphere,
        (Gas("H2O", shared), *reference.atmosphere.species[1:]),
    )
    fields = {
        f: getattr(reference, f)
        for f in (
            "opacities",
            "bulk",
            "absorption",
            "scattering",
            "rt_engine",
            "nu_grid",
            "n_nu",
            "directions",
        )
    }
    with pytest.raises(ValueError, match="layer count"):
        ExoJaxPhysicalModel(atmosphere=air, **fields)


def test_repr_summarizes_physical_model_state():
    """``__repr__`` is human-readable and includes MMR + VMR side-by-side.

    Avoids the default Equinox PyTree dump (which would print every
    array element) and gives a concise per-planet summary including
    the implicit N2 residual.
    """
    model = make_physical_model(K=2)
    s = repr(model)
    # Header lines.
    assert "ExoJaxPhysicalModel(K=2)" in s
    assert "Wavelength:" in s
    assert "Planet 0:" in s
    assert "Planet 1:" in s
    # What the planet is made of.
    assert "T(P=1bar) = 288.0 K" in s
    assert "g = 981 cm/s^2" in s
    assert "clouds=GrayCloud" in s
    # Mixing-ratio table with both columns.
    assert "MMR / VMR" in s
    for mol in ("H2O", "CO2", "CH4", "O2", "O3", "N2"):
        assert mol in s


def test_repr_truncates_for_many_planets():
    """For K > 3, only the first 3 planets are shown in full."""
    model = make_physical_model(K=10)
    s = repr(model)
    assert "Planet 0:" in s
    assert "Planet 2:" in s
    assert "Planet 3:" not in s
    assert "... and 7 more planets" in s


def test_physical_model_init_signature_uses_default_setup():
    """``from_default_setup`` is the documented entry point.

    Verifies it exists and accepts the documented kwargs (without
    actually running it -- the real ExoJAX setup would trigger
    database downloads).
    """
    assert hasattr(ExoJaxPhysicalModel, "from_default_setup")
    import inspect

    sig = inspect.signature(ExoJaxPhysicalModel.from_default_setup)
    required_kwargs = {"atmosphere", "directions"}
    for name in required_kwargs:
        assert name in sig.parameters, f"missing {name} in from_default_setup"
    # How the atmosphere is lit is the caller's to say.
    assert sig.parameters["directions"].default is inspect.Parameter.empty
    # Rp_Rearth should NOT be on the signature -- it lives on Planet now.
    assert "Rp_Rearth" not in sig.parameters


# ---------------------------------------------------------------------------
# directions: the atmosphere lit from the star and read toward the observer
# ---------------------------------------------------------------------------


@pytest.mark.float64_only(reason="the solve with directions refuses float32")
@pytest.mark.parametrize("cached", [False, True])
def test_clear_air_over_ground_is_a_matte_ball(cached, tmp_path):
    """With nothing in the air the planet is a matte ball, and no more.

    Fails if a factor of 2/3 or Lambert's curve is applied on top of the solve,
    or if the ground is given to every azimuth term.
    """
    model = make_physical_model(K=2, n_nu=4, n_layers=3, directions=4)
    model = eqx.tree_at(
        lambda m: (
            *(s.rayleigh_xs for s in m.opacities),
            m.bulk.rayleigh_xs,
            *(g.profile.log_mmr for g in m.atmosphere.species),
        ),
        model,
        replace=(*[jnp.zeros(4)] * 6, *[jnp.full((2,), -300.0)] * 5),
    )
    model = eqx.tree_at(
        lambda m: m.atmosphere.clouds.log_opt_depth, model, jnp.full((2,), -300.0)
    )
    if cached:
        PrecomputedPhysicalModel.from_physical_model(model).save(tmp_path / "a.npz")
        model = PrecomputedPhysicalModel.load(tmp_path / "a.npz")
        assert model.directions == 4
    phase = jnp.array([[0.0, 1.0, 2.2], [0.4, 1.6, jnp.pi]])
    dist, radius = jnp.full((2, 3), 1.3), jnp.array([1.0, 2.0])
    wavelengths = jnp.array([500.0, 800.0])
    got = model.contrast_cube(phase, dist, wavelengths, radius)
    ball = LambertianPhysicalModel(Ag=jnp.full((2,), 2.0 / 3.0 * 0.3))
    want = ball.contrast(phase, dist, wavelengths[0], radius)
    np.testing.assert_allclose(got[0], want, rtol=1e-9, atol=1e-22)
    np.testing.assert_allclose(got[1], want, rtol=1e-9, atol=1e-22)
    one = model.contrast(phase, dist, wavelengths[1], radius)
    np.testing.assert_allclose(one, got[1], rtol=1e-12)


@pytest.mark.float64_only(reason="the solve with directions refuses float32")
def test_directions_change_color_with_phase_and_give_slopes():
    """A cloudy atmosphere changes color with phase, and abundances have slopes."""
    model = make_physical_model(K=1, n_nu=6, n_layers=4, directions=3)
    model = eqx.tree_at(
        lambda m: (
            m.atmosphere.clouds.log_pressure_bar,
            m.atmosphere.clouds.log_opt_depth,
        ),
        model,
        replace=(jnp.array([-0.3]), jnp.array([0.7])),
    )
    model = eqx.tree_at(
        lambda m: m.atmosphere.surface.spectrum, model, jnp.linspace(1.0, 0.2, 6)
    )
    phase = jnp.array([[0.5, 2.0]])
    dist, radius = jnp.ones((1, 2)), jnp.ones(1)
    wavelengths = jnp.array([420.0, 900.0])

    @jax.jit
    def cube(model):
        return model.contrast_cube(phase, dist, wavelengths, radius)

    color = cube(model)[0, 0] / cube(model)[1, 0]
    assert not np.isclose(color[0], color[1], rtol=1e-2)
    with pytest.raises(ValueError, match="depends on the angles"):
        model.reflectivity()

    def total(log_albedo):
        moved = eqx.tree_at(
            lambda m: m.atmosphere.surface.log_albedo, model, log_albedo
        )
        return cube(moved).sum()

    at = model.atmosphere.surface.log_albedo
    step = 1e-5
    np.testing.assert_allclose(
        jax.grad(total)(at)[0],
        (total(at + step) - total(at - step)) / (2 * step),
        rtol=1e-6,
    )
    slopes = eqx.filter_grad(lambda m: cube(m).sum())(model)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(slopes))


@pytest.mark.parametrize("directions", ["angles", 1, 6.0])
def test_directions_is_a_number_or_column(directions):
    """Anything but ``"column"`` or an int of at least 2 is refused."""
    with pytest.raises(ValueError, match="directions must be"):
        make_physical_model(K=1, directions=directions)


class _Lines:
    """Stands in for ``MdbHitran``: no line list, a molar mass."""

    engine = "vaex"
    molmass = 18.0

    def __init__(self, *args, **kwargs):
        self.df = type("Frame", (), {"close": lambda self: None})()

    def activate(self, frame):
        """Nothing to extract."""


class _Premodit:
    """Stands in for ``OpaPremodit``: a flat cross-section that grows with T."""

    def __init__(self, *, mdb, nu_grid, auto_trange):
        self.n_nu = len(nu_grid)

    def xsmatrix(self, Tarr, pressure):
        return 1.0e-24 * (Tarr / 300.0)[:, None] * jnp.ones(self.n_nu)


def _spectra(models):
    """What the two models of a file make, compiled, so engines are made inside."""
    reflected, emitted = models
    waves = jnp.linspace(610.0, 690.0, 7)
    half_pi, au = jnp.full((1, 1), jnp.pi / 2), jnp.ones((1, 1))
    return (
        eqx.filter_jit(reflected.contrast_cube)(half_pi, au, waves, jnp.ones(1)),
        eqx.filter_jit(emitted.flux_density_jy)(waves, jnp.ones(1), 10.0),
    )


_MODELS_OF_A_FILE = """
import sys
sys.path.insert(0, sys.argv[1])
import jax
jax.config.update("jax_enable_x64", True)
from hwoutils.files import load, save
import skyscapes.physical_model.exojax.components.species as species_pm
import test_physical_model_exojax as t

species_pm.MdbHitran, species_pm.OpaPremodit = t._Lines, t._Premodit
models = load(sys.argv[2])
spectra = t._spectra(models)
save(sys.argv[3], (models, spectra))
"""


@pytest.mark.filterwarnings("ignore:R_grid=:UserWarning")
def test_a_file_holds_the_exojax_models(tmp_path, monkeypatch):
    """Both models come back in another process and make the same spectra."""
    monkeypatch.setattr(species_pm, "MdbHitran", _Lines)
    monkeypatch.setattr(species_pm, "OpaPremodit", _Premodit)
    # The O3 table is in the cache already, so nothing is fetched.
    (tmp_path / "psg_o3_xs.txt").write_text(
        "#TEMP: 200 300\n0.55 1e-22 2e-22\n0.75 3e-22 4e-22\n"
    )
    setup = {"low_nm": 600.0, "high_nm": 700.0, "databases_dir": str(tmp_path)}
    air = Atmosphere(
        species={"H2O": jnp.array([-3.0]), "O3": jnp.array([-6.0])},
        tp_profile=PowerLawTPProfile(
            T_eq_K=jnp.array([288.0]), T_alpha=jnp.array([0.07])
        ),
        surface=FlatSurface(log_albedo=jnp.array([-0.5])),
        log_gravity_cgs=jnp.array([2.99]),
    )
    engines = build_exojax_engines(
        molecules=("H2O", "O3"), n_wavenumbers=200, n_layers=5, **setup
    )
    models = (
        ExoJaxPhysicalModel.from_engines(engines, air, directions="column"),
        ExoJaxEmissionModel.from_default_setup(
            air, n_wavenumbers=200, n_layers=5, **setup
        ),
    )
    save(tmp_path / "models", models)
    args = (Path(__file__).parent, tmp_path / "models", tmp_path / "back")
    subprocess.run(
        [sys.executable, "-c", _MODELS_OF_A_FILE, *args], check=True, timeout=300
    )
    back, spectra = load(tmp_path / "back")
    assert difference(models, back) is None
    assert difference(_spectra(models), spectra) is None
    assert all(jnp.all(jnp.isfinite(s)) and jnp.any(s > 0) for s in spectra)


def test_lossless_column_over_black_ground():
    """Fails if the conservative limit divides by zero.

    For unit isotropic scattering depth the net flux is constant.
    The two hemispheric fluxes each drop by that net flux across
    the slab, so equal shares emerge above and below. Allow 16
    roundings per layer for the four additions.
    """
    rt = build_exojax_engines(molecules=(), bulk_gas=None, n_layers=4, n_wavenumbers=8)[
        "rt_engine"
    ]
    air = jnp.ones((4, 8))

    def reflected(tau):
        return rt.run(air * tau / 4, air, 0 * air, jnp.zeros(8), jnp.ones(8))[0]

    value, slope = jax.value_and_grad(reflected)(1.0)
    np.testing.assert_array_max_ulp(
        np.asarray([value, slope]), np.asarray([0.5, 0.25], dtype=value.dtype), 64
    )
