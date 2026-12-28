"""Tests for PrecomputedPhysicalModel and from_default_setup_cached.

Uses the fake engines from test_physical_model_exojax so the spectrum
is deterministic without triggering real ExoJAX downloads.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.conversions import nm_to_wavenumber_cm, wavenumber_cm_to_nm
from hwoutils.leaves import canonical
from hwoutils.testing import ulps

from skyscapes.physical_model import (
    PrecomputedPhysicalModel,
)
from skyscapes.physical_model.lambertian import reflected_contrast

from .test_physical_model_exojax import make_physical_model


def test_precomputed_spectrum_matches_source_at_grid_wavelengths():
    """At a wavelength on the cached grid the spectrum matches source closely.

    Interpolation between grid points loses some precision; we
    test on wavelengths sampled from the grid itself to keep the
    interpolation lossless.
    """
    K = 1
    model = make_physical_model(K=K)
    cached = PrecomputedPhysicalModel.from_physical_model(model)

    # Sample a wavelength on the grid (no interp error).
    nu_mid = model.nu_grid.values[model.n_nu // 2]
    wl_nm = jnp.array(1.0e7 / float(nu_mid))

    phase = jnp.full((K, 1), 0.5)
    dist = jnp.full((K, 1), 1.0)
    Rp = jnp.ones(K)
    out_model = model.contrast(phase, dist, wl_nm, Rp)
    out_cached = cached.contrast(phase, dist, wl_nm, Rp)
    assert jnp.allclose(out_model, out_cached, rtol=1.0e-5, atol=0)


def test_save_load_roundtrip_preserves_values(tmp_path):
    """``save`` then ``load`` yields the same spectrum."""
    K = 2
    model = make_physical_model(K=K)
    cached = PrecomputedPhysicalModel.from_physical_model(model)
    path = tmp_path / "cached.npz"
    cached.save(path)
    loaded = PrecomputedPhysicalModel.load(path)

    phase = jnp.full((K, 1), 0.5)
    dist = jnp.full((K, 1), 1.0)
    wl = jnp.array(550.0)
    Rp = jnp.ones(K)
    out_orig = cached.contrast(phase, dist, wl, Rp)
    out_loaded = loaded.contrast(phase, dist, wl, Rp)
    assert jnp.allclose(out_orig, out_loaded, rtol=1.0e-7, atol=0)


@pytest.mark.parametrize("version", [1, 9999])
def test_load_rejects_mismatched_cache_format_version(tmp_path, version):
    """A cache of an older or a newer format version raises clearly."""
    import numpy as np

    path = tmp_path / "bad.npz"
    np.savez(
        path,
        cache_format_version=np.asarray(version),
        reflectivity=np.ones((1, 50)),
        nu_grid=np.linspace(1.0e4, 2.5e4, 50),
    )
    with pytest.raises(ValueError, match="format version"):
        PrecomputedPhysicalModel.load(path)


def test_precomputed_jit_stable():
    """JIT-compiling ``contrast`` matches eager output."""
    K = 1
    model = make_physical_model(K=K)
    cached = PrecomputedPhysicalModel.from_physical_model(model)
    phase = jnp.full((K, 1), 0.5)
    dist = jnp.full((K, 1), 1.0)
    wl = jnp.array(550.0)
    Rp = jnp.ones(K)

    f = jax.jit(lambda a: a.contrast(phase, dist, wl, Rp))
    eager = cached.contrast(phase, dist, wl, Rp)
    jitted = f(cached)
    assert jnp.allclose(eager, jitted, rtol=1.0e-6, atol=0)


def test_repr_mentions_precomputed_nature():
    """The repr identifies it as a precomputed (no-RT) physical model."""
    model = make_physical_model(K=2)
    cached = PrecomputedPhysicalModel.from_physical_model(model)
    s = repr(cached)
    assert "PrecomputedPhysicalModel" in s
    assert "K=2" in s
    assert "Wavelength:" in s


def test_cache_key_is_stable_and_input_sensitive():
    """The same kwargs hash to the same key; changing any kwarg flips it."""
    from skyscapes.physical_model.exojax.physical_model import _cache_key

    base_kwargs = {
        "log_mmrs": {"H2O": jnp.full((1,), -2.5)},
        "T_eq_K": jnp.full((1,), 288.0),
        "low_nm": 400.0,
        "n_layers": 100,
    }
    key1 = _cache_key(**base_kwargs)
    key2 = _cache_key(**base_kwargs)
    assert key1 == key2, "same kwargs should hash identically"

    # Flip a scalar config -- key must change.
    modified2 = {**base_kwargs, "n_layers": 50}
    key4 = _cache_key(**modified2)
    assert key4 != key1

    # Flip a dict-of-arrays value -- key must change.
    modified3 = {
        **base_kwargs,
        "log_mmrs": {"H2O": jnp.full((1,), -3.0)},
    }
    key5 = _cache_key(**modified3)
    assert key5 != key1

    # The place of a value counts, not only the order of the values.
    assert _cache_key(x=((1, 2), 3)) != _cache_key(x=(1, (2, 3)))


def test_cache_key_handles_eqx_modules():
    """Passing an AbstractMmrProfile (eqx.Module) is hashable."""
    from skyscapes.physical_model.exojax.components import (
        ConstantMmr,
        StratosphericPeakMmr,
    )
    from skyscapes.physical_model.exojax.physical_model import _cache_key

    profile_const = ConstantMmr(log_mmr=jnp.full((1,), -2.5))
    profile_peak = StratosphericPeakMmr(
        log_peak_mmr=jnp.full((1,), -5.0),
        log_peak_pressure_bar=jnp.full((1,), -2.0),
        log_sigma_decades=jnp.full((1,), 0.5),
    )
    k_const = _cache_key(log_mmrs={"O3": profile_const})
    k_peak = _cache_key(log_mmrs={"O3": profile_peak})
    assert k_const != k_peak, "different profile types should hash differently"


def test_cached_setup_roundtrip_using_fake_engines(tmp_path, monkeypatch):
    """``from_default_setup_cached`` round-trips: build -> save -> load.

    Uses the fake engines from test_physical_model_exojax by monkey-patching
    ``build_exojax_engines`` to return them, so we don't actually
    invoke ExoJAX. Verifies that the second call (cache hit) returns
    the same PrecomputedPhysicalModel as the first (cache miss).
    """
    import skyscapes.physical_model.exojax.physical_model as exojax_pm_mod
    from skyscapes.physical_model import ExoJaxPhysicalModel
    from skyscapes.physical_model.exojax import (
        Atmosphere,
        FlatSurface,
        PowerLawTPProfile,
    )

    K = 1
    model = make_physical_model(K=K)
    built_resolutions = []

    # Monkey-patch build_exojax_engines to skip ExoJAX entirely.
    directories = []

    def fake_build(*, molecules, resolving_power=None, databases_dir=None, **_):
        built_resolutions.append(resolving_power)
        directories.append(databases_dir)
        species_prebuilt = {
            s.name: {
                "molmass": s.molmass,
                "opa": s.opa,
                "rayleigh_xs": s.rayleigh_xs,
            }
            for s in model.opacities
        }
        bulk_prebuilt = {
            "name": model.bulk.name,
            "molmass": model.bulk.molmass,
            "rayleigh_xs": model.bulk.rayleigh_xs,
        }
        return {
            "rt_engine": model.rt_engine,
            "nu_grid": model.nu_grid,
            "n_nu": model.n_nu,
            "species_prebuilt": species_prebuilt,
            "bulk_prebuilt": bulk_prebuilt,
        }

    monkeypatch.setattr(exojax_pm_mod, "build_exojax_engines", fake_build)

    kwargs = dict(
        atmosphere=Atmosphere(
            species={"H2O": jnp.full((K,), -3.0)},
            tp_profile=PowerLawTPProfile(
                T_eq_K=jnp.full((K,), 288.0), T_alpha=jnp.full((K,), 0.07)
            ),
            surface=FlatSurface(log_albedo=jnp.full((K,), jnp.log10(0.3))),
            log_gravity_cgs=jnp.full((K,), jnp.log10(981.0)),
        ),
        directions="column",
        low_nm=400.0,
        high_nm=1000.0,
        n_layers=20,
        cache_dir=tmp_path,
    )

    # First call: cache miss, builds + saves.
    cached_a = ExoJaxPhysicalModel.from_default_setup_cached(**kwargs)
    assert isinstance(cached_a, PrecomputedPhysicalModel)
    files = list(tmp_path.glob("*.npz"))
    assert len(files) == 1, "cache file should be written on miss"

    # Second call: cache hit, loads same file.
    cached_b = ExoJaxPhysicalModel.from_default_setup_cached(**kwargs)
    assert built_resolutions == [6.0e5], "a cache hit must reuse the default grid"
    assert isinstance(cached_b, PrecomputedPhysicalModel)
    files_after = list(tmp_path.glob("*.npz"))
    assert len(files_after) == 1, "cache hit should not write a new file"

    ExoJaxPhysicalModel.from_default_setup_cached(**kwargs, resolving_power=3.0e5)
    assert built_resolutions == [6.0e5, 3.0e5]
    assert len(list(tmp_path.glob("*.npz"))) == 2, "resolution must enter the cache key"
    for other in ("other", "other", "third"):
        ExoJaxPhysicalModel.from_default_setup_cached(**kwargs, databases_dir=other)
    assert directories == [None, None, "other", "third"], "one spectrum for each"

    # The two should produce identical spectra at the same wavelength.
    phase = jnp.full((K, 1), 0.5)
    dist = jnp.full((K, 1), 1.0)
    wl = jnp.array(550.0)
    Rp = jnp.ones(K)
    assert jnp.allclose(
        cached_a.contrast(phase, dist, wl, Rp),
        cached_b.contrast(phase, dist, wl, Rp),
        atol=0,
    )


def test_cached_and_live_models_agree_on_contrast_cube():
    """Cached and live models give the same cube for the same reflectivity.

    Fails if the two models diverge in interpolation, albedo conversion or
    contrast. Tolerance: rtol 1e-6 (both run the one shared projection).
    """
    K, T = 2, 3
    model = make_physical_model(K=K)
    cached = PrecomputedPhysicalModel.from_physical_model(model)
    assert cached.reflectivity.shape == model.reflectivity().shape
    phase = jnp.linspace(0.3, 2.0, K * T).reshape(K, T)
    dist = jnp.linspace(0.8, 1.6, K * T).reshape(K, T)
    wls = jnp.linspace(450.0, 900.0, 5)
    Rp = jnp.array([1.0, 1.4])
    live = model.contrast_cube(phase, dist, wls, Rp)
    assert jnp.allclose(
        live, cached.contrast_cube(phase, dist, wls, Rp), rtol=1.0e-6, atol=0
    )


def test_a_spectrum_in_32_bits_is_read_at_the_same_places():
    """Fails if 32 bits read another place between two knots.

    Truth: a reflectivity that grows evenly with the wavenumber, read in 64 bits.
    """
    knots = np.linspace(1.0e4, 2.0e4, 6)
    model = PrecomputedPhysicalModel(jnp.linspace(0.1, 0.9, 6)[None], knots, 6)
    at = 1.0e7 / jnp.array([1.0e4, 1.13e4, 1.57e4, 1.99e4])
    args = jnp.full((1, 1), 0.5), jnp.ones((1, 1)), at, jnp.ones(1)
    wide = model.contrast_cube(*args)
    narrow, args = canonical((model, args), precision="float32")
    np.testing.assert_allclose(narrow.contrast_cube(*args), wide, rtol=1e-5)
    np.testing.assert_allclose(wide[:, 0, 0] / wide[0, 0, 0], [1, 2.04, 5.56, 8.92])


@pytest.mark.parametrize("which", ["cached", "live"])
def test_scalar_contrast_is_the_cube_entry(which):
    """``contrast`` at one wavelength equals the matching ``contrast_cube`` entry."""
    K, T = 2, 3
    model = make_physical_model(K=K)
    if which == "cached":
        model = PrecomputedPhysicalModel.from_physical_model(model)
    phase = jnp.linspace(0.3, 2.0, K * T).reshape(K, T)
    dist = jnp.linspace(0.8, 1.6, K * T).reshape(K, T)
    wls = jnp.array([500.0, 640.0, 780.0])
    Rp = jnp.array([1.0, 1.4])
    cube = model.contrast_cube(phase, dist, wls, Rp)
    for i, wl in enumerate(wls):
        single = model.contrast(phase, dist, wl, Rp)
        assert single.shape == (K, T)
        assert jnp.allclose(single, cube[i], rtol=1.0e-6, atol=0)


def test_project_reflected_lambert_sphere_anchor():
    """A Lambert sphere at quadrature, 1 Rearth and 1 AU has a known contrast.

    R = 1.5 gives geometric albedo 2/3 * 1.5 = 1; Lambert phase at pi/2 is
    1/pi; so contrast = (R_earth / AU)^2 / pi, built here from the IAU values.
    """
    from skyscapes.physical_model.lambertian import project_reflected

    nu = jnp.linspace(1.0e4, 2.5e4, 20)
    out = project_reflected(
        jnp.full((1, 20), 1.5),
        nu,
        phase_angle_rad=jnp.full((1, 1), jnp.pi / 2),
        star_planet_distance_AU=jnp.ones((1, 1)),
        wavelength_nm=jnp.array([600.0]),
        radius_Rearth=jnp.ones(1),
    )
    expected = (6.3781e6 / 1.495978707e11) ** 2 / jnp.pi
    assert out.shape == (1, 1, 1)
    assert jnp.allclose(out[0, 0, 0], expected, rtol=1.0e-5, atol=0)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("repeated", [False, True])
def test_a_read_between_close_knots_follows_the_line(repeated, jit):
    """Fails if knots 6e-7 apart in relative terms are merged or misplaced.

    Truth: linear interpolation by hand halfway between the two close knots, or
    the shared value at a repeated knot. Eight roundings cover the
    interpolation and the contrast scaling.
    """
    phase, distance, radius = jnp.array([[0.7]]), jnp.array([[1.2]]), jnp.array([1.0])
    values = np.array([0.2, 0.5, 0.8])
    if repeated:
        knots = np.array([17000.0001, 17000.0001, 18000.0002])
        wave, albedo = float(wavenumber_cm_to_nm(knots[0])), values[1]
    else:
        knots = np.array([17857.142, 17857.152, 18868.0])
        wave = float(wavenumber_cm_to_nm((knots[0] + knots[1]) / 2))
        share = (nm_to_wavenumber_cm(wave) - knots[0]) / (knots[1] - knots[0])
        albedo = values[0] + share * (values[1] - values[0])
    model = PrecomputedPhysicalModel(jnp.asarray(values)[None], knots, len(knots))
    read = eqx.filter_jit(type(model).contrast) if jit else type(model).contrast
    expected = reflected_contrast(phase, distance, float(albedo) * 2 / 3, radius)
    np.testing.assert_allclose(
        read(model, phase, distance, wave, radius),
        expected,
        rtol=float(ulps(8, 1.0)),
        atol=0,
    )


@pytest.mark.parametrize(
    "directions",
    [
        "column",
        pytest.param(
            4,
            marks=pytest.mark.float64_only(
                reason="the solve with directions refuses float32"
            ),
        ),
    ],
)
def test_a_computed_spectrum_is_points_by_either_route(directions):
    """Fails if one route of a computed atmosphere is not read as points.

    Truth: halfway in wavenumber between two grid points the contrast is the mean
    of the contrasts at the two, live and cached. Sixty-four roundings cover two
    solves of one program and the interpolation.
    """
    model = make_physical_model(K=1, n_nu=4, n_layers=3, directions=directions)
    # A surface that brightens along the grid, so that the two ends differ.
    model = eqx.tree_at(
        lambda m: m.atmosphere.surface.spectrum, model, jnp.linspace(0.2, 1.0, 4)
    )
    nu = model.nu_grid.values
    wave = wavenumber_cm_to_nm(np.array([nu[1], (nu[1] + nu[2]) / 2, nu[2]]))
    phase, distance, radius = jnp.full((1, 1), 0.7), jnp.ones((1, 1)), jnp.ones(1)
    for source in (model, PrecomputedPhysicalModel.from_physical_model(model)):
        assert source.held == "linear"
        assert source.spectral_degree == 1
        low, middle, high = source.contrast_cube(phase, distance, wave, radius)
        np.testing.assert_allclose(
            middle, (low + high) / 2, rtol=float(ulps(64, 1.0)), atol=0
        )
        assert np.all(np.abs(high - low) > 0)
        # Beside the grid a straight line would go on to negative light.
        beside = wavenumber_cm_to_nm(np.array([0.9 * nu[0], nu[1]]))
        compiled = eqx.filter_jit(
            lambda nm, source=source: source.contrast_cube(phase, distance, nm, radius)
        )
        refusals = ValueError, eqx.EquinoxRuntimeError
        for asked in (beside, jnp.asarray(beside), float(beside[0])):
            nm = asked if np.ndim(asked) else [asked]
            for read in (
                compiled,
                lambda nm: source.contrast_cube(  # noqa: B023
                    phase, distance, nm, radius
                ),
            ):
                with pytest.raises(refusals, match="cannot extrapolate"):
                    jax.block_until_ready(read(nm))


def test_a_scalar_read_accepts_one_wavelength_only():
    """Accept a singleton array and refuse a multi-wavelength scalar read."""
    phase, distance = jnp.array([[0.7, 1.3]]), jnp.array([[1.1, 1.2]])
    wave, radius = jnp.asarray(900.0), jnp.array([1.1])
    model = PrecomputedPhysicalModel(jnp.array([[0.2, 0.5]]), [8000.0, 14000.0], 2)
    np.testing.assert_array_equal(
        model.contrast(phase, distance, wave.reshape(1, 1), radius),
        model.contrast(phase, distance, wave, radius),
    )
    with pytest.raises(TypeError, match="single wavelength"):
        model.contrast(phase, distance, jnp.stack((wave, wave)), radius)


def test_a_falling_grid_is_refused():
    """Fails if a table in ascending wavelength is read as if it ascended in wavenumber.

    The search for a cell needs an ascending grid. On these three points it gave the
    dark end where the spectrum is brightest.
    """
    nu = np.array([20000.0, 15000.0, 10000.0])
    with pytest.raises(ValueError, match="ascending wavenumber"):
        PrecomputedPhysicalModel(jnp.array([[0.0, 0.9, 0.0]]), nu, 3)
