"""Absorption by colliding pairs, in thermal and in reflected light.

The tables are made up. What HITRAN holds is read only from a local copy.
"""

from pathlib import Path
from unittest.mock import patch

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps

from skyscapes.physical_model.exojax import (
    Atmosphere,
    ConstantMmr,
    ExoJaxEmissionModel,
    ExoJaxPhysicalModel,
    FlatSurface,
    Gas,
    PolynomialTPProfile,
    StratosphericPeakMmr,
    build_exojax_emission_engines,
    build_exojax_engines,
    emission,
)
from skyscapes.physical_model.exojax.cia import load_cia

FILES = {
    "N2-N2": "N2-N2_2021.cia",
    "O2-O2": "O2-O2_2024.cia",
    "O2-N2": "O2-N2_2024.cia",
    "CO2-CO2": "CO2-CO2_2024.cia",
    "N2-H2O": "N2-H2O_2018.cia",
    "H2-H2": "H2-H2_2011.cia",
    "H2-He": "H2-He_2011.cia",
}
CACHE = Path.home() / ".cache" / "skyscapes" / "cia"


def _write_cia(path, pair, blocks):
    with path.open("w") as stream:
        for temperature, nu, coefficients in blocks:
            stream.write(f"{pair:>20} {nu[0]} {nu[-1]} {len(nu)} {temperature} 0 0\n")
            for x, y in zip(nu, coefficients, strict=True):
                stream.write(f"{x} {y} 0\n")  # optional uncertainty column


def _air(species=(), coefficients=((250.0,),), **kwargs):
    """A black ground at 300 K under the gases given as (name, profile)."""
    planets = len(coefficients)
    kwargs = {"mean_molecular_weight": 28.97} | kwargs
    return Atmosphere(
        species=tuple(Gas(name, profile) for name, profile in species),
        tp_profile=PolynomialTPProfile(coefficients=jnp.asarray(coefficients)),
        surface=FlatSurface(log_albedo=jnp.full(planets, -jnp.inf)),
        log_gravity_cgs=jnp.full(planets, 3.0),
        **kwargs,
    )


def _engines(engines, species=()):
    """The engines with a lineless opacity of 32 g/mol for each gas."""
    one = {"molmass": 32.0, "opa": None, "rayleigh_xs": jnp.zeros(engines["n_nu"])}
    return dict(engines, species_prebuilt={name: one for name, _ in species})


def _model(engines, species=(), **kwargs):
    air = _air(species, surface_temperature_K=jnp.array([300.0]), **kwargs)
    return ExoJaxEmissionModel.from_engines(_engines(engines, species), air)


def test_empty_cia_is_bitwise_identical(tmp_path):
    """Explicitly disabling CIA preserves the existing nonisothermal output."""
    kwargs = dict(molecules=(), n_wavenumbers=20, n_layers=3)
    original = _model(build_exojax_emission_engines(**kwargs)).emergent_flux()
    explicit = _model(
        build_exojax_emission_engines(**kwargs, cia_pairs=(), cia_dir=tmp_path)
    ).emergent_flux()
    np.testing.assert_array_equal(original, explicit)


@pytest.mark.parametrize(
    "molecules",
    [
        pytest.param((), id="continuum"),
        pytest.param(
            ("O2",),
            id="with-lines",
        ),
    ],
)
def test_missing_cia_names_expected_path(tmp_path, molecules):
    """Missing CIA fails locally before any line-list loading can download."""
    with (
        patch(
            "skyscapes.physical_model.exojax.components.species.MdbHitran",
            side_effect=AssertionError("opened HITRAN before checking CIA"),
        ) as reader,
        pytest.raises(FileNotFoundError) as exc,
    ):
        build_exojax_emission_engines(
            molecules=molecules,
            cia_pairs=("O2-O2",),
            cia_dir=tmp_path,
            databases_dir=str(tmp_path),
            n_wavenumbers=400,
        )
    reader.assert_not_called()
    assert str(tmp_path / FILES["O2-O2"]) in str(exc.value)
    assert "https://hitran.org/cia/" in str(exc.value)


def test_cia_variable_grids_temperatures_and_spectral_gaps(tmp_path):
    """Disjoint bands stay zero, and the coefficient is linear in temperature.

    Floating-point bound: one conversion, two linear interpolations (four
    operations each) and one band sum, in nm^5 per molecule pair.
    """
    _write_cia(
        tmp_path / FILES["N2-N2"],
        "N2-N2",
        [
            (300, [100, 200, 300], [2e-44, 4e-44, 6e-44]),
            (200, [100, 300], [1e-44, 3e-44]),
            (200, [500, 600], [8e-44, 8e-44]),
            (200, [800, 900], [-1e-44, 2e-44]),  # noise, and air absorbs or does not
        ],
    )
    at = np.array([50, 100, 200, 300, 400, 550, 700, 800, 900])
    cia = load_cia("N2-N2", tmp_path, at)
    for pair, nu, message in (
        ("O2-O2", [100, 200, 300], "header"),
        ("O2-N2", [100, 300, 200], "data block"),
    ):
        _write_cia(tmp_path / FILES["O2-N2"], pair, [(300, nu, [1e-44] * 3)])
        with pytest.raises(ValueError, match=message):
            load_cia("O2-N2", tmp_path, np.array([150.0]))
    temperatures = jnp.array([250.0])
    actual = cia.coefficient_matrix_nm5(temperatures)[0]
    rtol = float(ulps(10, 1.0))
    np.testing.assert_allclose(
        actual, [0, 1.5e-9, 3e-9, 4.5e-9, 0, 8e-9, 0, 0, 2e-9], rtol=rtol, atol=0
    )
    np.testing.assert_allclose(
        eqx.filter_jit(lambda c: c.coefficient_matrix_nm5(jnp.array([250.0])))(cia)[0],
        actual,
        rtol=rtol,
        atol=0,
    )


@pytest.fixture
def constant_engines(tmp_path):
    """A uniform cm^5 continuum with two temperature samples."""
    _write_cia(
        tmp_path / FILES["O2-N2"],
        "O2-N2",
        [
            (200, [500, 3000], [1e-45, 1e-45]),
            (300, [500, 3000], [3e-45, 3e-45]),
        ],
    )
    return build_exojax_emission_engines(
        molecules=(),
        n_wavenumbers=20,
        n_layers=3,
        cia_pairs=("O2-N2",),
        cia_dir=tmp_path,
    )


def test_cia_uses_profile_vmr_and_hydrostatic_column(constant_engines):
    """Independent cgs normalization catches MMR/VMR or pressure-unit errors.

    The reference allows 3e-8 for the ExoJAX atomic mass and 20 roundings
    across density, scale height, pressure widths, VMRs and interpolation.
    The flux has three layers and four rays. Its Planck exponent is below
    18, allowing 4 * 18 roundings for the exponent and 20 for the source,
    transmissions, and ray sums when comparing eager and fused evaluation.
    """
    species = (("O2", ConstantMmr(jnp.array([np.log10(0.2 * 32.0 / 28.97)]))),)
    model = _model(constant_engines, species=species, cia_vmr={"N2": 0.78})
    actual = model._pair_depth(0, model.cia)
    pressure = np.asarray(model.rt_engine.pressure)
    width = np.asarray(model.rt_engine.dParr)
    n = pressure * 1e6 / (1.380649e-16 * 250)
    dz = 1.380649e-16 * 250 / (28.97 * 1.66053906660e-24 * 1e3) * width / pressure
    expected = 2e-45 * (0.2 * n) * (0.78 * n) * dz
    np.testing.assert_allclose(
        actual,
        np.broadcast_to(expected[:, None], actual.shape),
        rtol=3e-8 + float(ulps(20, 1.0)),
    )
    np.testing.assert_allclose(
        eqx.filter_jit(lambda m: m.emergent_flux())(model),
        model.emergent_flux(),
        rtol=float(ulps(4 * 18 + 20, 1.0)),
    )

    def flux(vmr):
        changed = eqx.tree_at(lambda m: m.atmosphere.cia_vmr["N2"], model, vmr)
        return jnp.mean(changed.emergent_flux())

    assert np.isfinite(jax.grad(flux)(jnp.array(0.78)))
    assert jax.grad(flux)(jnp.array(0.78)) < 0
    assert np.isfinite(jax.grad(flux)(jnp.array(0.0)))


def test_cia_is_read_piece_by_piece(tmp_path, monkeypatch):
    """A band over a part of the range and a pair with none, in one piece and in five.

    Fails if a piece reads the columns of another one, or if a pair without a band here
    takes the length of the whole grid.
    """
    blocks = [(200, [1000, 1500], [1e-45, 9e-45])]
    _write_cia(tmp_path / FILES["O2-N2"], "O2-N2", blocks)
    _write_cia(tmp_path / FILES["O2-O2"], "O2-O2", [(200, [5000, 6000], [1e-45] * 2)])

    def flux():
        engines = build_exojax_emission_engines(
            molecules=(),
            n_wavenumbers=48,
            n_layers=3,
            cia_pairs=("O2-N2", "O2-O2"),
            cia_dir=tmp_path,
        )
        return _model(engines, cia_vmr={"N2": 0.78, "O2": 0.21}).emergent_flux()

    whole = flux()
    monkeypatch.setattr(emission, "_PIECE", 10)
    np.testing.assert_allclose(flux(), whole, rtol=1e-13)


def test_missing_partner_is_explicit(constant_engines):
    """An unspecified filler must not silently remove an enabled continuum."""
    with pytest.raises(ValueError, match="cia_vmr"):
        _model(constant_engines, cia_vmr={"N2": 0.78})


@pytest.mark.parametrize("pair", FILES)
@pytest.mark.slow
def test_cached_cia_matches_tabulated_point(pair):
    """A direct file sample is reproduced at its temperature and frequency."""
    path = CACHE / FILES[pair]
    if not path.exists():
        pytest.skip(f"data-absent: {path}")
    with path.open() as stream:
        header = stream.readline().split()
        rows = np.array(
            [
                list(map(float, stream.readline().split()[:2]))
                for _ in range(int(header[3]))
            ]
        )
    index = np.argmax(rows[:, 1])
    nu, expected = rows[index]
    cia = load_cia(pair, CACHE, np.array([nu]))
    actual = cia.coefficient_matrix_nm5(jnp.array([float(header[4])]))[0, 0]
    np.testing.assert_allclose(actual, expected * 1e35, rtol=1e-6, atol=0)


def test_cia_profiles_follow_planet_and_layer(constant_engines):
    """CIA uses each planet's varying profile, even with a conflicting constant.

    Floating-point bound: the optical-depth ratio has at most 20 products,
    divisions and profile operations. The Gaussian shape's log pressure
    contributes up to 2 * |log10(P)+1| / sigma^2 conditioned roundings.
    """
    profile = StratosphericPeakMmr(
        log_peak_mmr=jnp.array([-1.0, -2.0]),
        log_peak_pressure_bar=jnp.array([-1.0, -1.0]),
        log_sigma_decades=jnp.array([0.5, 0.5]),
    )
    species = (("O2", profile),)
    model = ExoJaxEmissionModel.from_engines(
        _engines(constant_engines, species),
        _air(species, ((250.0,), (250.0,)), cia_vmr={"N2": 0.78, "O2": 0.0}),
    )
    tau0 = model._pair_depth(0, model.cia)
    tau1 = model._pair_depth(1, model.cia)
    np.testing.assert_allclose(tau1, 0.1 * tau0, rtol=float(ulps(20, 1.0)))
    pressure = np.asarray(model.rt_engine.pressure)
    reduced = np.asarray(tau0[:, 0]) / (pressure * model.rt_engine.dParr)
    shape = np.exp(-0.5 * ((np.log10(pressure) + 1) / 0.5) ** 2)
    condition = 2 * np.max(np.abs(np.log10(pressure) + 1)) / 0.5**2
    np.testing.assert_allclose(
        reduced / reduced[-1],
        shape / shape[-1],
        rtol=float(ulps(20 + int(np.ceil(condition)), 1.0)),
    )


def test_cia_constructs_under_jit_and_temperature_gradient(constant_engines):
    """Temperature interpolation remains live during traced construction."""

    def construct(temperature):
        model = _model(constant_engines, cia_vmr={"N2": 0.78, "O2": 0.21})
        model = eqx.tree_at(
            lambda m: m.atmosphere.tp_profile.coefficients,
            model,
            temperature.reshape(1, 1),
        )
        return jnp.mean(model.emergent_flux())

    temperature = jnp.array(250.0)
    np.testing.assert_allclose(
        jax.jit(construct)(temperature), construct(temperature), rtol=1e-12
    )
    step = 1e-2
    expected = (construct(temperature + step) - construct(temperature - step)) / (
        2 * step
    )
    np.testing.assert_allclose(jax.grad(construct)(temperature), expected, rtol=1e-6)


def test_adjacent_cia_bands_with_overlapping_edges_keep_both(tmp_path):
    """Both bands contribute in the overlap.

    Three roundings cover coefficient conversion, storage and addition.
    """
    _write_cia(
        tmp_path / FILES["O2-O2"],
        "O2-O2",
        [
            (200, [100, 200, 300], [1e-44, 1e-44, 1e-44]),
            (200, [290, 400, 500], [2e-44, 2e-44, 2e-44]),
        ],
    )
    cia = load_cia("O2-O2", tmp_path, np.array([150, 295, 450]))
    np.testing.assert_allclose(
        cia.coefficient_matrix_nm5(jnp.array([200.0]))[0],
        [1e-9, 3e-9, 2e-9],
        rtol=float(ulps(3, 1.0)),
        atol=0,
    )


def test_repeated_temperature_only_replaces_covered_frequencies(tmp_path):
    """A later alternate measurement cannot delete an uncovered band wing.

    Two roundings cover the conversion to nm^5 and table storage.
    """
    _write_cia(
        tmp_path / FILES["O2-O2"],
        "O2-O2",
        [
            (200, [100, 200, 300, 400], [1e-44] * 4),
            (200, [200, 300, 400, 500], [2e-44] * 4),
        ],
    )
    cia = load_cia("O2-O2", tmp_path, np.array([150, 250, 450]))
    np.testing.assert_allclose(
        cia.coefficient_matrix_nm5(jnp.array([200.0]))[0],
        [1e-9, 2e-9, 2e-9],
        rtol=float(ulps(2, 1.0)),
        atol=0,
    )


def test_a_temperature_without_a_measurement_is_read_from_its_neighbors(tmp_path):
    """Sets of one band that cover different ranges, as those of O2-O2 near 577 nm.

    Fails if the set at 250 K, which begins at 200 per cm, reads as zero below that and
    opens a gap in temperature there. Ten roundings cover three interpolations.
    """
    _write_cia(
        tmp_path / FILES["O2-O2"],
        "O2-O2",
        [
            (200, [100, 400], [1e-44, 1e-44]),
            (300, [100, 400], [3e-44, 3e-44]),
            (250, [200, 500], [5e-44, 5e-44]),
        ],
    )
    cia = load_cia("O2-O2", tmp_path, np.array([50, 150, 300, 450]))
    np.testing.assert_allclose(
        cia.coefficient_matrix_nm5(jnp.array([200.0, 250.0, 275.0])),
        [[0, 1e-9, 1e-9, 5e-9], [0, 2e-9, 5e-9, 5e-9], [0, 2.5e-9, 4e-9, 5e-9]],
        rtol=float(ulps(10, 1.0)),
        atol=0,
    )


def test_emission_model_refuses_a_shared_layer_array(constant_engines):
    """Fails if a layer-length array is accepted where a per-planet one is required.

    Truth: a construction check with no tolerance. With two planets and three
    layers, a length-3 profile would be sliced as if its layers were planets;
    scalar-per-planet and (planets, n) profiles are accepted.
    """

    def build(log_mmr):
        species = (("O2", ConstantMmr(log_mmr)),)
        return ExoJaxEmissionModel.from_engines(
            _engines(constant_engines, species),
            _air(species, ((250.0,), (250.0,)), cia_vmr={"N2": 0.78, "O2": 0.0}),
        )

    for ok in (jnp.array(-1.0), jnp.full((2,), -1.0), jnp.full((2, 5), -1.0)):
        build(ok)
    with pytest.raises(ValueError, match="layer count"):
        build(jnp.full((3,), -1.0))


def _oxygen(folder, ground_bar=1.0, **settings):
    """Pure oxygen at 250 K in reflected light, and the record of its air.

    The pair absorbs between 800 and 1000 nm, and nothing else does.
    """
    band = [(t, [10000, 12500], [3e-46, 3e-46]) for t in (200, 300)]
    _write_cia(folder / FILES["O2-O2"], "O2-O2", band)
    engines = build_exojax_engines(
        molecules=(),
        bulk_gas=None,
        low_nm=700.0,
        high_nm=1000.0,
        n_wavenumbers=24,
        pressure_btm_bar=ground_bar,
        cia_dir=folder,
        **settings,
    )
    air = Atmosphere(
        species={"O2": jnp.array([0.0])},
        tp_profile=PolynomialTPProfile(coefficients=jnp.array([[250.0]])),
        surface=FlatSurface(log_albedo=jnp.log10(jnp.array([0.3]))),
        log_gravity_cgs=jnp.array([3.0]),
        bulk=None,
    )
    return _engines(engines, (("O2", None),)), air


def _depth_of_oxygen(ground_bar):
    """Depth of isothermal oxygen: ``k (p / k_B T)^2 H / 2``, in cgs."""
    thermal = 1.380649e-16 * 250.0
    height = thermal / (32.0 * 1.66053906660e-24 * 1e3)
    return 3e-46 * (ground_bar * 1e6 / thermal) ** 2 * height / 2


@pytest.mark.float64_only(reason="the solve with directions is in float64")
def test_pairs_darken_reflected_light_by_the_square_of_the_air(tmp_path):
    """The depth and the light at full phase against both formulas, at 1 and 2 bar.

    Nothing scatters, so the ground is seen through the air twice, and the geometric
    albedo is ``2 A`` times the integral of ``mu^2 exp(-2 depth / mu)``. Fails if the
    depth goes as the density and not its square, if the mean weight is that of dry air,
    or if the band is not in the light. A layer reads the pressure at its middle:
    0.2 percent with 100 layers.
    """
    mu, weight = np.polynomial.legendre.leggauss(200)
    mu, weight = (mu + 1) / 2, weight / 2
    for ground_bar in (1.0, 2.0):
        engines, air = _oxygen(tmp_path, ground_bar, cia_pairs=("O2-O2",))
        model = ExoJaxPhysicalModel.from_engines(engines, air, directions=8)
        depth = _depth_of_oxygen(ground_bar)
        total = np.asarray(model._pair_depth(0, model.cia)).sum(axis=0)
        nu = np.asarray(model.nu_grid)
        np.testing.assert_allclose(total[nu < 12400], depth, rtol=3e-3)
        assert np.all(total[nu > 12600] == 0)
        light = model.contrast_cube(
            jnp.zeros((1, 1)), jnp.ones((1, 1)), jnp.array([720.0, 950.0]), jnp.ones(1)
        )[:, 0, 0]
        seen = 3 * np.sum(weight * mu**2 * np.exp(-2 * depth / mu))
        np.testing.assert_allclose(light[1] / light[0], seen, rtol=3e-3)
        assert 0.3 < seen < 0.95


@pytest.mark.float64_only(reason="central differences")
def test_thermal_and_reflected_light_read_one_depth(tmp_path):
    """One record of air on one grid gives both models the same depth, to rounding.

    The slope with the share of oxygen, whose rest is nitrogen, agrees with differences.
    Fails if the two models weigh the air or its partners apart.
    """
    _write_cia(
        tmp_path / FILES["O2-N2"], "O2-N2", [(250, [9000, 13000], [1e-45, 3e-45])]
    )
    _oxygen(tmp_path)
    grid = dict(
        molecules=(),
        low_nm=800.0,
        high_nm=1000.0,
        n_wavenumbers=12,
        n_layers=10,
        pressure_top_bar=1e-4,
        cia_pairs=("O2-N2", "O2-O2"),
        cia_dir=tmp_path,
    )
    species = (("O2", ConstantMmr(jnp.array([-0.6]))),)
    air = _air(species, mean_molecular_weight=None)
    thermal = ExoJaxEmissionModel.from_engines(
        _engines(build_exojax_emission_engines(**grid), species), air
    )
    reflected = ExoJaxPhysicalModel.from_engines(
        _engines(build_exojax_engines(**grid), species), air, directions="column"
    )
    both = [model._pair_depth(0, model.cia) for model in (thermal, reflected)]
    np.testing.assert_allclose(*both, rtol=1e-13)
    assert np.all(both[0] > 0)

    def light(log_mmr):
        air = _air((("O2", ConstantMmr(log_mmr)),), mean_molecular_weight=None)
        model = eqx.tree_at(lambda m: m.atmosphere, reflected, air)
        return jnp.sum(model._pair_depth(0, model.cia))

    at, step = jnp.array([-0.6]), 1e-5
    slope = (light(at + step) - light(at - step)) / (2 * step)
    np.testing.assert_allclose(jax.grad(light)(at)[0], slope, rtol=1e-7)


def test_a_model_names_the_pairs_that_it_lacks(tmp_path):
    """Fails if a pair of the air is missing in silence, or a loaded one is named."""
    engines, air = _oxygen(tmp_path)
    model = ExoJaxPhysicalModel.from_engines(engines, air, directions="column")
    assert model.pairs_left_out() == ("O2-O2",)
    assert "pair O2-O2" in model.left_out()
    assert "angles" in model.left_out()
    assert "O2-O2" in repr(model)
    engines, air = _oxygen(tmp_path, cia_pairs=("O2-O2",))
    model = ExoJaxPhysicalModel.from_engines(engines, air, directions=6)
    assert model.pairs_left_out() == ()
    assert "angles" not in model.left_out()
