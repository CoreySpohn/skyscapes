"""Light a stack of layers over a ground sends out: answers from outside the code.

The solver takes depths, shares, moments of the phase function and the albedo of
the ground, so these tests need no gases and no ExoJAX.
"""

from __future__ import annotations

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.precision import PrecisionError

from skyscapes.physical_model import _layers, lambert_phase, respond
from skyscapes.physical_model._layers import (
    _tanh_over_root,
    respond_evenly,
    respond_spectrum,
)

pytestmark = pytest.mark.float64_only(reason="the solve with directions is float64")

# Moments of (3/4)(1 + cos^2).
RAYLEIGH = np.array([1.0, 0.0, 0.1])


def henyey_greenstein(g, order=128):
    """Moments ``g**l`` of a Henyey-Greenstein function."""
    return g ** np.arange(order)


def padded(*moments):
    """Stack moments of several kinds, shape (order, kinds)."""
    order = max(len(m) for m in moments)
    return jnp.stack([jnp.pad(jnp.asarray(m), (0, order - len(m))) for m in moments], 1)


def one_column(*layers, directions, solver=respond, **options):
    """Solve one column, given without the axis of columns."""
    layers = (jnp.asarray(x)[None] for x in layers)
    return solver(*layers, directions=directions, **options)


@functools.partial(jax.jit, static_argnums=4)
def curve(dtau, share, moments, ground, directions, alpha):
    """The curve of one column as one compiled program."""
    solved = one_column(dtau, share, moments, ground, directions=directions)
    return solved.contrast_curve(alpha)[0]


def once_over_disk(alpha, tau, phase_value):
    """Contrast of light scattered once by a single layer of share one.

    Own quadrature in longitude and latitude over the lit and seen lune.
    """
    x, w = np.polynomial.legendre.leggauss(200)
    half = (np.pi - alpha) / 2
    lon, wlon = alpha / 2 + half * x, half * w
    lat, wlat = np.pi / 2 * x, np.pi / 2 * w
    mu = np.cos(lat)[None, :] * np.cos(lon)[:, None]
    mu0 = np.cos(lat)[None, :] * np.cos(lon - alpha)[:, None]
    r = phase_value * -np.expm1(-tau * (1 / mu + 1 / mu0)) / (4 * (mu + mu0))
    area = np.outer(wlon, wlat * np.cos(lat))
    return (area * mu * mu0 * r).sum() / np.pi


# Geometric albedo, then brightness at 60, 90 and 120 degrees over it, of a deep
# layer that scatters evenly, from Chandrasekhar's H function on 400 points (van
# de Hulst 1980 lists 0.690 for the albedo of the layer that loses nothing).
H_FUNCTION = {
    0.9: (0.309569, 0.605724, 0.339566, 0.137339),
    1.0: (0.689673, 0.583815, 0.300757, 0.106212),
}


@pytest.mark.parametrize("share", sorted(H_FUNCTION))
def test_deep_even_scattering_matches_h_function(share):
    """A deep layer that scatters evenly, with 8 directions, to 1e-3."""
    albedo, *ratios = H_FUNCTION[share]
    got = curve(
        jnp.full((1, 1), 1e7),
        jnp.full((1, 1, 1), share),
        jnp.ones((1, 1)),
        jnp.zeros(1),
        8,
        jnp.radians(jnp.array([0.0, 60.0, 90.0, 120.0])),
    )[:, 0]
    np.testing.assert_allclose(got, albedo * np.array([1.0, *ratios]), rtol=1e-3)


@pytest.mark.parametrize("directions", [2, 6])
def test_bare_ground_is_a_matte_ball(directions):
    """2/3 of the albedo times Lambert's curve, with no air above the ground.

    Fails if the ground is given to every azimuth term.
    """
    alpha = jnp.radians(jnp.array([0.0, 30.0, 90.0, 150.0]))
    ground = jnp.array([0.3, 1.0])
    nothing = jnp.zeros((1, 2, 2))
    got = curve(jnp.zeros((2, 2)), nothing, jnp.ones((1, 1)), ground, directions, alpha)
    want = 2.0 / 3.0 * ground * lambert_phase(alpha)[:, None]
    np.testing.assert_allclose(got, want, rtol=1e-9)


@pytest.mark.medium
@pytest.mark.parametrize(
    ("moments", "phase"),
    [
        (RAYLEIGH, lambda c: 0.75 * (1 + c * c)),
        (henyey_greenstein(0.85), lambda c: 0.2775 / (1.7225 - 1.7 * c) ** 1.5),
    ],
    ids=["gas", "cloud"],
)
def test_thin_layer_is_light_scattered_once(moments, phase):
    """A layer of depth 1e-6 sends back light scattered once, peak included.

    Fails if light scattered once is counted twice, or if the forward peak cut
    for the matrices is not put back.
    """
    tau = 1e-6
    alpha = np.radians([10.0, 90.0, 160.0])
    got = curve(
        jnp.full((1, 1), tau),
        jnp.ones((1, 1, 1)),
        padded(moments),
        jnp.zeros(1),
        6,
        jnp.asarray(alpha),
    )
    want = [once_over_disk(a, tau, phase(-np.cos(a))) for a in alpha]
    np.testing.assert_allclose(got[:, 0], want, rtol=2e-4)


@pytest.mark.medium
def test_thin_layer_scattered_twice():
    """What is left after light scattered once is light scattered twice.

    The second order is summed here over the same Gauss directions for the way
    in between, with the depth integrals in closed form and the angles from
    direction vectors. Fails if the azimuth is counted from the wrong side.
    """
    n, tau = 8, 1e-4
    moments = henyey_greenstein(0.5, 4)
    degree = np.arange(moments.size)

    def phase(cos_angle):
        return np.polynomial.legendre.legval(cos_angle, (2 * degree + 1) * moments)

    x, w = np.polynomial.legendre.leggauss(n)
    nodes, weights = (x + 1) / 2, w / 2
    azimuth = 2 * np.pi * np.arange(32) / 32

    def way(mu, phi):
        sine = np.sqrt(1 - mu**2)
        return np.stack(
            [sine * np.cos(phi), sine * np.sin(phi), mu * np.ones_like(phi)]
        )

    def depth_integral(rate):
        return -np.expm1(-rate * tau) / rate

    def twice(mu, mu0, cos_azimuth):
        toward_star = way(mu0, np.array(0.0))
        toward_observer = way(mu, np.arccos(cos_azimuth))
        total = 0.0
        for u, weight in zip(nodes, weights, strict=True):
            for up in (True, False):
                between = way(u if up else -u, azimuth)
                # u equals mu or mu0 at some places; take the limit.
                v = u * (1 + 1e-7)
                first = phase(-toward_star @ between)
                second = phase(toward_observer @ between)
                both = 1 / mu + 1 / mu0
                if up:  # the second scattering lies above the first
                    depths = depth_integral(both) - depth_integral(1 / mu0 + 1 / v)
                    depths /= 1 - v / mu
                else:  # below it
                    lower = np.exp(-(1 / v + 1 / mu) * tau)
                    depths = depth_integral(both) - lower * depth_integral(
                        1 / mu0 - 1 / v
                    )
                    depths /= 1 + v / mu
                total += weight * 2 * np.pi * np.mean(first * second) * depths
        return total / (16 * np.pi * mu * mu0)

    # Places at direction nodes, where no interpolation enters.
    mu = nodes[[2, 5, 6, 3]]
    mu0 = nodes[[4, 1, 6, 7]]
    cos_azimuth = np.array([0.9, -0.4, -1.0, 0.2])
    solved = one_column(
        jnp.full((1, 1), tau),
        jnp.ones((1, 1, 1)),
        padded(moments),
        [0.0],
        directions=n,
    )
    sines = np.sqrt((1 - mu**2) * (1 - mu0**2))
    once = (
        phase(-(mu * mu0 + sines * cos_azimuth))
        * -np.expm1(-tau * (1 / mu + 1 / mu0))
        / (4 * (mu + mu0))
    )
    got = solved.reflection_factor(mu, mu0, cos_azimuth)[0, :, 0] - once
    want = [twice(*place) for place in zip(mu, mu0, cos_azimuth, strict=True)]
    np.testing.assert_allclose(got, want, rtol=1e-2)


def mixed_layers():
    """Three layers, two wavelengths: no scattering, no loss, and both at once."""
    dtau = jnp.array([[0.3, 1.2], [0.7, 0.05], [2.0, 0.4]])
    share = jnp.array(
        [
            [[0.0, 0.0], [0.4, 1.0], [0.3, 0.2]],
            [[0.0, 0.0], [0.6, 0.0], [0.5, 0.7]],
        ]
    )
    moments = padded(RAYLEIGH, henyey_greenstein(0.8, 40))
    return dtau, share, moments, jnp.array([0.2, 0.6])


@pytest.mark.medium
def test_source_and_observer_change_places():
    """The reflection factor is the same with star and observer exchanged.

    Whole numbers for the cosines read as fractions do, and the value at the limb is
    the limit of the values beside it.
    """
    solved = one_column(*mixed_layers(), directions=5)
    factor = eqx.filter_jit(solved.reflection_factor)
    rng = np.random.default_rng(3)
    mu, mu0, cos_azimuth = rng.uniform(0.02, 1.0, (3, 6))
    np.testing.assert_allclose(
        factor(mu, mu0, cos_azimuth),
        factor(mu0, mu, cos_azimuth),
        rtol=1e-12,
    )
    np.testing.assert_array_equal(factor(1, 1, 1), factor(1.0, 1.0, 1.0))
    limb, beside = factor(jnp.array([0.0, 1e-9]), 0.5, 0.3)[0]
    np.testing.assert_allclose(limb, beside, rtol=1e-7)


def test_deep_layer_resolves_distinct_small_eigenvalues():
    """A rotation mixes the two values by their divided difference."""
    m = jnp.diag(jnp.array([0.0, 1e-6]))
    dx = jnp.array([[0.0, 1.0], [1.0, 0.0]])
    _, slope = jax.jvp(lambda x: _tanh_over_root(x, 1e4), (m,), (dx,))
    expected = (1000 * np.tanh(10.0) - 1e4) / 1e-6
    np.testing.assert_allclose(slope, dx * expected, rtol=1e-12)


def test_a_cloud_with_a_color_scatters_at_each_wavelength_as_it_does_alone():
    """Fails if light of one wavelength is scattered by the law of another."""
    dtau, share, _, ground = mixed_layers()
    clouds = [padded(RAYLEIGH, henyey_greenstein(g, 40)) for g in (0.2, 0.8)]
    alpha = np.radians([20.0, 90.0, 140.0])
    both = curve(dtau, share, jnp.stack(clouds, axis=-1), ground, 4, alpha)
    for i, cloud in enumerate(clouds):
        one = slice(i, i + 1)
        alone = curve(dtau[:, one], share[..., one], cloud, ground[one], 4, alpha)
        np.testing.assert_allclose(both[:, i], alone[:, 0], rtol=1e-12)


def test_two_halves_are_one_layer():
    """Cutting every layer in two changes nothing."""
    dtau, share, moments, ground = mixed_layers()
    alpha = np.radians([20.0, 90.0, 140.0])
    whole = curve(dtau, share, moments, ground, 4, alpha)
    halves = curve(
        jnp.repeat(dtau, 2, 0) / 2, jnp.repeat(share, 2, 1), moments, ground, 4, alpha
    )
    np.testing.assert_allclose(halves, whole, rtol=1e-10)


@pytest.mark.medium
def test_slopes_are_those_of_differences():
    """Every depth, share and ground, and the phase angle.

    One layer scatters nothing and one loses nothing, where forms that divide
    by the share or by one less it break.
    """
    dtau, share, moments, ground = mixed_layers()
    # No kind's share is at zero in the layer that loses nothing at the second
    # wavelength, so that a step in either direction stays a share.
    inputs = (dtau, share, ground, jnp.radians(jnp.array([25.0, 110.0])))

    @jax.jit
    def total(dtau, share, ground, alpha):
        solved = one_column(dtau, share, moments, ground, directions=3)
        return jnp.sum(solved.contrast_curve(alpha))

    slopes = jax.grad(total, (0, 1, 2, 3))(*inputs)
    step = 1e-6
    for which, slope in enumerate(slopes):
        flat = inputs[which].reshape(-1)
        for i in range(flat.size):
            moved = list(inputs)
            values = []
            for sign in (1, -1):
                moved[which] = flat.at[i].add(sign * step).reshape(slope.shape)
                values.append(total(*moved))
            difference = (values[0] - values[1]) / (2 * step)
            np.testing.assert_allclose(
                slope.reshape(-1)[i], difference, rtol=1e-6, atol=1e-8
            )


def earth(clouded):
    """Seven broad wavelengths over 30 layers of an Earth, clear or clouded.

    Rayleigh scattering of 1 bar, ozone high up, water near the ground, a water
    cloud of depth 10 at 0.7 bar with g = 0.85, ground albedo 0.15. Synthetic.
    """
    edges = np.linspace(0, 1, 31) ** 1.5  # pressure in bar, finer at the top
    p, dp = (edges[1:] + edges[:-1]) / 2, np.diff(edges)
    nm = np.array([450.0, 550.0, 600.0, 670.0, 750.0, 850.0, 940.0])
    gas = 0.097 * (550.0 / nm) ** 4 * dp[:, None]
    absorbed = np.zeros_like(gas)
    ozone = np.exp(-0.5 * ((np.log10(p) + 1.8) / 0.3) ** 2)
    absorbed[:, 2] = 0.03 * ozone / ozone.sum()
    wet = np.exp(-0.5 * ((p - 0.95) / 0.15) ** 2)
    absorbed[:, 6] = 2.0 * wet / wet.sum()
    where = np.exp(-0.5 * ((p - 0.7) / 0.05) ** 2)
    cloud = clouded * 10.0 * (where / where.sum())[:, None] * np.ones_like(gas)
    total = gas + cloud + absorbed
    share = np.stack([gas, cloud]) / total
    moments = padded(RAYLEIGH, henyey_greenstein(0.85))
    return total, share, moments, np.full(7, 0.15)


@pytest.mark.medium
def test_six_directions_are_enough_for_an_earth():
    """Half clouded Earth, phases 30 to 135: 6 directions against 16, to 1.5 %."""
    alpha = np.radians([30.0, 60.0, 90.0, 120.0, 135.0])

    def half_clouded(directions):
        return sum(curve(*earth(c), directions, alpha) for c in (0, 1))

    np.testing.assert_allclose(half_clouded(6), half_clouded(16), rtol=1.5e-2)


def test_refuses_float32_session():
    """Without float64 the solve says so instead of losing the accuracy."""
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(PrecisionError, match="float64"):
            respond(*(np.ones((1,) * n) for n in (3, 4, 3, 2)), directions=2)
    finally:
        jax.config.update("jax_enable_x64", True)


def test_thick_bottom_keeps_the_depth_above_it():
    """Fails if subtracting a deep layer erases the absorbing screen above.

    Both lower slabs are opaque to many roundings. Use a nonconservative
    layer so neither has an almost singular transfer matrix. At the limb
    and away from direction nodes the single-scattering correction matters.
    """
    solved = one_column(
        [[0.5, 0.5], [1e5, 1e16]],
        [[[0.0, 0.0], [0.5, 0.5]]],
        jnp.ones((1, 1)),
        jnp.zeros(2),
        directions=2,
    )
    values = solved.reflection_factor(0.1, 0.2, 0.0)[0, 0]
    np.testing.assert_array_max_ulp(values[0], values[1], 32)


@pytest.mark.medium(reason="every wavelength of a small spectrum solved, 10 s")
def test_a_spectrum_from_a_few_of_its_columns(monkeypatch):
    """Fails if a wavelength is mixed from the wrong columns, or loses its slope.

    Lines of two gases, one high up and one near the ground, over a cloud, and a ground
    with the red edge of leaves. The reference solves all 701 wavelengths, which
    are mixed in two sections that share one. The first error is that of a point, over
    the brightest one.
    """
    monkeypatch.setattr(_layers, "_SECTION", 400)
    rng = np.random.default_rng(5)
    p = np.linspace(0.05, 1, 10)[:, None]
    high, low = 10 ** rng.uniform(-3, 1.5, (2, 701))
    waves = np.linspace(-1, 1, 701)
    gas = 0.02 * (1 - 0.3 * waves) * np.ones_like(p)
    cloud = np.where(abs(p - 0.7) < 0.1, 2.0, 0.0) * np.ones(701)
    ground = 0.1 + 0.4 / (1 + np.exp(-(waves - 0.4) / 0.02))
    moments = padded(RAYLEIGH, henyey_greenstein(0.85))
    alpha = jnp.radians(jnp.array([40.0, 100.0]))

    def spectrum(solver, amount):
        absorbed = amount * (high * np.exp(-5 * p) + low * p**3)
        total = gas + cloud + absorbed
        share = jnp.stack([gas / total, cloud / total])
        solved = one_column(total, share, moments, ground, directions=3, solver=solver)
        return solved.contrast_curve(alpha)[0]

    slope = [jnp.array(1.0)], [jnp.array(1.0)]
    (exact, by_all), (mixed, by_few) = (
        jax.jvp(lambda x, f=f: spectrum(f, x), *slope)
        for f in (respond, respond_spectrum)
    )
    np.testing.assert_allclose(mixed, exact, rtol=0, atol=2e-3 * float(exact.max()))
    np.testing.assert_allclose(mixed.mean(1), exact.mean(1), rtol=1e-4)
    np.testing.assert_allclose(by_few.mean(1), by_all.mean(1), rtol=1e-3)


def planck(nm, kelvin):
    """Black-body radiance per wavelength, without its constants."""
    return nm**-5.0 / np.expm1(1.438777e7 / (nm * kelvin))


NODES, WEIGHTS = (np.polynomial.legendre.leggauss(6)[i] / 2 for i in (0, 1))
NODES = NODES + 0.5


@pytest.mark.parametrize("ground", [0.0, 0.3, 1.0])
def test_one_temperature_sends_out_what_it_does_not_reflect(ground):
    """Kirchhoff: own heat and reflected even light of that temperature are its light.

    Any depth, a cloud in the middle, a layer that loses nothing. The phase functions
    end at the order that six directions resolve, so no forward peak is set apart.
    """
    depth = np.array([[1e-9, 0.2], [3.0, 0.7], [0.5, 1e4], [1e-3, 2.0]])
    share = np.array([[0.1, 0.9], [0.05, 0.1], [0.3, 0.0], [1.0, 0.5]])[None, :, :]
    share = np.concatenate(
        [share, np.array([0, 0.9, 0.4, 0])[None, :, None] * (1 - share)]
    )
    moments = padded(RAYLEIGH, henyey_greenstein(0.7, 12))
    light = np.array([2.0, 5.0])
    solved = one_column(
        depth,
        share,
        moments,
        np.full(2, ground),
        np.broadcast_to(light, depth.shape),
        light,
        directions=6,
    )
    # Even light: every direction, and every azimuth.
    mu, mu0, azimuth = np.meshgrid(
        NODES, NODES, 2 * np.pi * np.arange(24) / 24, indexing="ij"
    )
    factor = solved.reflection_factor(mu.ravel(), mu0.ravel(), np.cos(azimuth).ravel())
    factor = factor.reshape(6, 6, 24, 2).mean(2)
    reflected = np.einsum("ijw,j->iw", factor, 2 * WEIGHTS * NODES) * light
    total = solved.radiance(NODES)[0] + reflected
    np.testing.assert_allclose(total, np.broadcast_to(light, (6, 2)), rtol=1e-10)


@pytest.mark.parametrize("share", [0.5, 0.95])
def test_deep_warm_air_shines_by_the_h_function(share):
    """Half a space of one temperature that scatters evenly: ``sqrt(1 - w) H(mu) B``.

    Chandrasekhar (1960), Radiative Transfer, Ch. V. Fails if light that is scattered on
    its way out is lost or counted twice.
    """
    x, w = np.polynomial.legendre.leggauss(200)
    x, w = (x + 1) / 2, w / 2
    h = np.ones(200)
    for _ in range(300):
        kernel = (x[None, :] / (x[:, None] + x[None, :])) @ (w * h)
        h = 1 / (np.sqrt(1 - share) + share / 2 * kernel)
    ones = np.ones((1, 1))
    solved = one_column(
        1e6 * ones, share * ones[None], ones, [0.0], ones, [1.0], directions=16
    )
    mu = (np.polynomial.legendre.leggauss(16)[0] + 1) / 2
    mu = mu[mu > 0.1]
    want = np.sqrt(1 - share) * np.interp(mu, x, h)
    np.testing.assert_allclose(solved.radiance(mu)[0, :, 0], want, rtol=1e-3)


def test_clear_air_sends_out_the_sum_of_its_layers():
    """Without scattering a layer is dimmed by those above it, and a matte ground
    sends back what comes down. Worked out here with exponentials alone.
    """
    rng = np.random.default_rng(1)
    depth = 10 ** rng.uniform(-9, 1, (12, 5))
    heat = np.linspace(1, 4, 12)[:, None] * np.ones(5)
    ground, below = 0.25, 6.0
    through = np.exp(-depth[None] / NODES[:, None, None])
    emitted = heat * -np.expm1(-depth[None] / NODES[:, None, None])
    up, down = np.zeros((6, 5)), np.zeros((6, 5))
    for layer in range(12):
        down = down * through[:, layer] + emitted[:, layer]
    up = (1 - ground) * below + ground * 2 * (WEIGHTS * NODES) @ down
    for layer in reversed(range(12)):
        up = up * through[:, layer] + emitted[:, layer]
    nothing, even = np.zeros((1, 12, 5)), np.ones((1, 1))
    arguments = depth, nothing, even, np.full(5, ground), heat, np.full(5, below)
    solved = one_column(*arguments, directions=6, starlight=False)
    np.testing.assert_allclose(solved.radiance(NODES)[0], up, rtol=1e-10)
    flux = 2 * np.pi * (WEIGHTS * NODES) @ up
    np.testing.assert_allclose(solved.heat_flux()[0], flux, rtol=1e-10)
    with pytest.raises(ValueError, match="light of the star"):
        solved.contrast_curve(1.0)


def giant(waves, layers):
    """A cloudy giant at 1.6 um, 300 to 2500 K, with the lines of an invented gas."""
    rng = np.random.default_rng(0)
    x = np.arange(waves)
    centers = rng.uniform(-50, waves + 50, waves // 16)
    strength = 10 ** rng.uniform(-4, 1.5, centers.size)
    edges = np.geomspace(1e-5, 30.0, layers + 1)
    p, dp = np.sqrt(edges[1:] * edges[:-1]), np.diff(edges)
    width = 1 + 40 * p
    lines = sum(
        s * width[:, None] / ((x - c) ** 2 + width[:, None] ** 2)
        for s, c in zip(strength, centers, strict=True)
    )
    kelvin = 900 * (p / 0.1) ** 0.17 + 300
    cloud = np.exp(-0.5 * (np.log10(p / 0.5) / 0.2) ** 2)
    cloud = 5.0 * (cloud / cloud.sum())[:, None] * np.ones(waves)
    depth = lines * dp[:, None] + cloud
    nm = np.linspace(1600.0, 1600.0 + 22.5 * waves / 8192, waves)
    heat = planck(nm, kelvin[:, None]) / planck(1600.0, 1200.0)
    below = planck(nm, kelvin[-1] * 1.02) / planck(1600.0, 1200.0)
    moments = henyey_greenstein(0.6, 64)[:, None]
    return depth, (0.9 * cloud / depth)[None], moments, np.zeros(waves), heat, below


@pytest.mark.medium(reason="every wavelength of a small spectrum solved, 10 s")
def test_the_heat_of_a_spectrum_from_a_few_of_its_columns():
    """Two columns, with and without the cloud, against a solve of all 1200 points.

    The cloud hides a hot ground that shines between the lines. Fails if scattered heat
    is mixed from the wrong points, if a column takes the answer of the other, or if the
    slope in the depth of the gas is lost.
    """
    *cloudy, ground, heat, below = giant(1200, 30)
    gas = cloudy[0] * (1 - cloudy[1][0] / 0.9)

    def flux(solver, amount):
        depth = jnp.stack([cloudy[0] + (amount - 1) * gas, amount * gas])
        share = jnp.stack([cloudy[1][0] * cloudy[0] / depth[0], 0 * gas])[:, None]
        twice = (jnp.stack([x, x]) for x in (cloudy[2], ground, heat, below))
        solved = solver(depth, share, *twice, directions=6, starlight=False)
        return solved.heat_flux()

    (exact, by_all), (mixed, by_few) = (
        jax.jvp(lambda x, f=f: flux(f, x), [jnp.array(1.0)], [jnp.array(1.0)])
        for f in (respond, respond_spectrum)
    )
    brightest = exact.max(1, keepdims=True)
    assert np.all(abs(mixed - exact) < 5e-4 * brightest)
    np.testing.assert_allclose(mixed.mean(1), exact.mean(1), rtol=2e-5)
    np.testing.assert_allclose(mixed[1], exact[1], rtol=1e-9)
    np.testing.assert_allclose(by_few.mean(1), by_all.mean(1), rtol=1e-3)


def test_columns_mix_by_their_part_of_the_face():
    """A cover that changes with the phase, and the same program without compilation."""
    clear, clouded = mixed_layers(), list(mixed_layers())
    clouded[0] = clouded[0] * 3
    both = [jnp.stack(pair) for pair in zip(clear, clouded, strict=True)]
    warm = jnp.ones((2, 3, 2)) * jnp.array([1.0, 4.0])[:, None, None], jnp.ones((2, 2))
    solved = respond(*both, *warm, directions=3)
    alpha = jnp.array([0.4, 1.3])
    cover = jnp.array([[0.2, 0.9], [0.8, 0.1]])
    each = jnp.stack([curve(*column, 3, alpha) for column in (clear, clouded)])
    want = jnp.sum(cover[:, :, None] * each, 0)
    np.testing.assert_allclose(solved.contrast_curve(alpha, cover), want, rtol=1e-12)
    flux = solved.heat_flux()
    np.testing.assert_allclose(solved.heat_flux(cover), cover.T @ flux, rtol=1e-12)
    with jax.disable_jit():
        slow = respond(
            *(x[:1, ..., :1] for x in both[:2]),
            *(both[2][:1], both[3][:1, :1]),
            *(w[:1, ..., :1] for w in warm),
            directions=2,
        )
    fast = respond(
        *(x[:1, ..., :1] for x in both[:2]),
        *(both[2][:1], both[3][:1, :1]),
        *(w[:1, ..., :1] for w in warm),
        directions=2,
    )
    np.testing.assert_allclose(slow.matrices, fast.matrices, rtol=1e-12)
    np.testing.assert_allclose(slow.heat, fast.heat, rtol=1e-12)


def _even_light(depth, share, g=0.0, ground=0.0, heat=None):
    """Two streams through layers of one kind at one wavelength, one column."""
    depth = jnp.asarray(depth, float)[None, :, None]
    share = jnp.broadcast_to(jnp.asarray(share, float), depth.shape)[:, None]
    moments = (jnp.asarray(g, float) ** jnp.arange(256))[None, :, None, None]
    ground = jnp.full((1, 1), ground)
    warm = () if heat is None else tuple(jnp.asarray(h)[None] for h in heat)
    return respond_evenly(depth, share, moments, ground, *warm, starlight=True)


def test_two_streams_without_loss_share_the_light():
    """Layers of depth 1 in all, which lose nothing, send half of the light back.

    The net flux is the same at every height and both fluxes fall by it over a unit of
    depth, so the share is ``t / (1 + t)``, with the slope ``1 / (1 + t)^2``. Fails if
    the limit without loss divides by zero.
    """

    def back(t):
        return _even_light(jnp.full(4, t / 4), 1.0).reflectivity[0, 0]

    value, slope = jax.value_and_grad(back)(1.0)
    np.testing.assert_allclose([value, slope], [0.5, 0.25], rtol=1e-12)


@pytest.mark.parametrize(("share", "g"), [(0.3, 0.0), (0.97, 0.0), (0.999999, 0.0)])
def test_two_streams_follow_the_closed_form(share, g):
    """``b tanh(k d) / (k + a tanh(k d))`` for one layer over black ground.

    ``a = 2 - w (1 + g)``, ``b = w (1 - g)`` and ``k^2 = a^2 - b^2``. In one layer and
    in seven of unlike depth.
    """
    a, b, d = 2 - share * (1 + g), share * (1 - g), 0.8
    k = np.sqrt(a * a - b * b)
    want = b * np.tanh(k * d) / (k + a * np.tanh(k * d))
    parts = np.arange(1, 8) / 28
    for depth in ([d], d * parts):
        got = _even_light(depth, share, g).reflectivity
        np.testing.assert_allclose(got, want, rtol=1e-7)


def test_two_streams_of_one_temperature_obey_kirchhoff():
    """The heat is ``pi B (1 - R)`` for a cloud, a gas and a ground, to 0.1 percent.

    The heat that is not scattered is exact and the light of the star is that of two
    streams alone, so the two differ by what two streams miss.
    """
    depth, share = [0.3, 2.0, 0.7], jnp.array([0.2, 0.95, 0.5])[None, :, None]
    glow = jnp.full((3, 1), 2.5), jnp.full((1,), 2.5)
    planet = _even_light(depth, share, 0.6, 0.4, glow)
    want = np.pi * 2.5 * (1 - planet.reflectivity)
    np.testing.assert_allclose(planet.heat_flux(), want, rtol=1e-3)


def test_a_cloud_left_out_of_the_heat_makes_a_giant_too_bright():
    """Three layers of 1000, 1400 and 1900 K with a cloud of depth 3 in the middle one.

    The cloud scatters 95 or 70 percent. Without it the planet is 83 to 222 percent too
    bright at 1.1 and 1.6 micron, and with its absorption alone still 27 to 90 percent.
    Reference: another solver of the same equations, written apart from this one.
    """
    gas, warm = np.array([0.3, 0.7, 5.0]), np.array([1000.0, 1400.0, 1900.0])
    brighter = []
    for micron, scatters in ((1.1, 2.85), (1.1, 2.1), (1.6, 2.85), (1.6, 2.1)):
        glow = np.expm1(14388 / (micron * warm[1])) / np.expm1(14388 / (micron * warm))
        flux = []
        for cloud, lit in ((3.0, scatters), (0.0, 0.0), (3.0 - scatters, 0.0)):
            depth = gas + np.array([0.0, cloud, 0.0])
            share = np.array([0.0, lit, 0.0]) / depth
            solved = respond(
                jnp.asarray(depth)[None, :, None],
                jnp.asarray(share)[None, None, :, None],
                (0.6 ** jnp.arange(64))[None, :, None, None],
                jnp.zeros((1, 1)),
                jnp.asarray(glow)[None, :, None],
                jnp.asarray(glow[-1:])[None],
                directions=8,
                starlight=False,
            )
            flux.append(float(solved.heat_flux()[0, 0]))
        brighter.append(100 * (np.array(flux[1:]) / flux[0] - 1))
    print("too bright by [percent]", np.round(brighter, 1).tolist())
    clear, absorbing = np.transpose(brighter)
    np.testing.assert_allclose([clear.min(), clear.max()], [83, 222], atol=1)
    np.testing.assert_allclose([absorbing.min(), absorbing.max()], [27, 90], atol=1)
