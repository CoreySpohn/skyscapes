"""Line-of-sight quadrature rules of the parametric disks.

Gauss-Legendre is checked against a high-node reference. Images are 16 x 16
pixels.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.numerics import eps
from scipy.special import erfcx
from zodi import DensityDust

from skyscapes.disk import (
    AnchoredHenyeyGreensteinPhase,
    GaussianVerticalProfile,
    ParametricDisk,
    PowerExponentialVerticalProfile,
    TwoPowerLawRadialProfile,
    from_augereau,
    from_exovista,
)
from skyscapes.disk._los import (
    _NODE_COUNTS,
    los_integrate_scattered,
    nodes_that_serve,
)
from tests.conftest import radiance, sky_grid

_GRID = sky_grid(16, 16, 0.015)

_PA_DEG = 30.0

_UNIT = DensityDust(
    level=1.0, profile_id="parametric-disk", calibration_id="unit-profile"
)


def _ring(n_los_nodes: int) -> ParametricDisk:
    """Narrow ring at 0.7 AU (alpha = 5, h/r = 0.05) with tapered edges."""
    return from_augereau(
        sma_AU=0.7,
        alpha_in=5.0,
        alpha_out=-5.0,
        ksi0_AU=0.035,
        gamma=2.0,
        beta=1.0,
        rmin_AU=0.15,
        rmax_AU=2.5,
        taper_width_AU=0.1,
        wavelengths_nm=jnp.array([400.0, 1000.0]),
        g_HG_grid=jnp.array([0.3, 0.3]),
        Ag_grid=jnp.array([1.0, 1.0]),
        amplitude=_UNIT,
        reference_wavelength_nm=500.0,
        n_los_nodes=n_los_nodes,
    )


@eqx.filter_jit
def _image(disk, incl_deg, grid=_GRID):
    return radiance(
        disk,
        jnp.array(500.0),
        jnp.array(0.0),
        incl_deg,
        90.0 - (jnp.array(_PA_DEG)),
        dist_pc=10.0,
        grid=grid,
    )


def _render(disk, incl_deg: float, grid=_GRID) -> np.ndarray:
    return np.asarray(_image(disk, jnp.array(incl_deg), grid))


def _peak_error(image: np.ndarray, reference: np.ndarray) -> float:
    return float(np.abs(image - reference).max() / reference.max())


@pytest.fixture(scope="module")
def reference():
    """Gauss-Legendre images at 513 nodes, by inclination."""
    disk = _ring(513)
    return {incl: _render(disk, incl) for incl in (45.0, 60.0, 88.0, 90.0)}


@pytest.mark.parametrize(
    ("n_slices_los", "incl", "tolerance"),
    [
        (48, 60.0, 1e-5),
        (96, 88.0, 1e-3),
        (96, 90.0, 1e-3),
    ],
)
def test_rule_converges_to_the_reference(reference, n_slices_los, incl, tolerance):
    """Fails if a rule's nodes or path weights are misplaced.

    Largest pixel error over the image peak, tapered edges. Tolerance basis:
    about ten times the errors measured on this grid (48 nodes at 60 deg:
    4e-8; 96 at 88 deg: 7e-5; 96 at 90 deg: 4.5e-5).
    """
    disk = _ring(n_slices_los)
    error = _peak_error(_render(disk, incl), reference[incl])
    print(f"{n_slices_los} at {incl}: {error:.2e}")
    assert error < tolerance


def test_radial_law_gradient_is_finite_past_the_power_overflow():
    """Steep inner slope: value and gradient stay finite and match the log form.

    At r = peak / 2 the inner slope is set 20 percent past the point where a
    direct power x^(-2 alpha) overflows the lane dtype, so a law evaluated by
    powers gives a zero value and a NaN gradient (a fit drove the slope
    there). The law is ``exp(-0.5 (LSE(-2 a s, -2 b s) - LSE(-2 a p, -2 b p)))``
    with ``s = ln(r / r_peak) + p`` and ``p = ln(-a / b) / (2 (a - b))``, and
    ``LSE`` the log-sum-exp; the reference evaluates it in NumPy float64 and
    differentiates it by central differences with a 1e-6 relative step.
    Tolerance: the value is exp(a ln x), so a rounding of its argument grows
    by |a ln x| (about 400 in float64); allow four times that in relative
    epsilons. The finite-difference gradient is checked to
    1e-5 relative to the largest component.
    """
    dtype = jnp.asarray(1.0).dtype
    peak, x, outer = 3.0, 0.5, -3.0
    inner = 1.2 * float(np.log(jnp.finfo(dtype).max)) / (2.0 * np.log(1.0 / x))

    def law(a, b, r_peak):
        profile = TwoPowerLawRadialProfile(r_peak, a, b, 1e-3, 100.0, 1e-3)
        return profile(jnp.asarray(x * peak), jnp.asarray(0.0))

    def reference(a, b, r_peak):
        p = np.log(-a / b) / (2.0 * (a - b))
        s = np.log(x * peak / r_peak) + p
        lse = lambda u, v: np.logaddexp(-2.0 * a * u, -2.0 * b * v)  # noqa: E731
        return np.exp(-0.5 * (lse(s, s) - lse(p, p)))

    args = (inner, outer, peak)
    value, grads = jax.value_and_grad(law, argnums=(0, 1, 2))(
        *(jnp.asarray(v) for v in args)
    )
    expected = reference(*args)
    tol = 4 * (1.0 + abs(inner * np.log(x))) * eps(value)
    assert expected > 0.0
    np.testing.assert_allclose(value, expected, rtol=tol, atol=0.0)
    assert np.all(np.isfinite(np.array(grads)))
    step = 1e-6
    fd = np.array(
        [
            (
                reference(
                    *(v * (1 + step) if k == j else v for k, v in enumerate(args))
                )
                - reference(
                    *(v * (1 - step) if k == j else v for k, v in enumerate(args))
                )
            )
            / (2 * step * args[j])
            for j in range(3)
        ]
    )
    np.testing.assert_allclose(
        np.array(grads) / expected,
        fd / expected,
        rtol=0,
        atol=1e-5 * np.abs(fd / expected).max(),
    )


def test_unusable_rule_is_rejected_at_construction():
    """Fails if a nonpositive node count surfaces only inside a trace."""
    with pytest.raises(ValueError, match="must be positive"):
        _ring(0)


def _exovista(n_los_nodes: int) -> ParametricDisk:
    """Ring at 20 AU with a halo to 80 AU on the 16-pixel grid, 3 AU pixels."""
    return from_exovista(
        r0_AU=20.0,
        dror=0.1,
        rinner_AU=2.0,
        hor=0.05,
        eta=1.0,
        g0=0.9,
        g1=0.6,
        g2=0.0,
        w0=0.7,
        w1=0.25,
        w2=0.05,
        rmin_AU=0.5,
        rmax_AU=80.0,
        taper_width_AU=0.1,
        wavelengths_nm=jnp.array([400.0, 1000.0]),
        Ag_grid=jnp.array([0.5, 0.5]),
        amplitude=_UNIT,
        reference_wavelength_nm=550.0,
        n_los_nodes=n_los_nodes,
    )


def test_exovista_rules_converge_to_the_reference():
    """Fails if the ExoVista scale height handed to the rules is wrong.

    The window needs ``h = sqrt(2) hor r`` (the Gaussian 1-sigma scale is
    ``hor r``). Reference: 513 nodes. Tolerance basis: measured errors
    2.1e-4 (96 nodes at 60 deg) and 2.8e-3 (96 at 90 deg), with margin.
    """
    reference = {
        i: _render(_exovista(513), i, sky_grid(16, 16, 0.3)) for i in (60.0, 90.0)
    }
    cases = (
        (96, 60.0, 1e-3),
        (96, 90.0, 2e-2),
    )
    for n_los_nodes, incl, tolerance in cases:
        image = _render(_exovista(n_los_nodes), incl, sky_grid(16, 16, 0.3))
        error = _peak_error(image, reference[incl])
        print(f"exovista {n_los_nodes} at {incl}: {error:.2e}")
        assert error < tolerance


def _thick_disk(n_los_nodes: int) -> ParametricDisk:
    """Belt at 50 AU with a 6.65 AU Gaussian e-folding height, as a fit may reach."""
    return ParametricDisk(
        surface_density=TwoPowerLawRadialProfile(50.0, 5.0, -5.0, 10.0, 120.0, 5.0),
        vertical=GaussianVerticalProfile(6.65, 1.0, 50.0),
        phase=AnchoredHenyeyGreensteinPhase(g=jnp.array([0.4])),
        amplitude=_UNIT,
        n_los_nodes=n_los_nodes,
    )


@pytest.mark.parametrize(
    "vertical",
    [
        GaussianVerticalProfile(0.02, 1.0, 0.5),
        PowerExponentialVerticalProfile(0.02, 1.0, 0.5, 1.0),
    ],
    ids=["gaussian", "exponential"],
)
@pytest.mark.parametrize("incl", [0.0, 60.0, 80.0, 85.0, 88.0, 90.0])
def test_a_flat_ring_at_every_tilt(incl, vertical):
    """Fails if the nodes miss a ring that is short beside the line of sight.

    A ring at 0.5 AU, 0.02 AU high, in a disk that ends at 5 AU: seen at 80 degrees or
    more its light lies on two short pieces of the way through the disk. The truth is
    a sum over 16,000 even steps in depth, with its own geometry. Even nodes in depth,
    64 of them, are wrong by up to 0.6 of the brightest point there.
    """
    radius, height, outer = 0.5, 0.02, 5.0
    disk = ParametricDisk(
        surface_density=TwoPowerLawRadialProfile(radius, 6.0, -2.0, 0.3, outer, 0.1),
        vertical=vertical,
        phase=AnchoredHenyeyGreensteinPhase(g=jnp.array([0.4])),
        amplitude=_UNIT,
        n_los_nodes=64,
    )
    cos_i, sin_i = np.cos(np.radians(incl)), np.sin(np.radians(incl))
    x, across = np.meshgrid([0.0, 0.05, 0.2, 0.35, 0.9, 1.02], [0.02, 0.5, 0.75, 1.0])
    x, across = radius * x.ravel(), (radius * cos_i + height) * across.ravel()

    # From edge to edge of the disk, or through its layer where it is seen from above.
    if incl > 45:
        half, center = np.sqrt(outer**2 - x**2) / sin_i, -across * cos_i / sin_i
    else:
        half, center = np.full(x.shape, 1.0), across * sin_i / cos_i
    steps = (np.arange(16000) + 0.5) / 8000 - 1
    depth = jnp.asarray(center + half * steps[:, None])
    y, z = across * cos_i + depth * sin_i, -across * sin_i + depth * cos_i
    distance = jnp.sqrt(x**2 + y**2 + z**2)
    light = disk.surface_density(x, y) * disk.vertical(z, jnp.hypot(x, y))
    light = light * disk.phase(depth / distance, None, jnp.array(500.0)) / distance**2
    truth = np.asarray(light.sum(0) * half / 8000)

    image = disk._gray_integral(
        jnp.array(500.0), -across, x, jnp.array(incl), jnp.array(0.0)
    )
    most = 5e-3 if incl else 1e-4
    np.testing.assert_allclose(image, truth, rtol=0, atol=most * truth.max())


def test_a_narrow_ring_chooses_its_nodes():
    """Fails if a ring that is narrow beside its disk is built with too few nodes.

    Slopes of 20 at 2.5 AU between 0.5 and 12 AU, seen at 85 and 90 degrees at the star
    and at the tip of the ring. 64 nodes are wrong by 0.2 of the brightest ray there.
    The components give the same number inside a compiled function, the finished disk
    keeps it there when a slope is traced, and a disk built from a traced slope is
    refused with the way out. Tolerance basis: 1024 nodes, and the few 1e-3 that the
    docstring states.
    """

    def ring(slope, **nodes):
        return ParametricDisk(
            surface_density=TwoPowerLawRadialProfile(2.5, slope, -20, 0.5, 12, 0.05),
            vertical=GaussianVerticalProfile(0.05, 1.0, 2.5),
            phase=AnchoredHenyeyGreensteinPhase(g=jnp.array([0.4])),
            amplitude=_UNIT,
            **nodes,
        )

    @eqx.filter_jit
    def image(disk, slope):
        parts = known.surface_density, known.vertical, known.phase, known.amplitude
        assert ParametricDisk(*parts).n_los_nodes == known.n_los_nodes
        disk = eqx.tree_at(lambda d: d.surface_density.inner_slope, disk, slope)
        x, incl = jnp.array([0.0, 2.4, 0.0, 2.4]), jnp.array([85.0, 85.0, 90.0, 90.0])
        return jax.vmap(
            lambda x, i: disk._gray_integral(
                jnp.array(500.0), jnp.array(0.0), x, i, jnp.array(0.0)
            )
        )(x, incl)

    known, slope = ring(20.0), jnp.array(20.0)
    truth = image(ring(20.0, n_los_nodes=1024), slope)
    atol = 5e-3 * float(truth.max())
    np.testing.assert_allclose(image(known, slope), truth, rtol=0, atol=atol)
    with pytest.raises(ValueError, match="give n_los_nodes"):
        eqx.filter_jit(ring)(slope)
    with pytest.raises(ValueError, match="Bring the radii closer"):
        ring(500.0)


def test_the_chosen_nodes_are_the_least_that_serve():
    """Sum the isotropic light of a ring seen edge-on with the chosen nodes, and fewer.

    The ring at 50 AU has nothing within 45 AU, and the disk ends at 300 AU. The rays
    lie in the midplane, one on the star and fifty from the inner edge outward.

    Fails if the empty hole asks for nodes, so that a disk is twice as slow or refused,
    or if nodes are chosen for light that does not get weaker with its distance.
    Tolerance basis: 1024 nodes, and the 1e-3 of the brightest ray that decides.
    """
    density = TwoPowerLawRadialProfile(50.0, 40.0, -2.0, 45.0, 300.0, 1.0)
    vertical = GaussianVerticalProfile(2.5, 1.0, 50.0)
    phase, x = AnchoredHenyeyGreensteinPhase(g=jnp.array([0.0])), np.geomspace(45, 294)
    x, nm = jnp.array(np.append(x, 0.0)), jnp.array(500.0)

    def rays(count):
        disk = ParametricDisk(density, vertical, phase, _UNIT, n_los_nodes=count)
        tilt = jnp.array(90.0), jnp.array(0.0)
        return np.asarray(disk._gray_integral(nm, jnp.zeros_like(x), x, *tilt))

    chosen = nodes_that_serve(density, vertical)
    fewer = _NODE_COUNTS[_NODE_COUNTS.index(chosen) - 1]
    truth = rays(1024)
    enough, too_few = (_peak_error(rays(n), truth) for n in (chosen, fewer))
    assert enough <= 1e-3 < too_few, (chosen, enough, too_few)


def test_a_thick_disk_needs_more_than_31_line_of_sight_nodes():
    """Fails if 31 nodes stop under-resolving a thick disk, or 64 stop resolving it.

    A photometric fit that frees the disk height can reach an e-folding
    height of 6.65 AU at 50 AU (three sigma of the fit's height prior), and
    the nodes of one Gauss-Legendre rule then spread over a chord that is
    thick compared with them. The image at 55 deg on 5 AU pixels is compared
    with 400 nodes. Tolerance basis: spike, peak-relative errors 2.5e-2 at 31
    nodes and 2.9e-4 at 64 (the forward-fit fixture recorded 0.26 at its
    brightest pixel, 6e-3 at 64): the 31-node error must exceed 1e-2, so a
    default lowered to 31 is caught, and the 64-node error must stay under
    1e-3. A fit of such a disk passes ``n_los_nodes >= 64``.
    """
    grid = sky_grid(16, 16, 0.5)
    reference = _render(_thick_disk(400), 55.0, grid)
    errors = {
        n: _peak_error(_render(_thick_disk(n), 55.0, grid), reference) for n in (31, 64)
    }
    assert errors[31] > 1e-2, errors
    assert errors[64] < 1e-3, errors


def test_legendre_window_captures_the_outer_halo():
    """Fails if the local Gaussian column is truncated in the outer halo.

    Exact-algebra basis: integral exp(-z^2/(2 sigma^2))/(r^2+z^2) dz
    is pi/r * erfcx(r/(sqrt(2)*sigma)). Allow 3e-7 relative for omitted
    exp(-16) tails at four local sqrt(2)*sigma heights and quadrature error.
    """
    radii = jnp.array([[55.0, 65.0, 75.0]])
    hor = 0.05

    def integrand(sample):
        r = jnp.sqrt(sample.x_AU**2 + sample.y_AU**2)
        density = (r / 20.0) ** -1.5 * jnp.exp(-0.5 * (sample.z_AU / (hor * r)) ** 2)
        return density / sample.distance_AU**2

    def height_bounds(r_lo, r_hi, tail_tolerance):
        return np.sqrt(-np.log(tail_tolerance)) * np.sqrt(2.0) * hor * r_hi

    image = los_integrate_scattered(
        integrand,
        inclination_deg=0.0,
        position_angle_deg=0.0,
        east_AU=radii,
        north_AU=jnp.zeros_like(radii),
        outer_radius_AU=80.0,
        height_bounds=height_bounds,
        n_nodes=48,
    )
    expected = (np.asarray(radii) / 20.0) ** -1.5 * np.pi / np.asarray(radii)
    expected *= erfcx(1.0 / (np.sqrt(2.0) * hor))
    np.testing.assert_allclose(image, expected, rtol=3e-7, atol=0.0)
