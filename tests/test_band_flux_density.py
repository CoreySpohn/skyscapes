"""Tests for AbstractStar.band_flux_density_jy."""

from typing import ClassVar

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import Jy, h
from hwoutils.conversions import jy_to_photons_per_nm_per_m2
from hwoutils.leaves import as_float_leaf
from hwoutils.testing import ulps
from jaxtyping import Array
from optixstuff.spectral import Band, Quadrature, Resolution

from skyscapes.scene import AbstractStar, BlackbodyStar, FlatStar, Star


class _FlatFnuStar(AbstractStar):
    """Smooth star with constant F_nu in Jy across wavelength."""

    flux_jy: Array = eqx.field(default=1.0, converter=as_float_leaf)
    flux_scale: Array = eqx.field(default=1.0, converter=as_float_leaf, kw_only=True)
    apparent_spectrum: ClassVar[bool] = True

    def angular_diameter_arcsec(self, dist_pc: Array) -> Array:
        """Return zero angular diameter for a point source."""
        return jnp.zeros_like(jnp.asarray(dist_pc))

    def _photon_flux_density(
        self,
        wavelength_nm: Array,
        time_d: Array,
        *,
        dist_pc: Array,
    ) -> Array:
        """Return jy_to_photons_per_nm_per_m2(flux_jy, wavelength_nm)."""
        return jy_to_photons_per_nm_per_m2(self.flux_jy, jnp.asarray(wavelength_nm))


@vv.case("stellar-photometry", "code-verification")
def test_flat_fnu_star_returns_one_jy(precision):
    """Fails if f0 is read at band center, or response or weights are dropped.

    Kills: evaluating the 1 Jy reference at the band center instead of at the
    quadrature nodes; omitting the response or the weights from only one of the
    numerator and denominator. Omitting either from both sums is caught by the
    constant-photon-flux test, where the reference is not proportional to the
    source.

    Truth: by definition, a source with photon flux density equal to
    jy_to_photons_per_nm_per_m2(1.0, lambda) has band flux density identically
    1.0 Jy through any positive chromatic response. Tolerance: ulps(16, 1.0)
    (floating-point roundoff over 4 quadrature nodes).
    """
    rule = Quadrature.build([Band(500.0, 600.0)], order=4)
    resolution = Resolution()
    tau = 0.2 + (rule.nodes_nm - 500.0) / 100.0
    times = jnp.array([0.0, 10.0], dtype=precision)
    star = _FlatFnuStar(flux_jy=1.0)

    actual = star.band_flux_density_jy(rule, resolution, tau, times, dist_pc=10.0)
    assert actual.shape == (1, 2)

    expected = np.ones((1, 2), dtype=precision)
    tol = float(ulps(16, precision.type(1.0)))
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=0.0, atol=tol)

    scaled_tau = 3.7 * tau
    actual_scaled_tau = star.band_flux_density_jy(
        rule, resolution, scaled_tau, times, dist_pc=10.0
    )
    np.testing.assert_allclose(
        np.asarray(actual_scaled_tau), expected, rtol=0.0, atol=tol
    )


@vv.case("stellar-photometry", "code-verification")
def test_constant_photon_flux_density_and_flux_scale(precision):
    """Fails if flux_scale is applied twice, omitted, or response/weights drop.

    Kills: applying flux_scale twice (giving scale**2) or not at all (giving
    1.0x); dropping the chromatic response or quadrature weights from both
    numerator and denominator; depending on the overall scale of the response
    on a non-flat-F_nu spectrum; mis-converting f0.

    Truth: for constant photon flux density f_c, the band flux density is
    f_c * sum_q(tau_q * w_q) / sum_q(f0_q * tau_q * w_q), scaling flux_scale
    by 1.7 scales the result by 1.7, and rescaling tau by 3.7 leaves the
    result unchanged. Tolerance: ulps(16, scale) (floating-point roundoff over
    4 quadrature nodes).
    """
    rule = Quadrature.build([Band(500.0, 600.0)], order=4)
    resolution = Resolution()
    tau = 0.2 + (rule.nodes_nm - 500.0) / 100.0
    times = jnp.array([0.0, 10.0], dtype=precision)
    f_c = 1.0e5
    scale = 1.7

    base_star = FlatStar(flux_phot_per_nm_m2=f_c)
    scaled_star = FlatStar(flux_phot_per_nm_m2=f_c, flux_scale=scale)

    actual_base = base_star.band_flux_density_jy(
        rule, resolution, tau, times, dist_pc=10.0
    )
    actual_scaled = scaled_star.band_flux_density_jy(
        rule, resolution, tau, times, dist_pc=10.0
    )
    assert actual_base.shape == (1, 2)
    assert actual_scaled.shape == (1, 2)

    nodes_np = np.asarray(rule.nodes_nm, dtype=np.float64)
    weights_np = np.asarray(rule.weights_nm, dtype=np.float64)
    tau_np = np.asarray(tau, dtype=np.float64)
    expected_band = np.empty(nodes_np.shape[0], dtype=np.float64)
    for w in range(nodes_np.shape[0]):
        num = 0.0
        den = 0.0
        for q in range(nodes_np.shape[1]):
            f0_q = (Jy / h) / nodes_np[w, q]
            num += f_c * tau_np[w, q] * weights_np[w, q]
            den += f0_q * tau_np[w, q] * weights_np[w, q]
        expected_band[w] = num / den
    expected_base = np.broadcast_to(expected_band[:, None], (1, 2))

    tol_base = float(ulps(16, precision.type(expected_band[0])))
    tol_scaled = float(ulps(16, precision.type(scale * expected_band[0])))
    np.testing.assert_allclose(
        np.asarray(actual_base), expected_base, rtol=0.0, atol=tol_base
    )
    np.testing.assert_allclose(
        np.asarray(actual_scaled),
        scale * expected_base,
        rtol=0.0,
        atol=tol_scaled,
    )
    np.testing.assert_allclose(
        np.asarray(actual_scaled),
        precision.type(scale) * np.asarray(actual_base),
        rtol=0.0,
        atol=tol_scaled,
    )

    scaled_tau = 3.7 * tau
    actual_scaled_tau = base_star.band_flux_density_jy(
        rule, resolution, scaled_tau, times, dist_pc=10.0
    )
    np.testing.assert_allclose(
        np.asarray(actual_scaled_tau), expected_base, rtol=0.0, atol=tol_base
    )


@vv.case("stellar-photometry", "code-verification")
def test_response_rescaling_avoids_overflow_on_non_flat_star(precision):
    """Fails if unnormalized response * weights products overflow to NaN.

    Kills: omitting per-band response normalization before weighting (which
    overflows tau * weights and both band sums to inf / inf = NaN); normalizing
    only after forming tau * weights (which still overflows tau * weights).

    Truth: band_flux_density_jy is invariant to any finite positive rescaling
    of response, even when raw response * weights products exceed finfo.max.
    Tolerance: ulps(16, unscaled) (floating-point roundoff from rescaling and
    normalizing over 4 quadrature nodes).
    """
    rule = Quadrature.build([Band(500.0, 600.0)], order=4)
    resolution = Resolution()
    tau = 0.2 + (rule.nodes_nm - 500.0) / 100.0
    times = jnp.array([0.0], dtype=precision)
    star = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)

    unscaled = star.band_flux_density_jy(rule, resolution, tau, times, dist_pc=10.0)
    assert unscaled.shape == (1, 1)
    assert bool(jnp.all(jnp.isfinite(unscaled)))

    fmax = precision.type(np.finfo(precision).max)
    big = fmax / precision.type(20.0)
    huge_tau = jnp.asarray(big, dtype=precision) * tau
    assert bool(jnp.all(jnp.isfinite(huge_tau)))
    # Confirm unnormalized tau * weights would exceed finfo.max without overflowing.
    fmax_arr = jnp.asarray(fmax, dtype=precision)
    assert bool(jnp.any(huge_tau > fmax_arr / rule.weights_nm))

    scaled = star.band_flux_density_jy(rule, resolution, huge_tau, times, dist_pc=10.0)
    assert scaled.shape == (1, 1)
    assert bool(jnp.all(jnp.isfinite(scaled)))

    tol = float(ulps(16, unscaled[0, 0]))
    np.testing.assert_allclose(
        np.asarray(scaled), np.asarray(unscaled), rtol=0.0, atol=tol
    )

    # A peak within a factor of eight of the largest finite value.
    peak_tau = (
        jnp.asarray(fmax / precision.type(2.0), dtype=precision) * tau / tau.max()
    )
    at_peak = star.band_flux_density_jy(rule, resolution, peak_tau, times, dist_pc=10.0)
    expected = star.band_flux_density_jy(rule, resolution, tau, times, dist_pc=10.0)
    np.testing.assert_allclose(
        np.asarray(at_peak), np.asarray(expected), rtol=0.0, atol=tol
    )


@vv.case("stellar-photometry", "code-verification")
def test_zero_flux_is_exact_zero_with_finite_derivative(precision):
    """Fails if zero flux yields NaN, nonzero floor, or nonfinite derivative.

    Kills: dividing by the star's own total flux (0/0 -> NaN); guarding a
    star-total division with jnp.where without sanitizing the denominator
    (NaN gradient); adding a positive floor to the star flux.

    Truth: a zero-flux star has band flux density identically 0.0 Jy, and the
    derivative with respect to flux_scale (at flux_scale=0 for nonzero base
    flux) or base flux (at flux=0) equals the linear sensitivity
    sum_q(tau_q * w_q) / sum_q(f0_q * tau_q * w_q) (times base flux for
    flux_scale). Tolerance: exact equality at zero; ulps(16, expected_grad)
    for the linear derivatives.
    """
    rule = Quadrature.build([Band(500.0, 600.0)], order=4)
    resolution = Resolution()
    tau = 0.2 + (rule.nodes_nm - 500.0) / 100.0
    times = jnp.array([0.0], dtype=precision)
    f_c = 1.0e5

    zero_source = FlatStar(flux_phot_per_nm_m2=0.0)
    actual_zero_source = zero_source.band_flux_density_jy(
        rule, resolution, tau, times, dist_pc=10.0
    )
    assert actual_zero_source.shape == (1, 1)
    np.testing.assert_array_equal(
        np.asarray(actual_zero_source), np.zeros((1, 1), dtype=precision)
    )

    zero_scale = FlatStar(flux_phot_per_nm_m2=f_c, flux_scale=0.0)
    actual_zero_scale = zero_scale.band_flux_density_jy(
        rule, resolution, tau, times, dist_pc=10.0
    )
    assert actual_zero_scale.shape == (1, 1)
    np.testing.assert_array_equal(
        np.asarray(actual_zero_scale), np.zeros((1, 1), dtype=precision)
    )

    def total_wrt_scale(scale):
        star = eqx.tree_at(lambda s: s.flux_scale, zero_scale, scale)
        return jnp.sum(
            star.band_flux_density_jy(rule, resolution, tau, times, dist_pc=10.0)
        )

    def total_wrt_flux(flux):
        star = eqx.tree_at(lambda s: s.flux_phot_per_nm_m2, zero_source, flux)
        return jnp.sum(
            star.band_flux_density_jy(rule, resolution, tau, times, dist_pc=10.0)
        )

    zero = jnp.asarray(0.0, dtype=precision)
    grad_scale = jax.grad(total_wrt_scale)(zero)
    grad_flux = jax.grad(total_wrt_flux)(zero)
    assert bool(jnp.isfinite(grad_scale))
    assert bool(jnp.isfinite(grad_flux))

    nodes_np = np.asarray(rule.nodes_nm, dtype=np.float64)
    weights_np = np.asarray(rule.weights_nm, dtype=np.float64)
    tau_np = np.asarray(tau, dtype=np.float64)
    num = 0.0
    den = 0.0
    for q in range(nodes_np.shape[1]):
        f0_q = (Jy / h) / nodes_np[0, q]
        num += tau_np[0, q] * weights_np[0, q]
        den += f0_q * tau_np[0, q] * weights_np[0, q]
    expected_grad_flux = num / den
    expected_grad_scale = f_c * expected_grad_flux

    np.testing.assert_allclose(
        float(grad_flux),
        expected_grad_flux,
        rtol=0.0,
        atol=float(ulps(16, precision.type(expected_grad_flux))),
    )
    np.testing.assert_allclose(
        float(grad_scale),
        expected_grad_scale,
        rtol=0.0,
        atol=float(ulps(16, precision.type(expected_grad_scale))),
    )


@vv.case("stellar-photometry", "code-verification")
def test_narrow_line_signed_node_coefficients_match_dense_integral(precision):
    """Fails if signed values are clipped or a static spectrum loses later dates.

    Kills: clipping node_flux_density at zero (positivity clip); dividing by
    the star's own total flux; sampling a rough table at nodes instead of
    applying the node-effective operator.

    Truth: for a piecewise-linear tabulated Star and a linear response
    tau(lambda) = 0.5 + 0.025 * (lambda - 540.0) (degree 1, below the rule
    order 4), the node-effective quadrature is exact for the numerator and
    accurate below float64 roundoff for the smooth 1/lambda reference
    denominator. A narrow emission line near the left band edge makes at
    least one node-effective value negative. Tolerance: relative 1e-4 in
    float32 and 1e-10 in float64; the table is piecewise linear, so a dense
    independent numpy integral with the knots included (50x refinement per
    knot interval) is exact up to roundoff and O((h/50)^2) trapezoid error.
    """
    knots = np.linspace(540.0, 560.0, 201)
    flux_jy = np.ones((knots.size, 1), dtype=np.float64)
    # One-knot emission line at 540.4 nm, left of all four order-4 Gauss nodes,
    # where the second Lagrange basis function is negative.
    flux_jy[4, 0] += 500.0

    star = Star(
        wavelengths_nm=knots,
        times_d=jnp.array([0.0], dtype=precision),
        flux_density_jy=jnp.asarray(flux_jy, dtype=precision),
        interpolation_method="linear",
    )
    # Build the band rule without splitting at the star's 201 knots so
    # Resolution reduces the rough table onto the 4 band nodes with signed
    # Lagrange-moment coefficients.
    rule = Quadrature.build([Band(540.0, 560.0)], order=4)
    resolution = Resolution.build(rule, star)
    times = jnp.array([0.0, 10.0, 20.0], dtype=precision)
    tau = 0.5 + 0.025 * (rule.nodes_nm - 540.0)

    node_flux = star.node_flux_density(rule, resolution, times, dist_pc=10.0)
    assert bool(jnp.any(node_flux < 0.0))

    actual = star.band_flux_density_jy(rule, resolution, tau, times, dist_pc=10.0)
    assert actual.shape == (1, times.size)

    photons_at_knots = flux_jy[:, 0] * (Jy / h) / knots
    refine = 50
    num_expected = 0.0
    den_expected = 0.0
    for i in range(knots.size - 1):
        lam_sub = np.linspace(knots[i], knots[i + 1], refine + 1)
        frac = np.linspace(0.0, 1.0, refine + 1)
        phi_sub = photons_at_knots[i] + frac * (
            photons_at_knots[i + 1] - photons_at_knots[i]
        )
        tau_sub = 0.5 + 0.025 * (lam_sub - 540.0)
        f0_sub = (Jy / h) / lam_sub
        num_expected += float(np.trapezoid(phi_sub * tau_sub, lam_sub))
        den_expected += float(np.trapezoid(f0_sub * tau_sub, lam_sub))
    expected_jy = num_expected / den_expected

    rtol = 1e-10 if precision == np.dtype(np.float64) else 1e-4
    np.testing.assert_allclose(
        np.asarray(actual), np.full((1, times.size), expected_jy), rtol=rtol, atol=0.0
    )
