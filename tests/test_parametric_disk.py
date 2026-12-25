"""Parametric disk system: components, line-of-sight integrator and readers."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import arcsec2rad, pc2AU
from hwoutils.conversions import jy_to_photons_per_nm_per_m2
from hwoutils.testing import (
    PeakRtol,
    ulps,
)
from jax.scipy.signal import convolve2d
from jax.test_util import check_grads
from jax.tree_util import GetAttrKey, SequenceKey
from optixstuff.spectral import Band, Quadrature, Resolution
from scipy.integrate import quad
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.special import erfcx
from zodi import DensityDust, SurfaceBrightnessDust, Viewing

from skyscapes.disk import (
    AnchoredHenyeyGreensteinPhase,
    ChromaticAnchoredHenyeyGreensteinPhase,
    CompositeDisk,
    ExovistaRadialProfile,
    GaussianRingRadialProfile,
    GaussianVerticalProfile,
    LogPolynomialPhase,
    LogSplinePhase,
    MajorAxisDipole,
    ParametricDisk,
    PowerExponentialVerticalProfile,
    SplineRadialProfile,
    SumSurfaceDensity,
    TabulatedScatteringSpectrum,
    TwoPowerLawRadialProfile,
    density_level,
    from_augereau,
    from_exovista,
    thin_disk_scattering_cosine_range,
    zero_magnitude_photon_flux_density,
)
from skyscapes.disk._bspline import cardinal_cubic, cardinal_cubic_values
from skyscapes.disk._los import TAIL_TOLERANCE
from skyscapes.disk._phase import henyey_greenstein
from skyscapes.disk.amplitude import _reference_response
from skyscapes.scene import FlatStar, Scene, Star
from skyscapes.scene.star import _NodeStar
from skyscapes.viz._geometry import disk_axes_sky
from tests.conftest import radiance, sky_grid
from tests.test_disk import solar_star
from tests.test_disk_calibration import _LuminousBlackbody

_LEGACY_PATH = Path(__file__).parent / "data" / "legacy_disk_references.npz"

# The stored images and leaf derivatives (tests/data/legacy_disk_references.npz)
# were captured from the pre-rewrite Grater and ExoVista disk classes, on the
# kernel they were written for, and are goldens for the two builders. The Grater ring is
# chromatic between its knots and tapered; the ExoVista component keeps its hard
# support edges. Both are read at 550 nm, between their wavelength knots. The
# ExoVista derivatives are taken for leaves that move no slope break: a leaf that
# moves one (r0_AU, hor) has a quadrature derivative that converges only at a few
# percent of its peak at 1025 nodes.
LEGACY_GRATER = dict(
    sma_AU=0.7,
    alpha_in=5.0,
    alpha_out=-5.0,
    ksi0_AU=0.035,
    gamma=2.0,
    beta=1.0,
    rmin_AU=0.15,
    rmax_AU=2.5,
    wavelengths_nm=(400.0, 700.0, 1000.0),
    g_HG_grid=(0.2, 0.35, 0.5),
    Ag_grid=(0.6, 0.5, 0.45),
    cutoff_width_AU=0.1,
)
LEGACY_EXOVISTA = dict(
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
    wavelengths_nm=(400.0, 1000.0),
    Ag_grid=(0.6, 0.4),
)
# name: (kind, inclination [deg], Gauss-Legendre nodes, pixel step [arcsec],
# the two leaves whose image derivatives are stored).
LEGACY_CASES = {
    "grater_i60": ("grater", 60.0, 96, 0.015, ("sma_AU", "alpha_out")),
    "grater_i90": ("grater", 90.0, 257, 0.015, ("sma_AU", "alpha_out")),
    "exovista_i60": ("exovista", 60.0, 257, 0.3, ("g0", "eta")),
}
LEGACY_POSITION_ANGLE_DEG = 60.0
LEGACY_WAVELENGTH_NM = 550.0
LEGACY_DIST_PC = 10.0


def legacy_image(disk, inclination_deg, step):
    """Unit-illumination radiance of a legacy or parametric disk on 16 x 16 pixels."""
    return radiance(
        disk,
        jnp.asarray(LEGACY_WAVELENGTH_NM),
        0.0,
        inclination_deg,
        LEGACY_POSITION_ANGLE_DEG,
        grid=sky_grid(16, 16, step),
        dist_pc=LEGACY_DIST_PC,
    )


def _legacy_bound(key):
    """Peak-relative bound of a stored key; basis in the test docstring."""
    return PeakRtol(5e-5 if key.startswith("exovista") else 1e-6)


# The legacy ExoVista edges are hard; the port ramps them over 0.1 AU.
_PORT_EXOVISTA_TAPER_AU = 0.1


def ported_disk(kind, n_nodes, **moved):
    """The ParametricDisk port of one legacy case, with some legacy inputs moved."""
    if kind == "grater":
        params = {**LEGACY_GRATER, **moved}
        taper = params.pop("cutoff_width_AU")
        return from_augereau(
            **params,
            taper_width_AU=taper,
            amplitude=DensityDust(
                level=1.0, profile_id="parametric-disk", calibration_id="unit-profile"
            ),
            reference_wavelength_nm=LEGACY_WAVELENGTH_NM,
            n_los_nodes=n_nodes,
        )
    return from_exovista(
        **{**LEGACY_EXOVISTA, **moved},
        taper_width_AU=_PORT_EXOVISTA_TAPER_AU,
        amplitude=DensityDust(
            level=1.0, profile_id="parametric-disk", calibration_id="unit-profile"
        ),
        reference_wavelength_nm=LEGACY_WAVELENGTH_NM,
        n_los_nodes=n_nodes,
    )


@vv.regression
def test_ports_match_the_legacy_references():
    """Fails if from_augereau or from_exovista stops rendering its legacy disk.

    The ports of the legacy cases (a chromatic Grater ring read at 550 nm,
    between knots where g and the albedo both vary, and an ExoVista ring) are
    rendered on the stored grids and compared with the legacy images, and in
    float64 their derivatives by central differences (relative step 1e-5)
    with the stored legacy derivatives. Tolerance basis: spike, the legacy
    bounds of 1e-6 (Grater) and 5e-5 (ExoVista) of each key's peak, above the
    about 1e-7 to which float64 images converge (the window drops the
    vertical law below TAIL_TOLERANCE, exp(-16) = 1.1e-7 of its peak); measured
    8.5e-9 and 1.35e-5 for the images in float64 (the ExoVista value is the
    legacy class's own drift on the new window, not the port). The derivatives
    differ by at most 6.3e-8 and 1.2e-5. Mutants: without forward scattering (g = 0)
    the Grater image moves by 0.49 of its peak; linear interpolation of the
    tabulated g and albedo moves it by 5.7e-3 (g is linear across these knots, so
    only the albedo's interpolation is pinned).
    """
    stored = np.load(_LEGACY_PATH)
    for name, (kind, inclination, n_nodes, step, leaves) in LEGACY_CASES.items():
        base = LEGACY_GRATER if kind == "grater" else LEGACY_EXOVISTA
        render = eqx.filter_jit(lambda d, i=inclination, s=step: legacy_image(d, i, s))
        values = {"image": render(ported_disk(kind, n_nodes))}
        for leaf in leaves:
            delta = 1e-5 * abs(base[leaf])
            up, down = (
                render(ported_disk(kind, n_nodes, **{leaf: base[leaf] + d}))
                for d in (delta, -delta)
            )
            values[f"d_{leaf}"] = (up - down) / (2 * delta)
        for key, value in values.items():
            reference = stored[f"float64/{name}/{key}"]
            bound = _legacy_bound(name).rtol * np.abs(reference).max()
            np.testing.assert_allclose(
                np.asarray(value), reference, rtol=0, atol=bound, err_msg=key
            )
    # The lobes of the dust may be named in any order.
    turned = ported_disk("exovista", 8, g0=0.6, g1=0.9, w0=0.25, w1=0.7)
    assert eqx.tree_equal(turned, ported_disk("exovista", 8))


# ---------------------------------------------------------------------------
# Parametric disks: shared components on one 16 x 16 grid at 10 pc
# ---------------------------------------------------------------------------

_UNIT = DensityDust(
    level=1.0, profile_id="parametric-disk", calibration_id="unit-profile"
)
# Thirteen breakpoints, evenly spaced in ln r: nine weights, and the basis sums
# to one between t_3 = 0.5 AU and t_9 = 2 AU.
_KNOTS_AU = np.geomspace(0.25, 4.0, 13)
_GRID = sky_grid(16, 16, 0.025)
# Odd, so the centre pixel is the star (all offsets zero).
_ODD_GRID = sky_grid(9, 9, 0.05)
_DIST_PC = 10.0


def _belt(**overrides):
    """Two-power-law belt peaking at 1 AU, support 0.3 to 3 AU."""
    settings = dict(
        peak_radius_AU=1.0,
        inner_slope=6.0,
        outer_slope=-4.0,
        inner_radius_AU=0.3,
        outer_radius_AU=3.0,
        taper_width_AU=0.3,
    )
    settings.update(overrides)
    return TwoPowerLawRadialProfile(**settings)


def _disk(
    surface_density=None,
    *,
    vertical=None,
    phase=None,
    spectrum=None,
    amplitude=_UNIT,
    n_los_nodes=64,
):
    """A ParametricDisk with the belt, a 5 percent linear flare and a forward phase."""
    return ParametricDisk(
        surface_density=_belt() if surface_density is None else surface_density,
        vertical=(
            GaussianVerticalProfile(0.05, 1.0, 1.0) if vertical is None else vertical
        ),
        phase=LogPolynomialPhase(jnp.array([0.6, 0.2])) if phase is None else phase,
        amplitude=amplitude,
        spectrum=spectrum,
        n_los_nodes=n_los_nodes,
    )


@eqx.filter_jit
def _image(disk, inclination_deg, position_angle_deg=0.0, grid=_GRID):
    """Unit-illumination radiance at 550 nm on a caller-owned grid."""
    return radiance(
        disk,
        jnp.asarray(550.0),
        0.0,
        inclination_deg,
        position_angle_deg,
        grid=grid,
        dist_pc=_DIST_PC,
    )


def _point(disk, east_AU, north_AU, inclination_deg, position_angle_deg=0.0):
    """Unit-illumination radiance at 550 nm at sky offsets given in AU."""
    star = FlatStar(jnp.asarray((_DIST_PC * pc2AU) ** -2))
    return disk.photon_radiance_at(
        jnp.asarray(550.0),
        0.0,
        jnp.asarray(east_AU) / _DIST_PC,
        jnp.asarray(north_AU) / _DIST_PC,
        star=star,
        dist_pc=_DIST_PC,
        inclination_deg=inclination_deg,
        position_angle_deg=position_angle_deg,
    )


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t**3 * (10.0 - 15.0 * t + 6.0 * t * t)


def _taper(r, inner, outer, width):
    return _smoothstep((r - inner) / width) * _smoothstep((outer - r) / width)


# ---------------------------------------------------------------------------
# Test 2: independent quadrature references
# ---------------------------------------------------------------------------


@vv.case("disk-brightness", "code-verification")
@pytest.mark.parametrize("flaring", [0.0, 0.5])
def test_face_on_gaussian_layer_matches_its_closed_form(flaring):
    """Fails if the window, the vertical normalization or the 1/d^2 is wrong.

    Face-on, isotropic phase, unit surface density (spline weights of one,
    whose basis sums to one between 0.5 and 2 AU) and a thick Gaussian layer,
    ``h / r = 0.3`` at 1 AU. The ray at radius r integrates
    ``Z / (r^2 + z^2)``, exactly ``sqrt(pi) erfcx(r / h) / (r h)``; the
    thin-disk value ``1 / r^2`` is 1.5 to 9 percent away here, so the test
    separates quadrature error from that approximation. Tolerance basis:
    floating-point plus truncation. The exp(-16) window omits a 1e-8 relative
    tail, and 64 nodes converge spectrally on this smooth integrand: measured
    1.0e-8 in float64. Allow 1e-7 relative error.
    """
    disk = _disk(
        SplineRadialProfile(_KNOTS_AU, jnp.ones(9)),
        vertical=GaussianVerticalProfile(0.3, flaring, 1.0),
        phase=LogPolynomialPhase(jnp.zeros(1)),
    )
    radii = np.array([0.6, 1.0, 1.7])
    image = np.asarray(_point(disk, radii, np.zeros(3), 0.0))
    height = 0.3 * radii**flaring
    expected = np.sqrt(np.pi) * erfcx(radii / height) / (radii * height)
    assert np.all(np.abs(expected * radii**2 - 1) > 0.01)
    tolerance = 1e-7
    np.testing.assert_allclose(image, expected, rtol=tolerance, atol=0)


@vv.case("disk-brightness", "code-verification")
def test_an_exponential_layer_is_drawn_as_one():
    """Fails if a layer with another vertical exponent is drawn as a Gaussian one.

    Truth: the density ``exp(-|z| / h)`` over that of the Gaussian, each integrated
    with ``1 / (r^2 + z^2)`` along a face-on ray, for the same density in the midplane.
    The layer is thick, ``h / r = 0.43``, so another shape differs by 9 percent. The
    law has a kink in the midplane: one rule across it leaves 2.5 percent at 64 nodes.
    Tolerance: the tail beyond the window, 1e-7 of the exponential.
    """
    thick = dict(ksi0_AU=0.3, g_HG_grid=(0.0, 0.0, 0.0))
    radii = np.array([0.5, 0.7, 1.4])
    light, gaussian = (
        _point(ported_disk("grater", 64, gamma=g, **thick), radii, 0 * radii, 0.0)
        for g in (1.0, 2.0)
    )

    def column(r, gamma):
        height = 0.3 * r / 0.7
        return quad(
            lambda z: np.exp(-((z / height) ** gamma)) / (r * r + z * z), 0, np.inf
        )[0]

    expected = [column(r, 1) / column(r, 2) for r in radii]
    np.testing.assert_allclose(light / gaussian, expected, rtol=2e-7)


def _chord_reference(case, inclination_deg, east_AU, north_AU, position_angle_deg):
    """Independent integral over the whole chord of the outer cylinder.

    Float64 NumPy formulas of the density and phase, integrated by adaptive
    quadrature with the midplane crossing as a breakpoint.
    """
    c1, c2 = 0.6, 0.2
    i, p = np.radians([inclination_deg, position_angle_deg])
    x = np.sin(p) * east_AU + np.cos(p) * north_AU
    y0 = -np.cos(p) * east_AU + np.sin(p) * north_AU
    outer = 3.0
    half = np.sqrt(outer**2 - x**2)
    low, high = sorted(
        ((-half - y0 * np.cos(i)) / np.sin(i), (half - y0 * np.cos(i)) / np.sin(i))
    )

    def integrand(depth):
        y = y0 * np.cos(i) + depth * np.sin(i)
        z = -y0 * np.sin(i) + depth * np.cos(i)
        r = np.hypot(x, y)
        distance_sq = x * x + y * y + z * z
        mu = depth / np.sqrt(distance_sq)
        if case == "convex_flare":
            height = 0.05 * r**1.5
            a, b = 6.0, -4.0
            shift = np.log(-a / b) / (2 * (a - b))
            u = np.log(max(r, 0.3)) + shift
            shape = np.exp(
                -0.5 * (np.logaddexp(-2 * a * u, -2 * b * u))
                + 0.5 * np.logaddexp(-2 * a * shift, -2 * b * shift)
            )
        else:
            height = 0.02 * r
            u = np.log(max(r, 0.3) / 1.2)
            shape = np.exp(-0.5 * (u / (0.03 if u < 0 else 0.05)) ** 2)
        sigma = shape * _taper(r, 0.3, 3.0, 0.3)
        vertical = np.exp(-((z / height) ** 2)) / (np.sqrt(np.pi) * height)
        return sigma * vertical * np.exp(c1 * mu + c2 * mu * mu) / distance_sq

    crossing = y0 * np.tan(i)
    points = [crossing] if low < crossing < high else None
    return quad(integrand, low, high, points=points, limit=500, epsabs=0, epsrel=1e-11)[
        0
    ]


_CHORD_DISKS = {
    "convex_flare": lambda: _disk(
        vertical=GaussianVerticalProfile(0.05, 1.5, 1.0), n_los_nodes=512
    ),
    "narrow_ring": lambda: _disk(
        GaussianRingRadialProfile(1.2, 0.03, 0.05, 0.3, 3.0, 0.3),
        vertical=GaussianVerticalProfile(0.02, 1.0, 1.0),
        n_los_nodes=512,
    ),
}
# Along the line of nodes (sin 30, cos 30) and across it, (-cos 30, sin 30), in AU:
# near the ansae, inside the ring and off the midplane.
_NODES_30 = np.array([0.5, np.sqrt(3) / 2])
_ACROSS_30 = np.array([-np.sqrt(3) / 2, 0.5])
_CHORD_POINTS_AU = np.array(
    [
        s * _NODES_30 + t * _ACROSS_30
        for s, t in [(1.2, 0.01), (-1.1, -0.02), (0.6, 0.015), (0.9, 0.3)]
    ]
)


@vv.case("disk-brightness", "code-verification")
@pytest.mark.parametrize("case", sorted(_CHORD_DISKS))
@pytest.mark.parametrize("inclination", [70.0, 88.5, 110.0])
def test_inclined_rays_match_an_independent_chord_integral(case, inclination):
    """Fails if the integrator's window clips emission or its nodes are misplaced.

    A convex flare (``h ~ r^1.5``, where a tangent window loses light) and a
    narrow ring (ln-r widths 0.03 and 0.05, ``h / r = 0.02``), at
    inclinations on both sides of 90 deg and near edge-on, against adaptive
    quadrature over the whole chord of the outer cylinder with independent
    NumPy formulas. Tolerance basis: spike, 2e-5 of the largest value. With
    512 nodes the float64 error is at most 1.2e-8 of it, except 9.3e-6 for
    the narrow ring at 88.5 deg, whose window is the 5 AU chord crossing a
    0.05 AU ring twice (a subdivided window would need fewer nodes).
    Float64 agreement is limited to about 1e-7 of the peak by
    the window, which drops the vertical law below TAIL_TOLERANCE (exp(-16),
    1.1e-7 of its peak).
    """
    disk = _CHORD_DISKS[case]()
    east, north = _CHORD_POINTS_AU.T
    image = np.asarray(_point(disk, east, north, inclination, 30.0))
    expected = np.array(
        [_chord_reference(case, inclination, e, n, 30.0) for e, n in _CHORD_POINTS_AU]
    )
    assert expected.max() > 0
    np.testing.assert_allclose(image, expected, rtol=0, atol=2e-5 * expected.max())


def _edge_on_ring(n_nodes):
    """An ExoVista-like ring at 1 AU, dror 0.05, scale height 0.07 AU."""
    return _disk(
        ExovistaRadialProfile(1.0, 0.05, 0.2, 1.0, 0.1, 3.0, 0.05),
        vertical=GaussianVerticalProfile(0.05 * math.sqrt(2.0), 1.0, 1.0),
        phase=AnchoredHenyeyGreensteinPhase(g=jnp.array([0.4])),
        n_los_nodes=n_nodes,
    )


@vv.case("disk-brightness", "code-verification")
def test_narrow_edge_on_ring_converges_at_the_documented_node_counts():
    """Fails if the node count a narrow edge-on ring needs grows past the docs.

    An ExoVista-like ring (``dror = 0.05``, C0 slope breaks, outer radius
    3 AU) at 88.5 deg, read along the midplane from ansa to ansa and 0.03 AU
    off it, against 1024 nodes. A single Gauss-Legendre rule spans the whole
    chord, so its nodes must resolve the 0.1 AU ring on a chord of up to 6 AU:
    convergence is algebraic, not spectral. Tolerance basis: spike, the
    measured peak-relative errors with a margin of about 1.5: 0.67 at 32
    nodes, 0.16 at 64, 0.077 at 128 and 7.1e-4 at 512 (the reference itself
    is 2.2e-4 from 2048 nodes). ``ParametricDisk`` documents 512 nodes for
    1e-3 on such a ring.
    """
    east = np.linspace(-1.3, 1.3, 53)
    east = np.concatenate([east, east])
    north = np.repeat([0.0, 0.03], 53)
    reference = np.asarray(_point(_edge_on_ring(1024), east, north, 88.5))
    peak = np.abs(reference).max()
    errors = {
        n: np.abs(
            np.asarray(_point(_edge_on_ring(n), east, north, 88.5)) - reference
        ).max()
        / peak
        for n in (32, 64, 128, 512)
    }
    bounds = {32: 1.0, 64: 0.25, 128: 0.12, 512: 1.1e-3}
    assert all(errors[n] <= bounds[n] for n in bounds), errors
    assert errors[32] > errors[64] > errors[128] > errors[512], errors


# ---------------------------------------------------------------------------
# Test 3: linearity and the adjoint
# ---------------------------------------------------------------------------


def _leaf_at(tree, path):
    for key in path:
        tree = getattr(tree, key.name) if isinstance(key, GetAttrKey) else tree[key.idx]
    return tree


def _with_coefficients(tree, paths, values):
    return eqx.tree_at(lambda t: [_leaf_at(t, p) for p in paths], tree, list(values))


def _linear_scene():
    """Nested composite: two spline blocks, a fixed belt, a dipole and an SB child."""
    first = _disk(
        SumSurfaceDensity(
            (
                SplineRadialProfile(_KNOTS_AU, jnp.zeros(9)),
                MajorAxisDipole(SplineRadialProfile(_KNOTS_AU, jnp.zeros(9))),
                _belt(),
                MajorAxisDipole(_belt(peak_radius_AU=1.5)),
            )
        )
    )
    second = _disk(
        SplineRadialProfile(_KNOTS_AU, jnp.zeros(9)),
        phase=AnchoredHenyeyGreensteinPhase(g=jnp.array([0.4])),
    )
    calibrated = _disk(
        SplineRadialProfile(_KNOTS_AU, jnp.ones(9)),
        amplitude=SurfaceBrightnessDust(level=1.0),
    )
    return CompositeDisk((first, CompositeDisk((second, calibrated))))


@vv.case("disk-brightness", "code-verification")
def test_coefficient_block_is_affine_with_an_exact_transpose():
    """Fails if the declared block is incomplete, nonlinear or misordered.

    A nested composite holds a spline, a spline dipole, a fixed belt and an
    analytic dipole (so the zero-coefficient image b is not zero), a second
    spline disk, and a surface-brightness child that must declare nothing.
    The paths are checked in packing order. Additivity of the centred render
    and a forward-transpose dot product through a fixed 5 x 5 Gaussian PSF
    use random blocks. Tolerance basis: floating-point, 32 roundings of the
    image peak for additivity and of the summed terms of the dot product
    (measured at most 3.7 and 0.1 roundings).
    """
    scene = _linear_scene()
    first = (GetAttrKey("components"), SequenceKey(0), GetAttrKey("surface_density"))
    second = (
        GetAttrKey("components"),
        SequenceKey(1),
        GetAttrKey("components"),
        SequenceKey(0),
        GetAttrKey("surface_density"),
    )
    expected = (
        (*first, GetAttrKey("terms"), SequenceKey(0), GetAttrKey("weights")),
        (
            *first,
            GetAttrKey("terms"),
            SequenceKey(1),
            GetAttrKey("profile"),
            GetAttrKey("weights"),
        ),
        (*second, GetAttrKey("weights")),
    )
    paths = scene.linear_coefficients()
    assert paths == expected
    assert scene.components[1].components[1].linear_coefficients() == ()

    def render(values):
        return _image(_with_coefficients(scene, paths, values), 60.0, 30.0)

    zero = [jnp.zeros_like(_leaf_at(scene, p)) for p in paths]
    rng = np.random.default_rng(0)

    def draw():
        return [jnp.asarray(rng.normal(size=z.shape), dtype=z.dtype) for z in zero]

    a, b = draw(), draw()
    base = render(zero)
    assert float(jnp.max(jnp.abs(base))) > 0
    centred = [
        render(v) - base for v in (a, b, [x + y for x, y in zip(a, b, strict=True)])
    ]
    peak = float(jnp.max(jnp.abs(render(a)))) + float(jnp.max(jnp.abs(base)))
    np.testing.assert_allclose(
        centred[2], centred[0] + centred[1], rtol=0, atol=float(ulps(32, peak))
    )

    kernel = jnp.exp(-0.5 * (jnp.arange(-2, 3) ** 2)[:, None] / 1.5)
    kernel = (kernel * kernel.T).astype(base.dtype)
    _, linear = jax.linearize(render, zero)

    def forward(values):
        return convolve2d(linear(values), kernel, mode="same")

    np.testing.assert_allclose(
        linear(a), centred[0], rtol=0, atol=float(ulps(32, peak))
    )
    v = jnp.asarray(np.random.default_rng(1).normal(size=base.shape), base.dtype)
    (transpose,) = jax.linear_transpose(forward, zero)(v)
    lhs = jnp.vdot(forward(a), v)
    rhs = sum(jnp.vdot(x, t) for x, t in zip(a, transpose, strict=True))
    scale = float(jnp.sum(jnp.abs(forward(a) * v)))
    np.testing.assert_allclose(lhs, rhs, rtol=0, atol=float(ulps(32, scale)))


# ---------------------------------------------------------------------------
# Test 4: gradients against central differences
# ---------------------------------------------------------------------------

_GRADIENT_START = jnp.ones(8)


def _scaled(disk, p):
    """The disk with seven leaves scaled by p[:7] and the inclination by p[7]."""
    sd, vertical = disk.surface_density, disk.vertical
    return eqx.tree_at(
        lambda d: [
            d.surface_density.peak_radius_AU,
            d.surface_density.outer_slope,
            d.surface_density.inner_radius_AU,
            d.surface_density.outer_radius_AU,
            d.vertical.e_folding_height_AU,
            d.vertical.flaring_index,
            d.phase.coefficients,
        ],
        disk,
        [
            p[0] * sd.peak_radius_AU,
            p[1] * sd.outer_slope,
            p[2] * sd.inner_radius_AU,
            p[3] * sd.outer_radius_AU,
            p[4] * vertical.e_folding_height_AU,
            p[5] * vertical.flaring_index,
            p[6] * disk.phase.coefficients,
        ],
    )


@jax.jit
def _gradient_image(p, inclination):
    """The gradient fixture's 9 x 9 image, star pixel at the centre."""
    disk = _scaled(_disk(n_los_nodes=96), p)
    return _image(disk, inclination + p[7] - 1.0, 30.0, _ODD_GRID)


@jax.jit
def _gradient_probe(p, inclination, weights, norms):
    """A weighted image sum and the star pixel, each over its value at p = 1."""
    image = _gradient_image(p, inclination)
    return jnp.stack([jnp.sum(weights * image) / norms[0], image[4, 4] / norms[1]])


# The window closes onto the chord where 4 h0 / r_h tan(i) = 1 for a linear flare.
_CLOSING_DEG = math.degrees(math.atan(1.0 / (4.0 * 0.05)))


@vv.case("disk-brightness", "code-verification")
@pytest.mark.parametrize("inclination", [0.0, _CLOSING_DEG, 90.0])
def test_gradients_match_central_differences(inclination):
    """Fails if a gradient is wrong, not only if it is infinite.

    ``check_grads`` (forward and reverse) of a weighted image sum and of the
    star pixel alone, with respect to the peak radius, the outer slope, both
    moving support ends, the scale height, the flaring index, the phase
    coefficients and the inclination (a degree per unit), at face-on,
    edge-on and the inclination where the window closes onto the chord.
    Every parameter is order one. Tolerance basis: central differences.
    Float64: step 1e-5, bound 1e-5 (measured 3e-9 absolute on order-one
    derivatives). The star pixel reads finite with finite
    reverse-mode gradients; face-on it is exactly zero (the ray stays at
    r = 0, inside every density's zero region).
    """
    weights = jnp.asarray(np.random.default_rng(0).random(_ODD_GRID.shape))
    start = _GRADIENT_START.astype(weights.dtype)
    reference = _gradient_image(start, inclination)
    norms = jnp.stack([jnp.sum(weights * reference), jnp.max(reference)])

    def probe(p):
        return _gradient_probe(p, inclination, weights, norms)

    eps, tolerance = 1e-5, 1e-5
    check_grads(
        probe,
        (start,),
        order=1,
        modes=("fwd", "rev"),
        eps=eps,
        atol=tolerance,
        rtol=tolerance,
    )
    star_value, star_gradient = jax.value_and_grad(lambda p: probe(p)[1])(start)
    assert np.isfinite(float(star_value))
    assert np.all(np.isfinite(np.asarray(star_gradient)))


# ---------------------------------------------------------------------------
# Test 5: vertical normalization and conservative bounds
# ---------------------------------------------------------------------------

_VERTICAL_LAWS = {
    "gaussian": lambda flaring: GaussianVerticalProfile(0.1, flaring, 1.0),
    "power_exponential": lambda flaring: PowerExponentialVerticalProfile(
        0.1, flaring, 1.0, 1.3
    ),
}


@vv.case("disk-brightness", "code-verification")
@pytest.mark.parametrize("law", sorted(_VERTICAL_LAWS))
def test_vertical_laws_integrate_to_one_and_bound_conservatively(law):
    """Fails if a law's normalization or its height bound is wrong.

    Normalization: adaptive quadrature of Z over height at three radii is one.
    Tolerance basis: floating-point, ten times the quadrature's relative
    target, 1e-12 in float64.
    Bound: for a convex flare (index 1.5) over radial intervals, Z at the
    bound is below the tail tolerance of its midplane value at every radius
    in the interval (allowing 16 roundings); the bound at the interval
    midpoint, a non-conservative choice, fails at the outer end, so the
    check has teeth.
    """
    vertical = _VERTICAL_LAWS[law](1.0)
    quad_rtol = 1e-12
    for radius in (0.5, 1.0, 2.5):
        r = jnp.asarray(radius)

        def density(z, r=r):
            return float(vertical(jnp.asarray(z, dtype=r.dtype), r))

        # The law is even in z; the power-exponential cusp sits at the end point.
        total = 2 * quad(density, 0, np.inf, epsabs=0, epsrel=quad_rtol, limit=200)[0]
        np.testing.assert_allclose(total, 1.0, rtol=10 * quad_rtol)

    convex = _VERTICAL_LAWS[law](1.5)
    for low, high in ((0.4, 1.0), (1.0, 3.0), (0.0, 2.0)):
        bound = convex.height_bounds(
            jnp.asarray(low), jnp.asarray(high), TAIL_TOLERANCE
        )
        radii = jnp.linspace(max(low, 1e-3), high, 201)
        ratio = convex(bound, radii) / convex(jnp.zeros_like(radii), radii)
        assert float(jnp.max(ratio)) <= TAIL_TOLERANCE * (1 + float(ulps(16, 1.0)))
        middle = jnp.asarray(0.5 * (low + high))
        short = convex.height_bounds(middle, middle, TAIL_TOLERANCE)
        at_end = convex(short, jnp.asarray(high)) / convex(0.0, jnp.asarray(high))
        assert float(at_end) > TAIL_TOLERANCE
    # Whole numbers for the radius read the same heights as fractions.
    whole = GaussianVerticalProfile(0.1, 1.0, 2.5).height_AU(jnp.array([0, 5]))
    np.testing.assert_allclose(whole, [0.1, 0.2], rtol=float(ulps(4, 1.0)))


# ---------------------------------------------------------------------------
# Test 6: phase functions
# ---------------------------------------------------------------------------

_MU_KNOTS = np.linspace(-0.8, 0.8, 5)
_PHASE_KNOTS_NM = np.array([450.0, 550.0, 700.0, 900.0])


def _phases():
    return {
        "log_polynomial": LogPolynomialPhase(jnp.array([0.7, 0.3, -0.1])),
        "log_spline": LogSplinePhase(
            _MU_KNOTS, jnp.array([0.4, -0.2, 0.1, 0.5, 0.9, 1.3])
        ),
        "anchored_hg": AnchoredHenyeyGreensteinPhase(
            g=jnp.array([0.6, -0.3, 0.1]), weights=jnp.array([0.4, 0.2])
        ),
        "chromatic_hg": ChromaticAnchoredHenyeyGreensteinPhase(
            _PHASE_KNOTS_NM, jnp.array([0.2, 0.35, 0.5, 0.6])
        ),
    }


def _hg(mu, g):
    """Sphere-normalized Henyey-Greenstein, written independently in NumPy."""
    return (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * mu) ** 1.5)


@vv.case("disk-brightness", "code-verification")
@pytest.mark.parametrize("name", sorted(_phases()))
def test_phase_is_one_at_ninety_degrees_for_every_wavelength(name):
    """Fails if a phase function loses its 90-degree anchor at any wavelength.

    Read at ``mu = 0`` at knot and between-knot wavelengths, as the integrator
    passes them (a leading wavelength axis). Tolerance basis: exact algebra,
    two roundings of one (numerator and denominator are the same expression).
    """
    phase = _phases()[name]
    wave = jnp.array([450.0, 500.0, 551.0, 900.0])[:, None]
    values = jnp.broadcast_to(phase(jnp.zeros(1), None, wave), (4, 1))
    np.testing.assert_allclose(values, 1.0, rtol=0, atol=float(ulps(2, 1.0)))


@vv.case("disk-brightness", "code-verification")
@pytest.mark.parametrize("name", ["one_term", *_phases()])
def test_a_compiled_disk_equals_the_plain_one_at_many_points(name):
    """The disk is a constant of the compiled function, as in a fit of other values.

    A compiled CPU program takes another path from 4096 elements on. For one
    Henyey-Greenstein term that path once returned values wrong by the size of the
    image, without an error. The reference is the same disk read point by point.
    """
    one_term = AnchoredHenyeyGreensteinPhase(g=jnp.array([0.5]))
    disk = _disk(phase=one_term if name == "one_term" else _phases()[name])
    east, north = jnp.asarray(np.random.default_rng(0).uniform(-1.5, 1.5, (2, 5000)))
    plain = np.asarray(_point(disk, east, north, 60.0))
    compiled = np.asarray(jax.jit(lambda e, n: _point(disk, e, n, 60.0))(east, north))
    assert plain.max() > 0
    np.testing.assert_allclose(compiled, plain, rtol=1e-9, atol=1e-12 * plain.max())


def test_phase_families_match_their_definitions():
    """Fails if a phase family is mis-normalized, degenerate or extrapolates.

    The anchored HG mixture equals the NumPy mixture over its value at 90 deg
    (16 roundings of the peak). The log-spline contrasts have a full-rank
    Jacobian on 41 sampled cosines (smallest singular value above 1e-3 of the
    largest, measured 0.03), so no direction of the leaves is null, while the
    old parameterization with one coefficient per basis function has a null
    direction (a common shift). Outside its knots the log-spline is constant
    (exact). The chromatic phase equals HG(g(lambda)) over its 90-deg value at
    a knot (16 roundings), and between knots g and a spectrum follow SciPy's cubic with
    the slopes that the module states, the mean of the two lines at a knot (16
    roundings); a not-a-knot spline is 1e-3 away. In the forward
    peak of g = 0.999 the float32 phase is right to 1e-5, where 1 + g^2 - 2 g mu would
    lose a tenth of it.
    """
    phases = _phases()
    mu = jnp.linspace(-1.0, 1.0, 41)
    g, w = np.array([0.6, -0.3, 0.1]), np.array([1.0, 0.4, 0.2])
    mixture = (w[:, None] * _hg(np.asarray(mu)[None], g[:, None])).sum(0)
    expected = mixture / (w * _hg(0.0, g)).sum()
    actual = phases["anchored_hg"](mu, None, jnp.asarray(550.0))
    np.testing.assert_allclose(actual, expected, atol=float(ulps(16, expected.max())))

    spline = phases["log_spline"]

    def log_phase(contrasts):
        return jnp.log(
            eqx.tree_at(lambda p: p.contrasts, spline, contrasts)(mu, None, 0)
        )

    jacobian = np.asarray(jax.jacfwd(log_phase)(spline.contrasts), dtype=np.float64)
    singular = np.linalg.svd(jacobian, compute_uv=False)
    assert singular.min() > 1e-3 * singular.max()
    # One coefficient per basis function: the reference column is minus the sum
    # of the others (the basis sums to one), a null direction of the leaves.
    every = np.insert(jacobian, spline.reference_index, -jacobian.sum(1), axis=1)
    assert np.linalg.matrix_rank(every) == every.shape[1] - 1

    beyond = spline(jnp.array([-1.0, -0.9, 0.85, 1.0]), None, 0)
    edges = spline(jnp.array([-0.8, -0.8, 0.8, 0.8]), None, 0)
    np.testing.assert_array_equal(beyond, edges)

    chromatic = phases["chromatic_hg"](mu, None, jnp.asarray([[550.0]]))[0]
    expected = _hg(np.asarray(mu), 0.35) / _hg(0.0, 0.35)
    np.testing.assert_allclose(
        chromatic, expected, atol=float(ulps(16, expected.max()))
    )
    knots, g = _PHASE_KNOTS_NM, np.asarray(phases["chromatic_hg"].g)
    wave = np.linspace(knots[0], knots[-1], 50)
    lines = np.diff(g) / np.diff(knots)
    slopes = np.concatenate([lines[:1], (lines[1:] + lines[:-1]) / 2, lines[-1:]])
    cubic = CubicHermiteSpline(knots, g, slopes)(wave)
    assert np.abs(CubicSpline(knots, g)(wave) - cubic).max() > 1e-3
    np.testing.assert_allclose(
        phases["chromatic_hg"].asymmetry(wave), cubic, atol=float(ulps(16, 1.0))
    )
    table = TabulatedScatteringSpectrum(knots, g, 550.0)
    np.testing.assert_allclose(table(wave), cubic / 0.35, atol=float(ulps(32, 1.0)))
    between = replace(table, reference_wavelength_nm=550.5)
    assert between(jnp.array([700])) == between(jnp.array([700.0]))

    g, mu = np.float32(0.999), np.float32(1.0)
    peak = henyey_greenstein(jnp.asarray(mu), jnp.asarray(g))
    assert float(peak) == pytest.approx(_hg(1.0, float(g)), rel=1e-5)


# ---------------------------------------------------------------------------
# Test 7: sign anchors from the shared sky fixture
# ---------------------------------------------------------------------------


@vv.case("disk-brightness", "code-verification")
@pytest.mark.parametrize("inclination", [60.0, 120.0])
def test_dipole_and_near_side_follow_the_documented_axes(inclination):
    """Fails if the dipole or the forward-scattering side has a sign error.

    Expected directions come from the viz disk basis (line of nodes and near
    half), not from the integrator. A positive major-axis dipole brightens the
    ansa along +nodes at either inclination; forward scattering brightens the
    projected near half, which reverses across 90 deg. Each half outshines the
    other by a factor well above one, so only a sign error fails.
    """
    pa = 30.0
    nodes, near, _ = disk_axes_sky(inclination, pa)
    east, north = _GRID.orientation.detector_to_sky(*_GRID.coordinates())
    east, north = np.asarray(east), np.asarray(north)
    along_nodes = east * nodes[0] + north * nodes[1]
    along_near = east * near[0] + north * near[1]

    dipole = _disk(
        SumSurfaceDensity((_belt(), MajorAxisDipole(_belt()))),
        phase=LogPolynomialPhase(jnp.zeros(1)),
    )
    image = np.asarray(_image(dipole, inclination, pa))
    plus = image[along_nodes > 0.05].sum()
    minus = image[along_nodes < -0.05].sum()
    assert plus > 3 * minus

    forward = np.asarray(_image(_disk(), inclination, pa))
    assert forward[along_near > 0.01].sum() > 1.5 * forward[along_near < -0.01].sum()


# ---------------------------------------------------------------------------
# Test 8: calibration
# ---------------------------------------------------------------------------


def _ring_reads(disk, star, wavelength_nm, radius_AU, n_azimuths=12):
    """Face-on radiance at n azimuths of one radius, wavelength axes first."""
    angles = 2 * np.pi * np.arange(n_azimuths) / n_azimuths
    arcsec = radius_AU / _DIST_PC
    return disk.photon_radiance_at(
        jnp.asarray(wavelength_nm),
        0.0,
        jnp.asarray(arcsec * np.cos(angles)),
        jnp.asarray(arcsec * np.sin(angles)),
        star=star,
        dist_pc=_DIST_PC,
        inclination_deg=0.0,
        position_angle_deg=0.0,
    )


@pytest.mark.parametrize("inclination", [0.0, 35.0, 90.0, 145.0])
def test_thin_disk_scattering_cosines_span_plus_minus_sin_i(inclination):
    """Fails if the thin-disk range is not the midplane's own extremes.

    A midplane point at azimuth phi from the line of nodes scatters at
    ``mu = sin(i) sin(phi)``: the extremes are ``-+|sin i|``, reached on the
    minor axis, and the range is symmetric about 90 deg. Tolerance basis:
    floating-point, 2 roundings of one.
    """
    low, high = thin_disk_scattering_cosine_range(jnp.asarray(inclination))
    phi = np.linspace(0.0, 2.0 * np.pi, 721)
    mu = np.sin(np.radians(inclination)) * np.sin(phi)
    tolerance = float(ulps(2, 1.0))
    np.testing.assert_allclose([low, high], [mu.min(), mu.max()], atol=tolerance)


@vv.regression
def test_parity_clamped_spline(precision):
    """Fails if either disk reader shifts a tap or extends the wrong interval.

    Test-only copy of the previous clamped polynomials. Allow 16 roundings
    at the coefficient scale for reordered cubics and the four-term sum.
    """
    coefficients = np.array([0.2, 1.0, -0.7, 2.0, 0.1], dtype=precision)
    points = np.array([-0.1, 0, 0.1, 0.5, 0.9, 1, 1.7, 2, 2.2], dtype=precision)
    expected = []
    for point in points:
        s = np.clip(float(point), 0.0, 2.0)
        i = min(int(s), 1)
        t = s - i
        basis = np.zeros(5)
        basis[i : i + 4] = (
            np.array(
                [
                    (1 - t) ** 3,
                    3 * t**3 - 6 * t**2 + 4,
                    -3 * t**3 + 3 * t**2 + 3 * t + 1,
                    t**3,
                ]
            )
            / 6
        )
        np.testing.assert_array_max_ulp(
            cardinal_cubic_values(point, 5), basis, maxulp=16
        )
        expected.append(basis @ coefficients)
    actual = cardinal_cubic(jnp.asarray(points), jnp.asarray(coefficients))
    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=float(ulps(16, coefficients.max()))
    )


def test_spline_difference_matrix_annihilates_low_order_weights():
    """Fails if the smoothness penalty misses or adds a polynomial null space.

    The ``order``-th difference of the weights vanishes on polynomials in
    the weight index below that order and not on the next one, which the
    operator maps to the constant ``order!``. Shape ``(n - order, n)``.
    Tolerance basis: floating-point, 64 roundings of the largest weight.
    """
    profile = SplineRadialProfile(_KNOTS_AU, jnp.ones(9))
    index = np.arange(9.0)
    for order in (1, 2, 3):
        matrix = np.asarray(profile.difference_matrix(order))
        assert matrix.shape == (9 - order, 9)
        tolerance = float(ulps(64, index.max() ** order))
        for power in range(order):
            np.testing.assert_allclose(matrix @ index**power, 0.0, atol=tolerance)
        np.testing.assert_allclose(
            matrix @ index**order, math.factorial(order), atol=tolerance
        )


@vv.case("disk-brightness", "code-verification")
class _TwoSides(MajorAxisDipole):
    """A profile that is brighter on both ends of the major axis."""

    def __call__(self, x_AU, y_AU):
        side = (x_AU**2 - y_AU**2) / (x_AU**2 + y_AU**2)
        return self.profile(x_AU, y_AU) * side


def test_surface_brightness_calibrates_the_azimuthal_mean():
    """Fails if the calibration reads one point, or a density level is rescaled.

    A belt that is brighter on one side of the major axis and on both of its ends, by
    the strength of the belt, ``SurfaceBrightnessDust`` level 3
    (22 mag arcsec^-2 per zodi, solar host at 10 pc, reference radius the
    EEID, 1 AU). The mean face-on radiance over twelve azimuths at 1 AU (not
    the eight the calibration uses; exact for the dipole either way) equals
    ``3 10^(-8.8)`` times the 550 nm zero point per arcsec^2, from primitives.
    Tolerance basis: floating-point, 64 roundings (measured 8e-16 in float64).
    A read at one point is three times the mean on the axis and nil beside it,
    so a point calibration fails. A density level passes through unchanged, and a
    level at a radius without dust is refused.
    """
    star = solar_star()
    belts = _belt(), MajorAxisDipole(_belt()), _TwoSides(_belt())
    disk = _disk(SumSurfaceDensity(belts), amplitude=SurfaceBrightnessDust(level=3.0))
    reads = np.asarray(_ring_reads(disk, star, 550.0, 1.0))
    zero = jy_to_photons_per_nm_per_m2(3636.0, 550.0)
    expected = 3 * 10 ** (-0.4 * 22) * zero / arcsec2rad**2
    np.testing.assert_allclose(reads.mean(), expected, rtol=float(ulps(64, 1.0)))
    # Azimuth 90 deg is north, the +x ansa of the dipole at position angle 0.
    assert abs(reads[3] / expected - 1) > 0.25
    nowhere = SurfaceBrightnessDust(level=3.0, reference_radius_au=5.0)
    with pytest.raises(RuntimeError, match="must scatter"):
        _ring_reads(_disk(amplitude=nowhere), star, 550.0, 1.0)
    density = replace(_UNIT, level=2.5)
    assert float(density_level(density, _disk(), star=star, dist_pc=_DIST_PC)) == 2.5


_CHROMATIC = TabulatedScatteringSpectrum(
    np.array([480.0, 550.0, 620.0]), jnp.array([1.6, 1.0, 0.5]), 550.0
)


@vv.case("disk-brightness", "code-verification")
@pytest.mark.parametrize("rule", ["band", "bolometric"])
def test_band_calibration_matches_independent_passband_integration(rule):
    """Fails if a chromatic calibration samples the band center or drops the star.

    A chromatic gray-phase disk (its spectrum falls threefold across V) on a
    5000 K blackbody host. Truth: the band mean of the rendered face-on
    azimuthal-mean radiance at 1 AU, by 32-point Gauss-Legendre on each side
    of the spectrum's knot in 506 to 594 nm, equals the promised surface
    brightness: the flux ratio of the host's band magnitude (from its own band
    mean on the same points) times the band-mean zero point per arcsec^2.
    Tolerance basis: floating-point, 1e-10 relative; the
    calibration's eight points per cell between breaks give 7e-16 in float64.
    A band-center read of the response moves the level
    by 1.7e-3, far above.
    """
    star = _LuminousBlackbody(5000.0, 6.957e8, luminosity_Lsun=0.6)
    amplitude = SurfaceBrightnessDust(level=3.0, luminosity_rule=rule)
    disk = _disk(phase=LogPolynomialPhase(jnp.zeros(1)), spectrum=_CHROMATIC)
    disk = replace(disk, amplitude=amplitude)
    band = Band(506.0, 594.0)
    # 32 points on each side of the spectrum's knot at 550 nm.
    x, w = np.polynomial.legendre.leggauss(32)
    nodes = np.concatenate([528.0 + 22.0 * x, 572.0 + 22.0 * x])
    w = np.concatenate([w, w]) * 22.0 / band.width_nm
    reads = np.asarray(_ring_reads(disk, star, nodes, 1.0)).mean(axis=-1)
    observed = np.sum(w * reads)
    flux = np.asarray(star.photon_flux_density(jnp.asarray(nodes), 0.0, dist_pc=10.0))
    zero = np.sum(w * jy_to_photons_per_nm_per_m2(3636.0, nodes))
    host_mag = -2.5 * np.log10(np.sum(w * flux) / zero)
    promised = (
        amplitude.flux_ratio(
            host_band_abs_mag=host_mag, host_luminosity_lsun=0.6, r_au=1.0
        )
        * zero
        / arcsec2rad**2
    )
    tolerance = 1e-10
    np.testing.assert_allclose(observed, promised, rtol=tolerance)
    library_zero = zero_magnitude_photon_flux_density(amplitude.passband, band=band)
    np.testing.assert_allclose(library_zero, zero, rtol=tolerance)
    center = replace(disk, spectrum=None)
    level_ratio = float(
        density_level(amplitude, disk, star=star, dist_pc=10.0)
        / density_level(amplitude, center, star=star, dist_pc=10.0)
    )
    assert abs(level_ratio - 1) > 1e-3


def _kinked_star():
    """A linearly interpolated table with knots inside V that are not the disk's."""
    return Star(
        wavelengths_nm=jnp.array([400.0, 530.0, 575.0, 700.0]),
        times_d=jnp.array([0.0]),
        flux_density_jy=jnp.array([[2000.0], [4000.0], [2500.0], [3000.0]]),
        luminosity_Lsun=1.0,
        held="linear",
    )


def _band_rule(edges, n_points):
    """Gauss-Legendre nodes and band-mean weights on the cells between edges."""
    x, w = np.polynomial.legendre.leggauss(n_points)
    widths = np.diff(edges)[:, None]
    nodes = (edges[:-1, None] + widths * (x + 1) / 2).ravel()
    weights = (widths * w / 2).ravel() / (edges[-1] - edges[0])
    return nodes, weights


@vv.regression
def test_parity_disk_reference_response():
    """Fails if the disk loses a stellar break or ignores the stellar weights.

    Test-only copy of the former eight-point cells and weighted response.
    Allow 16 roundings at the response scale for the two reductions.
    """
    star = _kinked_star()
    disk = _disk(phase=LogPolynomialPhase(jnp.zeros(1)), spectrum=_CHROMATIC)
    band = Band(506.0, 594.0)
    nodes, weights = _band_rule(np.array([506.0, 530.0, 550.0, 575.0, 594.0]), 8)

    @eqx.filter_jit
    def responses(profile, host, wave, widths):
        radius = jnp.ones_like(wave, shape=())
        flux = host.photon_flux_density(wave, 0.0, dist_pc=_DIST_PC)
        weighted = widths * flux.reshape(wave.shape)
        response = profile._face_on_reference_integral(wave, radius)
        old = jnp.sum(weighted * response) / jnp.sum(weighted)
        current = _reference_response(
            profile,
            band,
            jnp.asarray(band.center_nm, dtype=wave.dtype),
            radius,
            star=host,
            dist_pc=_DIST_PC,
            time_d=0.0,
        )
        return old, current

    old, current = responses(
        disk, star, jnp.asarray(nodes), jnp.asarray(weights * band.width_nm)
    )
    np.testing.assert_allclose(current, old, rtol=0, atol=float(ulps(16, old)))


@vv.case("disk-brightness", "code-verification")
@pytest.mark.parametrize("star_kind", ["solar", "kinked"])
def test_band_calibration_on_a_tabulated_star_matches_a_dense_reference(
    star_kind, precision
):
    """Fails if a chromatic calibration on a tabulated host ignores its knots.

    The chromatic gray-phase disk of the band test on the linear solar table
    of the other disk tests (one knot in V, at the spectrum's own 550 nm), and
    on a table with knots at 530 and 575 nm that the disk does not have.
    Truth: the band mean of the rendered face-on azimuthal-mean radiance at
    1 AU, by 32-point Gauss-Legendre on every cell between all breaks, equals
    the promised surface brightness of the band rule. Tolerance basis:
    floating-point, 1e-10 relative; the calibration's eight
    points per cell are exact for the linear table times the cubic spectrum
    (measured 1.6e-15 in float64). The response-only
    cells (the rule before the star's knots were added) are off by 3.2e-5 on
    the kinked table, far above.
    """
    star = solar_star() if star_kind == "solar" else _kinked_star()
    amplitude = SurfaceBrightnessDust(level=3.0)
    disk = _disk(phase=LogPolynomialPhase(jnp.zeros(1)), spectrum=_CHROMATIC)
    disk = replace(disk, amplitude=amplitude)
    knots = np.asarray(star.spectral_breaks_nm())
    breaks = np.concatenate([[550.0], knots[(knots > 506.0) & (knots < 594.0)]])
    edges = np.unique(np.concatenate([[506.0, 594.0], breaks]))
    nodes, w = _band_rule(edges, 32)
    reads = np.asarray(_ring_reads(disk, star, nodes, 1.0)).mean(axis=-1)
    flux = np.asarray(star.photon_flux_density(jnp.asarray(nodes), 0.0, dist_pc=10.0))
    zero = np.sum(w * jy_to_photons_per_nm_per_m2(3636.0, nodes))
    host_mag = -2.5 * np.log10(np.sum(w * flux) / zero)
    promised = (
        amplitude.flux_ratio(
            host_band_abs_mag=host_mag, host_luminosity_lsun=1.0, r_au=1.0
        )
        * zero
        / arcsec2rad**2
    )
    tolerance = 1e-10
    np.testing.assert_allclose(np.sum(w * reads), promised, rtol=tolerance)
    if star_kind == "kinked":
        # The same eight-point rule on the response's cells alone.
        coarse, cw = _band_rule(np.array([506.0, 550.0, 594.0]), 8)
        coarse_reads = np.asarray(_ring_reads(disk, star, coarse, 1.0)).mean(axis=-1)
        coarse_flux = np.asarray(
            star.photon_flux_density(jnp.asarray(coarse), 0.0, dist_pc=10.0)
        )
        dense_flux = np.asarray(
            star.photon_flux_density(jnp.asarray(nodes), 0.0, dist_pc=10.0)
        )
        per_flux = np.sum(w * reads) / np.sum(w * dense_flux)
        coarse_per_flux = np.sum(cw * coarse_reads) / np.sum(cw * coarse_flux)
        assert abs(coarse_per_flux / per_flux - 1) > 1e-5


@vv.case("disk-brightness", "code-verification")
def test_scene_route_calibrates_a_chromatic_disk_against_the_full_star():
    """Fails if a scene band route calibrates against the node star or not at all.

    A chromatic surface-brightness disk (alone and inside a composite) on the
    tabulated star with knots at 530 and 575 nm, rendered through
    ``Scene.photon_radiance_at`` with ``Sources.node_star``. Truth: the direct
    read against the full star, rescaled by the node-effective star over its
    point value, since the level is the only star-dependent factor beyond the
    flux. Tolerance basis: floating-point, 64 roundings of the peak (the
    calibration's cells and the 48-node line of sight, measured below that).
    Mutants: a read of the disk against the node star itself is refused, and a
    level calibrated with the node star's value in place of the star's spectrum
    would move the level by the weighting change, which the comparison with the
    point-star read bounds from below at 1e-5.
    """
    star = _kinked_star()
    one = replace(
        _disk(phase=LogPolynomialPhase(jnp.zeros(1)), spectrum=_CHROMATIC),
        amplitude=SurfaceBrightnessDust(level=3.0),
    )
    rule = Quadrature.build([Band(500.0, 555.0), Band(560.0, 610.0)])
    grid = sky_grid(2, 2, 0.1)
    east, north = grid.orientation.detector_to_sky(*grid.coordinates())
    for disk in (one, CompositeDisk((one, one))):
        scene = Scene.from_classical(
            star,
            (),
            star_mass_Msun=1.0,
            planet_mass_Msun=jnp.empty(0),
            a_AU=jnp.empty(0),
            e=jnp.empty(0),
            W_rad=jnp.empty(0),
            i_rad=jnp.empty(0),
            w_rad=jnp.empty(0),
            M0_rad=jnp.empty(0),
            dist_pc=_DIST_PC,
            disk=disk,
            midplane_inc_deg=50.0,
            midplane_position_angle_deg=20.0,
        )
        sources = scene.sources(
            rule, Resolution.build((rule,), *scene.spectral_tables()), jnp.zeros(1)
        )
        nodes = rule.nodes_nm
        every = scene.photon_radiance_at(
            nodes, 0.0, east, north, star=sources.node_star()
        )
        direct = scene.photon_radiance_at(nodes, 0.0, east, north)
        point = star.photon_flux_density(nodes, jnp.zeros(()), dist_pc=_DIST_PC)
        expected = direct * (sources.unscaled_star[..., 0] / point)[..., None, None]
        tolerance = float(ulps(64, jnp.max(expected)))
        np.testing.assert_allclose(every, expected, rtol=0, atol=tolerance)
        assert float(jnp.max(jnp.abs(every / direct - 1))) > 1e-5
        with pytest.raises(LookupError, match="node star"):
            disk.photon_radiance_at(
                nodes[0, 0],
                0.0,
                east,
                north,
                star=sources.node_star(0, 0),
                dist_pc=_DIST_PC,
                inclination_deg=50.0,
                position_angle_deg=20.0,
            )


def test_calibration_and_construction_errors_raise():
    """Fails if an inconsistent disk or calibration is accepted silently.

    Exact refusals: a legacy profile id (directly and through both builders), a
    chromatic surface-brightness disk on a node star (no knots to integrate
    between), nonpositive ring widths,
    an inclined calibration, a spectrum reference outside its knots, slopes
    that do not straddle zero (directly and through ``from_augereau``), a
    weight count that does not match the breakpoints, unevenly spaced
    breakpoints, a nonpositive node count, asymmetries outside (-1, 1), and heights
    that are not positive or fall with radius.
    """
    chromatic = replace(
        _disk(spectrum=_CHROMATIC), amplitude=SurfaceBrightnessDust(level=1.0)
    )
    one = jnp.ones(())
    node_star = _NodeStar(
        values=one, diameter_arcsec=0 * one, luminosity_Lsun=one, flux_scale=one
    )
    with pytest.raises(LookupError, match="node star"):
        density_level(chromatic.amplitude, chromatic, star=node_star, dist_pc=10.0)
    for g, weights in (([1.5], []), ([0.5, 0.2], [-0.1])):
        with pytest.raises(ValueError, match="must be finite and in"):
            AnchoredHenyeyGreensteinPhase(np.array(g), np.array(weights))
    with pytest.raises(ValueError, match="g must be finite and in"):
        ChromaticAnchoredHenyeyGreensteinPhase([400.0, 600.0, 800.0], [0.2, 1.1, 0.3])
    for bad, name in (((-0.1, 1.0), "e_folding"), ((0.1, -1.0), "flaring_index")):
        with pytest.raises(ValueError, match=name):
            GaussianVerticalProfile(*bad, 1.0)
    with pytest.raises(ValueError, match="exponent"):
        PowerExponentialVerticalProfile(0.1, 1.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="taper_width_AU"):
        _belt(taper_width_AU=np.nan)
    with pytest.raises(ValueError, match="inner_radius_AU < outer_radius_AU"):
        _belt(inner_radius_AU=3.0, outer_radius_AU=0.3)
    with pytest.raises(ValueError, match="outer_log_width must be"):
        GaussianRingRadialProfile(1.2, 0.03, 0.0, 0.3, 3.0, 0.3)
    with pytest.raises(ValueError, match="dror must be"):
        ExovistaRadialProfile(1.0, -0.05, 0.2, 1.0, 0.1, 3.0, 0.05)
    augereau = {**LEGACY_GRATER, "taper_width_AU": LEGACY_GRATER["cutoff_width_AU"]}
    del augereau["cutoff_width_AU"]
    for old_id in ("grater-1999", "exovista-parametric"):
        legacy = replace(_UNIT, profile_id=old_id)
        with pytest.raises(ValueError, match="profile_id"):
            _disk(amplitude=legacy)
        with pytest.raises(ValueError, match="profile_id"):
            from_augereau(
                **{
                    **{
                        k: v for k, v in LEGACY_GRATER.items() if k != "cutoff_width_AU"
                    },
                    "taper_width_AU": 0.1,
                },
                amplitude=legacy,
                reference_wavelength_nm=LEGACY_WAVELENGTH_NM,
                n_los_nodes=8,
            )
        with pytest.raises(ValueError, match="profile_id"):
            from_exovista(
                **LEGACY_EXOVISTA,
                taper_width_AU=0.1,
                amplitude=legacy,
                reference_wavelength_nm=LEGACY_WAVELENGTH_NM,
                n_los_nodes=8,
            )
    with pytest.raises(ValueError, match="face-on"):
        _disk(
            amplitude=SurfaceBrightnessDust(
                level=1.0,
                viewing=Viewing(inclination_deg=30.0, position_angle_deg=0.0),
            )
        )
    with pytest.raises(ValueError, match="reference_radius_au"):
        _disk(amplitude=SurfaceBrightnessDust(level=1.0, reference_radius_au=0.0))
    with pytest.raises(ValueError, match="outside the knots"):
        TabulatedScatteringSpectrum(np.array([500.0, 600.0]), jnp.ones(2), 700.0)
    read = _CHROMATIC(jnp.array([470.0, 480.0, 630.0]))
    np.testing.assert_array_equal(np.isfinite(read), [False, True, False])
    with pytest.raises(ValueError, match="straddle"):
        _belt(outer_slope=1.0)
    with pytest.raises(ValueError, match="straddle zero"):
        from_augereau(
            sma_AU=1.0,
            alpha_in=5.0,
            alpha_out=-2.0,
            ksi0_AU=0.05,
            gamma=2.0,
            beta=3.0,
            rmin_AU=0.3,
            rmax_AU=3.0,
            taper_width_AU=0.2,
            wavelengths_nm=np.array([500.0, 600.0]),
            g_HG_grid=np.zeros(2),
            Ag_grid=np.ones(2),
            amplitude=_UNIT,
            reference_wavelength_nm=550.0,
            n_los_nodes=8,
        )
    with pytest.raises(ValueError, match="weights must have shape"):
        SplineRadialProfile(_KNOTS_AU, jnp.ones(8))
    with pytest.raises(ValueError, match="strictly increasing"):
        SplineRadialProfile(_KNOTS_AU[::-1], jnp.ones(9))
    with pytest.raises(ValueError, match="evenly spaced"):
        SplineRadialProfile(np.linspace(0.25, 4.0, 13), jnp.ones(9))
    with pytest.raises(ValueError, match="n_los_nodes"):
        _disk(n_los_nodes=0)


# ---------------------------------------------------------------------------
# Test 9: readers and mixed inputs
# ---------------------------------------------------------------------------


def _reader_disk():
    """Chromatic phase and spectrum, so wavelength reaches the integrand."""
    return _disk(
        SumSurfaceDensity(
            (
                SplineRadialProfile(_KNOTS_AU, jnp.linspace(0.2, 1.0, 9)),
                MajorAxisDipole(_belt()),
            )
        ),
        phase=ChromaticAnchoredHenyeyGreensteinPhase(
            _PHASE_KNOTS_NM, jnp.array([0.2, 0.35, 0.5, 0.6])
        ),
        spectrum=TabulatedScatteringSpectrum(
            _PHASE_KNOTS_NM, jnp.array([1.2, 1.0, 0.9, 0.7]), 550.0
        ),
        n_los_nodes=48,
    )


@vv.case("disk-brightness", "code-verification")
def test_point_image_and_scene_readers_agree_eagerly_and_under_jit():
    """Fails if a reader uses another frame, wavelength layout or program.

    Scalar and (2, 2) wavelengths; the eager and jitted point reader, the image
    reader at the grid's own sky coordinates, and a scene whose midplane is the
    read orientation. Tolerance basis: floating-point, 48 roundings of the
    peak (rotation, density, phase, a positive 48-node sum and flux scaling).
    """
    disk = _reader_disk()
    star = FlatStar(jnp.asarray(1e9))
    grid = sky_grid(6, 5, 0.03)
    east, north = grid.orientation.detector_to_sky(*grid.coordinates())
    read = dict(star=star, dist_pc=10.0, inclination_deg=50.0, position_angle_deg=20.0)
    empty = jnp.empty(0)
    scene = Scene.from_classical(
        star,
        (),
        star_mass_Msun=1.0,
        planet_mass_Msun=empty,
        a_AU=empty,
        e=empty,
        W_rad=empty,
        i_rad=empty,
        w_rad=empty,
        M0_rad=empty,
        dist_pc=10.0,
        disk=disk,
        midplane_inc_deg=50.0,
        midplane_position_angle_deg=20.0,
    )
    for wave in (jnp.asarray(600.0), jnp.array([[480.0, 550.0], [610.0, 800.0]])):
        eager = disk.photon_radiance_at(wave, 0.0, east, north, **read)
        assert eager.shape == wave.shape + grid.shape
        jitted = eqx.filter_jit(
            lambda d, w: d.photon_radiance_at(w, 0.0, east, north, **read)
        )(disk, wave)
        image = disk.photon_radiance(wave, 0.0, grid=grid, **read).data
        from_scene = scene.photon_radiance(wave, 0.0, grid=grid).data
        tolerance = float(ulps(48, jnp.max(eager)))
        for other in (jitted, image, from_scene):
            np.testing.assert_allclose(other, eager, rtol=0, atol=tolerance)
        assert float(jnp.min(eager)) > 0


def test_a_ring_beyond_another_one_is_drawn_whole():
    """Fails if a sum of rings ends where its smallest one does. Exact but roundoff."""
    near, far = _belt(outer_radius_AU=1.4), _belt(peak_radius_AU=2.0)
    both, *alone = (
        np.asarray(_point(_disk(ring, n_los_nodes=512), [0.0, 0.3], [1.0, 2.4], 60.0))
        for ring in (SumSurfaceDensity((near, far)), near, far)
    )
    np.testing.assert_allclose(both, sum(alone), rtol=1e-6)
    assert both[1] > 0


def test_the_jacobian_is_finite_through_the_star():
    """Fails if a derivative that a fit uses is not finite on the star's pixel.

    The forward Jacobian of a 9 x 9 image (star pixel included) with respect
    to the spline weights, the belt's peak radius and outer slope, the scale
    height, the flaring index and the inclination, at 60 deg.
    """
    disk = _reader_disk()
    east, north = _ODD_GRID.orientation.detector_to_sky(*_ODD_GRID.coordinates())

    @eqx.filter_jit
    def jacobian(disk):
        sd = disk.surface_density
        dtype = sd.terms[0].weights.dtype
        star = FlatStar(1e9)
        leaves = (
            sd.terms[0].weights,
            sd.terms[1].profile.peak_radius_AU,
            sd.terms[1].profile.outer_slope,
            disk.vertical.e_folding_height_AU,
            disk.vertical.flaring_index,
            jnp.asarray(60.0, dtype=dtype),
        )

        def render(values):
            moved = eqx.tree_at(
                lambda d: [
                    d.surface_density.terms[0].weights,
                    d.surface_density.terms[1].profile.peak_radius_AU,
                    d.surface_density.terms[1].profile.outer_slope,
                    d.vertical.e_folding_height_AU,
                    d.vertical.flaring_index,
                ],
                disk,
                list(values[:5]),
            )
            return moved.photon_radiance_at(
                jnp.asarray(600.0, dtype=dtype),
                0.0,
                east.astype(dtype),
                north.astype(dtype),
                star=star,
                dist_pc=10.0,
                inclination_deg=values[5],
                position_angle_deg=30.0,
            )

        return jax.jacfwd(render)(leaves)

    for block in jacobian(disk):
        assert np.all(np.isfinite(block)) and np.any(block)


@vv.case("disk-brightness", "code-verification")
def test_broad_ring_slope():
    """Fails if an absent inner drag region poisons the Gaussian slope.

    The point lies inside the untapered Gaussian. Allow 16 roundings
    for its analytic width derivative.
    """

    def density(width):
        ring = ExovistaRadialProfile(1.0, width, 0.1, 1.0, 0.1, 3.0, 0.05)
        return ring(jnp.asarray(0.6), jnp.asarray(0.0))

    np.testing.assert_allclose(
        jax.grad(density)(1.0), 0.16 * np.exp(-0.08), rtol=float(ulps(16, 1.0))
    )


@vv.case("disk-brightness", "code-verification")
def test_zero_star_scale_keeps_chromatic_calibration():
    """Fails if a zero stellar scale removes the color used for calibration.

    The density level stays identical at any stellar amplitude.
    """
    disk = _disk(spectrum=_CHROMATIC, amplitude=SurfaceBrightnessDust(level=1.0))

    def level(scale):
        star = FlatStar(1.0, flux_scale=scale)
        return density_level(disk.amplitude, disk, star=star, dist_pc=_DIST_PC)

    assert level(0.0) == level(1.0)
