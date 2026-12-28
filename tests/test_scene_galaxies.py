"""Field galaxies: the Sersic profile, its sky orientation, centres and node fluxes.

Truths come from closed forms written here from primitives (the Sersic
profile, the incomplete gamma function, the position-angle definition), never
from the profile code under test. Radii are in units of the effective radius.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import arcsec2rad
from hwoutils.epoch import Epoch
from hwoutils.numerics import roundoff
from jax.scipy.special import gammainc
from optixstuff.spectral import Band, Quadrature, Resolution
from orbix.observatory import GeocentricObserver

from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import (
    FieldGalaxies,
    FieldSources,
    FlatStar,
    Planet,
    Scene,
)
from skyscapes.scene.field import sersic_b

DIST_PC = 10.0
PARALLAX_MAS = 1000.0 / DIST_PC
# The exact b_1 solving gammainc(2, b) = 1/2, to the digits printed by an
# independent root solve of the regularised incomplete gamma function.
B_EXPONENTIAL = 1.6783469900166605


GEO = GeocentricObserver()


def _galaxies(*, east=0.0, north=0.0, radius=1.0, n=1.0, q=1.0, pa=0.0, flux=1.0, **kw):
    return FieldGalaxies.from_galaxies(
        east_arcsec=[east],
        north_arcsec=[north],
        half_light_radius_arcsec=[radius],
        sersic_index=[n],
        axis_ratio=[q],
        position_angle_deg=[pa],
        spectra=[FlatStar(flux)],
        **kw,
    )


def _density(galaxies, east, north, centre=(0.0, 0.0)):
    """Profile of galaxy 0 at points, in arcsec^-2 (the code returns sr^-1)."""
    out = galaxies.surface_density(
        jnp.asarray(east),
        jnp.asarray(north),
        jnp.asarray([centre[0]]),
        jnp.asarray([centre[1]]),
    )[0]
    return np.asarray(out) * arcsec2rad**2


def _scene(*, galaxies=None, field=None, pm=(0.0, 0.0), star=None, epoch=None):
    model = GridPhysicalModel(
        jnp.array([400.0, 700.0]),
        jnp.array([0.0, 180.0]),
        jnp.full((1, 2, 2), 1e-10),
        held="linear",
    )
    return Scene.from_classical(
        FlatStar(1e6) if star is None else star,
        Planet(jnp.ones(1), model),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=DIST_PC,
        a_AU=1.0,
        e=0.0,
        i_rad=0.5,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.3,
        ra_deg=0.0,
        dec_deg=0.0,
        pm_east_mas_per_yr=pm[0],
        pm_north_mas_per_yr=pm[1],
        epoch=Epoch(2451545.0) if epoch is None else epoch,
        field_galaxies=galaxies,
        field_sources=field,
    )


@pytest.mark.parametrize(
    ("n", "tol"), [(0.5, 2e-4), (1.0, 2e-5), (2.0, 1e-6), (4.0, 1e-6), (8.0, 1e-6)]
)
def test_sersic_b_puts_half_the_light_inside_the_effective_radius(n, tol):
    """Fails if b_n is not the half-light constant.

    Truth: the enclosed fraction of a Sersic profile inside x = r / R_e is the
    regularised lower incomplete gamma function P(2n, b_n x^(1/n)), so b_n must
    satisfy P(2n, b_n) = 1/2. The Ciotti and Bertin (1999) expansion is
    truncated after the n^-4 term; the measured residual is 1.3e-4 at n = 0.5,
    1.3e-5 at n = 1 and below 1e-6 from n = 2, and the tolerance column is
    twice that.
    """
    half = float(gammainc(2.0 * n, sersic_b(n)))
    assert half == pytest.approx(0.5, abs=tol)


@pytest.mark.parametrize(("n", "q"), [(1.0, 1.0), (4.0, 0.5), (0.7, 0.3)])
def test_profile_integrates_to_the_stated_total_and_matches_the_enclosed_fraction(n, q):
    """Fails if the normalisation misses a factor of n, q, R_e^2 or Gamma(2n).

    Truth: the flux inside the elliptical radius x R_e is
    P(2n, b_n x^(1/n)) of the total (incomplete gamma function). The profile
    along the major axis is integrated as 2 pi q R_e^2 times the integral of
    x I dx on a 20000-point log grid from 1e-7 to 3000 R_e (trapezoid in
    ln x); the quadrature error of that grid is below 1e-4 relative, which
    sets the tolerance. The unit-flux
    profile integrates to one at large radius.
    """
    radius = 0.4
    galaxies = _galaxies(radius=radius, n=n, q=q)
    x = np.geomspace(1e-7, 3000.0, 20001)
    density = _density(galaxies, np.zeros_like(x), x * radius)  # arcsec^-2
    integrand = 2 * np.pi * q * (x * radius) ** 2 * density  # per ln x
    cumulative = np.concatenate(
        [[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(np.log(x)))]
    )
    b = float(sersic_b(n))
    truth = np.asarray(gammainc(2.0 * n, b * x ** (1.0 / n)))
    probe = np.searchsorted(x, [0.3, 1.0, 5.0, 40.0])
    np.testing.assert_allclose(cumulative[probe], truth[probe], rtol=0, atol=1e-4)
    assert cumulative[-1] == pytest.approx(1.0, abs=1e-4)


def test_exponential_profile_matches_its_closed_form_radially():
    """Fails if the n = 1 profile departs from the exponential disk.

    Truth: I(r) = b^2 / (2 pi R_e^2 q Gamma(2)) exp(-b r / R_e) with the exact
    b_1 above, here with q = 0.6 along the major axis and a centre offset.
    The b_n expansion is off the exact b_1 by about 4e-5, which over r <= 6 R_e
    moves the profile by up to 2.5e-4 relative; the tolerance is 5e-4.
    """
    radius, q = 0.3, 0.6
    galaxies = _galaxies(radius=radius, n=1.0, q=q, pa=0.0)
    r = np.linspace(0.0, 6.0, 25) * radius
    centre = (0.05, -0.02)
    got = _density(galaxies, centre[0] + 0 * r, centre[1] + r, centre=centre)
    truth = (
        B_EXPONENTIAL**2
        / (2 * np.pi * radius**2 * q)
        * np.exp(-B_EXPONENTIAL * r / radius)
    )
    np.testing.assert_allclose(got, truth, rtol=5e-4, atol=0)


def test_position_angle_and_axis_ratio_set_the_sky_orientation():
    """Fails on a flipped position-angle sign or an inverted axis ratio.

    Truth, by definition: the major axis lies at the position angle measured
    from north through east, so the unit vector (east, north) =
    (sin PA, cos PA) lies on it, and a point on the major axis at distance d
    has elliptical radius d, while a point on the minor axis at d has d / q.
    A profile of the same index and radius with q = 1 at radius d therefore
    gives the major-axis value times q (the 1/q of the normalisation), and at
    radius d / q the minor-axis value times q. Checked for PA 0, 90 and 30
    degrees, whose major axes are north, east and 30 degrees east of north,
    and a point mirrored across north (which tells the PA sign). Tolerance 64
    rounding operations of the lane.
    """
    q, d = 0.4, 0.5
    round_galaxy = _galaxies(n=2.0, q=1.0)
    tol = float(roundoff(1, n_ops=64, dtype=jnp.asarray(1.0).dtype))

    def value(pa, east, north):
        return _density(_galaxies(n=2.0, q=q, pa=pa), east, north)

    def round_at(r):
        return _density(round_galaxy, np.asarray([r]), np.asarray([0.0]))

    for pa in (0.0, 90.0, 30.0, -50.0):
        s, c = np.sin(np.deg2rad(pa)), np.cos(np.deg2rad(pa))
        major = value(pa, np.asarray([d * s]), np.asarray([d * c]))
        minor = value(pa, np.asarray([-d * c]), np.asarray([d * s]))
        np.testing.assert_allclose(major * q, round_at(d), rtol=tol, atol=0)
        np.testing.assert_allclose(minor * q, round_at(d / q), rtol=tol, atol=0)
    # PA = +30 is east of north: the point mirrored to the west of north is off axis.
    on_axis = value(30.0, np.asarray([d * 0.5]), np.asarray([d * np.sqrt(3) / 2]))
    mirrored = value(30.0, np.asarray([-d * 0.5]), np.asarray([d * np.sqrt(3) / 2]))
    assert float(on_axis[0]) > 1.5 * float(mirrored[0])
    # PA 0 is elongated north, PA 90 east.
    assert float(value(0.0, np.asarray([0.0]), np.asarray([d]))[0]) > float(
        value(0.0, np.asarray([d]), np.asarray([0.0]))[0]
    )
    assert float(value(90.0, np.asarray([d]), np.asarray([0.0]))[0]) > float(
        value(90.0, np.asarray([0.0]), np.asarray([d]))[0]
    )


def test_a_galaxy_centre_moves_exactly_like_a_field_point_source():
    """Fails if the centre track differs from the point-source track.

    Truth: a galaxy and a point source with the same offset, proper motion and
    parallax read the same ``(2, 1, T)`` track, bitwise, over three epochs
    with a host proper motion and an Earth parallax factor in play; and a
    galaxy at rest with the host's parallax moves by minus the host's proper
    motion, (-0.100, +0.050) arcsec after 365.25 d, to 4 rounding operations.
    """
    times = jnp.array([0.0, 100.0, 365.25])
    pm, plx = (100.0, -50.0), 0.0
    both = _scene(
        galaxies=_galaxies(
            east=0.2,
            north=-0.1,
            pm_east_mas_per_yr=[3.0],
            pm_north_mas_per_yr=[-4.0],
            parallax_mas=[plx],
        ),
        field=FieldSources.from_sources(
            east_arcsec=[0.2],
            north_arcsec=[-0.1],
            pm_east_mas_per_yr=[3.0],
            pm_north_mas_per_yr=[-4.0],
            parallax_mas=[plx],
            spectra=[FlatStar(1.0)],
        ),
        pm=pm,
    )
    np.testing.assert_array_equal(
        np.asarray(both.field_galaxy_offsets(times, GEO)),
        np.asarray(both.field_offsets(times, GEO)),
    )
    host = _scene(galaxies=_galaxies(parallax_mas=[PARALLAX_MAS]), pm=pm)
    assert host.requires_observer
    rest = host.field_galaxy_offsets(jnp.array([0.0, 365.25]), GEO)
    moved = np.asarray(rest[:, 0, 1] - rest[:, 0, 0])
    np.testing.assert_allclose(
        moved,
        [-0.100, 0.050],
        rtol=0,
        atol=roundoff(0.1, n_ops=4, dtype=rest.dtype),
    )


def test_galaxy_node_fluxes_are_masked_and_ignore_the_host_scale():
    """Fails if a padded slot carries light or the host flux_scale reaches it.

    Truth: ``Sources.field_galaxies`` is ``(W, Q, G, T)``, a padded slot reads
    exactly zero, a slot's value is its own spectrum's node flux density
    (2 rounding operations for the stacking), and doubling the host's scale
    leaves the galaxy values bitwise unchanged.
    """
    galaxies = FieldGalaxies.from_galaxies(
        east_arcsec=[0.1, -0.1],
        north_arcsec=[0.0, 0.2],
        half_light_radius_arcsec=0.2,
        spectra=[FlatStar(2e-3), FlatStar(5e-4, flux_scale=3.0)],
        capacity=3,
    )
    rule = Quadrature.build([Band(450.0, 650.0)])
    values = []
    for scale in (1.0, 2.0):
        scene = _scene(galaxies=galaxies, star=FlatStar(1e6, flux_scale=scale))
        sources = scene.sources(
            rule, Resolution.build(rule, *scene.spectral_tables()), jnp.zeros(1)
        )
        values.append(sources.field_galaxies)
    assert sources.field_sources is None
    assert values[0].shape == (*rule.nodes_nm.shape, 3, 1)
    np.testing.assert_array_equal(values[0], values[1])
    np.testing.assert_array_equal(np.asarray(values[0][..., 2, :]), 0.0)
    alone = FlatStar(5e-4, flux_scale=3.0).node_flux_density(
        rule, Resolution.build(rule), jnp.zeros(1), dist_pc=DIST_PC
    )
    np.testing.assert_allclose(
        np.asarray(values[0][..., 1, :]),
        np.asarray(alone),
        rtol=roundoff(1, n_ops=2, dtype=alone.dtype),
        atol=0,
    )


def test_refusals_of_unphysical_profiles_and_batches():
    """Fails if a nonpositive radius, a small index or a bad axis ratio is accepted."""
    for kw in (dict(radius=0.0), dict(n=0.3), dict(q=1.2), dict(q=0.0)):
        with pytest.raises(ValueError):
            _galaxies(**kw)
    with pytest.raises(ValueError, match="capacity"):
        _galaxies(capacity=0)
    scene = _scene(galaxies=_galaxies())
    with pytest.raises(ValueError, match="proper motion"):
        eqx.tree_at(
            lambda s: s.dynamics.frame.pm_east_mas_per_yr,
            scene,
            None,
            is_leaf=lambda x: x is None,
        ).field_galaxy_offsets(jnp.zeros(1), GEO)
    with pytest.raises(ValueError, match="no field galaxies"):
        _scene().field_galaxy_offsets(jnp.zeros(1), GEO)


def test_galaxy_leaves_are_live_under_jit_without_retrace():
    """Fails if a galaxy value is static, so a new radius or flux recompiles."""
    scene = _scene(galaxies=_galaxies(radius=0.2, capacity=2))
    calls = []

    @eqx.filter_jit
    def read(s):
        calls.append(1)
        return s.field_galaxies.surface_density(
            jnp.asarray([0.1]),
            jnp.asarray([0.05]),
            s.field_galaxies.east_arcsec,
            s.field_galaxies.north_arcsec,
        )

    first = read(scene)
    varied = eqx.tree_at(
        lambda s: (
            s.field_galaxies.half_light_radius_arcsec,
            s.field_galaxies.sersic_index,
            s.field_galaxies.axis_ratio,
            s.field_galaxies.position_angle_deg,
            s.field_galaxies.valid,
        ),
        scene,
        (
            jnp.asarray([0.3, 1.0]),
            jnp.asarray([2.0, 1.0]),
            jnp.asarray([0.5, 1.0]),
            jnp.asarray([40.0, 0.0]),
            jnp.asarray([True, True]),
        ),
    )
    second = read(varied)
    assert len(calls) == 1
    assert float(first[0, 0]) > 0 and float(first[1, 0]) == 0.0
    assert float(second[1, 0]) > 0


def test_profile_gradient_in_radius_and_total_flux():
    """Fails if the effective radius has no live gradient.

    Truth: a central difference with h = 1e-6 arcsec of the profile at an
    off-centre point of an n = 2 ellipse (relative step 3e-6, so the h^2
    truncation is under 1e-10 relative), matched to 1e-6 relative; and the
    exact scaling of the total: at fixed shape, the profile times the flux is
    linear, so d/dflux of flux * profile equals the profile.
    """
    galaxies = _galaxies(radius=0.3, n=2.0, q=0.6, pa=25.0)
    east, north = jnp.asarray([0.2]), jnp.asarray([0.15])

    def profile(radius):
        varied = eqx.tree_at(
            lambda g: g.half_light_radius_arcsec, galaxies, jnp.asarray([radius])
        )
        return varied.surface_density(
            east, north, jnp.asarray([0.0]), jnp.asarray([0.0])
        )[0, 0]

    grad = jax.grad(profile)(0.3)
    h = 1e-6
    slope = (profile(0.3 + h) - profile(0.3 - h)) / (2 * h)
    assert abs(float(slope)) > 0
    np.testing.assert_allclose(float(grad), float(slope), rtol=1e-6, atol=0)

    def weighted(flux):
        return flux * profile(0.3)

    np.testing.assert_allclose(
        float(jax.grad(weighted)(2.0)), float(profile(0.3)), rtol=1e-12, atol=0
    )


def _sweep(n, radius_cells, *, q=1.0, pa=0.0):
    """Rendered and raw sampled totals over 16 sub-cell phases of the centre."""
    from optixstuff.grids import PixelGrid, SkyOrientation

    from skyscapes.disk.base import _sky_coordinates

    step, size = 0.01, 200
    grid = PixelGrid.regular(
        (size, size), step, "arcsec", orientation=SkyOrientation(0.0)
    )
    scene = _scene(galaxies=_galaxies(radius=radius_cells * step, n=n, q=q, pa=pa))
    east, north = _sky_coordinates(grid, jnp.zeros(()).dtype)
    rendered, raw = [], []
    for dx in (0.0, 0.25, 0.5, 0.75):
        for dy in (0.0, 0.25, 0.5, 0.75):
            centre = jnp.asarray([[dx * step], [dy * step]])
            image = scene.field_galaxy_radiance(jnp.ones(1), centre, grid=grid)
            rendered.append(float(jnp.sum(image.data)) * grid.cell_area("sr"))
            density = scene.field_galaxies.surface_density(
                east, north, centre[0], centre[1]
            )
            raw.append(float(jnp.sum(density)) * grid.cell_area("sr"))
    return np.asarray(rendered), np.asarray(raw)


@pytest.mark.parametrize(("n", "radius_cells"), [(1.0, 4), (4.0, 4), (4.0, 8)])
def test_total_flux_is_independent_of_the_centre_phase(n, radius_cells):
    """Fails if the rendered total depends on the centre's sub-cell phase.

    Truth: the analytic enclosed flux, P(2n, b_n (r / R_e)^(1/n)), inside the
    circle of radius 1.0 arcsec (half the 2 arcsec grid; the grid also holds
    the corners, so the true total is between that value and 1). Target:
    within 1 percent of it for all 16 centre phases (4 by 4 offsets of 0, 1/4,
    1/2 and 3/4 of a cell) at R_e of 4 and 8 cells, n = 1 and 4. The same
    sweep of the raw point samples (before the correction) must violate the
    target for the compact n = 4 galaxy, which is why the correction exists.
    """
    rendered, raw = _sweep(n, radius_cells)
    b = float(sersic_b(n))
    truth = float(gammainc(2.0 * n, b * (1.0 / (radius_cells * 0.01)) ** (1.0 / n)))
    assert np.max(np.abs(rendered / truth - 1.0)) < 0.01
    if n == 4.0 and radius_cells == 4:
        assert np.max(np.abs(raw / truth - 1.0)) > 0.01


def _grid(size=100, step=0.01):
    from optixstuff.grids import PixelGrid, SkyOrientation

    return PixelGrid.regular(
        (size, size), step, "arcsec", orientation=SkyOrientation(0.0)
    )


def test_footprint_fraction_of_a_galaxy_cut_by_the_edge():
    """Fails if the enclosed fraction ignores the footprint edge or its orientation.

    Truth: the raw point samples of a smooth galaxy (n = 1, R_e = 8 cells, axis
    ratio 0.5, position angle 30 degrees) on a grid 4 R_e wider than its
    centre's distance to the edge, summed over the pixels, taken as the flux
    inside the footprint (the sampled sum of a smooth profile is exact to about
    3e-4 here); the angular rule adds under 1e-3, so the tolerance is 3e-3.
    A centre off the grid has a smaller fraction, one well inside has one.
    """
    from skyscapes.disk.base import _sky_coordinates

    grid = _grid()
    east, north = _sky_coordinates(grid, jnp.zeros(()).dtype)
    galaxies = _galaxies(radius=0.08, n=1.0, q=0.5, pa=30.0)
    cell = grid.cell_area("sr")
    # A circular n=1/2 profile is Gaussian. The other three sides
    # lie over ten sigma away. Fails if a fixed angular rule misses
    # the strip swept by the galaxy crossing the right edge.
    gaussian = _galaxies(radius=0.05, n=0.5)

    def fraction(offset):
        return gaussian.footprint_fraction(
            east, north, jnp.array([offset]), jnp.zeros(1)
        )[0]

    b = float(sersic_b(0.5))
    assert fraction(0.4995) == pytest.approx(
        0.5 + 0.5 * math.erf(0.01 * np.sqrt(b)), abs=1e-3
    )
    assert jax.grad(fraction)(0.5) == pytest.approx(
        -np.sqrt(b / np.pi) / 0.05, rel=1e-3
    )

    fractions = []
    for centre in ((0.0, 0.0), (0.45, 0.0), (0.0, -0.5), (0.9, 0.3)):
        c_east, c_north = jnp.asarray([centre[0]]), jnp.asarray([centre[1]])
        sampled = float(
            jnp.sum(galaxies.surface_density(east, north, c_east, c_north)) * cell
        )
        got = float(galaxies.footprint_fraction(east, north, c_east, c_north)[0])
        assert got == pytest.approx(sampled, abs=3e-3)
        fractions.append(got)
    assert fractions[0] > 0.999 and 0.1 < fractions[2] < 0.9 and fractions[3] < 0.5


def test_padded_galaxy_slots_add_exactly_nothing():
    """Fails if a padded slot contributes light or a nonfinite value.

    Truth: a padded slot's profile is exactly zero, so any flux assigned to it
    leaves the image bitwise unchanged; the image stays finite.
    """
    grid = _grid(60)
    scene = _scene(galaxies=_galaxies(radius=0.05, n=2.0, capacity=3))
    centres = jnp.zeros((2, 3))
    base = scene.field_galaxy_radiance(jnp.asarray([1.0, 0.0, 0.0]), centres, grid=grid)
    other = scene.field_galaxy_radiance(
        jnp.asarray([1.0, 1e9, 7.0]), centres, grid=grid
    )
    np.testing.assert_array_equal(np.asarray(base.data), np.asarray(other.data))
    assert bool(jnp.all(jnp.isfinite(base.data)))
    assert float(jnp.max(base.data)) > 0


def test_rendered_radiance_gradient_in_index_radius_and_centre():
    """Fails if the footprint correction breaks a gradient.

    Truth: central differences of a fixed weighted sum of the rendered
    radiance with respect to the Sersic index (h = 1e-6), the effective radius
    (h = 1e-7 arcsec) and the centre's east offset (h = 1e-7 arcsec) of an
    n = 2 galaxy of R_e = 5 cells with its centre at a sub-cell phase; each
    matched to 1e-5 relative (truncation h^2 terms are below 1e-9).
    """
    grid = _grid(60)
    weights = jnp.sin(jnp.arange(3600.0).reshape(60, 60) / 17.0)

    def weighted(params):
        galaxies = eqx.tree_at(
            lambda g: (g.sersic_index, g.half_light_radius_arcsec),
            _galaxies(radius=0.05, n=2.0),
            (params[0:1], params[1:2]),
        )
        centre = jnp.stack([params[2:3], jnp.asarray([0.002])])
        image = _scene(galaxies=galaxies).field_galaxy_radiance(
            jnp.ones(1), centre, grid=grid
        )
        return jnp.sum(weights * image.data)

    params = jnp.asarray([2.0, 0.05, 0.003])
    grad = jax.grad(weighted)(params)
    for i, h in enumerate((1e-6, 1e-7, 1e-7)):
        step = jnp.zeros(3).at[i].set(h)
        slope = (weighted(params + step) - weighted(params - step)) / (2 * h)
        assert abs(float(slope)) > 0
        np.testing.assert_allclose(float(grad[i]), float(slope), rtol=1e-5, atol=0)


def test_one_pixel_galaxy_footprint():
    """Subdividing the same patch of sky cannot change its integrated flux."""
    from optixstuff.grids import PixelGrid, SkyOrientation

    scene = _scene(galaxies=_galaxies())

    def total(n):
        grid = PixelGrid.regular(
            (n, n), 1.0 / n, "arcsec", orientation=SkyOrientation(0.0)
        )
        image = scene.field_galaxy_radiance(jnp.ones(1), jnp.zeros((2, 1)), grid=grid)
        return image.data.sum() * grid.cell_area("sr")

    np.testing.assert_allclose(total(1), total(2), rtol=1e-6)
