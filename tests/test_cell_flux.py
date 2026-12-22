"""Area integrals, orientation and dust derivatives."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import arcsec2rad
from optixstuff import Pointing
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule
from optixstuff.spectral import Band
from scipy.integrate import quad
from scipy.special import erf

from skyscapes.disk import AbstractDisk, AYOExozodi
from skyscapes.light import cell_flux, sources
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene
from tests.test_parametric_disk import ported_disk

pytestmark = pytest.mark.float64_only(reason="disk integral and derivative references")
RULE = BandRule.from_band(Band(495.0, 605.0), order=2)
NODES = RULE.nodes_nm


def scene(disk):
    return Scene.from_classical(
        FlatStar(1e6),
        Planet(jnp.ones(1), LambertianPhysicalModel(jnp.array([0.3]))),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=0.5,
        e=0.0,
        i_rad=0.0,
        W_rad=np.arctan2(3.0, 4.0),
        w_rad=0.0,
        M0_rad=0.0,
        disk=disk,
    )


@vv.case("disk-brightness", "code-verification")
def test_inner_edge():
    """Integrate in polar coordinates to the square boundary.

    The hole cuts the middle pixel and its neighbors. Resolving it by
    sampling centers fails at every pitch. Compare every coarse pixel with
    the sum of its children as well as the independently integrated total.
    """
    sky = scene(AYOExozodi(inner_radius_AU=0.13))
    grid = PixelGrid.regular((5, 5), 0.02, "arcsec")
    norm = sky.photon_radiance_at(NODES, 0.0, 1.0, 0.0) * arcsec2rad**2
    expected = (
        norm * 8 * quad(lambda a: np.log(0.05 / (0.013 * np.cos(a))), 0, np.pi / 4)[0]
    )
    for radius in (-0.5, 0, np.inf, np.nan):
        with pytest.raises(ValueError, match="inner_radius_AU"):
            AYOExozodi(inner_radius_AU=radius)
    np.testing.assert_array_equal(sky.photon_radiance_at(NODES, 0.0, 0.01, 0.0), 0)
    limb = eqx.tree_at(lambda s: s.star, scene(AYOExozodi()), FlatStar(1e6, 0.026))
    np.testing.assert_array_equal(limb.photon_radiance_at(NODES, 0.0, 0.0, 0.0), 0)
    base = cell_flux(sky, RULE, 0.0, grid, Pointing(17.0))
    np.testing.assert_allclose(
        cell_flux(limb, RULE, 0.0, grid, Pointing(17.0)), base, rtol=1e-12
    )
    # A star aimed one cell to the right and two down takes its dust along.
    aimed = cell_flux(sky, RULE, 0.0, grid, Pointing(17.0, [20.0, -40.0]))
    np.testing.assert_allclose(aimed[:, :-2, 1:], base[:, 2:, :-1], rtol=1e-12)
    with pytest.raises(ValueError, match="one instant"):
        turning = Pointing(17.0, roll_stop_deg=20.0)
        cell_flux(sky, RULE, 0.0, grid, turning)
    integrate = eqx.filter_jit(cell_flux)
    for factor in (1, 2, 4):
        fine = grid.refined(factor)
        result = integrate(sky, RULE, 0.0, fine, Pointing(17.0))
        np.testing.assert_allclose(result.sum((1, 2)), expected, rtol=1e-11)
        rebuilt = result.reshape(2, 5, factor, 5, factor).sum((2, 4))
        np.testing.assert_allclose(rebuilt, base, rtol=1e-10, atol=0)
    with pytest.raises(eqx.EquinoxRuntimeError, match="inner radius"):
        cell_flux(scene(AYOExozodi()), RULE, 0.0, grid, Pointing(0.0))


@vv.case("disk-brightness", "code-verification")
def test_moving_hole():
    """The missing ring gives dF/dR = -2 pi A/R, even across cell edges."""
    grid = PixelGrid.regular((4, 4), 0.02, "arcsec")
    sky = scene(AYOExozodi(inner_radius_AU=0.1))
    norm = sky.photon_radiance_at(NODES, 0.0, 1.0, 0.0).sum() * arcsec2rad**2

    def total(radius):
        changed = eqx.tree_at(lambda s: s.disk.inner_radius_AU, sky, radius)
        return cell_flux(changed, RULE, 0.0, grid, Pointing(37.0)).sum()

    radii = jnp.array([0.003, 0.17, 0.24])
    grads = eqx.filter_jit(jax.vmap(jax.grad(total)))(radii)
    np.testing.assert_allclose(grads, -2 * np.pi * norm / radii, rtol=1e-10)
    np.testing.assert_allclose(jax.jacfwd(total)(radii[1]), grads[1], rtol=1e-11)


class _Spot(AbstractDisk):
    flux_scale: jax.Array

    def _photon_radiance_at(
        self, wavelength_nm, time_d, east_arcsec, north_arcsec, **kwargs
    ):
        r2 = (east_arcsec - 0.03) ** 2 + (north_arcsec - 0.04) ** 2
        return wavelength_nm[:, None] * jnp.exp(-r2 / (2 * 0.003**2))


@vv.case("disk-brightness", "code-verification")
@pytest.mark.medium(
    reason="mapped rotation and derivative through adaptive integration"
)
def test_spot():
    """A spot coincident with the planet lands left of center, then above.

    An offset of the pointing moves it along the detector's axes at any roll.
    The two Gaussian integrals separate. Compare to their error functions
    in absolute photon units. The spot width is 0.3 pixels.
    """
    sky = scene(_Spot(jnp.ones(())))
    grid = PixelGrid.regular((13, 13), 0.01, "arcsec")
    offset = sources(sky, RULE, 0.0, 0.0).offset_arcsec[1]
    np.testing.assert_allclose(offset, [0.03, 0.04], rtol=1e-13)

    def read(roll):
        return cell_flux(sky, RULE, 0.0, grid, Pointing(roll))

    def integral(center):
        edges = (np.arange(14) - 6.5) * 0.01
        return (
            0.003
            * np.sqrt(np.pi / 2)
            * np.diff(erf((edges - center) / (np.sqrt(2) * 0.003)))
        )

    aimed = cell_flux(sky, RULE, 0.0, grid, Pointing(90.0, [20.0, -10.0]))
    rolls = jnp.array([0.0, 90.0])
    mapped = eqx.filter_jit(jax.vmap(read))(rolls)

    def signal(scale):
        changed = eqx.tree_at(lambda s: s.disk.flux_scale, sky, scale)
        return cell_flux(changed, RULE, 0.0, grid, Pointing(0.0)).sum()

    np.testing.assert_allclose(
        aimed[:, :-1, 2:], mapped[1, :, 1:, :-2], rtol=0, atol=1e-10 * mapped.max()
    )
    derivative = eqx.filter_jit(jax.grad(signal))(2.0)
    total = NODES.sum() * 2 * np.pi * 0.003**2 * arcsec2rad**2
    np.testing.assert_allclose(derivative, total, rtol=1e-10)
    for i, (x, y) in enumerate(((-0.03, 0.04), (0.04, 0.03))):
        expected = (
            NODES[:, None, None] * np.outer(integral(y), integral(x)) * arcsec2rad**2
        )
        for actual in (read(rolls[i]), mapped[i]):
            np.testing.assert_allclose(
                actual, expected, rtol=0, atol=float(expected.max()) * 1e-10
            )


class _Ring(AbstractDisk):
    flux_scale: jax.Array

    def _photon_radiance_at(
        self, wavelength_nm, time_d, east_arcsec, north_arcsec, **kwargs
    ):
        r2 = east_arcsec**2 + north_arcsec**2
        profile = jnp.exp(-(((r2 - 0.06**2) / 0.0004) ** 2))
        return wavelength_nm[:, None] * profile


@vv.case("disk-brightness", "code-verification")
def test_thin_ring():
    """The area variable pi*r^2 makes this narrow belt a Gaussian integral.

    Both missing tails are beyond nine widths. The ring width at the peak
    is 1/12 of a coarse pixel. An eight-point tensor rule alone misses it.
    """
    sky = scene(_Ring(jnp.ones(())))
    grid = PixelGrid.regular((5, 5), 0.04, "arcsec")
    expected = NODES * np.pi**1.5 * 0.0004 * arcsec2rad**2
    for factor in (1, 2, 4):
        flux = cell_flux(sky, RULE, 0.0, grid.refined(factor), Pointing(27.0))
        np.testing.assert_allclose(flux.sum((1, 2)), expected, rtol=1.0e-5)


@vv.case("disk-brightness", "code-verification")
@pytest.mark.medium(
    reason="compile line-of-sight quadrature with the scene closed over"
)
def test_compiled_augereau():
    """Fails if a constant one-term phase corrupts the compiled CPU image."""
    disk = ported_disk("grater", 32, g_HG_grid=(0.5, 0.5, 0.5))
    sky = eqx.tree_at(lambda s: s.midplane_inc_deg, scene(disk), jnp.array(60.0))
    cells = PixelGrid.regular((13, 13), 0.02, "arcsec")

    def read(roll):
        return cell_flux(sky, RULE, 0.0, cells, Pointing(roll))

    angle = jnp.array(33.0)
    plain = read(angle)
    assert plain.max() > 0
    np.testing.assert_allclose(
        eqx.filter_jit(read)(angle), plain, rtol=0, atol=1e-11 * plain.max()
    )
