"""Disk light on the points of a lattice: integrals, orientation and derivatives."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import arcsec2rad, mas2arcsec
from optixstuff import Pointing
from optixstuff.grids import PixelGrid, SkyOrientation
from optixstuff.light import BandRule, Lattice
from optixstuff.spectral import Band
from scipy.integrate import quad

from skyscapes.disk import AbstractDisk, AYOExozodi, CompositeDisk, ExovistaDisk
from skyscapes.disk.base import at_the_middle
from skyscapes.light import _cells_in_room, lattice_flux, sources
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene
from tests.test_parametric_disk import ported_disk

pytestmark = pytest.mark.float64_only(reason="disk integral and derivative references")
RULE = BandRule.from_band(Band(495.0, 605.0), order=2)
NODES = RULE.nodes_nm
PITCH = 0.005
CUTOFF = 0.25 / PITCH
# Waves up to the cutoff, in cycles per arcsec, along both axes and between them.
WAVES = CUTOFF * np.array([[0, 0], [0.3, 0], [0, 0.3], [0.99, 0], [-0.6, 0.79]])


def lattice_of(count=48, turn=0.0, center=None):
    """Points 0.005 arcsec apart, a quarter of the shortest wave."""
    c, s = PITCH * np.cos(turn), PITCH * np.sin(turn)
    middle = (count - 1) / 2
    x, y = (middle, middle) if center is None else center
    grid = PixelGrid((count, count), x, y, ((c, -s), (s, c)), "arcsec")
    return Lattice(grid, CUTOFF)


def waves(light, lattice):
    """Sum the light on the points times each wave. Light holds up to the cutoff."""
    x, y = (np.asarray(a) for a in lattice.grid.coordinates())
    phase = 2j * np.pi * (WAVES[:, 0, None, None] * x + WAVES[:, 1, None, None] * y)
    return np.einsum("qyx,kyx->qk", np.asarray(light), np.exp(phase))


def cells_of(sky, grid, pointing):
    """The exact light of an inverse-square disk in each cell."""
    disk, aim = sky.disk, pointing.offset_xy_arcsec
    radius = disk._edge_arcsec(sky.star, sky.dist_pc)
    light = disk._integrate(grid, np.zeros(2) if aim is None else aim, radius)
    spectrum = disk._coefficient(NODES, 0.0, sky.star, sky.dist_pc)
    return disk.flux_scale * spectrum[:, None, None] * light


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
@pytest.mark.medium(reason="the exact integral at three pitches and two lattices")
def test_inner_edge():
    """Integrate in polar coordinates to the square boundary.

    The hole cuts the middle pixel and its neighbors. Resolving it by
    sampling centers fails at every pitch. Compare every coarse pixel with
    the sum of its children as well as the independently integrated total.
    """
    sky = scene(AYOExozodi(3.0, inner_radius_AU=0.13))
    grid = PixelGrid.regular((5, 5), 0.02, "arcsec")
    norm = sky.photon_radiance_at(NODES, 0.0, 1.0, 0.0) * arcsec2rad**2
    expected = (
        norm * 8 * quad(lambda a: np.log(0.05 / (0.013 * np.cos(a))), 0, np.pi / 4)[0]
    )
    for radius in (-0.5, 0, np.inf, np.nan):
        with pytest.raises(ValueError, match="inner_radius_AU"):
            AYOExozodi(3.0, inner_radius_AU=radius)
    with pytest.raises(ValueError, match="level_zodis"):
        AYOExozodi(-3.0)
    np.testing.assert_array_equal(sky.photon_radiance_at(NODES, 0.0, 0.01, 0.0), 0)
    limb = eqx.tree_at(lambda s: s.star, scene(AYOExozodi(3.0)), FlatStar(1e6, 0.026))
    np.testing.assert_array_equal(limb.photon_radiance_at(NODES, 0.0, 0.0, 0.0), 0)
    base = cells_of(sky, grid, Pointing(17.0))
    np.testing.assert_allclose(cells_of(limb, grid, Pointing(17.0)), base, rtol=1e-12)
    # A star aimed one cell to the right and two down takes its dust along.
    aimed = cells_of(sky, grid, Pointing(17.0, [20.0, -40.0]))
    np.testing.assert_allclose(aimed[:, :-2, 1:], base[:, 2:, :-1], rtol=1e-12)
    with pytest.raises(ValueError, match="one instant"):
        turning = Pointing(17.0, roll_stop_deg=20.0)
        lattice_flux(sky, RULE, 0.0, lattice_of(), turning)
    for factor in (1, 2, 4):
        fine = grid.refined(factor)
        result = cells_of(sky, fine, Pointing(17.0))
        np.testing.assert_allclose(result.sum((1, 2)), expected, rtol=1e-11)
        rebuilt = result.reshape(2, 5, factor, 5, factor).sum((2, 4))
        np.testing.assert_allclose(rebuilt, base, rtol=1e-10, atol=0)
    with pytest.raises(eqx.EquinoxRuntimeError, match="inner radius"):
        lattice_flux(scene(AYOExozodi(3.0)), RULE, 0.0, lattice_of(), Pointing(0.0))


@vv.case("disk-brightness", "code-verification")
@pytest.mark.medium(reason="mapped and forward derivatives through the exact integral")
def test_moving_hole():
    """Fails if a hole moves incorrectly or an aligned cell loses an endpoint.

    The missing ring gives dF/dR = -2 pi A/R. In an outer cell the
    pointing derivative is the integral on its left minus its right.
    The 24-node edge rule gives this smooth integral to 1e-10 relative.
    """
    grid = PixelGrid.regular((4, 4), 0.02, "arcsec")
    sky = scene(AYOExozodi(3.0, inner_radius_AU=0.05))
    norm = sky.photon_radiance_at(NODES, 0.0, 1.0, 0.0).sum() * arcsec2rad**2

    def total(radius):
        changed = eqx.tree_at(lambda s: s.disk.inner_radius_AU, sky, radius)
        return cells_of(changed, grid, Pointing(37.0)).sum()

    radii = jnp.array([0.003, 0.17, 0.24])
    grads = eqx.filter_jit(jax.vmap(jax.grad(total)))(radii)
    np.testing.assert_allclose(grads, -2 * np.pi * norm / radii, rtol=1e-10)
    np.testing.assert_allclose(jax.jacfwd(total)(radii[1]), grads[1], rtol=1e-11)

    def outer(offset_mas):
        aim = Pointing(0.0, jnp.array([offset_mas, 0.0]))
        return cells_of(sky, grid, aim)[:, -1, 2].sum()

    pitch = 0.02
    expected = quad(lambda y: 1 / y**2 - 1 / (pitch**2 + y**2), pitch, 2 * pitch)[0]
    np.testing.assert_allclose(
        jax.grad(outer)(0.0), norm * expected * mas2arcsec, rtol=1e-10
    )


class _Spot(AbstractDisk):
    flux_scale: jax.Array

    def _photon_radiance_at(
        self, wavelength_nm, time_d, east_arcsec, north_arcsec, **kwargs
    ):
        r2 = (east_arcsec - 0.03) ** 2 + (north_arcsec - 0.04) ** 2
        return wavelength_nm[:, None] * jnp.exp(-r2 / (2 * 0.003**2))


def spot_waves(center):
    """The closed form of ``waves`` for a Gaussian spot of 3 mas."""
    total = NODES[:, None] * 2 * np.pi * 0.003**2 * arcsec2rad**2
    smooth = np.exp(-2 * (np.pi * 0.003) ** 2 * (WAVES**2).sum(1))
    return total * smooth * np.exp(2j * np.pi * (WAVES @ np.asarray(center)))


@vv.case("disk-brightness", "code-verification")
@pytest.mark.medium(reason="compile a disk on a lattice and its derivative")
@pytest.mark.parametrize(
    ("turn", "center"),
    [(0.0, None), (0.5, (21.3, 25.1))],
    ids=["centered", "turned and off center"],
)
def test_spot(turn, center):
    """A spot coincident with the planet lands left of center, then above.

    An offset of the pointing moves it along the detector's axes at any roll. The sum
    of the light times a wave is known in closed form, and is right to the error that
    the lattice states. The points may be turned, and their middle may miss the axis.
    """
    sky = scene(_Spot(jnp.ones(())))
    lattice = lattice_of(turn=turn, center=center)
    offset = sources(sky, RULE, 0.0, 0.0).offset_arcsec[1]
    np.testing.assert_allclose(offset, [0.03, 0.04], rtol=1e-13)
    read = eqx.filter_jit(lattice_flux)
    for pointing, at in (
        (Pointing(0.0), (-0.03, 0.04)),
        (Pointing(90.0), (0.04, 0.03)),
        (Pointing(90.0, [20.0, -10.0]), (0.06, 0.02)),
    ):
        expected = spot_waves(at)
        got = waves(read(sky, RULE, 0.0, lattice, pointing), lattice)
        atol = lattice.error * float(np.abs(expected).max())
        np.testing.assert_allclose(got, expected, rtol=0, atol=atol)

    def signal(scale):
        changed = eqx.tree_at(lambda s: s.disk.flux_scale, sky, scale)
        return lattice_flux(changed, RULE, 0.0, lattice, Pointing(0.0)).sum()

    derivative = eqx.filter_jit(jax.grad(signal))(2.0)
    np.testing.assert_allclose(
        derivative, spot_waves((0, 0))[:, 0].real.sum(), rtol=1e-9
    )


@vv.case("disk-brightness", "code-verification")
@pytest.mark.medium(reason="the exact integral on 18,000 and 70,000 cells")
@pytest.mark.parametrize("count, inner_radius_AU", [(32, 0.0825), (64, 0.5)])
def test_sharp_edge(count, inner_radius_AU):
    """Fails if a sharp edge counts as one sample in each cell.

    The truth is the same exact integral over cells a quarter as wide. The lattice's
    cells are 1/8 of the shortest wave, and the hole has a radius of 3.3 of them, or
    of 20, more than the cells beside the star that are always integrated.
    """
    sky = scene(AYOExozodi(3.0, inner_radius_AU=inner_radius_AU))
    lattice = lattice_of(count=count)
    flux = lattice_flux(sky, RULE, 0.0, lattice, Pointing(17.0))
    # The room is 17 points wide, 34 cells of the lattice, or 33 and 66.
    n = 4 * (count + 2)
    fine = PixelGrid.regular((n, n), 2 * lattice.room_arcsec / n, "arcsec")
    wide = cells_of(sky, fine.padded(1), Pointing(17.0))
    here = wide[:, 1:-1, 1:-1]
    beside = wide[:, 1:-1, 2:] + wide[:, 1:-1, :-2] + wide[:, 2:, 1:-1]
    truth = here - (beside + wide[:, :-2, 1:-1] - 4 * here) / 24
    truth = waves(lattice.deposit_cells(truth, fine), lattice)
    atol = 1e-3 * np.abs(truth).max()
    np.testing.assert_allclose(waves(flux, lattice), truth, rtol=0, atol=atol)


@vv.case("disk-brightness", "code-verification")
@pytest.mark.medium(reason="compile the exact integral and its slope")
@pytest.mark.parametrize(
    "place_mas, inner_radius_AU",
    [((0.0, 0.0), None), ((3.4, -1.1), None), ((0.0, 0.0), 0.47)],
)
def test_slope_in_the_place_of_the_star(place_mas, inner_radius_AU):
    """Fails if a star on a corner of a cell loses the slope of the dust around it.

    That is where a star on the axis stands. The slopes are those of differences, whose
    own error is 3e-6 of the largest one for steps of 0.01 mas.
    """
    star = FlatStar(1e6, 0.004)
    disk = AYOExozodi(3.0, inner_radius_AU=inner_radius_AU)
    sky = eqx.tree_at(lambda s: s.star, scene(disk), star)

    @eqx.filter_jit
    def light(place_mas):
        return lattice_flux(sky, RULE, 0.0, lattice_of(44), Pointing(17.0, place_mas))

    slopes = eqx.filter_jit(jax.jacfwd(light))(jnp.array(place_mas))
    for i, step in enumerate(0.01 * np.eye(2)):
        due = (light(place_mas + step) - light(place_mas - step)) / 0.02
        atol = 3e-5 * float(jnp.abs(due).max())
        np.testing.assert_allclose(slopes[..., i], due, rtol=0, atol=atol)


@vv.case("disk-brightness", "code-verification")
@pytest.mark.medium(reason="the exact integral over all cells of a lattice")
@pytest.mark.parametrize("magnification", [None, 1.3])
@pytest.mark.parametrize("turn", [0.0, 0.5])
def test_dust_away_from_the_star(turn, magnification):
    """Fails if dust is wrong where the integral ends, or the star is off the axis.

    The law is integrated in 16 cells on each side of the star, and the room has 58. The
    truth is the exact integral over each of them. Beyond the 16 the two differ by the
    fourth derivative of the law: 1e-5 of the light there, and up to 8e-8 of the light
    at the star. The second star stands so near to the rim that the 16 cells end there.
    """
    star = FlatStar(1e6, 0.004)
    sky = eqx.tree_at(lambda s: s.star, scene(AYOExozodi(3.0)), star)
    lattice, size = lattice_of(44, turn), magnification or 1.0
    cells = _cells_in_room(lattice)
    assert cells.shape == (58, 58)

    def truth(pointing):
        basis = tuple(tuple(b / size for b in row) for row in cells.basis)
        on_sky = replace(cells, basis=basis)
        light = at_the_middle(cells_of(sky, on_sky.padded(1), pointing))
        return lattice.deposit_cells(light, cells)

    for place_mas in ([0.0, 0.0], [44.1, -31.7]):
        pointing = Pointing(17.0, jnp.array(place_mas))
        got = lattice_flux(sky, RULE, 0.0, lattice, pointing, magnification)
        due = truth(pointing)
        np.testing.assert_allclose(got, due, rtol=0, atol=2e-7 * float(due.max()))


def picture(step_arcsec):
    """A grid of this pixel size over 0.15 arcsec, and an even picture on it."""
    count = int(0.15 / step_arcsec) | 1
    grid = PixelGrid.regular(
        (count, count), step_arcsec, "arcsec", orientation=SkyOrientation(0.0)
    )
    return grid, jnp.full((2, count, count), 1e-12)


@vv.case("disk-brightness", "code-verification")
def test_picture():
    """Fails if a stored picture is moved, turned, or read between its pixels.

    Pixels a quarter of the shortest wave wide hold a spot of 12 mas. The sum of its
    light times a wave is known, and pixels wider than half a wave are refused.
    """
    grid, _ = picture(PITCH)
    x, y = grid.coordinates()
    east, north = (np.asarray(a) for a in grid.orientation.detector_to_sky(x, y))
    spot = np.exp(-((east - 0.021) ** 2 + (north + 0.013) ** 2) / (2 * 0.012**2))
    image = 1e-9 * spot * PITCH**2 / (2 * np.pi * 0.012**2)
    # The mean over a pixel is the middle value plus a 24th of the second difference.
    for offset in (east - 0.021, north + 0.013):
        curvature = ((offset / 0.012) ** 2 - 1) / 0.012**2
        image = image * (1 + curvature * PITCH**2 / 24)
    disk = ExovistaDisk(grid, [450.0, 650.0], jnp.asarray(np.stack([image, image])))
    sky = scene(disk)
    lattice = lattice_of()
    got = waves(lattice_flux(sky, RULE, 0.0, lattice, Pointing(90.0)), lattice)
    flux = np.asarray(sky.star.photon_flux_density(NODES, 0.0, dist_pc=10.0))
    # At a roll of 90 degrees north is along -x of the detector.
    sx, sy = SkyOrientation(90.0).sky_to_detector(0.021, -0.013)
    smooth = np.exp(-2 * (np.pi * 0.012) ** 2 * (WAVES**2).sum(1))
    shift = np.exp(2j * np.pi * (WAVES @ np.array([sx, sy])))
    expected = 1e-9 * flux[:, None] * smooth * shift
    atol = 1e-3 * np.abs(expected).max()
    np.testing.assert_allclose(got, expected, rtol=0, atol=atol)

    grid, cube = picture(1.01 * 0.5 / CUTOFF)
    coarse = scene(ExovistaDisk(grid, [450.0, 650.0], cube))
    with pytest.raises(ValueError, match="needs pixels of"):
        lattice_flux(coarse, RULE, 0.0, lattice, Pointing(0.0))
    both = scene(CompositeDisk((ExovistaDisk(grid, [450.0, 650.0], cube),)))
    with pytest.raises(ValueError, match="needs pixels of"):
        lattice_flux(both, RULE, 0.0, lattice, Pointing(0.0))
    grid, cube = picture(0.99 * 0.5 / CUTOFF)
    fine = ExovistaDisk(grid, [450.0, 650.0], cube)
    light = lattice_flux(scene(fine), RULE, 0.0, lattice, Pointing(0.0))
    assert light.sum() > 0
    # A telescope that magnifies sees finer detail, and needs finer pixels.
    with pytest.raises(ValueError, match="needs pixels of"):
        lattice_flux(scene(fine), RULE, 0.0, lattice, Pointing(0.0), 1.1)
    twice = scene(CompositeDisk((fine,), flux_scale=2.0))
    np.testing.assert_allclose(
        lattice_flux(twice, RULE, 0.0, lattice, Pointing(0.0)), 2 * light, rtol=1e-12
    )


@vv.case("disk-brightness", "code-verification")
@pytest.mark.medium(
    reason="compile line-of-sight quadrature with the scene closed over"
)
def test_compiled_augereau():
    """Fails if a constant one-term phase corrupts the compiled CPU image."""
    disk = ported_disk("grater", 32, g_HG_grid=(0.5, 0.5, 0.5))
    sky = eqx.tree_at(lambda s: s.midplane_inc_deg, scene(disk), jnp.array(60.0))
    lattice = lattice_of(count=24)

    def read(roll):
        return lattice_flux(sky, RULE, 0.0, lattice, Pointing(roll))

    angle = jnp.array(33.0)
    plain = read(angle)
    assert plain.max() > 0
    np.testing.assert_allclose(
        eqx.filter_jit(read)(angle), plain, rtol=0, atol=1e-11 * plain.max()
    )


@pytest.mark.medium(reason="two disks on two lattices")
@pytest.mark.parametrize("kind", ["ayo", "picture", "spot"])
def test_a_magnified_lattice_is_one_of_finer_points(kind):
    """Fails if a lattice for a telescope 1/s as wide reads the sky at the wrong angle.

    Points drawn at u hold the sky's light at u/s and cells cover 1/s^2 of the sky, so
    the light is that on a lattice s times as fine, with the pointing on the sky.
    """
    if kind == "ayo":
        disk = AYOExozodi(2.0, inner_radius_AU=0.1)
    elif kind == "spot":
        disk = _Spot(jnp.ones(()))
    else:
        grid, cube = picture(0.6 * 0.5 / CUTOFF)
        disk = ExovistaDisk(grid, [450.0, 650.0], cube)
    sky, size = scene(disk), 1.4
    pointing = Pointing(30.0, jnp.asarray([0.004, -0.003]))
    drawn = lattice_of()
    fine = PixelGrid((48, 48), 23.5, 23.5, ((PITCH / size, 0), (0, PITCH / size)),
                     "arcsec")  # fmt: skip
    fine = Lattice(fine, CUTOFF * size)
    got = lattice_flux(sky, RULE, 0.0, drawn, pointing, size)
    want = lattice_flux(sky, RULE, 0.0, fine, pointing)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-10 * float(want.max()))
