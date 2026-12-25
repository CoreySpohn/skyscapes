"""Dust and galaxies read at places on the axes of an optic."""

import equinox as eqx
import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import arcsec2rad
from optixstuff import Pointing

from skyscapes.disk import AYOExozodi
from skyscapes.light import (
    disk_brightness,
    disk_radiance,
    even_flux,
    galaxy_brightness,
    galaxy_flux,
    lattice_flux,
)
from tests.test_lattice_flux import NODES, RULE, lattice_of, scene

pytestmark = pytest.mark.float64_only(reason="dust compared with its own integral")


@vv.case("disk-brightness", "code-verification")
@pytest.mark.parametrize("size", [None, 1.25])
def test_the_brightness_is_that_of_the_light_on_a_lattice(size):
    """Fails if a place is turned, moved or scaled in another way than the lattice is.

    Far from the star the light on a point of the lattice is the brightness there times
    the area of a point, up to the curvature of the dust over a point. The light ends
    with the room, and on the points near this edge it rings.
    """
    sky = scene(AYOExozodi(3.0, inner_radius_AU=0.05))
    lattice, pointing = lattice_of(96), Pointing(35.0, offset_mas=(60.0, -35.0))
    x, y = (np.asarray(axis) for axis in lattice.grid.coordinates())
    size_or_1 = 1.0 if size is None else size
    away = np.hypot(x - 0.06 * size_or_1, y + 0.035 * size_or_1) > 0.12
    inside = np.maximum(np.abs(x), np.abs(y)) < lattice.room_arcsec - 0.1
    where = away & inside
    light = lattice_flux(sky, RULE, 0.0, lattice, pointing, size)[:, where]
    found = disk_brightness(sky, RULE, 0.0, (x[where], y[where]), pointing, size)
    assert found.shape == (NODES.size, where.sum())
    found = found * lattice.grid.pixel_area * arcsec2rad**2
    np.testing.assert_allclose(found, light, rtol=0.01)
    if size is None:
        # On the axes of the sky it is the radiance toward that place.
        one = disk_brightness(sky, RULE, 0.0, ([0.1], [0.2]), Pointing(0.0))[:, 0]
        toward = disk_radiance(sky, RULE, 0.0, (-0.1, 0.2))
        np.testing.assert_allclose(one, toward, rtol=1e-13)


def test_an_even_sky_fills_the_room_and_no_more():
    """Fails if the even sky ends elsewhere than the light of a disk does.

    Its end has waves finer than the cutoff. They ring on the 26 points next to it, and
    no optic passes them.
    """
    lattice = lattice_of(64, turn=0.3)
    light = np.asarray(even_flux(lattice))
    area = (2 * lattice.room_arcsec * arcsec2rad) ** 2
    np.testing.assert_allclose(light.sum(), area, rtol=lattice.error)
    each = lattice.grid.pixel_area * arcsec2rad**2
    np.testing.assert_allclose(light[30:34, 30:34], each, rtol=1e-5)


def test_a_scene_without_dust_or_galaxies_is_dark():
    """Fails if an absent part has another shape than a present one."""
    dark = eqx.tree_at(lambda s: s.disk, scene(AYOExozodi(1.0)), None)
    places = jnp.zeros(3), jnp.ones(3)
    for function in (disk_brightness, galaxy_brightness):
        found = function(dark, RULE, 0.0, places, Pointing(0.0))
        np.testing.assert_array_equal(found, np.zeros((NODES.size, 3)))
    assert galaxy_flux(dark, RULE, 0.0, lattice_of(), Pointing(0.0)).ndim == 3
    with pytest.raises(ValueError, match="one instant"):
        galaxy_flux(dark, RULE, 0.0, lattice_of(), Pointing(0.0, roll_stop_deg=5.0))
