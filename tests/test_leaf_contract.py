"""Disk construction turns host values into strong working-precision leaves."""

import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import canonical

from skyscapes.disk import AYOExozodi, CompositeDisk
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import FlatStar, Planet


def _working():
    return canonical(jnp.ones(())).dtype


def test_ayo_exozodi_python_numbers_become_strong_leaves():
    disk = AYOExozodi(level_zodis=3.0, surface_brightness_mag_arcsec2=22.0)
    for leaf in (
        disk.level_zodis,
        disk.surface_brightness_mag_arcsec2,
        disk.flux_scale,
    ):
        assert leaf.dtype == _working()
        assert not leaf.weak_type


def test_flux_scale_from_numpy_takes_the_working_precision():
    disk = AYOExozodi(3.0, flux_scale=np.float32(2.0))
    assert disk.flux_scale.dtype == _working()
    assert CompositeDisk((disk,), flux_scale=np.float32(1.0)).flux_scale.dtype == (
        _working()
    )


def test_star_and_planet_python_numbers_become_strong_leaves():
    star = FlatStar(1e9)
    planet = Planet(np.float32([1.0]), LambertianPhysicalModel(0.3), flux_scale=1.0)
    for leaf in (
        star.flux_phot_per_nm_m2,
        star.fixed_diameter_arcsec,
        planet.Rp_Rearth,
        planet.flux_scale,
        planet.physical_model.Ag,
    ):
        assert leaf.dtype == _working()
        assert not leaf.weak_type
