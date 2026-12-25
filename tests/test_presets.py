"""Profiles built from the composition presets."""

import jax.numpy as jnp
import numpy as np

from skyscapes.physical_model.exojax.presets import (
    EARTH_MODERN_VMRS,
    vmr_dict_to_earth_profile_dict,
    vmr_dict_to_mmr_dict,
)


def test_earth_profile_keeps_the_ozone_column():
    """The peaked ozone has the mean over the column that was asked for."""
    edges = np.geomspace(1e-7, 1.0, 2001)
    centers = np.sqrt(edges[1:] * edges[:-1])
    ozone = vmr_dict_to_earth_profile_dict(EARTH_MODERN_VMRS)["O3"].evaluate(
        jnp.asarray(centers)
    )
    mean = np.sum(np.asarray(ozone) * np.diff(edges))
    expected = float(vmr_dict_to_mmr_dict(EARTH_MODERN_VMRS)["O3"])
    np.testing.assert_allclose(mean, expected, rtol=1e-3)
