"""Mean flux density of a star through a measured filter."""

from typing import Any

import equinox as eqx
import jax.numpy as jnp
from hwoutils.conversions import jy_to_photons_per_nm_per_m2
from jaxtyping import Array
from optixstuff.light import BandRule, Passband
from optixstuff.spectral import Band, Transmission

from ._tables import is_table
from .scene.star import AbstractStar


def mean_flux_density_jy(
    star: AbstractStar, transmission: Transmission, *, time_d=0.0, dist_pc
) -> Array:
    """Mean of F_nu through a filter, weighted by photons [Jy].

    It is the number of photons that the filter passes, over the number that it
    would pass of a source with one Jy at every wavelength::

        integral(F_nu T dw / w) / integral(T dw / w)

    The JWST flux calibration states its flux densities this way, and so does the
    AB magnitude system. The scale of the curve drops out. The integral is exact in
    the table of a star and in the curve, which is a straight line between its points.
    It needs float64.

    Args:
        star: The star. A tabulated one must cover the whole curve.
        transmission: Share of the photons that count against wavelength, such as the
            throughput of telescope, filter and detector together.
        time_d: Time, scalar days from the scene epoch.
        dist_pc: Distance to the star [pc]. A star with an apparent spectrum
            ignores it.

    Returns:
        The mean flux density [Jy], a scalar.
    """
    time = jnp.asarray(time_d)
    band = Band(transmission.low_nm, transmission.high_nm)
    passband = Passband(
        BandRule.from_band(band, order=2),
        transmission,
        transmission.spectral_breaks_nm(),
        1,
    )

    def light(wavelength_nm):
        return star.photon_flux_density(wavelength_nm, time, dist_pc=dist_pc)

    if is_table(star):
        knots: Any = star.knots  # the grid itself, whose ends are checked
        passed = passband.moments(light, knots, star.spectral_degree)
    else:
        passed = passband.moments(light, star.spectral_breaks_nm())
    flat = passband.moments(lambda nm: jy_to_photons_per_nm_per_m2(1.0, nm))
    weights = jnp.asarray(passband.weights_nm) * passband.response
    total = eqx.error_if(
        jnp.sum(weights * flat),
        jnp.sum(weights) <= 0,
        "the curve passes no light",
    )
    return jnp.sum(weights * passed) / total
