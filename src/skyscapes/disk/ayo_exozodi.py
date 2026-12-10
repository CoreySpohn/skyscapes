"""The AYO analytic exozodi as a disk model."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import AB_ZERO_POINT_JY
from hwoutils.conversions import arcsec_to_au, jy_to_photons_per_nm_per_m2
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import like
from jaxtyping import Array
from zodi.exozodi import MAG_1ZODI_V_ARCSEC2, exozodi_flux_ratio_v
from zodi.units import intensity_from_ab_mag_arcsec2, power_to_photon_intensity

from .._dtype import _working_dtype
from .base import AbstractDisk


class AYOExozodi(AbstractDisk):
    """Scalar AYO exozodi scaled by the host star's flux and colour.

    Stark et al. (2014), Eq. C4, sets the surface brightness at the
    Earth-equivalent instellation distance of the host star, and with the
    ``1/r**2`` illumination falloff the luminosity cancels. At wavelength
    lambda and physical separation r (AU) from the star the radiance is

        I(lambda, r) = level_zodis * 10**(-0.4 * x) * 10**(0.4 * MV_sun)
                       * F10(lambda) / r**2 per arcsec^2,

    where x is ``surface_brightness_mag_arcsec2`` (22 for one zodi), MV_sun
    is 4.83 and F10 is the host photon flux density the star would have at
    10 pc, ``star.photon_flux_density`` scaled by ``(dist_pc / 10)**2``. At
    V this is Eq. C4 with ``F0V * 10**(-0.4 * MV)`` replaced by the star's
    own flux, and at other wavelengths the exozodi colour follows the star
    (the grey-scatterer assumption of the ETC calibration task group). The
    flux enters through the star's absolute AB magnitude at lambda, passed
    to ``zodi.exozodi.exozodi_flux_ratio_v``. A star with a flat AB spectrum
    and absolute magnitude 4.83 (a solar twin in this convention) gives one
    zodi of exactly x AB mag arcsec^-2 at 1 AU: x is an AB surface brightness
    at the observing wavelength, and MV_sun = 4.83 is applied in that AB
    convention at every wavelength.

    The star's ``flux_scale`` carries through, so a disk drawn against a
    scaled star scales with it. Face-on and inclined definitions differ by a
    factor 0.49; no inclination correction is applied here.

    The radiance depends only on the projected physical separation
    ``dist_pc * hypot(east, north)`` from the star, not the orbital radius, so
    the disk is face-on symmetric and ignores time (beyond the star's own
    variation), the scene midplane angles and the stellar luminosity. The
    scalar law is singular at zero separation: sample it away from the star
    pixel.

    Attributes:
        level_zodis: Exozodi level, in zodis.
        surface_brightness_mag_arcsec2: Surface brightness of one zodi at
            the EEID of a solar twin, in mag arcsec^-2.
        flux_scale: Dimensionless factor on the radiance, default one; see
            :class:`~skyscapes.disk.AbstractDisk`.
    """

    level_zodis: Array = eqx.field(default=3.0, converter=as_float_leaf)
    surface_brightness_mag_arcsec2: Array = eqx.field(
        default=MAG_1ZODI_V_ARCSEC2, converter=as_float_leaf
    )
    flux_scale: Array = eqx.field(default=1.0, converter=as_float_leaf, kw_only=True)

    def spectral_breaks_nm(self) -> np.ndarray:
        """The analytic law has no wavelength breaks of its own.

        Returns:
            Empty 1-D array of wavelength breaks [nm].
        """
        return np.empty(0)

    def _photon_radiance_at(
        self,
        wavelength_nm,
        time_d,
        east_arcsec,
        north_arcsec,
        *,
        star,
        dist_pc,
        inclination_deg,
        position_angle_deg,
    ) -> Array:
        """Photons/s/m^2/nm/sr, wavelength axes first, then the sky shape.

        The analytic model is azimuthally symmetric: ``inclination_deg`` and
        ``position_angle_deg`` are accepted and ignored. ``star`` supplies
        the host flux and colour.
        """
        dtype = _working_dtype(
            wavelength_nm,
            east_arcsec,
            north_arcsec,
            dist_pc,
            self.flux_scale,
            self.level_zodis,
            self.surface_brightness_mag_arcsec2,
        )
        wave = jnp.asarray(wavelength_nm, dtype=dtype)
        east = jnp.asarray(east_arcsec, dtype=dtype)
        north = jnp.asarray(north_arcsec, dtype=dtype)
        separation = jnp.hypot(east, north)
        host = star.photon_flux_density(wave, time_d, dist_pc=dist_pc)
        host = (
            jnp.asarray(host, dtype=dtype) * (jnp.asarray(dist_pc, dtype) / 10.0) ** 2
        )
        trailing = (1,) * separation.ndim
        wave = wave.reshape(wave.shape + trailing)
        host = host.reshape(host.shape + trailing)
        zero_flux = jy_to_photons_per_nm_per_m2(like(AB_ZERO_POINT_JY, wave), wave)
        abs_mag = -2.5 * jnp.log10(host / zero_flux)
        magnitude = self.surface_brightness_mag_arcsec2
        if hasattr(magnitude, "dtype"):
            magnitude = like(magnitude, wave)
        # The zodi law evaluates a plain host magnitude's attenuation before
        # multiplying by device arrays. Preserve that host calculation.
        ratio = exozodi_flux_ratio_v(
            like(self.level_zodis, wave),
            abs_mag,
            arcsec_to_au(separation, like(dist_pc, wave)),
            mag_1zodi=magnitude,
        )
        intensity = intensity_from_ab_mag_arcsec2(like(0.0, wave), wave) * ratio
        return power_to_photon_intensity(intensity, wave) / 1000.0
