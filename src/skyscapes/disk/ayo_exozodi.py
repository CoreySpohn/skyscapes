"""The AYO analytic exozodi as a disk model."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2rad
from hwoutils.conversions import arcsec_to_au, au_to_arcsec
from hwoutils.leaves import as_float_leaf, is_concrete, optional
from hwoutils.precision import like
from jaxtyping import Array
from zodi.exozodi import MAG_1ZODI_V_ARCSEC2, exozodi_flux_ratio_v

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
    flux multiplies the zero-magnitude response from
    ``zodi.exozodi.exozodi_flux_ratio_v``. A star with a flat AB spectrum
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
    visible disk begins at the larger of the stellar limb and the specified
    inner radius. A point star needs an explicit radius for a finite integral.

    Attributes:
        level_zodis: Exozodi level, in zodis.
        surface_brightness_mag_arcsec2: Surface brightness of one zodi at
            the EEID of a solar twin, in mag arcsec^-2.
        inner_radius_AU: Positive inner radius in AU, or None for the limb.
        flux_scale: Dimensionless factor on the radiance, default one; see
            :class:`~skyscapes.disk.AbstractDisk`.
    """

    level_zodis: Array = eqx.field(default=3.0, converter=as_float_leaf)
    surface_brightness_mag_arcsec2: Array = eqx.field(
        default=MAG_1ZODI_V_ARCSEC2, converter=as_float_leaf
    )
    flux_scale: Array = eqx.field(default=1.0, converter=as_float_leaf, kw_only=True)
    inner_radius_AU: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf), kw_only=True
    )

    def __check_init__(self):
        """Require a physical edge when supplied."""
        radius = self.inner_radius_AU
        if radius is not None and is_concrete(radius):
            value = np.asarray(radius)
            if not np.all(np.isfinite(value) & (value > 0)):
                raise ValueError("inner_radius_AU must be finite and positive")

    def _edge_arcsec(self, star, dist_pc):
        """The visible edge includes occultation by the stellar disk."""
        limb = star.angular_diameter_arcsec(dist_pc) / 2
        if self.inner_radius_AU is None:
            return limb
        return jnp.maximum(limb, au_to_arcsec(self.inner_radius_AU, dist_pc))

    def _coefficient(self, wave, time_d, star, dist_pc):
        """Unmasked radiance times squared separation in arcsec, before scaling."""
        host = star.photon_flux_density(wave, time_d, dist_pc=dist_pc)
        # Factor out the host flux at 10 pc. Effective spectral values can
        # vanish or be signed, so do not take their logarithm.
        ratio = exozodi_flux_ratio_v(
            like(self.level_zodis, wave),
            like(0.0, wave),
            arcsec_to_au(1.0, like(dist_pc, wave)),
            mag_1zodi=like(self.surface_brightness_mag_arcsec2, wave),
        )
        return host * (like(dist_pc, wave) / 10.0) ** 2 * ratio / arcsec2rad**2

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
        r2 = east**2 + north**2
        visible = r2 >= self._edge_arcsec(star, dist_pc) ** 2
        coeff = self._coefficient(wave, time_d, star, dist_pc)
        value = coeff.reshape(wave.shape + (1,) * r2.ndim) / jnp.where(visible, r2, 1)
        return jnp.where(visible, value, 0)
