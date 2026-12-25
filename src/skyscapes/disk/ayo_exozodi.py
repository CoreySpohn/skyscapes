"""The AYO analytic exozodi as a disk model."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2rad
from hwoutils.conversions import arcsec_to_au, au_to_arcsec
from hwoutils.leaves import as_float_leaf, is_concrete, optional, require_range
from hwoutils.numerics import safe_sqrt
from hwoutils.precision import like
from hwoutils.quadrature import gauss_legendre_rule
from jaxtyping import Array
from optixstuff.grids import PixelGrid
from zodi.exozodi import MAG_1ZODI_V_ARCSEC2, exozodi_flux_ratio_v

from .._dtype import _working_dtype
from .base import AbstractDisk, at_the_middle

_BESIDE = 16
"""Cells on each side of the star over which the law is integrated. At their rim the
value in the middle of a cell and the one from its mean differ by 1e-5 of themselves."""


def _edge(x, y, dx, dy, radius):
    """Outside the hole, div(log(r/R) * (x, y) / r^2) = 1/r^2.

    Inside the hole the field is zero. In coordinates along
    the edge the integral is h log(r/R) du / r^2, h the signed distance to
    its line. Integrate from the circle crossing to each endpoint. A sinh
    substitution resolves close approaches even on very large cells.
    """
    length = jnp.hypot(dx, dy)
    h = (x * dy - y * dx) / length
    along = (x * dx + y * dy) / length
    scale = jnp.maximum(jnp.abs(h), radius)
    crossing = safe_sqrt(jnp.maximum(radius**2 - h**2, 0))
    lower = jnp.arcsinh(crossing / scale)
    points, weights = gauss_legendre_rule(0, 1, 24)

    def primitive(endpoint):
        # Signs belong to the limits. As factors they would lose the slope at zero,
        # where the corner of a cell lies straight beside the star.
        upper = jnp.arcsinh(endpoint / scale)
        first = jnp.where(upper < 0, -lower, lower)
        width = upper - jnp.where(jnp.abs(upper) < lower, upper, first)
        t = first[..., None] + width[..., None] * jnp.asarray(points)
        r2 = h[..., None] ** 2 + (scale[..., None] * jnp.sinh(t)) ** 2
        value = jnp.log(r2 / radius**2) * jnp.cosh(t) / r2
        return width * (value @ jnp.asarray(weights / 2))

    return h * scale * (primitive(along + length) - primitive(along))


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
    (the grey-scatterer assumption of the ETC calibration task group). So x is
    the brightness in V of the dust of a real star. It is an AB surface
    brightness at any other wavelength only for a star with a flat AB spectrum;
    for the Sun the same x = 22 is 21.7 at 1000 nm. The
    flux multiplies the zero-magnitude response from
    ``zodi.exozodi.exozodi_flux_ratio_v``. A star with a flat AB spectrum
    and absolute magnitude 4.83 (a solar twin in this convention) gives one
    zodi of exactly x AB mag arcsec^-2 at 1 AU at every wavelength, since
    MV_sun = 4.83 is applied in that AB convention at all of them.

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
            the EEID of a solar twin in V, in mag arcsec^-2.
        inner_radius_AU: Positive inner radius in AU, or None for the limb.
        flux_scale: Dimensionless factor on the radiance, default one; see
            :class:`~skyscapes.disk.AbstractDisk`.
    """

    level_zodis: Array = eqx.field(converter=as_float_leaf)
    surface_brightness_mag_arcsec2: Array = eqx.field(
        default=MAG_1ZODI_V_ARCSEC2, converter=as_float_leaf
    )
    flux_scale: Array = eqx.field(default=1.0, converter=as_float_leaf, kw_only=True)
    inner_radius_AU: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf), kw_only=True
    )

    def __check_init__(self):
        """Require dust that shines, and a physical edge when supplied."""
        require_range("level_zodis", self.level_zodis, 0.0)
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

    def light_on_lattice(
        self,
        wavelength_nm,
        time_d,
        lattice,
        cells,
        pointing,
        *,
        star,
        dist_pc,
        inclination_deg,
        position_angle_deg,
        magnification=None,
    ) -> Array:
        """Integrate the disk over the cells beside the star, and put it on the lattice.

        The hole behind the star is what one sample in a cell would miss. Farther out
        the law hardly changes across a cell. An inner radius of more than 15 cells
        cuts others, so all of them are integrated then. See
        :meth:`AbstractDisk.light_on_lattice` for the arguments.
        """
        radius = self._edge_arcsec(star, dist_pc)
        grown = 1.0 if magnification is None else magnification
        aim = pointing.offset_xy_arcsec
        aim = jnp.zeros(2) if aim is None else aim

        def middles(cells, aim):
            wide = self._integrate(cells.padded(1), aim, radius, grown)
            return at_the_middle(wide)

        def beside_the_star():
            x, y = cells.coordinates()
            square = (x / grown - aim[0]) ** 2 + (y / grown - aim[1]) ** 2
            seen = square >= radius**2
            light = cells.cell_area("sr") / grown**2 / jnp.where(seen, square, 1.0)
            light = jnp.where(seen, light, 0.0)
            # The cells about the star, from the one that lies nearest to it.
            star_px = jnp.stack(cells.unit_to_pixel(*(aim * grown)))
            size = np.minimum(2 * _BESIDE + 1, cells.shape)
            most = np.asarray(cells.shape) - size
            first = jnp.clip(jnp.round(star_px[::-1]).astype(int) - size // 2, 0, most)
            beside = PixelGrid(tuple(map(int, size)), 0.0, 0.0, cells.basis, "arcsec")
            place = jnp.stack(beside.pixel_to_unit(*(star_px - first[::-1]))) / grown
            return jax.lax.dynamic_update_slice(light, middles(beside, place), first)

        if self.inner_radius_AU is None:
            light = beside_the_star()
        else:
            # The narrowest way across a cell. The rim must lie in the cells beside.
            basis = np.asarray(cells.basis)
            cell = abs(np.linalg.det(basis)) / np.hypot(*basis).max()
            fits = radius * jnp.abs(grown) <= (_BESIDE - 1) * cell
            # A slope would keep the numbers of both ways, and one of them is large.
            all_cells = jax.checkpoint(lambda: middles(cells, aim))
            light = jax.lax.cond(fits, beside_the_star, all_cells)
        spectrum = self._coefficient(wavelength_nm, time_d, star, dist_pc)
        light = lattice.deposit_cells(light, cells)
        return self.flux_scale * spectrum[:, None, None] * light

    def _integrate(self, cells, aim_arcsec, radius, magnification=1.0) -> Array:
        """Return the integral of 1 / r^2 over the solid angle of each cell, (ny, nx).

        The cells share their boundaries, so each is integrated once.

        Args:
            cells: Cells in the detector frame, from the optical axis.
            aim_arcsec: Place (x, y) of the star on the sky, from the same axis.
            radius: Radius of the hole [arcsec].
            magnification: As for :meth:`light_on_lattice`.
        """
        radius = eqx.error_if(
            radius,
            ~jnp.isfinite(radius) | (radius <= 0),
            "AYO inverse-square disk needs a positive inner radius or stellar limb",
        )
        ny, nx = cells.shape
        row, col = jnp.indices((ny + 1, nx + 1))
        x, y = cells.pixel_to_unit(col - 0.5, row - 0.5)
        # The corners and sides of the cells as angles on the sky, from the star.
        x, y = x / magnification - aim_arcsec[0], y / magnification - aim_arcsec[1]
        (a, b), (c, d) = np.asarray(cells.basis) / magnification
        horizontal = _edge(x[:, :-1], y[:, :-1], a, c, radius)
        vertical = _edge(x[:-1], y[:-1], b, d, radius)
        total = jnp.diff(vertical, axis=1) - jnp.diff(horizontal, axis=0)
        return jnp.sign(a * d - b * c) * total * arcsec2rad**2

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
