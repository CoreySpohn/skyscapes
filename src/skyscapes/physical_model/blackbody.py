"""Blackbody thermal emission: a planet that shines by its own temperature."""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.constants import PLANCK_C2_UM_K, Rearth2m, nm2um, pc2m
from hwoutils.leaves import as_float_leaf
from hwoutils.planck import planck_photon_radiance
from jaxtyping import Array

from .._repr import fmt_scalar_or_array
from ..geometry import Geometry
from .base import AbstractPhysicalModel


def _log_occupation(wavelength_nm, temperature_k):
    """Log of the Planck occupation factor exp(-x) / (1 - exp(-x)).

    ``x = hc / (lambda k T)``. Two Planck radiances at one wavelength differ
    only by this factor, so their ratio is the exponential of a difference of
    these logs, which stays representable in float32 at any temperature.
    """
    exponent = PLANCK_C2_UM_K / (
        jnp.asarray(wavelength_nm) * nm2um * jnp.asarray(temperature_k)
    )
    return -exponent - jnp.log(-jnp.expm1(-exponent))


def blackbody_flux(wavelength_nm, teff_K, radius_m, dist_pc) -> Array:
    """Photon flux density [ph/s/m^2/nm] of a uniform blackbody sphere at a distance."""
    dilution = (radius_m / (dist_pc * pc2m)) ** 2
    return planck_photon_radiance(wavelength_nm, teff_K) * jnp.pi * dilution


class BlackbodyPhysicalModel(AbstractPhysicalModel):
    """Planet emitting as a uniform blackbody disk, independent of phase.

    The planet's photon flux density at the observer is
    ``pi B(T) (Rp / d)^2`` with ``B`` the Planck photon radiance (Rybicki &
    Lightman 1979, Radiative Processes in Astrophysics); the contrast is
    that flux over the host star's own ``photon_flux_density``, so any star
    model serves as the denominator.

    Attributes:
        teff_K: Planet effective temperature [K], shape ``(K,)``.
        lights: Own light alone.
        planet_fields: Names of the fields that go by planet.
    """

    teff_K: Array = eqx.field(converter=as_float_leaf)
    lights: ClassVar[tuple[str, ...]] = ("own",)
    planet_fields: ClassVar[tuple[str, ...]] = ("teff_K",)

    def _read(self, wavelength_nm, geometry, lights):
        """``pi B(T) (Rp / d)^2``."""
        radius_m = geometry.Rp_Rearth * Rearth2m
        flux = jax.vmap(
            lambda nm: blackbody_flux(nm, self.teff_K, radius_m, geometry.dist_pc)
        )(jnp.asarray(wavelength_nm))
        return None, flux[..., None] * jnp.ones_like(geometry.phase_rad)

    def contrast(self, wavelength_nm: Array, geometry: Geometry, star=None) -> Array:
        """Light of the planets over that of the star, which may be a black body too.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.
            geometry: Geometry of the ``K`` planets at ``T`` times.
            star: The star.

        Returns:
            Planet-to-star flux ratio, shape ``(K, T) + wavelength_nm.shape``.
        """
        # scene.Planet imports physical_model, so defer this circular dependency.
        from ..scene.star import BlackbodyStar

        if not isinstance(star, BlackbodyStar):
            return super().contrast(wavelength_nm, geometry, star)
        # Cancel the shared dilution and Planck prefactor before division,
        # so the ratio and its adjoints stay representable in float32.
        area = (geometry.Rp_Rearth * Rearth2m / star.radius_m) ** 2
        wave = jnp.asarray(wavelength_nm)
        planets = (slice(None), *(None,) * (wave.ndim + 1))
        log_ratio = _log_occupation(wave, self.teff_K[planets]) - _log_occupation(
            wave, star.teff_K
        )
        # The denominator is the star's scaled flux, so its scale divides.
        ratio = area[planets] * jnp.exp(log_ratio) / star.flux_scale
        times = geometry.phase_rad.shape + (1,) * wave.ndim
        return ratio * jnp.ones(times, ratio.dtype)

    def __repr__(self) -> str:
        """One-line summary of the effective temperature.

        Returns:
            One-line summary string.
        """
        return f"BlackbodyPhysicalModel(Teff={fmt_scalar_or_array(self.teff_K)} K)"
