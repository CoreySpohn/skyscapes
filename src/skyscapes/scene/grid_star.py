"""A star from a grid of model atmospheres, with free temperature and gravity."""

from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import Rsun2m, pc2m
from hwoutils.conversions import angular_diameter_arcsec
from hwoutils.leaves import as_float_leaf, require_range
from jaxtyping import Array
from optixstuff.spectral import Knots, digest_knots

from .._tables import read_table
from ..atmosphere_grid import GRAVITY, TEFF, GridAtmosphere
from .spots import SpotLaw
from .star import _SMALLEST_STAR_M, AbstractStar

_TEFF_SUN_K = 5772.0  # IAU 2015 Resolution B3 nominal value


class GridStar(AbstractStar):
    """A star that shines with the spectrum of a family of model atmospheres.

    The same record as for a planet says which atmosphere it is. A star's mass belongs
    to the dynamics of its scene, so its gravity is stated.

    Attributes:
        atmosphere: The family and the parameters, each a scalar.
        radius_m: Stellar radius in meters.
        flux_scale: Dimensionless factor on the flux, default one; see
            :class:`AbstractStar`.
        spots: Law of the spots, or None.
        held: ``"bins"``; the table holds means over bins.
        spectral_degree: 0; the photon density is constant in each bin.
        apparent_spectrum: False; the spectrum is diluted by the observer distance.
        smooth_spectrum: False; band integrals split at the edges of the bins.
    """

    atmosphere: GridAtmosphere
    radius_m: Array = eqx.field(converter=as_float_leaf)
    flux_scale: Array = eqx.field(default=1.0, converter=as_float_leaf, kw_only=True)
    spots: SpotLaw | None = eqx.field(default=None, kw_only=True)
    held: ClassVar[str] = "bins"
    spectral_degree: ClassVar[int] = 0
    apparent_spectrum: ClassVar[bool] = False
    smooth_spectrum: ClassVar[bool] = False

    def __check_init__(self):
        """Refuse a star without a size, a gravity, or with several atmospheres."""
        name = "radius_m, in meters (the Sun has 6.957e8),"
        require_range(name, self.radius_m, _SMALLEST_STAR_M)
        parameters = self.atmosphere.parameters
        if any(a.name not in parameters for a in self.atmosphere.grid.axes):
            raise ValueError(f"a star needs its {GRAVITY} stated")

    @property
    def knots(self) -> Knots:
        """Edges of the bins [nm]."""
        return self.atmosphere.grid.knots

    @property
    def knot_digest(self) -> str:
        """Digest of the static edges and ``held``."""
        return digest_knots(self.knots, self.held)

    @property
    def luminosity_Lsun(self) -> Array | None:
        """Luminosity from radius and temperature [solar luminosities].

        None for a grid without temperatures.
        """
        teff = self.atmosphere.parameters.get(TEFF)
        if teff is None:
            return None
        return (self.radius_m / Rsun2m) ** 2 * (teff / _TEFF_SUN_K) ** 4

    def angular_diameter_arcsec(self, dist_pc: Array) -> Array:
        """Small-angle diameter, 2 R / d, in arcseconds.

        Args:
            dist_pc: Observer distance [pc].

        Returns:
            Apparent angular diameter [arcsec].
        """
        return jnp.asarray(angular_diameter_arcsec(self.radius_m, dist_pc))

    def spectral_breaks_nm(self) -> np.ndarray:
        """Return the edges of the bins [nm].

        Returns:
            Increasing wavelengths [nm], float64 on the host.
        """
        return self.knots.nm

    def spectral_interpolant(self):
        """Return the read of the table as a function of its values.

        Returns:
            The function ``f(values, wavelength_nm)`` with one value for each edge, of
            which the last is not read.
        """
        edges, held = self.knots.nm, self.held

        def interpolant(values, wavelength_nm):
            return read_table(
                held, jnp.asarray(edges, values.dtype), values, wavelength_nm
            )

        return interpolant

    def _dilution(self, dist_pc):
        """Share of the surface flux that arrives: ``(R / d)^2``."""
        return (self.radius_m / (jnp.asarray(dist_pc) * pc2m)) ** 2

    def _photon_flux_density(
        self, wavelength_nm: Array, time_d: Array, *, dist_pc: Array
    ) -> Array:
        """Photon flux density at the observer, constant in time."""
        return self.atmosphere.photon_flux_density(wavelength_nm) * self._dilution(
            dist_pc
        )

    def _node_flux_density(self, quadrature, resolution, time_d, *, dist_pc):
        """Unscaled node-effective values from the operator for this table."""
        rule = resolution.rule(quadrature, self)
        if rule.kind == "table":
            bins = self.atmosphere.in_bins()
            # The operator takes one value per edge and never reads the last.
            nodes = rule.apply(jnp.concatenate((bins, bins[-1:])))
        else:
            points = quadrature.nodes_nm if rule.kind == "identity" else rule.fine_nm
            nodes = rule.apply(self.atmosphere.photon_flux_density(points))
        times = jnp.atleast_1d(jnp.asarray(time_d))
        nodes = nodes * self._dilution(dist_pc)
        return jnp.broadcast_to(nodes[..., None], (*nodes.shape, times.size))

    def __repr__(self) -> str:
        """The parameters, the size and the grid.

        Returns:
            A one-line text summary.
        """
        values = ", ".join(
            f"{k}={v:.4g}" for k, v in self.atmosphere.parameters.items()
        )
        return (
            f"GridStar({values}, radius={self.radius_m:.3g} m; {self.atmosphere.grid})"
        )
