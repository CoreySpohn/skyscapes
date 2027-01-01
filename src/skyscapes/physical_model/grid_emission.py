"""Thermal light of planets and companions from a grid of model atmospheres."""

from typing import ClassVar

import jax.numpy as jnp
from hwoutils.constants import Rearth2m, pc2m
from jaxtyping import Array
from optixstuff.spectral import Knots

from .._repr import fmt_scalar_or_array
from ..atmosphere_grid import GridAtmosphere
from ..geometry import Geometry
from .base import AbstractTimedModel


class GridEmissionModel(AbstractTimedModel):
    """Planets that shine with the spectra of a family of model atmospheres.

    The light at the observer is that of the surface times ``(Rp / d)^2``. The radius
    belongs to the ``Planet`` and the distance to the scene. Gravity comes from the
    planet's mass and radius when the record does not state it.

    The spectrum is the same from every side and at every time. The light of the star
    that the planet reflects is another model, which ``SumPhysicalModel`` adds.

    Attributes:
        atmosphere: The family and the parameters of each planet, shape ``(K,)``.
        spectral_degree: 0; the photon density is constant in each bin.
    """

    atmosphere: GridAtmosphere
    spectral_degree: ClassVar[int] = 0
    _knot_method = "bins"

    @property
    def knots(self) -> Knots:
        """Edges of the bins [nm]."""
        return self.atmosphere.grid.knots

    def at_geometry(self, geometry: Geometry) -> "GridEmissionModel":
        """Take gravity from mass and radius unless it is stated.

        Args:
            geometry: The planets' geometry record from a ``Scene``.

        Returns:
            The model with its gravity.
        """
        return GridEmissionModel(self.atmosphere.at_geometry(geometry))

    def _photon_flux_density(
        self,
        wavelength_nm: Array,
        *,
        phase_angle_rad: Array,
        star_planet_distance_AU: Array,
        Rp_Rearth: Array,
        time_d: Array,
        star,
        dist_pc: Array,
    ) -> Array:
        """Observer photon flux [ph/s/m^2/nm], shape ``(K, T)``."""
        surface = self.atmosphere.photon_flux_density(wavelength_nm)
        flux = surface * (Rp_Rearth * Rearth2m / (dist_pc * pc2m)) ** 2
        return flux[:, None] * jnp.ones_like(phase_angle_rad)

    def __repr__(self) -> str:
        """The parameters and the grid.

        Returns:
            One-line summary string.
        """
        values = ", ".join(
            f"{k}={fmt_scalar_or_array(v)}"
            for k, v in self.atmosphere.parameters.items()
        )
        return f"GridEmissionModel({values or 'one spectrum'}; {self.atmosphere.grid})"
