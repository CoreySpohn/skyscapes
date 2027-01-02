"""Thermal light of planets and companions from a grid of model atmospheres."""

from typing import ClassVar

import jax
import jax.numpy as jnp
from hwoutils.constants import Rearth2m, pc2m
from optixstuff.spectral import Knots

from .._repr import fmt_scalar_or_array
from ..atmosphere_grid import GridAtmosphere
from ..geometry import Geometry
from .base import AbstractPhysicalModel


class GridEmissionModel(AbstractPhysicalModel):
    """Planets that shine with the spectra of a family of model atmospheres.

    The light at the observer is that of the surface times ``(Rp / d)^2``. The radius
    belongs to the ``Planet`` and the distance to the scene. Gravity comes from the
    planet's mass and radius when the record does not state it, and the temperature of a
    ``CoolingPlanet`` from its mass and age.

    The spectrum is the same from every side and at every time. The light of the star
    that the planet reflects is another model, which ``SumPhysicalModel`` adds.

    Attributes:
        atmosphere: The family and the parameters of each planet, shape ``(K,)``.
        lights: Own light alone.
        planet_fields: Names of the fields that go by planet.
        spectral_degree: 0; the photon density is constant in each bin.
    """

    atmosphere: GridAtmosphere
    lights: ClassVar[tuple[str, ...]] = ("own",)
    planet_fields: ClassVar[tuple[str, ...]] = ("atmosphere",)
    spectral_degree: ClassVar[int] = 0
    _knot_method = "bins"

    @property
    def knots(self) -> Knots:
        """Edges of the bins [nm]."""
        return self.atmosphere.grid.knots

    def at_geometry(self, geometry: Geometry) -> "GridEmissionModel":
        """Take gravity and temperature from the planet unless they are stated.

        Args:
            geometry: The planets' geometry record from a ``Scene``.

        Returns:
            The model with both.
        """
        return GridEmissionModel(self.atmosphere.at_geometry(geometry))

    def _read(self, wavelength_nm, geometry, lights):
        """Light of the surface, thinned by ``(Rp / d)^2``."""
        surface = jax.vmap(self.atmosphere.photon_flux_density)(
            jnp.asarray(wavelength_nm)
        )
        flux = (
            surface * (geometry.Rp_Rearth * Rearth2m / (geometry.dist_pc * pc2m)) ** 2
        )
        return None, flux[..., None] * jnp.ones_like(geometry.phase_rad)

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
