"""Reflected light from one model and own light from another, for the same planets."""

from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array
from optixstuff.spectral import Knots, spectral_breaks

from .._tables import SMOOTH_DEGREE, in_common_range
from ..geometry import Geometry
from .base import AbstractPhysicalModel


def _added(one, other):
    """Sum of two parts, either of which may be missing."""
    if one is None or other is None:
        return other if one is None else one
    return one + other


class SumPhysicalModel(AbstractPhysicalModel):
    """Planets whose reflected light and own light come from different models.

    A matte ball and a black body, for example, or a matte ball and a grid of model
    atmospheres. Each light comes from one component: two of them with the same light
    are refused, because a planet has one surface. A ``LayeredPhysicalModel`` computes
    both lights itself and needs no sum.

    The sum merges knots within the common wavelength range. When a component
    is tabulated, the summed flux is integrated as one table on that union.

    Attributes:
        components: Models of the same ``K`` planets, whose ``lights`` differ.
        planet_fields: Names of the fields that go by planet.
    """

    components: tuple[AbstractPhysicalModel, ...] = eqx.field(converter=tuple)
    planet_fields: ClassVar[tuple[str, ...]] = ("components",)

    def __check_init__(self):
        """Refuse an empty sum and a light that comes twice."""
        if not self.components:
            raise ValueError("SumPhysicalModel needs at least one component")
        for light in ("reflected", "own"):
            twice = [type(c).__name__ for c in self.components if light in c.lights]
            if len(twice) > 1:
                raise ValueError(
                    f"{' and '.join(twice)} both have {light} light: a planet sends it "
                    "once"
                )

    @property
    def lights(self) -> tuple[str, ...]:
        """The lights of all components."""
        return tuple(sorted(light for c in self.components for light in c.lights))

    def _read(self, wavelength_nm, geometry, lights):
        """Each light from the component that has it."""
        contrast, flux = None, None
        for component in self.components:
            wanted = tuple(light for light in lights if light in component.lights)
            if wanted:
                one, other = component._read(wavelength_nm, geometry, wanted)
                # A table over time holds own light too as a ratio to the star.
                contrast, flux = _added(contrast, one), _added(flux, other)
        return contrast, flux

    def _component_with(self, light: str) -> AbstractPhysicalModel:
        """The one component that has a light."""
        self._require(light)
        return next(c for c in self.components if light in c.lights)

    def reflected_contrast(self, wavelength_nm: Array, geometry: Geometry) -> Array:
        """The reflected light of the component that has it.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.
            geometry: Geometry of the ``K`` planets at ``T`` times.

        Returns:
            Contrast, shape ``(K, T) + wavelength_nm.shape``.
        """
        part = self._component_with("reflected")
        return part.reflected_contrast(wavelength_nm, geometry)

    def own_flux_density(self, wavelength_nm: Array, geometry: Geometry) -> Array:
        """The own light of the component that has it.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.
            geometry: Geometry of the ``K`` planets at ``T`` times.

        Returns:
            Photon flux density [ph s^-1 m^-2 nm^-1], shape
            ``(K, T) + wavelength_nm.shape``.
        """
        return self._component_with("own").own_flux_density(wavelength_nm, geometry)

    def at_geometry(self, geometry: Geometry) -> "SumPhysicalModel":
        """Give every component the one geometry.

        Args:
            geometry: Geometry of the planets, from a ``Scene``.

        Returns:
            The sum of the components made ready.
        """
        return SumPhysicalModel(tuple(c.at_geometry(geometry) for c in self.components))

    @property
    def _tabulated(self) -> bool:
        """Whether any component declares knots."""
        return any(component._tabulated for component in self.components)

    @property
    def knots(self) -> Knots | None:
        """Merged knots on the shared domain, or None for analytic components.

        Derived from the components on every read, never stored, so replacing
        a component's grid cannot leave a stale copy here.
        """
        grids = [c.knots for c in self.components if c._tabulated]
        if not grids:
            return None
        if len(grids) == 1:
            return grids[0]
        merged = grids[0].union(*grids[1:]).nm
        return Knots(in_common_range(merged, *(grid.nm for grid in grids)))

    @property
    def spectral_degree(self) -> int:
        """Largest degree between knots; a smooth component counts as a cubic."""
        return max(
            component.spectral_degree if component._tabulated else SMOOTH_DEGREE
            for component in self.components
        )

    @property
    def _knot_method(self) -> str:
        """The components' interpolations, named together."""
        methods = sorted({c._knot_method for c in self.components if c._tabulated})
        return "sum of " + " and ".join(methods)

    @property
    def _phase_limits_rad(self):
        """Phase range every component reads [rad]."""
        lows, highs = zip(*(c._phase_limits_rad for c in self.components), strict=True)
        return jnp.max(jnp.stack(lows)), jnp.min(jnp.stack(highs))

    def spectral_breaks_nm(self) -> np.ndarray:
        """Component spectral breaks on the common wavelength range [nm].

        Returns:
            1-D array of the union of the component wavelength breaks [nm]:
            the merged knots when any component is tabulated.
        """
        if self._tabulated:
            return self.knots.nm
        return spectral_breaks(*self.components)
