"""Additive radiative components sharing one planet's geometry and radius."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array
from optixstuff.spectral import Knots, same_wavelength, spectral_breaks

from .._tables import SMOOTH_DEGREE
from ..geometry import Geometry
from .base import AbstractPhysicalModel


def _same_record(one, other) -> bool:
    """Whether two records are one: the same structure over the same leaves."""
    leaves, structure = jax.tree.flatten(one)
    other_leaves, other_structure = jax.tree.flatten(other)
    return structure == other_structure and all(
        a is b for a, b in zip(leaves, other_leaves, strict=True)
    )


class SumPhysicalModel(AbstractPhysicalModel):
    """Sum photon flux from a nonempty tuple of physical models.

    All components receive the same radius, orbit geometry, epochs and host
    star. Their parameters remain differentiable PyTree leaves. Contrast is
    the summed observer flux divided by the stellar flux.

    The sum merges knots within the common wavelength range. When a component
    is tabulated, the summed flux is integrated as one table on that union;
    otherwise each component keeps its own node form (contrast or flux).

    One planet has one atmosphere. Components built from the same
    ``Atmosphere`` record hand it to the sum, which holds it once, at
    ``atmosphere``; ``parts`` gives each component with it again. Components
    built from two records are refused.

    Attributes:
        components: Physical models describing the same ``K`` planets. An
            ExoJAX model here carries no atmosphere of its own.
        atmosphere: The record its ExoJAX components read, or None.
    """

    components: tuple[AbstractPhysicalModel, ...]
    atmosphere: eqx.Module | None

    def __init__(self, components, atmosphere=None):
        """Move the components' one atmosphere to the sum.

        Args:
            components: Physical models of the same planets. A sum among them
                is taken apart into its components.
            atmosphere: The record the components read, if they do not bring
                it themselves.

        Raises:
            ValueError: For no component, or for a second atmosphere.
        """
        if not components:
            raise ValueError("SumPhysicalModel needs at least one component")
        flat = []
        for component in components:
            if isinstance(component, SumPhysicalModel):
                flat.extend((c, component.atmosphere) for c in component.components)
            else:
                flat.append((component, None))
        held = []
        for component, shared in flat:
            own = getattr(component, "atmosphere", None)
            if own is not None:
                component = eqx.tree_at(lambda c: c.atmosphere, component, None)
            elif hasattr(component, "atmosphere"):
                own = shared
            if own is not None:
                if atmosphere is None:
                    atmosphere = own
                elif not _same_record(own, atmosphere):
                    raise ValueError(
                        "one planet has one atmosphere: build every component "
                        "from the same Atmosphere record"
                    )
            if atmosphere is not None and hasattr(component, "atmosphere"):
                component._check_atmosphere(atmosphere)
            held.append(component)
        self.components = tuple(held)
        self.atmosphere = atmosphere

    @property
    def parts(self) -> tuple[AbstractPhysicalModel, ...]:
        """The components, each with the sum's atmosphere."""
        return tuple(
            eqx.tree_at(
                lambda c: c.atmosphere,
                component,
                self.atmosphere,
                is_leaf=lambda x: x is None,
            )
            if self.atmosphere is not None and hasattr(component, "atmosphere")
            else component
            for component in self.components
        )

    def at_geometry(self, geometry: Geometry) -> "SumPhysicalModel":
        """Share one geometry among reflected and emitted components."""
        components = tuple(c.at_geometry(geometry) for c in self.components)
        atmosphere = self.atmosphere
        if atmosphere is not None:
            atmosphere = atmosphere.at_geometry(geometry)
        return SumPhysicalModel(components, atmosphere)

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
        low = max(grid.nm[0] for grid in grids)
        high = min(grid.nm[-1] for grid in grids)
        if low >= high or same_wavelength(low, high):
            raise ValueError("Use planet spectra with overlapping wavelength ranges")
        merged = grids[0].union(*grids[1:]).nm
        inside = ((merged >= low) | same_wavelength(merged, low)) & (
            (merged <= high) | same_wavelength(merged, high)
        )
        return Knots(merged[inside])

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

    def node_photon_flux_density(
        self,
        quadrature,
        resolution,
        time_d: Array,
        *,
        phase_angle_rad: Array,
        star_planet_distance_AU: Array,
        Rp_Rearth: Array,
        star,
        star_nodes: Array,
        dist_pc: Array,
    ) -> Array:
        """Summed node-effective flux; one table when any component declares knots.

        Args:
            quadrature: Band rule from ``optixstuff.spectral.Quadrature.build``.
            resolution: ``optixstuff.spectral.Resolution`` from
                ``scene.resolution(quadrature)``.
            time_d: Observation times in days from the scene epoch, shape ``(T,)``.
            phase_angle_rad: Phase angle [rad], shape ``(K, T)``.
            star_planet_distance_AU: Star-planet distance [AU], shape ``(K, T)``.
            Rp_Rearth: Planet radius [Earth radii], shape ``(K,)``.
            star: Host ``AbstractStar``.
            star_nodes: The host star's node-effective flux, shape ``(W, Q, T)``.
            dist_pc: Distance of the system from the observer [pc].

        Returns:
            Node-effective photon flux density, shape ``(W, Q, K, T)``.
        """
        arguments = dict(
            time_d=time_d,
            phase_angle_rad=phase_angle_rad,
            star_planet_distance_AU=star_planet_distance_AU,
            Rp_Rearth=Rp_Rearth,
            star=star,
            star_nodes=star_nodes,
            dist_pc=dist_pc,
        )
        if self._tabulated:
            return super().node_photon_flux_density(quadrature, resolution, **arguments)
        return sum(
            part.node_photon_flux_density(quadrature, resolution, **arguments)
            for part in self.parts
        )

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
        """Summed observer photon flux [ph/s/m^2/nm], shape ``(K, T)``.

        ``time_d`` is days from the scene epoch.
        """
        return sum(
            part._photon_flux_density(
                wavelength_nm,
                phase_angle_rad=phase_angle_rad,
                star_planet_distance_AU=star_planet_distance_AU,
                Rp_Rearth=Rp_Rearth,
                time_d=time_d,
                star=star,
                dist_pc=dist_pc,
            )
            for part in self.parts
        )

    def contrast(
        self,
        phase_angle_rad: Array,
        star_planet_distance_AU: Array,
        wavelength_nm: Array,
        Rp_Rearth: Array,
    ) -> Array:
        """Require the host star and epochs for the component fluxes.

        Args:
            phase_angle_rad: Phase angle [rad], shape ``(K, T)``; unused.
            star_planet_distance_AU: Star-planet distance [AU]; unused.
            wavelength_nm: Wavelength [nm]; unused.
            Rp_Rearth: Planet radius [Earth radii]; unused.

        Returns:
            Nothing; this method always raises ``ValueError``.
        """
        raise ValueError("Use contrast_at_time(..., time_d=..., star=...) for a sum")

    def contrast_at_time(
        self,
        phase_angle_rad: Array,
        star_planet_distance_AU: Array,
        wavelength_nm: Array,
        Rp_Rearth: Array,
        *,
        time_d: Array,
        star=None,
        dist_pc: Array | None = None,
    ) -> Array:
        """Summed photon flux over stellar flux, shape ``(K, T)``.

        ``time_d`` is days from the scene epoch.

        Args:
            phase_angle_rad: Star-planet-observer phase angle [rad], shape ``(K, T)``.
            star_planet_distance_AU: Star-planet distance [AU], shape ``(K, T)``.
            wavelength_nm: Scalar wavelength [nm].
            Rp_Rearth: Planet radius [Earth radii], shape ``(K,)``.
            time_d: Observation times in days from the scene epoch, shape ``(T,)``.
            star: Host ``AbstractStar``; required.
            dist_pc: Distance of the system from the observer [pc].

        Returns:
            Contrast (planet-to-star flux ratio), shape ``(K, T)``.
        """
        if star is None:
            raise ValueError("SumPhysicalModel needs the host star")
        flux = self._photon_flux_density(
            wavelength_nm,
            phase_angle_rad=phase_angle_rad,
            star_planet_distance_AU=star_planet_distance_AU,
            Rp_Rearth=Rp_Rearth,
            time_d=time_d,
            star=star,
            dist_pc=dist_pc,
        )
        return flux / star.photon_flux_density(wavelength_nm, time_d, dist_pc=dist_pc)
