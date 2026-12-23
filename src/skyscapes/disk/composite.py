"""Sum of scattered-light components on a caller's sky grid."""

from dataclasses import replace

import equinox as eqx
import numpy as np
from hwoutils.leaves import as_float_leaf
from jax.tree_util import GetAttrKey, SequenceKey
from jaxtyping import Array
from optixstuff.spectral import spectral_breaks

from .base import AbstractDisk


class CompositeDisk(AbstractDisk):
    """Sum radiance from components that may have different native grids.

    Each component applies its own ``flux_scale``; the composite's scales the sum.

    Attributes:
        components: Disks whose radiances are summed; at least one.
        flux_scale: Dimensionless scalar factor on the summed radiance, default one.
    """

    components: tuple[AbstractDisk, ...]
    flux_scale: Array = eqx.field(default=1.0, converter=as_float_leaf, kw_only=True)

    def spectral_breaks_nm(self) -> np.ndarray:
        """Union of all component spectral breaks [nm].

        Returns:
            1-D array of the union of the component wavelength breaks [nm].
        """
        return spectral_breaks(*self.components)

    def calibration_bands(self) -> tuple:
        """Calibration bands of all components, each distinct band once.

        Returns:
            The union of the component calibration bands, in component order.
        """
        return tuple(
            dict.fromkeys(b for c in self.components for b in c.calibration_bands())
        )

    def linear_coefficients(self) -> tuple:
        """Every component's linear coefficients, in component order.

        The composite's own ``flux_scale`` multiplies the sum and is excluded.

        Returns:
            Key paths prefixed by ``GetAttrKey("components")`` and the index.
        """
        return tuple(
            (GetAttrKey("components"), SequenceKey(i), *path)
            for i, component in enumerate(self.components)
            for path in component.linear_coefficients()
        )

    def calibrated_against(self, *, star, weight_star, dist_pc):
        """Calibrate every component against the scene's full star.

        Args:
            star: Star the disk is rendered against (a node star).
            weight_star: The scene's own full star, weighting a chromatic band.
            dist_pc: Distance of the system from the observer [pc].

        Returns:
            The composite with each component's level fixed as a density level.
        """
        return replace(
            self,
            components=tuple(
                c.calibrated_against(
                    star=star, weight_star=weight_star, dist_pc=dist_pc
                )
                for c in self.components
            ),
        )

    def __check_init__(self):
        """Validate the declared disk inputs."""
        if not self.components:
            raise ValueError("CompositeDisk requires at least one component.")

    def light_on_lattice(
        self, wavelength_nm, time_d, lattice, cells, pointing, **scene
    ):
        """Put each component's light on the lattice in its own way, and add them.

        See :meth:`AbstractDisk.light_on_lattice`.
        """
        return self.flux_scale * sum(
            c.light_on_lattice(wavelength_nm, time_d, lattice, cells, pointing, **scene)
            for c in self.components
        )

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
    ):
        """Sum component photon radiance in photons/s/m^2/nm/sr.

        Every component is read at the same orientation.
        """
        return sum(
            c.photon_radiance_at(
                wavelength_nm,
                time_d,
                east_arcsec,
                north_arcsec,
                star=star,
                dist_pc=dist_pc,
                inclination_deg=inclination_deg,
                position_angle_deg=position_angle_deg,
            )
            for c in self.components
        )
