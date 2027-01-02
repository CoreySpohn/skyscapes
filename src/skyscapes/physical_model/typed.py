"""Many planets of a few kinds, whose spectra were computed beforehand."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import ClassVar

import equinox as eqx
import interpax
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import Rearth2AU
from hwoutils.leaves import as_float_leaf, is_concrete, require_increasing
from jaxtyping import Array
from optixstuff.spectral import Knots, as_knots

from .._tables import checked_wavelength
from ..geometry import Geometry
from .base import AbstractPhysicalModel
from .lambertian import lambert_phase, reflected_contrast


class TypedPhysicalModel(AbstractPhysicalModel):
    """Reflected light of planets that each are of one of a few kinds.

    Every kind has one table of albedo against phase angle and wavelength. The albedo is
    the contrast over that of a planet with a geometric albedo of one that is lit as a
    matte ball is, ``lambert_phase(phase) * (Rp / r) ** 2``. At full phase it is the
    geometric albedo. It changes slowly with the phase angle, and the distance and the
    radius are those of every planet at every date.

    Attributes:
        type_index: Kind of every planet, a row of ``albedo``, shape ``(K,)``.
        knots: Wavelengths of the table [nm], static.
        albedo: Shape ``(kinds, phases, wavelengths)``. Between two wavelengths it is a
            straight line, and between phase angles a cubic that makes no new extremes.
        phase_angle_deg: Phase angles of the table [deg]. The first and the last one
            hold beyond their ends, so one angle makes every kind a matte ball.
        lights: Reflected light alone.
    """

    type_index: Array = eqx.field(converter=jnp.asarray)
    knots: Knots = eqx.field(static=True, converter=as_knots)
    albedo: Array = eqx.field(converter=as_float_leaf)
    phase_angle_deg: Array = eqx.field(
        default=(0.0,), converter=lambda x: as_float_leaf(jnp.asarray(x, float))
    )
    lights: ClassVar[tuple[str, ...]] = ("reflected",)

    def __check_init__(self):
        """Require a table that fits its axes, and kinds that are in it."""
        want = self.phase_angle_deg.size, len(self.knots)
        if self.albedo.ndim < 3 or self.albedo.shape[-2:] != want:
            raise ValueError(
                "albedo has the shape (kinds, phases, wavelengths), here "
                f"(.., {want[0]}, {want[1]}), and not {self.albedo.shape}"
            )
        if self.phase_angle_deg.size > 1:
            require_increasing("phase_angle_deg", self.phase_angle_deg)
        if not jnp.issubdtype(self.type_index.dtype, jnp.integer):
            raise ValueError("type_index holds whole numbers, rows of albedo")
        if is_concrete(self.type_index):
            index, kinds = np.asarray(self.type_index), self.albedo.shape[-3]
            if np.any((index < 0) | (index >= kinds)):
                raise ValueError(f"type_index names a kind beyond {kinds}")

    @classmethod
    def from_physical_models(
        cls,
        type_index: Array,
        models: Sequence[AbstractPhysicalModel],
        phase_angle_deg: Array,
    ) -> TypedPhysicalModel:
        """Read one model of each kind once, and keep its albedos.

        Args:
            type_index: Kind of every planet, a place in ``models``.
            models: Models of one planet each, on the same wavelengths. An atmosphere
                has to state its gravity, because there is no planet here to take it
                from.
            phase_angle_deg: Phase angles to keep [deg], rising and below 180, where
                nothing is lit. Steps of 3 deg keep a planet with air to 0.1 percent.

        Returns:
            The planets.

        Raises:
            ValueError: If the models have different wavelengths.
        """
        knots = models[0].knots
        if any(model.knots != knots for model in models):
            raise ValueError("every kind needs the same wavelengths")
        angle = jnp.deg2rad(jnp.asarray(phase_angle_deg, float))[None]
        # A planet whose radius is its distance from the star.
        view = Geometry.at_phase(angle, 1.0, 1.0 / Rearth2AU)
        seen = [model.reflected_contrast(knots.nm, view)[0] for model in models]
        albedo = jnp.stack(seen) / lambert_phase(angle[0])[:, None]
        return cls(type_index, knots, albedo, phase_angle_deg)

    def _read(self, wavelength_nm, geometry, lights):
        """Lambert's law at every date, with the albedo of the kind at the phase."""
        wave = checked_wavelength(wavelength_nm, self.knots, type(self).__name__)
        dtype = jnp.result_type(wave, self.albedo)
        points = self.knots.array(dtype)
        low = jnp.searchsorted(points, wave, side="right") - 1
        low = jnp.clip(low, 0, len(points) - 2)
        part = (wave - points[low]) / (points[low + 1] - points[low])
        at_wave = self.albedo[..., low] * (1 - part) + self.albedo[..., low + 1] * part
        kind = at_wave[self.type_index]  # (K, phases, W)
        phase = jnp.rad2deg(geometry.phase_rad)
        if self.phase_angle_deg.size == 1:
            albedo = jnp.broadcast_to(kind, (*phase.shape, len(wave)))
        else:
            angles = self.phase_angle_deg
            read = partial(interpax.interp1d, x=angles, method="monotonic")
            at = jnp.clip(phase, angles[0], angles[-1])
            albedo = jax.vmap(lambda table, x: read(x, f=table))(kind, at)
        contrast = reflected_contrast(
            geometry.phase_rad,
            geometry.star_planet_distance_AU,
            jnp.moveaxis(albedo, -1, 0),
            geometry.Rp_Rearth[:, None],
        )
        return contrast, None
