"""Exact reflected light of a rotating sphere with two Lambertian hemispheres."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import Rearth2AU
from hwoutils.leaves import as_float_leaf, is_concrete
from jax import Array
from orbix.system import from_axis_angle, rotate

from ..geometry import Geometry
from .base import AbstractPhysicalModel
from .lambertian import lambert_phase


def _angle(left, right):
    """Cosine, sine and angle of unit vectors, including parallel pairs."""
    cosine = jnp.sum(left * right, axis=-1)
    x, y, z = jnp.moveaxis(jnp.cross(left, right), -1, 0)
    sine = jnp.hypot(jnp.hypot(x, y), z)
    return cosine, sine, jnp.arctan2(sine, cosine)


class _GrayContrast(AbstractPhysicalModel):
    """Disk integral shared by all wavelengths at the requested times."""

    values: Array

    def contrast(
        self, phase_angle_rad, star_planet_distance_AU, wavelength_nm, Rp_Rearth
    ):
        """Return the prepared (planet, time) ratios."""
        return self.values


class TwoTonePhysicalModel(AbstractPhysicalModel):
    """Two gray hemispheres with their boundary fixed in the spinning body.

    All fields are vectors of length K. Ag_north and Ag_south are the
    geometric albedos a uniform sphere of each material would have. The
    north patch is centered at latitude 45 degrees on the prime meridian,
    so both rotation and the substellar latitude modulate its light.

    In the fixed Jacobi frame, azimuth runs from f toward g. Tilt the
    orbit normal by obliquity toward that azimuth. The meridian at zero
    longitude points along the tilted f axis after this azimuth rotation.
    Longitude increases by the right-hand rule about the spin axis from
    longitude_rad at the scene epoch, one turn per period_s seconds.
    """

    Ag_north: Array = eqx.field(converter=as_float_leaf)
    Ag_south: Array = eqx.field(converter=as_float_leaf)
    period_s: Array = eqx.field(converter=as_float_leaf)
    obliquity_rad: Array = eqx.field(converter=as_float_leaf)
    azimuth_rad: Array = eqx.field(converter=as_float_leaf)
    longitude_rad: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Require one spin and pair of albedos per planet."""
        fields = (
            self.Ag_north,
            self.Ag_south,
            self.obliquity_rad,
            self.azimuth_rad,
            self.longitude_rad,
        )
        if self.period_s.ndim != 1 or any(
            x.shape != self.period_s.shape for x in fields
        ):
            raise ValueError("Use matching planet vectors for albedos and spin")
        if is_concrete(self.period_s):
            period = np.asarray(self.period_s)
            if not np.all(np.isfinite(period) & (period > 0)):
                raise ValueError("period_s must be finite and positive")

    def at_geometry(self, geometry: Geometry) -> AbstractPhysicalModel:
        """Integrate the illuminated, visible part of each patch once.

        For star, observer and patch normals s, o, m the common hemisphere
        intersection has area A = 2 pi minus the three pair angles. On
        the unit sphere the Laplacian of F = (n.s)(n.o) is 2 s.o - 6 F.
        Integrating over the region leaves a boundary term on each great
        circle. Together they give 3 integral(F) = A s.o plus the cyclic
        sum of (m.o) sin(angle(m,s)). Divide by the full disk's 2 pi / 3.
        """
        if self.period_s.shape != geometry.present.shape:
            raise ValueError("Supply one spin per planet slot")
        longitude = self.longitude_rad[:, None] + 2 * jnp.pi * (
            geometry.time_s / self.period_s[:, None]
        )
        pole = jnp.stack(
            (jnp.cos(longitude), jnp.sin(longitude), jnp.ones_like(longitude)), axis=-1
        ) / jnp.sqrt(2.0)
        tilt = from_axis_angle([0.0, 1.0, 0.0], self.obliquity_rad)
        turn = from_axis_angle([0.0, 0.0, 1.0], self.azimuth_rad)
        pole = rotate(turn[:, None], rotate(tilt[:, None], pole))
        pole = rotate(geometry.orbit_quat[:, None], pole)

        a, sin_a, alpha = _angle(pole, geometry.star_direction)
        b, sin_b, beta = _angle(pole, geometry.observer_direction)
        phase = geometry.phase_angle_rad()
        area = 2 * jnp.pi - (phase + alpha + beta)
        north = (area * jnp.cos(phase) + jnp.sin(phase) + b * sin_a + a * sin_b) / (
            2 * jnp.pi
        )
        whole = lambert_phase(phase)
        # Roundoff at a vanishing crescent cannot light a dark hemisphere.
        north = jnp.clip(north, 0, whole)
        light = (
            self.Ag_south[:, None] * whole
            + (self.Ag_north - self.Ag_south)[:, None] * north
        )
        size = (
            geometry.Rp_Rearth[:, None] * Rearth2AU / geometry.star_planet_distance_AU
        )
        return _GrayContrast(light * size**2)

    def contrast(
        self, phase_angle_rad, star_planet_distance_AU, wavelength_nm, Rp_Rearth
    ):
        """Refuse a phase-only read because it loses the substellar longitude."""
        raise ValueError("Use Scene or at_geometry for a rotating surface")
