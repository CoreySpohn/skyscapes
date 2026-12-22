"""Planet illumination and viewing geometry in the fixed sky frame."""

from dataclasses import replace

import equinox as eqx
import jax.numpy as jnp
from hwoutils.constants import d2s
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import like, require_float64
from jax import Array
from orbix.system import distance_AU, offset_arcsec, phase_angle_rad


class Geometry(eqx.Module):
    """One scene's planets in photometric order, independent of wavelength.

    The right-handed axes are east, north, away. Directions point *from*
    the planet. The distant observer is on -z at the system distance
    dist_pc. Projecting minus star_direction times the separation gives
    the east, north displacement used for offset_arcsec. Both velocities
    are barycentric, positive receding, without systemic motion.

    For K planets and T times, star directions are (K,T,3), offsets (K,T,2),
    distances, phases and planet velocities (K,T). The observer direction
    (3,), star velocity (T,) and clock (T,) are shared. The clock retains
    the original days for exact interpolation of spectra. Radii, masses
    and presence are (K,). Ignore the finite fills where present is false.
    orbit_quat (K,4) rotates fixed Jacobi axes f, g, normal to the sky
    using orbix's scalar-first convention. It carries no planetary spin.
    """

    star_direction: Array
    observer_direction: Array
    star_planet_distance_AU: Array
    dist_pc: Array
    offset_arcsec: Array
    planet_rv_m_per_s: Array
    star_rv_m_per_s: Array
    orbit_quat: Array
    Rp_Rearth: Array
    mass_Msun: Array
    present: Array
    time_d: Array = eqx.field(converter=as_float_leaf)
    _phase_rad: Array

    @property
    def time_s(self) -> Array:
        """Seconds from the scene epoch."""
        return self.time_d * d2s

    def phase_angle_rad(self) -> Array:
        """Star-planet-observer angle, zero at full phase.

        Keep the angle of the original displacement. Normalizing it first
        can change the last bit, and acos loses narrow crescents.
        """
        return self._phase_rad

    def _group(self, slots):
        """Slice planet fields together, sharing the clock and observer."""
        return replace(
            self,
            star_direction=self.star_direction[slots],
            star_planet_distance_AU=self.star_planet_distance_AU[slots],
            offset_arcsec=self.offset_arcsec[slots],
            planet_rv_m_per_s=self.planet_rv_m_per_s[slots],
            orbit_quat=self.orbit_quat[slots],
            Rp_Rearth=self.Rp_Rearth[slots],
            mass_Msun=self.mass_Msun[slots],
            present=self.present[slots],
            _phase_rad=self._phase_rad[slots],
        )


@eqx.filter_jit
def _observables(ephemeris, indices):
    """Use one star-relative displacement for angles, distance and direction."""
    position = ephemeris.position_AU
    relative = jnp.take(position, indices, axis=0) - position[0]
    distance = distance_AU(relative)
    phase = phase_angle_rad(relative)
    east, north = offset_arcsec(relative, ephemeris.dist_pc)
    # A vectorized atan2(0, negative) can miss pi at exact new phase.
    new_phase = (east == 0) & (north == 0) & (phase > jnp.pi / 2)
    phase = jnp.where(new_phase, like(jnp.pi, phase), phase)
    return (
        distance,
        phase,
        jnp.stack((east, north), axis=-1),
        -relative / distance[..., None],
    )


def _from_ephemeris(scene, time_d, eph):
    """Attach scene-order physical properties to the already solved states."""
    indices = eph.scene_planet_indices
    distance, phase, offsets, star = _observables(eph, indices)
    mask = scene.valid
    radius = (
        jnp.concatenate([planet.Rp_Rearth for planet in scene.planets])
        if scene.planets
        else jnp.empty(0, dtype=distance.dtype)
    )
    quat = scene.dynamics.orbits.quat[indices - 1]
    return Geometry(
        star_direction=star,
        observer_direction=like([0, 0, -1], distance),
        star_planet_distance_AU=distance,
        dist_pc=eph.dist_pc,
        offset_arcsec=offsets,
        planet_rv_m_per_s=eph.radial_velocity_m_per_s(indices),
        star_rv_m_per_s=eph.radial_velocity_m_per_s(0),
        orbit_quat=jnp.where(mask[:, None], quat, like([1, 0, 0, 0], quat)),
        Rp_Rearth=jnp.where(mask, radius, 0),
        mass_Msun=jnp.where(mask, scene.planet_mass_Msun, 0),
        present=mask,
        time_d=time_d,
        _phase_rad=phase,
    )


def planet_geometry(scene, time_s: Array) -> Geometry:
    """Solve one scene at seconds from its epoch, keeping a time axis.

    Supply one instant or a vector of times. Map over systems with vmap.
    """
    require_float64("Planet geometry", scene, time_s)
    if scene.batch_shape or jnp.ndim(time_s) > 1:
        raise ValueError("Map planet_geometry over systems or time vectors")
    time_d = jnp.atleast_1d(time_s) / d2s
    return scene._geometry(time_d)
