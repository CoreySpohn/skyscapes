"""Planet illumination and viewing geometry in the fixed sky frame."""

from dataclasses import replace

import equinox as eqx
import jax.numpy as jnp
from hwoutils.constants import d2s
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import like, require_float64
from jax import Array
from orbix.system import (
    distance_AU,
    from_axis_angle,
    offset_arcsec,
    phase_angle_rad,
    rotate,
)


class Geometry(eqx.Module):
    """Illumination and viewing geometry in scene planet order.

    The right-handed axes are east, north, away. Directions point *from*
    the planet. The distant observer is on -z at the system distance
    dist_pc. Projecting minus star_direction times the separation gives
    the east, north displacement used for offset_arcsec. Both velocities
    are barycentric, positive receding, without systemic motion. The star
    is a point illuminator. All states share one time, so light travel
    delays, which can shift the phase of a fast rotator, are omitted.

    For K planets and T times, star directions are (K,T,3), offsets (K,T,2),
    distances, phases and planet velocities (K,T). The observer direction
    (3,), star velocity (T,) and clock (T,) are shared. The clock retains
    the original days from the scene epoch for interpolation of spectra.
    The phase is the star-planet-observer angle, zero at full phase. It is taken
    from the original displacement: normalizing that first can change the last
    bit, and acos loses narrow crescents.
    Radii, masses and presence are (K,). Nonpositive or missing masses
    appear as NaN here and count as zero in the orbital solve. Ignore finite
    fills where present is false. The rows of epoch_axes (K,3,3) are the
    Jacobi mean-longitude direction at the scene epoch, the direction a
    quarter turn ahead and the orbit normal, in sky coordinates.
    """

    star_direction: Array
    observer_direction: Array
    star_planet_distance_AU: Array
    dist_pc: Array
    offset_arcsec: Array
    planet_rv_m_per_s: Array
    star_rv_m_per_s: Array
    epoch_axes: Array
    Rp_Rearth: Array
    mass_Msun: Array
    present: Array
    time_d: Array = eqx.field(converter=as_float_leaf)
    phase_rad: Array

    @classmethod
    def at_phase(
        cls,
        phase_rad: Array,
        star_planet_distance_AU: Array,
        Rp_Rearth: Array,
        *,
        dist_pc: Array = 10.0,
        mass_Msun: Array = jnp.nan,
        time_d: Array | None = None,
    ) -> "Geometry":
        """Geometry of planets at given phases, to read a model without orbits.

        The star lies east of the observer's line as seen from each planet, and nothing
        moves. A Scene is the way to a planet on an orbit.

        Args:
            phase_rad: Star-planet-observer phase angles [rad], shape (K, T).
            star_planet_distance_AU: Distances from the star [AU], of a shape that fits.
            Rp_Rearth: Radii [Earth radii], shape (K,) or one number.
            dist_pc: Distance of the observer [pc].
            mass_Msun: Masses [solar masses], shape (K,) or one number; NaN if unknown.
            time_d: Times [days], shape (T,), zero by default.

        Returns:
            The record.
        """
        phase = as_float_leaf(phase_rad)
        if phase.ndim != 2:
            raise ValueError(
                f"phase_rad has the shape {phase.shape}: give (planets, times), so "
                "[[1.2]] for one planet at one time"
            )
        planets, times = phase.shape
        distance, dist, radius, mass = (
            like(x, phase)
            for x in (star_planet_distance_AU, dist_pc, Rp_Rearth, mass_Msun)
        )
        distance = jnp.broadcast_to(distance, phase.shape)
        zero = jnp.zeros_like(phase)
        east = -jnp.sin(phase) * distance / dist
        return cls(
            star_direction=jnp.stack([jnp.sin(phase), zero, -jnp.cos(phase)], -1),
            observer_direction=like([0, 0, -1], phase),
            star_planet_distance_AU=distance,
            dist_pc=dist,
            offset_arcsec=jnp.stack([east, zero], -1),
            planet_rv_m_per_s=zero,
            star_rv_m_per_s=zero[:1].reshape(-1),
            epoch_axes=jnp.broadcast_to(jnp.eye(3, dtype=phase.dtype), (planets, 3, 3)),
            Rp_Rearth=jnp.broadcast_to(radius, (planets,)),
            mass_Msun=jnp.broadcast_to(mass, (planets,)),
            present=jnp.ones(planets, bool),
            time_d=jnp.zeros(times, phase.dtype) if time_d is None else time_d,
            phase_rad=phase,
        )

    def body_direction(
        self,
        direction: Array,
        *,
        period_s: Array,
        obliquity_rad: Array,
        azimuth_rad: Array,
        longitude_rad: Array,
    ) -> Array:
        """Express a sky direction in the rotating planet frame, shape (K,T,3).

        Supply star_direction or observer_direction and one value per planet
        for each spin parameter. Tilt the orbit normal by obliquity_rad
        toward azimuth_rad, measured in the direction of orbital motion
        from the mean longitude at the scene epoch. A fit that changes
        that longitude or the orbital plane turns the spin axis with it.
        Quoting the same orbit at another element epoch leaves it fixed.

        For Earth use 23.4 degrees of tilt (in radians). At the June
        solstice the north pole leans toward the Sun, so its azimuth is
        the true anomaly of that solstice from periastron plus pi, minus
        the mean anomaly at the scene epoch.

        At zero longitude the prime meridian points along the tilted
        azimuth direction. It starts at longitude_rad at the scene epoch
        and advances by the right-hand rule about the pole. The sidereal
        rotation period is period_s in seconds (about 86164 for Earth).
        """
        sky = jnp.broadcast_to(direction, self.star_direction.shape)
        orbit = jnp.einsum("kij,ktj->kti", self.epoch_axes, sky)
        longitude = longitude_rad[:, None] + 2 * jnp.pi * (
            self.time_d * d2s / period_s[:, None]
        )
        turn = from_axis_angle([0.0, 0.0, 1.0], -azimuth_rad)
        tilt = from_axis_angle([0.0, 1.0, 0.0], -obliquity_rad)
        spin = from_axis_angle([0.0, 0.0, 1.0], -longitude)
        return rotate(spin, rotate(tilt[:, None], rotate(turn[:, None], orbit)))

    def _group(self, slots):
        """Slice planet fields together, sharing the clock and observer."""
        return replace(
            self,
            star_direction=self.star_direction[slots],
            star_planet_distance_AU=self.star_planet_distance_AU[slots],
            offset_arcsec=self.offset_arcsec[slots],
            planet_rv_m_per_s=self.planet_rv_m_per_s[slots],
            epoch_axes=self.epoch_axes[slots],
            Rp_Rearth=self.Rp_Rearth[slots],
            mass_Msun=self.mass_Msun[slots],
            present=self.present[slots],
            phase_rad=self.phase_rad[slots],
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
    dynamics = scene._masked_dynamics()
    orbit = dynamics.orbits
    # Orbix's first axis follows mean longitude at the elements' epoch.
    # Turn it back to the scene epoch, even on circular or face-on orbits.
    angle = -orbit.n_rad_per_d * orbit.epoch_d
    back = from_axis_angle([0.0, 0.0, 1.0], angle)
    axes = rotate(back[:, None], jnp.eye(3, dtype=distance.dtype))
    mass = scene.planet_mass_Msun
    return Geometry(
        star_direction=star,
        observer_direction=like([0, 0, -1], distance),
        star_planet_distance_AU=distance,
        dist_pc=eph.dist_pc,
        offset_arcsec=offsets,
        planet_rv_m_per_s=eph.radial_velocity_m_per_s(indices),
        star_rv_m_per_s=eph.radial_velocity_m_per_s(0),
        epoch_axes=rotate(orbit.quat[:, None], axes)[indices - 1],
        Rp_Rearth=jnp.where(mask, radius, 0),
        mass_Msun=jnp.where(mask, jnp.where(mass > 0, mass, jnp.nan), 0),
        present=mask,
        time_d=time_d,
        phase_rad=phase,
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
