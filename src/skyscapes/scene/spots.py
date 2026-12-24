"""Spots of a star: records of where they are, and the law by which they come and go.

:class:`StarSpots` is a record of spots at some dates, imported or drawn.
:class:`SpotLaw` states how strong, how fast and how lasting the spots of a star are,
and gives what its light and its velocity show of them together.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import d2s, deg2rad, two_pi
from hwoutils.leaves import as_float_leaf, is_concrete, optional
from hwoutils.precision import like, require_float64
from hwoutils.random import poisson
from jaxtyping import Array
from priorities import Process, correlation

# tol: algorithm, waves around the star. For spots on the equator, five leave out 0.2
# percent of the variance of the velocity.
_WAVES = 5
_LIVES = 12.0  # tol: algorithm, lives before the first date at which draws begin


class StarSpots(eqx.Module):
    """Recorded spot geometry and component temperatures.

    For an imported star ``times_d`` stores days from the first stellar sample. When it
    has a ``sample_origin``, its ``days`` give the first sample
    relative to the owning scene's epoch. Geometry arrays have shape
    ``(n_times, n_spots)``.
    ``area_m2`` is the total spot area, including the umbra; ``area_ratio`` is total
    spot area divided by umbra area, as used by ExoVista. Imported longitudes
    and latitudes retain the source's stellar coordinate convention.

    :meth:`SpotLaw.draw` makes records too. Their dates count from the epoch of the
    scene, and their longitudes from the meridian that faces the observer, so that they
    grow as the star turns.

    These are sampled source records, not an evolution or rendering
    model. In particular, loading them does not add asymmetric stellar
    leakage to a diameter-only coronagraph map. Temperatures may be
    unknown in files that omit the corresponding header cards.

    Attributes:
        times_d: Sample times, days from the first stellar sample, shape ``(n_times,)``.
        latitude_deg: Spot latitudes [deg], shape ``(n_times, n_spots)``.
        longitude_deg: Spot longitudes [deg], shape ``(n_times, n_spots)``.
        area_m2: Total spot area including the umbra [m^2], shape
            ``(n_times, n_spots)``.
        area_ratio: Total spot area divided by umbra area, dimensionless, shape
            ``(n_times, n_spots)``.
        umbra_temperature_K: Umbra temperature [K], or None when unknown.
        penumbra_temperature_K: Penumbra temperature [K], or None when unknown.
    """

    times_d: Array = eqx.field(converter=as_float_leaf)
    latitude_deg: Array = eqx.field(converter=as_float_leaf)
    longitude_deg: Array = eqx.field(converter=as_float_leaf)
    area_m2: Array = eqx.field(converter=as_float_leaf)
    area_ratio: Array = eqx.field(converter=as_float_leaf)
    umbra_temperature_K: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf)
    )
    penumbra_temperature_K: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf)
    )


class SpotLaw(eqx.Module):
    """How spots come and go on a star that turns.

    Spots appear at random dates and longitudes, on a few circles of latitude, and fade
    as ``exp(-t / life_d)``. A small spot that covers the share ``a`` of the disk and
    stands at the angle ``theta`` from its middle, with ``mu = cos(theta)``, takes the
    light ``a mu (darkness - faculae (1 - mu))``: that of the dark spot, less what the
    bright regions around it add towards the limb. The surface there moves along the
    line of sight as the star turns, so the line of the star moves by the light that is
    missing times that speed. Less gas rises there, which moves the line too::

        light lost  F = (darkness - faculae) M1 + faculae M2
        velocity      = R * slope of ((darkness - faculae) M2 / 2 + faculae M3 / 3)
                        + convection_m_per_s * M2

    with the radius ``R`` of the star, and ``Mn`` the sum of ``a mu**n`` over the spots
    that we see. The slope is that from the turning alone: spots that grow or fade shift
    nothing by it. Light and velocity are read from the same spots, and yet the velocity
    is no function of the light: the known product of F and its slope (Aigrain et al.
    2012, MNRAS 419, 3147) is exact for one dark spot only.

    **The waves.** Over a turn, each ``Mn`` is a sum of a few waves around the star,
    whose shares follow from the tilt of the axis and the latitudes. The strengths of
    the waves are random and forget in the life of a spot. They are a
    ``priorities.Process`` (:attr:`process`), and light and velocity are linear in them:
    :meth:`light` and :meth:`velocity_m_per_s` give what each strength does at some
    dates, and :meth:`covariance` what it makes data have in common.

    **What it leaves out.** The disk is as bright at its limb as in its middle, spots
    appear at full size, and all latitudes turn at one rate. A dark spot also hides
    light of the mean color of the star, which is two thirds of the speed of the rising
    gas times F and a few percent of the last term. For a planet that 30 velocities
    find, a darkening of 0.6, spots all over 30 degrees or spots that grow in 5 days
    change the real error over the quoted one by 13 percent at most.

    **Bright regions must not be left out in silence.** On a star like the Sun they give
    back about as much light as the spots take. With ``faculae`` at zero there, a fit
    that reads the brightness quotes an error 1.3 to 1.8 times too small.

    **What can be free.** Data see ``strength`` only times ``darkness``, ``faculae`` and
    ``convection_m_per_s``. So of these four, one has to be held. Where the rising gas
    leads, as on the Sun, velocities alone tell nothing of ``darkness`` and
    ``faculae``: hold both. With a series of the brightness in three runs of nights each
    is known to a fifth.

    Attributes:
        strength: Root of the mean sum of squares of the shares of the disk that spots
            cover. One spot of 0.1 percent that is always there has 0.001, and so have
            100 spots of 0.01 percent.
        rotation_d: Period of the rotation of the star [d].
        life_d: Time in which a spot fades to 1 / e [d].
        darkness: Share of its light that the surface loses under a spot, 1 for a black
            one, in the band of the velocities.
        convection_m_per_s: Velocity that the line gains for each share of the disk that
            spots cover in its middle [m/s], zero for none. Gas that rises towards us
            makes the line blue, and in a spot and in the bright region around it less
            gas rises. So it is the speed that is missing there, times the size of that
            region over the size of the spot. On the Sun this does more than rotation.
        faculae: Light that the bright regions around a spot add at the limb, over that
            of a part of the surface as large as the spot: their contrast at the limb,
            times their size over the size of the spot. Towards the middle of the disk
            they fade as ``1 - mu``. Zero for none.
        inclination_deg: Angle between the axis and the line of sight [deg], 90 for a
            star seen from its equator.
        latitude_deg: Latitudes on which spots appear with equal chance [deg], one or
            several. For belts, take a few places in them.
    """

    strength: Array = eqx.field(converter=as_float_leaf)
    rotation_d: Array = eqx.field(converter=as_float_leaf)
    life_d: Array = eqx.field(converter=as_float_leaf)
    darkness: Array = eqx.field(converter=as_float_leaf, kw_only=True)
    convection_m_per_s: Array = eqx.field(converter=as_float_leaf, kw_only=True)
    faculae: Array = eqx.field(default=0.0, converter=as_float_leaf, kw_only=True)
    inclination_deg: Array = eqx.field(
        default=90.0, converter=as_float_leaf, kw_only=True
    )
    latitude_deg: Array = eqx.field(
        default=(-15.0, 15.0),
        converter=lambda x: jnp.atleast_1d(as_float_leaf(x)),
        kw_only=True,
    )

    def __check_init__(self):
        """Refuse a law that no star can have, where its numbers are known."""
        for name, low, high in (
            ("strength", 0.0, 1.0),
            ("rotation_d", None, np.inf),
            ("life_d", None, np.inf),
            ("darkness", 0.0, 1.0),
            ("faculae", 0.0, np.inf),
            ("latitude_deg", -90.0, 90.0),
        ):
            value = getattr(self, name)
            if not is_concrete(value):
                continue
            value = np.asarray(value)
            above = value > 0 if low is None else value >= low
            if not np.all(above & (value <= high)):
                raise ValueError(f"{name} of a law of spots cannot be {value}")

    @property
    def process(self) -> Process:
        """The strengths of the waves, for each latitude the even one, then pairs.

        Their stationary scatter and their memory. It needs 64-bit values.
        """
        require_float64("the strengths of the spots", self.strength)
        belts = self.latitude_deg.size
        waves = [f"{s}{k}" for k in range(1, _WAVES + 1) for s in ("cos", "sin")]
        names = [f"{i}:{w}" for i in range(belts) for w in ("even", *waves)]
        pair = self.strength / jnp.sqrt(2.0 * belts)
        sigma = jnp.full((belts, 2 * _WAVES + 1), pair)
        sigma = sigma.at[:, 0].multiply(jnp.sqrt(2.0)).ravel()
        return Process(names, sigma, jnp.full_like(sigma, self.life_d * d2s))

    def _shares(self) -> tuple[Array, Array, Array]:
        """Shares of the waves in the cosine of a spot, its square and its cube.

        They are the Fourier coefficients over a turn of a spot of size one, which is
        seen where its cosine is positive.

        Returns:
            Three arrays ``(B, 1 + _WAVES)``.
        """
        latitude, tilt = self.latitude_deg * deg2rad, self.inclination_deg * deg2rad
        # Over a turn, the cosine of a spot is mean + swing * cos(longitude).
        mean = (jnp.cos(tilt) * jnp.sin(latitude))[:, None]
        swing = (jnp.sin(tilt) * jnp.cos(latitude))[:, None]
        rises = jnp.abs(mean) < swing
        below = (swing - mean) * (swing + mean)
        height = jnp.sqrt(jnp.where(rises, below, jnp.ones_like(below)))
        always = jnp.pi * like(mean > 0, mean)
        # Half of the turn during which it is seen.
        half = jnp.where(rises, jnp.arctan2(height, -mean), always)
        order = like(np.arange(1.0, _WAVES + 4), mean)
        power = jnp.concatenate((half, jnp.sin(order * half) / order), axis=-1)
        weight = like(np.array([1.0] + [2.0] * _WAVES) / np.pi, mean)
        out = []
        for _ in range(3):
            # A cosine moves half of each wave one up and half of it one down.
            down = jnp.concatenate((power[:, 1:2], power[:, :-2]), axis=-1)
            power = mean * power[:, :-1] + 0.5 * swing * (down + power[:, 1:])
            out.append(weight * power[:, : _WAVES + 1])
        return tuple(out)

    def _waves(self, time_d: Array, shares: Array, slope: bool = False) -> Array:
        """Return what each strength does at some dates, ``(T, M)``.

        Args:
            time_d: Dates [d], ``(T,)``.
            shares: Shares of the waves, ``(B, 1 + _WAVES)``.
            slope: Whether to return the slope from the turning of the star, per second.
        """
        order = like(np.arange(1.0, _WAVES + 1), self.rotation_d)
        rate = order * two_pi / self.rotation_d
        phase = jnp.asarray(time_d)[:, None] * rate
        even = jnp.ones_like(phase[:, :1])
        cosine, sine = jnp.cos(phase), -jnp.sin(phase)
        if slope:
            rate = rate / d2s
            even, cosine, sine = 0 * even, rate * sine, -rate * cosine
        turning = jnp.stack((cosine, sine), axis=-1).reshape(len(phase), 2 * _WAVES)
        waves = jnp.concatenate((even, turning), axis=-1)
        shares = jnp.repeat(shares, np.array([1] + [2] * _WAVES), axis=-1)
        return (waves[:, None] * shares).reshape(len(phase), shares.size)

    def light(
        self,
        time_d: Array,
        darkness: Array | None = None,
        faculae: Array | None = None,
    ) -> Array:
        """Return the share of the light that each strength takes from the star.

        Args:
            time_d: Dates [d], ``(T,)``.
            darkness: The darkness of the spots in the band of the light, or None for
                that of the law. Spots are fainter in the red.
            faculae: That of the bright regions in this band, or None for that of the
                law.

        Returns:
            ``(T, M)`` for the ``M`` strengths of :attr:`process`. The light lost is
            this times the strengths.
        """
        darkness = self.darkness if darkness is None else darkness
        faculae = self.faculae if faculae is None else faculae
        cosine, square, _ = self._shares()
        return self._waves(time_d, (darkness - faculae) * cosine + faculae * square)

    def velocity_m_per_s(self, time_d: Array, radius_m: Array) -> Array:
        """Return the velocity that each strength adds to the star [m/s].

        Args:
            time_d: Dates [d], ``(T,)``.
            radius_m: Radius of the star [m].

        Returns:
            ``(T, M)``, positive for a star that seems to recede.
        """
        _check_radius(radius_m)
        _, square, cube = self._shares()
        missing = (self.darkness - self.faculae) * square / 2 + self.faculae * cube / 3
        turning = radius_m * self._waves(time_d, missing, True)
        return turning + self.convection_m_per_s * self._waves(time_d, square)

    def covariance(self, time_d: Array, seen: Array) -> Array:
        """Return what the spots make some data have in common.

        Args:
            time_d: Date of each datum [d], ``(N,)``.
            seen: What each strength does to each datum, ``(N, M)``: rows of
                :meth:`light` and :meth:`velocity_m_per_s`, in any order.

        Returns:
            The covariance ``(N, N)``.
        """
        process = self.process
        time_s = jnp.asarray(time_d) * d2s
        # All strengths have one memory.
        alike = correlation(jnp.abs(time_s[:, None] - time_s), process.tau_s[0])
        scaled = seen * process.sigma
        return alike * (scaled @ scaled.T)

    def draw(self, key, time_d: Array, radius_m: Array, *, alive=10.0) -> StarSpots:
        """Draw spots, all of one size when they appear, and follow them.

        The law and the dates are known numbers here, since they set how many spots a
        record holds.

        Args:
            key: PRNG key.
            time_d: Dates of the record [d] from the epoch of the scene, ``(T,)``.
            radius_m: Radius of the star [m].
            alive: Mean number of spots that appear within one life. Many small spots
                make the light and the velocity normal, few do not.

        Returns:
            The spots at those dates. One that has not appeared yet has no area.
        """
        _check_radius(radius_m)
        dates = np.asarray(time_d, float)
        life_d = float(self.life_d)
        first = dates.min() - _LIVES * life_d
        span = dates.max() - first
        mean = alive * span / life_d
        slots = int(mean + 10 * np.sqrt(mean) + 10)
        shape = (slots,)
        count, born, turned, belt = jax.random.split(key, 4)
        exists = jnp.arange(slots) < poisson(count, mean)
        age = (
            jnp.asarray(time_d)[:, None]
            - first
            - span * jax.random.uniform(born, shape)
        )
        size = self.strength * jnp.sqrt(2.0 / alive)
        area = size * jnp.exp(-jnp.maximum(age, 0.0) / self.life_d)
        area = jnp.where(exists & (age > 0), area, 0.0) * jnp.pi * radius_m**2
        turns = jnp.asarray(time_d)[:, None] / self.rotation_d
        longitude = 360.0 * (jax.random.uniform(turned, shape) + turns)
        latitude = jax.random.choice(belt, self.latitude_deg, shape)
        return StarSpots(
            times_d=time_d,
            latitude_deg=jnp.broadcast_to(latitude, area.shape),
            longitude_deg=longitude % 360.0,
            area_m2=area,
            area_ratio=jnp.ones_like(area),
        )

    def light_and_velocity(
        self, spots: StarSpots, radius_m: Array
    ) -> tuple[Array, Array]:
        """Return what drawn spots do to the star, spot by spot and without waves.

        Args:
            spots: Spots with the longitudes of :meth:`draw`.
            radius_m: Radius of the star [m].

        Returns:
            The share of the light that is lost, and the velocity that is added [m/s],
            each ``(T,)``. They share the spots, so they belong together.
        """
        _check_radius(radius_m)
        latitude, tilt = spots.latitude_deg * deg2rad, self.inclination_deg * deg2rad
        longitude = spots.longitude_deg * deg2rad
        swing = jnp.sin(tilt) * jnp.cos(latitude)
        cosine = jnp.cos(tilt) * jnp.sin(latitude) + swing * jnp.cos(longitude)
        seen = spots.area_m2 / (jnp.pi * radius_m**2) * jnp.maximum(cosine, 0.0)
        lost = seen * (self.darkness - self.faculae * (1 - cosine))
        slope = -swing * jnp.sin(longitude) * two_pi / (self.rotation_d * d2s)
        turning = radius_m * jnp.sum(lost * slope, axis=-1)
        rising = self.convection_m_per_s * jnp.sum(seen * cosine, axis=-1)
        return jnp.sum(lost, axis=-1), turning + rising


def _check_radius(radius_m: Array) -> None:
    """Refuse a point for a star with spots, which would hide what the rotation does."""
    if is_concrete(radius_m) and not np.all(np.asarray(radius_m) > 0):
        raise ValueError("a star with spots needs a diameter, and this one is a point")
