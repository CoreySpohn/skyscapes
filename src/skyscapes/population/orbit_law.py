"""Laws on bound orbits: a density against the orbit reference measure.

The reference measure of every chart is normalized Haar orientation measure times
``dex dey`` times ``d(ln a)``, per orbit. An orbit law is a normalized density against
that measure, independent of any chart, so the same law is a population model in a draw
and a prior in a fit. A law is not a ``priorities.AbstractDistribution``: its value
is an orbit, and its measure is not ``d(value)``.

The scalar factors are ``priorities`` records, so a named eccentricity law such as
``skyscapes.population.kipping_eccentricity`` is the ``eccentricity`` argument.
"""

from abc import abstractmethod
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import priorities
from hwoutils.constants import two_pi
from hwoutils.precision import like, require_float64
from jax import Array
from orbix.equations.orbit import mean_motion, period_n
from orbix.system.frame_orbit import FrameOrbit

from .orientation import IsotropicInclination


class AbstractOrbitLaw(eqx.Module):
    """A normalized density on bound orbits against the orbit reference measure.

    A law may promise two things about itself. A host that needs one asks for the
    promise, since no number of draws can show it. Both are False unless a law says
    otherwise.

    Attributes:
        isotropic: Whether an orbit that is turned as a whole, any way, keeps its
            density. The law then knows no direction in space.
        stationary: Whether an orbit keeps its density while its planet goes around. The
            law is then the same for orbits that are stated at another epoch.
    """

    isotropic: ClassVar[bool] = False
    stationary: ClassVar[bool] = False

    @abstractmethod
    def log_prob(self, orbit: FrameOrbit) -> Array:
        """Return the log density of each orbit, with the orbit batch shape.

        Args:
            orbit: Orbits to evaluate, with batch shape B.

        Returns:
            Log density against the orbit reference measure, shape B.
        """

    @abstractmethod
    def sample(self, key, *, mu_AU3_per_d2, epoch_d=0.0) -> FrameOrbit:
        """Draw orbits at the given rate parameter and epoch.

        The batch shape is the broadcast of ``mu_AU3_per_d2`` and the law's parameters.

        Args:
            key: JAX PRNG key.
            mu_AU3_per_d2: Gravitational parameter in AU^3/day^2, broadcast with the
                law's parameters.
            epoch_d: Epoch of the returned orbits in days. Defaults to 0.

        Returns:
            Sampled orbits.
        """

    def support(self) -> dict[str, tuple[Array, Array]]:
        """Bounds of the scalar elements the law confines to a finite interval.

        The keys are ``"e"`` (eccentricity) and ``"a_AU"`` or ``"period_d"`` (the
        size element), present only for an element with a bounded interval; the set of
        keys is fixed by the law's static structure. Each value is ``(low, high)``,
        arrays that broadcast against the law's parameters. A block that frees
        coordinates uses these to give its coordinates no hard wall. The default
        reports no bound.

        Returns:
            Dictionary from "e", "a_AU" or "period_d" to a (low, high) pair of arrays,
            for each bounded element only.
        """
        return {}

    def edges(self) -> dict[str, tuple[Array, Array]]:
        """Edges of the support of each scalar element, bounded on any side or not.

        The keys are ``"e"`` and ``"a_AU"`` or ``"period_d"``; each value is
        ``(low, high)``, infinite on an open side. Unlike :meth:`support`, an element
        bounded on one side only is reported. A block compares these with the bounds
        its coordinates map to find its walls. Edges are the hull of the support: a
        law whose support has an interior gap (a mixture of disjoint intervals) is
        not detected. The default is :meth:`support`, so a law that reports no bound
        has no edge.

        Returns:
            Dictionary from "e" and "a_AU" or "period_d" to a (low, high) pair of
            arrays.
        """
        return self.support()

    @property
    def unit_size(self) -> int | None:
        """Unit-cube length per orbit of :meth:`from_unit`, or ``None``."""
        return None

    @property
    def unit_names(self) -> tuple[str, ...]:
        """Name of the element that each coordinate of :meth:`from_unit` sets."""
        raise NotImplementedError(f"{type(self).__name__} has no unit-cube map")

    @property
    def unit_circles(self) -> tuple[bool, ...]:
        """Whether each coordinate of :meth:`from_unit` is an angle over a full turn.

        Such a coordinate is periodic: :meth:`from_unit` takes any value of it, and a
        host that needs one chart may put the seam where it likes.
        """
        raise NotImplementedError(f"{type(self).__name__} has no unit-cube map")

    def elements(self, c) -> Array:
        """Return the elements at unit coordinates ``c``, ``(..., unit_size)``.

        Each element follows its own coordinate alone, in the order of
        :attr:`unit_names`. An angle is in radians and is not wrapped.

        Args:
            c: Unit-cube points, shape (..., unit_size).

        Raises:
            NotImplementedError: The law has no unit-cube map.
        """
        raise NotImplementedError(f"{type(self).__name__} has no unit-cube map")

    def unit_of(self, elements) -> Array:
        """Return the coordinates at which :meth:`elements` gives these values.

        Args:
            elements: Values in the order of :attr:`unit_names`, shape
                (..., unit_size).

        Raises:
            NotImplementedError: The law has no unit-cube map.
        """
        raise NotImplementedError(f"{type(self).__name__} has no unit-cube map")

    def to_unit(self, orbit: FrameOrbit) -> Array:
        """Return unit coordinates at which :meth:`from_unit` gives ``orbit``.

        Args:
            orbit: Orbits of batch shape B, at the epoch of which the coordinates are
                taken.

        Returns:
            Coordinates of shape B + (unit_size,). Those of angles are in [-1, 1],
            and are taken as any other turn of them.

        Raises:
            NotImplementedError: The law has no unit-cube map.
        """
        raise NotImplementedError(f"{type(self).__name__} has no unit-cube map")

    def from_unit(self, c, *, mu_AU3_per_d2, epoch_d=0.0) -> FrameOrbit:
        """Map unit-cube points ``c`` (shape ``(..., unit_size)``) to orbits.

        Deterministic, piecewise continuous, and with the pushforward of
        :meth:`sample` for uniform ``c``. A law with no inverse CDF keeps this
        refusal.

        Args:
            c: Unit-cube points in (0, 1), shape (..., unit_size).
            mu_AU3_per_d2: Gravitational parameter in AU^3/day^2, broadcast with the
                law's parameters.
            epoch_d: Epoch of the returned orbits in days. Defaults to 0.

        Returns:
            Orbits with the batch shape of the leading axes of c.

        Raises:
            NotImplementedError: When ``unit_size`` is ``None``.
        """
        raise NotImplementedError(f"{type(self).__name__} has no unit-cube map")


def _batch_shape(*parts) -> tuple[int, ...]:
    """Broadcast shape of arrays and scalar laws.

    A law contributes the batch of its support, which leaves out the component axis
    of a mixture, rather than the shapes of its parameter leaves.
    """
    shapes = [
        _distribution_batch(part)
        if isinstance(part, priorities.AbstractDistribution)
        else jnp.shape(part)
        for part in parts
    ]
    return jnp.broadcast_shapes(*shapes)


def _distribution_batch(dist):
    return () if type(dist) is IsotropicInclination else dist.support()[0].shape


def _draw(dist: priorities.AbstractDistribution, key, batch, *, dtype=None) -> Array:
    """Draw a scalar law at ``batch``, one independent variate per element.

    The law's own batch broadcasts to ``batch``. Sample axes are requested exactly
    where the law has no axis or an axis of length one, so an axis of length one is the
    same law for each element, never one shared draw. Only the shape rule of
    ``sample`` (``sample_shape + batch``) is used; no parameter is touched.
    """
    batch = tuple(batch)
    own = _distribution_batch(dist)
    lead = len(batch) - len(own)
    fresh = tuple(i for i in range(len(batch)) if i < lead or own[i - lead] != batch[i])
    shape = tuple(batch[i] for i in fresh)
    name = type(dist).__name__
    try:
        if type(dist) is IsotropicInclination:
            out = dist.sample(key, shape, dtype=dtype)
        else:
            out = dist.sample(key, shape)
    except (ValueError, TypeError, IndexError) as err:
        raise ValueError(
            f"{name}.sample failed for sample_shape {shape} with batch shape {own}; "
            "a law must return draws of shape sample_shape + batch"
        ) from err
    if jnp.shape(out) != shape + own:
        raise ValueError(
            f"{name}.sample returned shape {jnp.shape(out)} for sample_shape {shape}; "
            f"expected {shape + own} (sample_shape + batch)"
        )
    out = out.squeeze(tuple(len(shape) + i - lead for i in fresh if i >= lead))
    return jnp.moveaxis(out, range(len(shape)), fresh)


def size_term(log_p, log_volume) -> Array:
    """``log_p + log_volume``; a zero of the law wins over an infinite volume.

    Args:
        log_p: Log density of the size law.
        log_volume: Log of the size Jacobian factor.

    Returns:
        Sum log_p + log_volume, or -inf where log_p is -inf.
    """
    return jnp.where(jnp.isneginf(log_p), -jnp.inf, log_p + log_volume)


def eccentricity_term(eccentricity) -> Array:
    """``-ln(2 pi e)``, which turns a density per ``e`` into one per ``dex dey``.

    The periapsis direction is uniform. At ``e = 0`` the term ``-ln(e)`` is left
    out, so that the value and its gradient stay finite; a caller for which the
    density there is zero or infinite says so itself.

    Args:
        eccentricity: Eccentricities.

    Returns:
        The term, with the shape of the eccentricities.
    """
    safe = jnp.where(eccentricity > 0, eccentricity, 1.0)
    return -jnp.log(two_pi * safe)


class OrbitLaw(AbstractOrbitLaw):
    """Independent size and eccentricity, isotropic orientation, uniform phase.

    Exactly one of ``a_AU`` and ``period_d`` is given. Orientation and phase are
    uniform, which is density one against the reference measure. No field changes that,
    so every such law is ``isotropic`` and ``stationary``. A period law is conditional
    on the masses: the period is read from the orbit's own rate, and a draw at a given
    ``mu_AU3_per_d2`` has the period from the law, so its support in ``a`` moves with
    the mass and stays normalized.

    Parameters are array leaves, so one law serves several rows through a trailing
    rows axis. Parameter shapes broadcast against each other and the masses, and each
    element of the broadcast batch gets its own independent draw: a parameter of shape
    ``(1,)`` means the same law for each planet. A custom law must follow the shape
    rule of ``priorities.AbstractDistribution.sample``; a law that does not is refused
    when it is drawn.

    Attributes:
        eccentricity: Scalar law on the eccentricity, supported on ``[0, 1)``. A wider
            one is not refused, and draws orbits that are not closed: 4.4 percent of
            them for ``priorities.Rayleigh(0.4)``. ``rayleigh_eccentricity`` cuts it.
        a_AU: Scalar law on the semi-major axis in AU, or ``None``.
        period_d: Scalar law on the period in days, or ``None``.
    """

    eccentricity: priorities.AbstractDistribution
    a_AU: priorities.AbstractDistribution | None = None
    period_d: priorities.AbstractDistribution | None = None
    isotropic: ClassVar[bool] = True
    stationary: ClassVar[bool] = True

    def __check_init__(self):
        """Require exactly one size law, and scalar laws for the size and shape."""
        if (self.a_AU is None) == (self.period_d is None):
            raise ValueError("give exactly one of a_AU and period_d")
        for name in ("eccentricity", "a_AU", "period_d"):
            law = getattr(self, name)
            if law is not None and law.event_dim != 0:
                raise ValueError(f"{name} must be a scalar law (event_dim 0)")

    def log_prob(self, orbit: FrameOrbit) -> Array:
        """Return ``log p_e(e) - log(2 pi e)`` plus the size term, per orbit.

        The size term is ``log p_a(a) + log a`` for ``a_AU`` and
        ``log p_P(P) + log P + log(3/2)`` for ``period_d``, with ``P`` from the
        orbit's own rate. The exactly circular orbit has no density here (``-inf``):
        the eccentricity-vector density ``p_e(e) / (2 pi e)`` is singular there, a set
        of measure zero that no draw lands on. Where a size law gives zero density the
        result is ``-inf`` even at an infinite size. Density evaluation requires
        float64 and widens the supplied orbital coordinates before arithmetic.

        Args:
            orbit: Orbits to evaluate, with batch shape B.

        Returns:
            Log density against the orbit reference measure, shape B.
        """
        require_float64("OrbitLaw.log_prob", self)
        e = jnp.hypot(like(orbit.ex, self), like(orbit.ey, self))
        out = jnp.where(
            e > 0, self.eccentricity.log_prob(e) + eccentricity_term(e), -jnp.inf
        )
        if self.a_AU is not None:
            a = like(orbit.a_AU, self)
            return out + size_term(self.a_AU.log_prob(a), jnp.log(a))
        # Rounding the quotient first can move a draw across a period cut.
        period = period_n(like(orbit.n_rad_per_d, self))
        return out + size_term(self.period_d.log_prob(period), jnp.log(1.5 * period))

    def sample(self, key, *, mu_AU3_per_d2, epoch_d=0.0) -> FrameOrbit:
        """Draw orbits; orientation and phase are uniform.

        Args:
            key: JAX PRNG key.
            mu_AU3_per_d2: Gravitational parameter in AU^3/day^2, broadcast with the
                law's parameters.
            epoch_d: Epoch of the returned orbits in days. Defaults to 0.

        Returns:
            Sampled orbits with the broadcast batch shape of mu_AU3_per_d2 and the law's
            parameters.
        """
        size_law = self.a_AU if self.a_AU is not None else self.period_d
        parameters = jax.tree.leaves((self.eccentricity, size_law))
        dtype = jnp.result_type(
            *filter(eqx.is_inexact_array, parameters),
            *jax.tree.leaves((mu_AU3_per_d2, epoch_d)),
            0.0,
        )
        mu = jnp.asarray(mu_AU3_per_d2, dtype=dtype)
        batch = _batch_shape(self.eccentricity, size_law, mu)
        k_e, k_size, k_phase, k_quat = jax.random.split(key, 4)
        e = _draw(self.eccentricity, k_e, batch, dtype=dtype)
        size = _draw(size_law, k_size, batch, dtype=dtype)
        dtype = jnp.result_type(dtype, e, size, 0.0)
        mu = jnp.asarray(mu, dtype=dtype)
        size = jnp.asarray(size, dtype=dtype)
        a = (
            size
            if self.a_AU is not None
            else (mu * (size / two_pi) ** 2) ** (1.0 / 3.0)
        )
        phase = jax.random.uniform(
            k_phase,
            batch,
            dtype=dtype,
            minval=jnp.zeros((), dtype),
            maxval=jnp.asarray(two_pi, dtype=dtype),
        )
        quat = jax.random.normal(k_quat, (*batch, 4), dtype=dtype)
        quat = quat / jnp.linalg.norm(quat, axis=-1, keepdims=True)
        epoch = jnp.asarray(epoch_d, dtype=dtype)
        a, mu, epoch = jnp.broadcast_arrays(a, mu, epoch)
        return FrameOrbit(
            a,
            mean_motion(a, mu),
            e * jnp.cos(phase),
            e * jnp.sin(phase),
            quat,
            epoch,
        )

    def support(self) -> dict[str, tuple[Array, Array]]:
        """Bounds of the eccentricity and size laws that have a finite interval.

        The eccentricity bounds are clipped to ``[0, 1]``. A half-bounded or
        unbounded scalar law reports nothing.

        Returns:
            Dictionary from "e", "a_AU" or "period_d" to a (low, high) pair of arrays,
            for each bounded element only.
        """
        out = {}
        if self.eccentricity.bounds == "interval":
            low, high = self.eccentricity.support()
            out["e"] = (jnp.clip(low, 0.0, 1.0), jnp.clip(high, 0.0, 1.0))
        key, size = (
            ("a_AU", self.a_AU)
            if self.a_AU is not None
            else ("period_d", self.period_d)
        )
        if size.bounds == "interval":
            out[key] = size.support()
        return out

    def edges(self) -> dict[str, tuple[Array, Array]]:
        """The scalar laws' own supports, the eccentricity clipped to ``[0, 1]``.

        A law bounded on one side, which :meth:`support` leaves out, is reported
        here with an infinite other edge.

        Returns:
            Dictionary from "e" and "a_AU" or "period_d" to a (low, high) pair of
            arrays.
        """
        low, high = self.eccentricity.support()
        key, size = (
            ("a_AU", self.a_AU)
            if self.a_AU is not None
            else ("period_d", self.period_d)
        )
        return {
            "e": (jnp.clip(low, 0.0, 1.0), jnp.clip(high, 0.0, 1.0)),
            key: size.support(),
        }

    @property
    def unit_size(self) -> int | None:
        """Six per orbit if both scalar laws have an inverse CDF, else ``None``.

        The six are those of :attr:`unit_names`.
        """
        size = self.a_AU if self.a_AU is not None else self.period_d
        return 6 if self.eccentricity.has_icdf and size.has_icdf else None

    @property
    def unit_names(self) -> tuple[str, ...]:
        """``e``, the size (``a_AU`` or ``period_d``) and four angles."""
        size = "a_AU" if self.a_AU is not None else "period_d"
        return ("e", size, "peri_rad", "cos_i", "node_rad", "longitude_rad")

    @property
    def unit_circles(self) -> tuple[bool, ...]:
        """The periapsis angle, the node and the mean longitude go around."""
        return (False, False, True, False, True, True)

    def elements(self, c) -> Array:
        """Return the six elements at unit coordinates ``c``, ``(..., 6)``.

        ``e`` and the size are the quantiles of their laws. ``peri_rad`` is the angle
        of periapsis from the mean-longitude direction at the epoch, ``cos_i`` the
        cosine of the inclination, ``node_rad`` the position angle of the node and
        ``longitude_rad`` the mean longitude at the epoch, counted from the node.
        Uniform coordinates give an isotropic orientation and a uniform phase.

        Args:
            c: Unit-cube points, shape (..., 6). Angles may lie outside [0, 1].

        Returns:
            The elements in the order of :attr:`unit_names`, angles not wrapped.
        """
        if self.unit_size is None:
            raise NotImplementedError("a scalar law has no inverse CDF")
        c = jnp.asarray(c)
        size = self.a_AU if self.a_AU is not None else self.period_d
        parts = (
            self.eccentricity.icdf(c[..., 0]),
            size.icdf(c[..., 1]),
            two_pi * c[..., 2],
            2.0 * c[..., 3] - 1.0,
            two_pi * c[..., 4],
            two_pi * c[..., 5],
        )
        return jnp.stack(jnp.broadcast_arrays(*parts), axis=-1)

    def from_unit(self, c, *, mu_AU3_per_d2, epoch_d=0.0) -> FrameOrbit:
        """Orbits with the elements of :meth:`elements` at unit coordinates ``c``.

        The pushforward of uniform ``c`` is that of :meth:`sample`.

        Args:
            c: Unit-cube points, shape (..., 6). Angles may lie outside [0, 1].
            mu_AU3_per_d2: Gravitational parameter in AU^3/day^2, broadcast with the
                law's parameters.
            epoch_d: Epoch of the returned orbits in days. Defaults to 0.

        Returns:
            Orbits with the batch shape of the leading axes of c.
        """
        elements = self.elements(c)
        e, size, peri, cos_i, node, longitude = jnp.moveaxis(elements, -1, 0)
        dtype = jnp.result_type(*jax.tree.leaves(mu_AU3_per_d2), elements)
        mu = jnp.asarray(mu_AU3_per_d2, dtype=dtype)
        if self.a_AU is not None:
            a = size
        else:
            a = (mu * (size / two_pi) ** 2) ** (1.0 / 3.0)
        # The sine has no slope at a face-on orbit, where its derivative is infinite.
        square = 1.0 - cos_i**2
        face_on = square <= 0
        safe = jnp.where(face_on, jnp.ones_like(square), square)
        sin_i = jnp.where(face_on, jnp.zeros_like(square), jnp.sqrt(safe))
        # The mean anomaly at the epoch is minus the periapsis angle, and the
        # argument of periapsis is what is left of the longitude.
        argument = longitude + peri
        return FrameOrbit.from_classical_trig(
            a_AU=a,
            e=e,
            cos_i=cos_i,
            sin_i=sin_i,
            cos_W=jnp.cos(node),
            sin_W=jnp.sin(node),
            cos_w=jnp.cos(argument),
            sin_w=jnp.sin(argument),
            cos_M0=jnp.cos(peri),
            sin_M0=-jnp.sin(peri),
            mu_AU3_per_d2=mu,
            epoch_d=jnp.asarray(
                epoch_d, dtype=jnp.result_type(*jax.tree.leaves(epoch_d), elements)
            ),
        )

    def unit_of(self, elements) -> Array:
        """Return the coordinates at which :meth:`elements` gives these values.

        Args:
            elements: ``e``, the size and the four angles or cosine, (..., 6).

        Returns:
            Coordinates of shape (..., 6), those of angles not wrapped.
        """
        values = jnp.moveaxis(jnp.asarray(elements), -1, 0)
        e, size, peri, cos_i, node, longitude = values
        law = self.a_AU if self.a_AU is not None else self.period_d
        parts = (
            self.eccentricity.cdf(e),
            law.cdf(size),
            peri / two_pi,
            0.5 * (cos_i + 1.0),
            node / two_pi,
            longitude / two_pi,
        )
        return jnp.stack(jnp.broadcast_arrays(*parts), axis=-1)

    def to_unit(self, orbit: FrameOrbit) -> Array:
        """Return unit coordinates at which :meth:`from_unit` gives ``orbit``.

        Of a circular or a face-on orbit only a sum of angles is defined, and one of
        the splits is returned.

        Args:
            orbit: Orbits of batch shape B.

        Returns:
            Coordinates of shape B + (6,), those of angles not wrapped.
        """
        classical = orbit.to_classical()
        argument, anomaly = classical["w_rad"], classical["M0_rad"]
        parts = (
            classical["e"],
            classical["a_AU"] if self.a_AU is not None else orbit.period_d,
            -anomaly,
            jnp.cos(classical["i_rad"]),
            classical["W_rad"],
            argument + anomaly,
        )
        return self.unit_of(jnp.stack(jnp.broadcast_arrays(*parts), axis=-1))
