"""Surface densities of a parametric disk: one composable field in the disk plane.

A surface density is Sigma(x, y) at disk-centred in-plane coordinates [AU],
dimensionless; the vertical law carries AU^-1. Every analytic radial
shape equals one at its peak (or at a stated reference radius); a spline's
weights carry its own scale. Each term vanishes smoothly at its own support
ends and guards its own singular operations at the origin, where it is zero.
"""

import functools
import math
from abc import abstractmethod

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostGrid, as_float_leaf, is_concrete, require_range
from hwoutils.numerics import safe_sqrt
from jax.tree_util import GetAttrKey, SequenceKey
from jaxtyping import Array

from ._bspline import (
    cardinal_cubic,
    check_uniform_breakpoints,
    difference_matrix,
)


def cylindrical_radius(x_AU, y_AU):
    """In-plane radius with a finite gradient at the origin."""
    return safe_sqrt(x_AU * x_AU + y_AU * y_AU)


def _smoothstep(t):
    """Quintic ramp from zero at t <= 0 to one at t >= 1, C2 at both ends."""
    t = jnp.clip(t, jnp.zeros_like(t), jnp.ones_like(t))
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def support_taper(r_AU, inner_radius_AU, outer_radius_AU, taper_width_AU):
    """C2 window that is zero outside ``[inner, outer]`` and one a width inside.

    Args:
        r_AU: In-plane radius [AU].
        inner_radius_AU: Inner support end [AU]; zero at and below it.
        outer_radius_AU: Outer support end [AU]; zero at and beyond it.
        taper_width_AU: Width of each quintic ramp [AU], positive.

    Returns:
        Window values in [0, 1], the shape of ``r_AU``.
    """
    rise = _smoothstep((r_AU - inner_radius_AU) / taper_width_AU)
    fall = _smoothstep((outer_radius_AU - r_AU) / taper_width_AU)
    return rise * fall


def _check_support(inner, outer, width):
    """Refuse an empty support or a nonpositive ramp width, when concrete."""
    require_range("inner_radius_AU", inner, 0.0, open_low=True)
    require_range("taper_width_AU", width, 0.0, open_low=True)
    require_range("outer_radius_AU", outer, 0.0, open_low=True)
    if is_concrete(inner, outer) and not float(inner) < float(outer):
        raise ValueError("support needs inner_radius_AU < outer_radius_AU")


class AbstractSurfaceDensity(eqx.Module):
    """Sigma(x, y) in the disk plane, in units of the unit profile.

    ``x`` runs along the line of nodes and ``y`` perpendicular to it, positive
    toward the near half for inclinations below 90 degrees (the disk frame of
    the line-of-sight integrator). Sigma is zero at and beyond
    ``outer_radius_AU`` and at and inside ``inner_radius_AU``.

    Attributes:
        inner_radius_AU: Radius inside which the density is zero [AU]; the
            line-of-sight integrator puts no nodes there.
        outer_radius_AU: Radius beyond which the density is zero [AU]; the
            line-of-sight integrator covers the cylinder of this radius.
    """

    inner_radius_AU: eqx.AbstractVar[Array | float]
    outer_radius_AU: eqx.AbstractVar[Array | float]

    @abstractmethod
    def __call__(self, x_AU: Array, y_AU: Array) -> Array:
        """Surface density at in-plane coordinates.

        Args:
            x_AU: Coordinate along the line of nodes [AU], any shape.
            y_AU: Coordinate perpendicular to it [AU], broadcastable with x_AU.

        Returns:
            Sigma in units of the unit profile, the broadcast shape.
        """

    def linear_coefficients(self) -> tuple:
        """Key paths of the leaves the density is linear in, in packing order.

        Returns:
            A tuple of key paths (tuples of ``jax.tree_util`` keys) relative to
            this term; empty for a term with no linear coefficients.
        """
        return ()


class SplineRadialProfile(AbstractSurfaceDensity):
    """Axisymmetric cubic B-spline in ln r, linear in its weights.

    Breakpoints ``t_0 < ... < t_M`` are static and evenly spaced in ln r. The
    basis is the ``M - 3`` cubic B-splines whose support lies inside the
    breakpoints, so there are four fewer weights than breakpoints. Each basis
    function and its first two derivatives vanish at its support ends, so the
    profile and its first two derivatives go to zero at ``t_0`` and ``t_M``,
    and the profile is zero outside them: no radial mask is needed.

    The ``k``-th difference operator on the weights (:meth:`difference_matrix`)
    has as null space the weights sampled from a polynomial of degree below
    ``k`` in the weight index. In the interior ``[t_3, t_(M-3)]``, where the
    basis sums to one, those are polynomials of degree below ``k`` in ln r;
    the boundary basis pulls them to zero at the two ends.

    The profile is zero beyond ``t_M``, which is a physical statement: place
    the outer breakpoint beyond every point that a ray reaching the image
    crosses, inclined rays included, not only beyond the image's projected
    radius. The interval index is clipped, so a radius that rounds onto the
    outer breakpoint in float32 reads the last interval (where the profile is
    zero) rather than an out-of-range one.

    Attributes:
        knots_AU: Static breakpoints [AU], a ``HostGrid``, evenly spaced in
            ln r, at least five.
        weights: Spline weights, shape ``(len(knots_AU) - 4,)``: the surface
            density in units of the unit profile; they carry its scale.
    """

    knots_AU: HostGrid = eqx.field(static=True, converter=HostGrid)
    weights: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Require positive, ln-uniform breakpoints and a matching weight count."""
        knots = self.knots_AU.values
        if knots.size < 5 or np.any(knots <= 0):
            raise ValueError("knots_AU must hold at least five positive radii")
        check_uniform_breakpoints(np.log(knots), "ln(knots_AU)")
        if self.weights.shape != (knots.size - 4,):
            raise ValueError(
                f"weights must have shape ({knots.size - 4},), "
                f"four fewer than the {knots.size} breakpoints"
            )

    @property
    def inner_radius_AU(self) -> float:
        """The inner breakpoint [AU]."""
        return float(self.knots_AU.values[0])

    @property
    def outer_radius_AU(self) -> float:
        """The outer breakpoint [AU]."""
        return float(self.knots_AU.values[-1])

    def __call__(self, x_AU, y_AU):
        """Spline surface density at in-plane coordinates.

        Args:
            x_AU: Coordinate along the line of nodes [AU].
            y_AU: Coordinate perpendicular to it [AU].

        Returns:
            Sigma in units of the unit profile, the broadcast shape.
        """
        r = cylindrical_radius(x_AU, y_AU)
        log_knots = np.log(self.knots_AU.values)
        start = float(log_knots[0])
        spacing = float(log_knots[-1] - log_knots[0]) / (log_knots.size - 1)
        # The profile is zero below the first breakpoint, so the origin reads it.
        first = float(self.knots_AU.values[0])
        log_r = jnp.log(jnp.where(r > first, r, jnp.full_like(r, first)))
        s = (log_r - start) / spacing
        zeros = jnp.zeros(3, dtype=self.weights.dtype)
        padded = jnp.concatenate([zeros, self.weights, zeros])
        return cardinal_cubic(s, padded)

    def difference_matrix(self, order: int) -> Array:
        """Difference operator on the weights, for smoothness penalties.

        Args:
            order: Difference order, at least one.

        Returns:
            Array of shape ``(n_weights - order, n_weights)``.
        """
        return as_float_leaf(difference_matrix(self.weights.shape[0], order))

    def linear_coefficients(self) -> tuple:
        """The weights, the one linear block of this profile.

        Returns:
            ``((GetAttrKey("weights"),),)``.
        """
        return ((GetAttrKey("weights"),),)


class TwoPowerLawRadialProfile(AbstractSurfaceDensity):
    """Augereau two-power-law radial surface density, one at its peak.

    ``S = (x^(-2 a_in) + x^(-2 a_out))^(-1/2) / P`` with ``x = r / r_c`` and
    ``r_c`` placed so the peak sits at ``peak_radius_AU``, where ``S = 1``.
    It rises as ``r^a_in`` inside the peak and falls as ``r^a_out`` outside.
    It is evaluated in logs with ``logaddexp``, so steep slopes do not
    overflow. The slopes are dimensionless leaves: ``inner_slope`` is the
    inner sharpness. A C2 window (:func:`support_taper`) bounds the support.

    Attributes:
        peak_radius_AU: Radius of the peak [AU].
        inner_slope: Logarithmic slope inside the peak, positive.
        outer_slope: Logarithmic slope outside the peak, negative.
        inner_radius_AU: Inner support end [AU], positive.
        outer_radius_AU: Outer support end [AU].
        taper_width_AU: Width of each support ramp [AU], positive.
    """

    peak_radius_AU: Array = eqx.field(converter=as_float_leaf)
    inner_slope: Array = eqx.field(converter=as_float_leaf)
    outer_slope: Array = eqx.field(converter=as_float_leaf)
    inner_radius_AU: Array = eqx.field(converter=as_float_leaf)
    outer_radius_AU: Array = eqx.field(converter=as_float_leaf)
    taper_width_AU: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse slopes that do not straddle zero and an empty support."""
        _check_support(self.inner_radius_AU, self.outer_radius_AU, self.taper_width_AU)
        if is_concrete(self.inner_slope, self.outer_slope) and not (
            float(self.inner_slope) > 0 > float(self.outer_slope)
        ):
            raise ValueError(
                "the slopes must straddle zero (inner_slope > 0 > outer_slope) "
                "for the profile to have an interior peak"
            )

    def __call__(self, x_AU, y_AU):
        """Two-power-law surface density at in-plane coordinates.

        Args:
            x_AU: Coordinate along the line of nodes [AU].
            y_AU: Coordinate perpendicular to it [AU].

        Returns:
            Sigma in units of the unit profile, the broadcast shape.
        """
        r = cylindrical_radius(x_AU, y_AU)
        inner, outer = self.inner_slope, self.outer_slope
        # Inside the inner support end the density is zero; read the shape there.
        log_ratio = jnp.log(jnp.maximum(r, self.inner_radius_AU) / self.peak_radius_AU)
        log_peak = jnp.log(-inner / outer) / (2.0 * (inner - outer))
        shifted = log_ratio + log_peak
        log_shape = -0.5 * (
            jnp.logaddexp(-2.0 * inner * shifted, -2.0 * outer * shifted)
            - jnp.logaddexp(-2.0 * inner * log_peak, -2.0 * outer * log_peak)
        )
        taper = support_taper(
            r, self.inner_radius_AU, self.outer_radius_AU, self.taper_width_AU
        )
        return jnp.exp(log_shape) * taper


class GaussianRingRadialProfile(AbstractSurfaceDensity):
    """Asymmetric Gaussian in ln r, one at its peak.

    ``S = exp(-0.5 (ln(r / r_peak) / w)^2)`` with ``w = inner_log_width``
    inside the peak and ``outer_log_width`` outside. The profile is C1 at the
    peak (its second derivative changes there). A C2 window
    (:func:`support_taper`) bounds the support.

    Attributes:
        peak_radius_AU: Radius of the peak [AU].
        inner_log_width: Gaussian width in ln r inside the peak.
        outer_log_width: Gaussian width in ln r outside the peak.
        inner_radius_AU: Inner support end [AU], positive.
        outer_radius_AU: Outer support end [AU].
        taper_width_AU: Width of each support ramp [AU], positive.
    """

    peak_radius_AU: Array = eqx.field(converter=as_float_leaf)
    inner_log_width: Array = eqx.field(converter=as_float_leaf)
    outer_log_width: Array = eqx.field(converter=as_float_leaf)
    inner_radius_AU: Array = eqx.field(converter=as_float_leaf)
    outer_radius_AU: Array = eqx.field(converter=as_float_leaf)
    taper_width_AU: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse an empty support, a nonpositive ramp or a nonpositive width."""
        _check_support(self.inner_radius_AU, self.outer_radius_AU, self.taper_width_AU)
        for name in ("inner_log_width", "outer_log_width"):
            require_range(name, getattr(self, name), 0.0, open_low=True)

    def __call__(self, x_AU, y_AU):
        """Ring surface density at in-plane coordinates.

        Args:
            x_AU: Coordinate along the line of nodes [AU].
            y_AU: Coordinate perpendicular to it [AU].

        Returns:
            Sigma in units of the unit profile, the broadcast shape.
        """
        r = cylindrical_radius(x_AU, y_AU)
        log_ratio = jnp.log(jnp.maximum(r, self.inner_radius_AU) / self.peak_radius_AU)
        width = jnp.where(log_ratio < 0, self.inner_log_width, self.outer_log_width)
        taper = support_taper(
            r, self.inner_radius_AU, self.outer_radius_AU, self.taper_width_AU
        )
        return jnp.exp(-0.5 * (log_ratio / width) ** 2) * taper


def exovista_radial(r, *, r0_AU, dror, rinner_AU, eta):
    """ExoVista's four-region radial law (Image.cpp), one at ``r0_AU``.

    ``r > r0 + dr``: ``exp(-0.5) (r / (r0 + dr))^-1.5`` (outer halo);
    ``|r - r0| <= dr``: ``exp(-0.5 ((r - r0) / dr)^2)`` (Gaussian ring);
    ``r < r0 - dr``: ``exp(-0.5) / (1 + 4 eta (1 - sqrt(r / (r0 - dr))))``
    (inward decay, Wyatt 1999); times ``(r / rinner)^3`` at ``r <= rinner``.
    Values meet at the region boundaries, but slopes break there (C0).

    Args:
        r: In-plane radius [AU], positive.
        r0_AU: Ring centre [AU].
        dror: Fractional ring half-width, ``dr = dror r0``.
        rinner_AU: Radius of the cubic inner ramp [AU].
        eta: Drag to collision timescale ratio of the inward decay.

    Returns:
        The radial factor, the shape of ``r``.
    """
    dr_AU = dror * r0_AU
    # The ring owns its two edges, where it equals the neighbouring branch.
    outer_halo = r > r0_AU + dr_AU
    inner_drag = r < r0_AU - dr_AU
    ring = jnp.exp(-0.5 * ((r - r0_AU) / dr_AU) ** 2)
    halo = math.exp(-0.5) * (r / (r0_AU + dr_AU)) ** -1.5
    # The drag law is evaluated beyond its branch too: keep the root real and
    # the denominator away from zero there, so neither value nor gradient of
    # the unselected branch is infinite.
    drag_root = jnp.sqrt(r / jnp.where(inner_drag, r0_AU - dr_AU, r))
    denominator = 1.0 + 4.0 * eta * (1.0 - drag_root)
    drag = math.exp(-0.5) / jnp.where(
        inner_drag, denominator, jnp.ones_like(denominator)
    )
    radial = jnp.where(outer_halo, halo, jnp.where(inner_drag, drag, ring))
    return jnp.where(r <= rinner_AU, radial * (r / rinner_AU) ** 3, radial)


class ExovistaRadialProfile(AbstractSurfaceDensity):
    """ExoVista's four-region radial law with C2 tapers at its support ends.

    The law is :func:`exovista_radial`, one at ``r0_AU`` (Stark 2022). Its
    internal slope breaks at ``r0 -+ dr`` and ``rinner_AU`` stay C0: they slow
    line-of-sight convergence (algebraic, not spectral) and make the Laplace
    curvature of a leaf that moves a break unreliable. ExoVista's hard
    ``rmin``/``rmax`` become C2 ramps (:func:`support_taper`) inside the
    support ends.

    Attributes:
        r0_AU: Ring centre [AU].
        dror: Fractional ring half-width (dimensionless).
        rinner_AU: Radius of the cubic inner ramp [AU].
        eta: Drag to collision timescale ratio of the inward decay.
        inner_radius_AU: Inner support end [AU], positive.
        outer_radius_AU: Outer support end [AU].
        taper_width_AU: Width of each support ramp [AU], positive.

    References:
        Stark, C. C. 2022, AJ, 163, 105.
    """

    r0_AU: Array = eqx.field(converter=as_float_leaf)
    dror: Array = eqx.field(converter=as_float_leaf)
    rinner_AU: Array = eqx.field(converter=as_float_leaf)
    eta: Array = eqx.field(converter=as_float_leaf)
    inner_radius_AU: Array = eqx.field(converter=as_float_leaf)
    outer_radius_AU: Array = eqx.field(converter=as_float_leaf)
    taper_width_AU: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse an empty support, a nonpositive ramp or ring width."""
        _check_support(self.inner_radius_AU, self.outer_radius_AU, self.taper_width_AU)
        require_range("dror", self.dror, 0.0, open_low=True)

    def __call__(self, x_AU, y_AU):
        """ExoVista surface density at in-plane coordinates.

        Args:
            x_AU: Coordinate along the line of nodes [AU].
            y_AU: Coordinate perpendicular to it [AU].

        Returns:
            Sigma in units of the unit profile, the broadcast shape.
        """
        r = cylindrical_radius(x_AU, y_AU)
        radial = exovista_radial(
            jnp.maximum(r, self.inner_radius_AU),
            r0_AU=self.r0_AU,
            dror=self.dror,
            rinner_AU=self.rinner_AU,
            eta=self.eta,
        )
        taper = support_taper(
            r, self.inner_radius_AU, self.outer_radius_AU, self.taper_width_AU
        )
        return radial * taper


class MajorAxisDipole(AbstractSurfaceDensity):
    """Major-axis dipole ``S1(r) x / r`` of an axisymmetric radial profile.

    Positive ``S1`` brightens the half of the disk along ``+x``, the line of
    nodes direction (sin PA, cos PA) in (east, north). Linear in the wrapped
    profile's linear coefficients, if it has any. ``x / r`` is guarded at the
    origin, where the wrapped profile is zero.

    Attributes:
        profile: The axisymmetric radial profile ``S1``.
    """

    profile: AbstractSurfaceDensity

    @property
    def inner_radius_AU(self):
        """The wrapped profile's inner radius [AU]."""
        return self.profile.inner_radius_AU

    @property
    def outer_radius_AU(self):
        """The wrapped profile's outer radius [AU]."""
        return self.profile.outer_radius_AU

    def __call__(self, x_AU, y_AU):
        """Dipole surface density at in-plane coordinates.

        Args:
            x_AU: Coordinate along the line of nodes [AU].
            y_AU: Coordinate perpendicular to it [AU].

        Returns:
            Sigma in units of the unit profile, the broadcast shape.
        """
        r = cylindrical_radius(x_AU, y_AU)
        positive = r > 0
        safe_r = jnp.where(positive, r, jnp.ones_like(r))
        cosine = jnp.where(positive, x_AU / safe_r, jnp.zeros_like(r))
        return self.profile(x_AU, y_AU) * cosine

    def linear_coefficients(self) -> tuple:
        """The wrapped profile's linear coefficients, under ``profile``.

        Returns:
            The wrapped profile's key paths prefixed by ``GetAttrKey("profile")``.
        """
        prefix = (GetAttrKey("profile"),)
        return tuple(prefix + path for path in self.profile.linear_coefficients())


class SumSurfaceDensity(AbstractSurfaceDensity):
    """Sum of surface-density terms; its support is the union of theirs.

    Attributes:
        terms: The terms, at least one.
    """

    terms: tuple[AbstractSurfaceDensity, ...]

    def __check_init__(self):
        """Require at least one term."""
        if not self.terms:
            raise ValueError("SumSurfaceDensity needs at least one term")

    @property
    def inner_radius_AU(self):
        """The smallest inner radius of the terms [AU]."""
        return functools.reduce(jnp.minimum, (t.inner_radius_AU for t in self.terms))

    @property
    def outer_radius_AU(self):
        """The largest outer radius of the terms [AU]."""
        return functools.reduce(jnp.maximum, (t.outer_radius_AU for t in self.terms))

    def __call__(self, x_AU, y_AU):
        """Summed surface density at in-plane coordinates.

        Args:
            x_AU: Coordinate along the line of nodes [AU].
            y_AU: Coordinate perpendicular to it [AU].

        Returns:
            Sigma in units of the unit profile, the broadcast shape.
        """
        return sum(term(x_AU, y_AU) for term in self.terms)

    def linear_coefficients(self) -> tuple:
        """Every term's linear coefficients, in term order.

        Returns:
            Key paths prefixed by ``GetAttrKey("terms")`` and the term index.
        """
        return tuple(
            (GetAttrKey("terms"), SequenceKey(i), *path)
            for i, term in enumerate(self.terms)
            for path in term.linear_coefficients()
        )
