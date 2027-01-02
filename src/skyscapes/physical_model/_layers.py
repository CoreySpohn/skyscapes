"""Light that stacks of scattering layers over a matte ground send out.

Plane-parallel matrix method on ``n`` Gauss directions per hemisphere, one set of
matrices for each Fourier term in azimuth. One solve serves every phase angle:
``respond`` returns the matrices and ``Response.contrast_curve`` reads them at
each place of the disk. The heat of the layers and of the ground goes through the
same layers, in the one Fourier term that all azimuths share.

A homogeneous layer is solved exactly in its depth. With ``u = sqrt(w mu) I`` for
the upward (+) and downward (-) intensities, the transfer equation is

    d(u+ + u-)/dtau = E (u+ - u-),    d(u+ - u-)/dtau = F (u+ + u-),

with ``E`` and ``F`` symmetric. Reflection and transmission of the layer are
matrix functions of ``E F``, evaluated through one symmetric eigenproblem, so a
layer of any depth costs the same, a layer that loses nothing needs no special
case, and no expression divides by a depth or by ``1 - share``. The layers are
then added from the ground up.

Light scattered once is left out of the matrices and added in closed form at
each place with the full phase function: it grows without limit toward the limb
of a thin layer, and what remains is smooth in the directions. The part of a
forward peak that the directions cannot resolve is counted as unscattered
(delta-M scaling, Wiscombe 1977; single scattering after Nakajima and Tanaka
1988).

The reflection factor ``r(mu, mu0, azimuth)`` is one for a matte white surface,
and the contrast of a planet is ``(Rp / a)^2 / pi`` times the integral of
``r mu mu0`` over the part of its disk that is lit and seen.
"""

from __future__ import annotations

from abc import abstractmethod
from functools import partial
from math import factorial
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils import linalg
from hwoutils.constants import Rearth2AU, pc2AU
from hwoutils.conversions import spherical_to_geometric_albedo
from hwoutils.precision import require_float64
from hwoutils.quadrature import gauss_legendre_rule
from jax.scipy.linalg import solve_triangular
from jaxtyping import Array
from scipy.special import lpmv

from .._tables import read_wavenumbers
from .lambertian import lambert_phase

# Places on the lit and seen part of the disk, along longitude and along latitude, for
# light scattered once. The rest is summed over twice as many each way, which costs
# nothing for each wavelength: the sum is one of geometry alone.
_PLACES = 16
# Wavelengths solved at a time; bounds the memory of a solve and of its slope.
_BATCH = 100
# The same for what :func:`in_pieces` cuts.
_PIECE = 2048
# Wavelengths that are solved in one section of a spectrum, for the light of the star
# and for the heat, and the most that a section holds.
_SOLVED, _SOLVED_HEAT, _SECTION = 192, 384, 8192
# Mean way through a layer, in depths, of the light that turns round below it.
_SLANT = 4.0
_NO_STARLIGHT = "the light of the star was not asked for in this solve"
_NO_HEAT = "no heat was given to this solve"
_RIDGE = 1e-10  # tol: algorithm, of the likeness of a column to itself


def _associated_legendre(mu, terms, orders):
    """Normalized associated Legendre functions, shape (terms, orders, len(mu))."""
    out = np.zeros((terms, orders, len(mu)))
    for m in range(terms):
        for ell in range(m, orders):
            norm = np.sqrt(factorial(ell - m) / factorial(ell + m))
            out[m, ell] = norm * lpmv(m, ell, mu)
    return out


def _legendre(x, orders):
    """Legendre polynomials P_0 ... P_(orders-1) at ``x``, along a last axis."""

    # A loop: 256 orders written out take a compiler gigabytes.
    def step(pair, ell):
        lower, value = pair
        higher = ((2 * ell + 1) * x * value - ell * lower) / (ell + 1)
        return (value, higher), lower

    _, values = jax.lax.scan(
        step, (jnp.ones_like(x), x), jnp.arange(1, orders + 1, dtype=x.dtype)
    )
    return jnp.moveaxis(values, 0, -1)


def _tanh_over_root_values(eigenvalues, half):
    """``tanh(half sqrt(x)) / sqrt(x)`` and its derivative in ``x``.

    Both are smooth through ``x = 0``; a series replaces the quotients where
    ``half**2 x`` is small and their terms cancel. A layer that loses nothing
    has an eigenvalue of zero, which round-off may put a little below; far
    below, where only round-off times a huge depth can lead, the value at zero
    is taken.
    """
    x = jnp.where(half**2 * eigenvalues > -1e-2, eigenvalues, 0.0)
    y = half**2 * x
    small = y < 1e-2
    safe = jnp.where(small, 1.0, x)
    root = jnp.sqrt(safe)
    tanh = jnp.tanh(half * root)
    value = jnp.where(
        small,
        half * (1 + y * (-1 / 3 + y * (2 / 15 + y * (-17 / 315 + y * 62 / 2835)))),
        tanh / root,
    )
    slope = jnp.where(
        small,
        half**3 * (-1 / 3 + y * (4 / 15 + y * (-51 / 315 + y * 248 / 2835))),
        (half * (1 - tanh**2) - tanh / root) / (2 * safe),
    )
    return x, value, slope


@jax.custom_jvp
def _tanh_over_root(matrix, half):
    """The matrix function ``tanh(half sqrt(M)) / sqrt(M)`` of a symmetric M >= 0."""
    eigenvalues, vectors = linalg.eigh(matrix, symmetrize_input=False)
    _, value, _ = _tanh_over_root_values(eigenvalues, half)
    return (vectors * value) @ vectors.T


@_tanh_over_root.defjvp
def _tanh_over_root_jvp(primals, tangents):
    """Derivative by divided differences (Daleckii-Krein), finite for equal roots."""
    (matrix, half), (d_matrix, d_half) = primals, tangents
    eigenvalues, vectors = linalg.eigh(matrix, symmetrize_input=False)
    x, value, _ = _tanh_over_root_values(eigenvalues, half)
    gap = eigenvalues[:, None] - eigenvalues[None, :]
    scale = (
        jnp.abs(eigenvalues[:, None])
        + jnp.abs(eigenvalues[None, :])
        + 1.0 / jnp.maximum(1.0, half) ** 2
    )
    close = jnp.abs(gap) <= jnp.finfo(eigenvalues.dtype).eps ** (1 / 3) * scale
    _, _, slope = _tanh_over_root_values(
        (eigenvalues[:, None] + eigenvalues[None, :]) / 2, half
    )
    divided = jnp.where(
        close,
        slope,
        (value[:, None] - value[None, :]) / jnp.where(close, 1.0, gap),
    )
    rotated = vectors.T @ ((d_matrix + d_matrix.T) / 2) @ vectors
    # d/dhalf of tanh(half sqrt(x)) / sqrt(x) is 1 - tanh^2.
    in_half = 1 - x * value**2
    tangent = divided * rotated + jnp.diag(in_half * d_half)
    return (vectors * value) @ vectors.T, vectors @ tangent @ vectors.T


def _layer(depth, E, F):
    """Reflection and transmission matrices of one homogeneous layer."""
    identity = jnp.eye(E.shape[0], dtype=E.dtype)
    low = jnp.linalg.cholesky(E, symmetrize_input=False)
    g = _tanh_over_root(low.T @ F @ low, depth / 2)
    scaled = low @ g
    Y = scaled @ low.T
    Z = F @ solve_triangular(low.T, scaled.T, lower=False).T
    plus = jnp.linalg.solve(identity + Z, identity)
    minus = jnp.linalg.solve(identity + Y, identity)
    return plus - minus, plus + minus - identity


def _cut(moments, n):
    """Moments that ``n`` directions resolve, and the one after them, as the cut."""
    padded = jnp.zeros((2 * n + 1, *moments.shape[1:]), moments.dtype)
    count = min(2 * n + 1, moments.shape[0])
    padded = padded.at[:count].set(moments[:count])
    return padded[: 2 * n], padded[2 * n]


def _layer_matrices(depth, share, moments, n, terms):
    """Reflection and transmission of every layer at one wavelength.

    Args:
        depth: Layer depths, top first, shape (layers,).
        share: Share of each layer's depth scattered by each kind, (kinds, layers).
        moments: Legendre moments of each kind's phase function, (order, kinds).
        n: Directions per hemisphere.
        terms: Azimuth terms.

    Returns:
        Reflection, transmission and the scattering straight back, each
        ``(terms, layers, n, n)``; the scaled depths ``(layers,)``; and the factor
        ``1 - share . cut`` of each layer, ``(layers,)``.
    """
    dtype = depth.dtype
    orders = 2 * n
    mu, w = gauss_legendre_rule(0, 1, n)
    degree, azimuth = np.arange(orders), np.arange(terms)
    odd = jnp.asarray(((degree[None, :] + azimuth[:, None]) % 2), dtype)
    X = jnp.asarray(_associated_legendre(mu, terms, orders) * np.sqrt(w / mu), dtype)
    diagonal = jnp.diag(1 / jnp.asarray(mu, dtype))

    resolved, cut = _cut(moments, n)
    keep = 1 - cut @ share
    scaled = keep * depth
    # Kernel coefficients (2l + 1) of the scattering that remains, per layer.
    coefficient = (2 * jnp.arange(orders, dtype=dtype) + 1)[:, None] * (resolved - cut)
    coefficient = (coefficient @ share).T / keep[:, None]  # (layers, order)

    def operators(c, parity, basis):
        kernel = jnp.einsum("l,li,lj->ij", c * parity, basis, basis)
        return diagonal - kernel

    def term(parity_odd, basis):
        E = jax.vmap(operators, (0, None, None))(coefficient, parity_odd, basis)
        F = jax.vmap(operators, (0, None, None))(coefficient, 1 - parity_odd, basis)
        return E, F

    E, F = jax.vmap(term)(odd, X)  # (terms, layers, n, n)
    reflection, transmission = jax.vmap(jax.vmap(_layer), (None, 0, 0))(scaled, E, F)
    return reflection, transmission, (E - F) / 2, scaled, keep


def _matrices(depth, share, moments, ground, n):
    """Solve one wavelength for the light of the star.

    The arguments are those of :func:`_layer_matrices`, and the albedo of the ground.

    Returns:
        Azimuth terms of the reflection factor without light scattered once,
        ``(n, n, n)``; the scaled depths ``(layers,)``; and the factor
        ``1 - share . cut`` of each layer, ``(layers,)``.
    """
    dtype = depth.dtype
    mu, w = gauss_legendre_rule(0, 1, n)
    reflection, transmission, back, scaled, keep = _layer_matrices(
        depth, share, moments, n, n
    )
    # Light scattered once at the nodes, to be taken out of the matrices.
    stream = jnp.asarray(mu, dtype)
    air = 1 / stream[:, None] + 1 / stream[None, :]
    above = jnp.cumulative_sum(scaled[:-1], include_initial=True)
    seen = jnp.exp(-air * above[:, None, None]) * -jnp.expm1(
        -air * scaled[:, None, None]
    )
    once = jnp.sum(back / air * seen, axis=1)  # (terms, n, n)

    v = jnp.sqrt(jnp.asarray(w * mu, dtype))
    identity = jnp.eye(n, dtype=dtype)

    def add(below, layer):
        r, t = layer
        return r + t @ jnp.linalg.solve(identity - below @ r, below @ t), None

    def stack(m, r, t):
        # A matte ground sends the same light into every direction: first term only.
        start = jnp.where(m == 0, 2 * ground, 0.0) * jnp.outer(v, v)
        total, _ = jax.lax.scan(add, start, (r, t), reverse=True)
        return total

    total = jax.vmap(stack)(jnp.arange(n), reflection, transmission)
    return (total - once) / (2 * jnp.outer(v, v)), scaled, keep


def _heat(depth, share, moments, ground, heat, ground_heat, n):
    """Heat that leaves the top at one wavelength, on ``n`` directions.

    Each layer of one temperature sends ``(v - r v - t v) B`` up and down, which is what
    it does not reflect or let through of even light ``B``. Light from below and its own
    light are added to the stack from the ground up, as the matrices are.

    Args:
        depth: As in :func:`_layer_matrices`.
        share: As there.
        moments: As there.
        ground: Albedo of the ground, scalar.
        heat: Black-body radiance at the temperature of each layer, (layers,).
        ground_heat: The same for the ground, scalar.
        n: Directions per hemisphere.

    Returns:
        Radiance toward each direction, ``(n,)``.
    """
    mu, w = gauss_legendre_rule(0, 1, n)
    v = jnp.sqrt(jnp.asarray(w * mu, depth.dtype))
    identity = jnp.eye(n, dtype=depth.dtype)
    reflection, transmission, *_ = _layer_matrices(depth, share, moments, n, 1)

    def add(below, layer):
        below, up = below
        r, t, emitted = layer
        own = (v - r @ v - t @ v) * emitted
        sides = jnp.column_stack([below @ t, up + below @ own])
        sides = jnp.linalg.solve(identity - below @ r, sides)
        return (r + t @ sides[:, :n], own + t @ sides[:, n]), None

    start = 2 * ground * jnp.outer(v, v), (1 - ground) * ground_heat * v
    (_, up), _ = jax.lax.scan(
        add, start, (reflection[0], transmission[0], heat), reverse=True
    )
    return up / v


def _thinned(depth, share, moments, n):
    """Depths after the cut for ``n`` directions, and the share of them that absorbs."""
    keep = 1 - _cut(moments, n)[1] @ share
    return keep * depth, (1 - share.sum(0)) / keep


def _unscattered(scaled, absorbs, ground, heat, ground_heat, mu, w):
    """Heat that no layer scatters, exact toward every direction ``mu``.

    Args:
        scaled: Layer depths, (layers,).
        absorbs: Share of each that absorbs, and so shines, (layers,).
        ground: Albedo of the ground.
        heat: As in :func:`_heat`.
        ground_heat: As in :func:`_heat`.
        mu: Cosines of the directions, (n,).
        w: Their weights, for what the ground sends back.

    Returns:
        Radiance toward each direction, ``(n,)``.
    """
    mu, w = (jnp.asarray(a, scaled.dtype) for a in (mu, w))
    scaled = scaled[:, None]
    emitted = (absorbs * heat)[:, None] * -jnp.expm1(-scaled / mu)
    above = jnp.cumsum(scaled, 0) - scaled
    below = jnp.cumsum(scaled[::-1], 0)[::-1] - scaled
    down = jnp.sum(emitted * jnp.exp(-below / mu), 0)
    up = (1 - ground) * ground_heat + ground * 2 * jnp.sum(w * mu * down)
    through = jnp.exp(-jnp.sum(scaled) / mu)
    return jnp.sum(emitted * jnp.exp(-above / mu), 0) + up * through


def _heat_unscattered(depth, share, moments, ground, heat, ground_heat, n):
    """The part of :func:`_heat` that no layer scatters, on its directions."""
    layers = _thinned(depth, share, moments, n)
    return _unscattered(
        *layers, ground, heat, ground_heat, *gauss_legendre_rule(0, 1, n)
    )


def _lit_places(phase_angle_rad, count):
    """Places on the lit and seen part of the disk (Horak 1950).

    The equator here is the great circle through the places under the star and under the
    observer. Returns the longitude from the observer toward the star, the sine of the
    latitude on one half of the planet, and the solid angle of both halves, each of
    shape ``(count ** 2,)``.
    """
    x, wx = np.polynomial.legendre.leggauss(count)
    y, wy = gauss_legendre_rule(0, 1, count)
    x, y = (a.ravel() for a in np.meshgrid(x, y, indexing="ij"))
    weight = 2 * np.outer(wx, wy).ravel()
    dtype = phase_angle_rad.dtype
    x, y, weight = (jnp.asarray(a, dtype) for a in (x, y, weight))
    # Longitude from the place under the observer.
    half = (jnp.pi - phase_angle_rad) / 2
    return phase_angle_rad / 2 + half * x, y, half * weight


def _disk(phase_angle_rad, count):
    """Directions at the places of :func:`_lit_places`.

    Returns ``mu``, ``mu0``, the cosine of the azimuth between the ways to the
    star and to the observer, and the solid angle of each place.
    """
    longitude, y, solid = _lit_places(phase_angle_rad, count)
    c = jnp.sqrt(1 - y * y)
    mu = c * jnp.cos(longitude)
    mu0 = c * jnp.cos(longitude - phase_angle_rad)
    across = jnp.sqrt((1 - mu**2) * (1 - mu0**2))
    cos_azimuth = jnp.clip((jnp.cos(phase_angle_rad) - mu * mu0) / across, -1.0, 1.0)
    return mu, mu0, cos_azimuth, solid


def _before_new(phase_angle_rad):
    """Keep off new phase, where the lit disk has no width."""
    limit = jnp.pi - jnp.sqrt(jnp.finfo(phase_angle_rad.dtype).eps)
    return jnp.clip(phase_angle_rad, 0.0, limit)


def _interpolation(nodes, at):
    """Lagrange weights of the direction nodes at ``at``, shape at + (n,)."""
    others = ~np.eye(len(nodes), dtype=bool)
    nodes = jnp.asarray(nodes, at.dtype)
    ratio = (at[..., None, None] - nodes) / jnp.where(
        others, nodes[:, None] - nodes[None, :], 1.0
    )
    return jnp.prod(jnp.where(others, ratio, 1.0), axis=-1)


def _azimuth_basis(cos_azimuth, terms):
    """``(2 - delta_m0) cos(m (pi - azimuth))``, along a new last axis.

    The reflection matrices take the way the light goes as reference, and light
    goes on where the azimuth between star and observer is 180 degrees. The
    Chebyshev recurrence in ``-cos(azimuth)`` needs no inverse cosine.
    """
    x = -cos_azimuth
    values = [jnp.ones_like(x), x]
    for _ in range(2, terms):
        values.append(2 * x * values[-1] - values[-2])
    scale = np.full(terms, 2.0)
    scale[0] = 1.0
    return jnp.stack(values[:terms], -1) * jnp.asarray(scale, x.dtype)


def _once(phase, share, depth, keep, mu, mu0):
    """Reflection factor of light scattered once, shape of ``mu``.

    Args:
        phase: Each kind's phase function at the scattering angle, shape
            broadcastable to ``mu.shape + (kinds,)``.
        share: Share scattered by each kind, (kinds, layers).
        depth: Scaled layer depths, (layers,).
        keep: Factor ``1 - share . cut`` of each layer, (layers,).
        mu: Cosine toward the observer, any shape.
        mu0: Cosine toward the star, same shape.
    """
    air = (1 / mu + 1 / mu0)[..., None]
    above = jnp.cumulative_sum(depth[:-1], include_initial=True)
    each = jnp.exp(-air * above) * -jnp.expm1(-air * depth)
    scattered = phase @ share / keep
    return jnp.sum(scattered * each, -1) / (4 * (mu + mu0))


class PlaceParts(NamedTuple):
    """Part of each column at the places of the lit disk, ``(C,) + phases + (places,)``.

    Attributes:
        coarse: At ``n ** 2`` places, for light scattered once.
        fine: At ``4 n ** 2`` places, for the rest.
    """

    coarse: Array
    fine: Array


class AbstractResponse(eqx.Module):
    """What columns of layers over a ground send out, for all phase angles at once.

    ``C`` counts the columns. A planet whose face is a mix of them is read with
    ``cover``, the part of the face under each.
    """

    @property
    @abstractmethod
    def lights(self) -> tuple[str, ...]:
        """The lights that were solved, of ``"reflected"`` and ``"own"``."""

    @abstractmethod
    def contrast_curve(self, phase_angle_rad, cover=None) -> Array:
        """Contrast of a planet of ``Rp = a`` at each phase angle and wavelength.

        Args:
            phase_angle_rad: Star-planet-observer phase angles [rad], any shape.
            cover: Part of each column, shape ``(C,)``, or ``(C,)`` and the shape of
                the phase angles if it changes. For a map a :class:`PlaceParts`.
                None gives every column by itself.

        Returns:
            Shape ``(C,) + phase_angle_rad.shape + (waves,)``, and without ``C`` if a
            cover is given. A matte white ball gives 2/3 of Lambert's phase function.
            Multiply by ``(Rp / a)**2``.
        """

    @abstractmethod
    def _flux(self) -> Array:
        """Heat flux of every column, shape ``(C, waves)``."""

    @abstractmethod
    def _toward(self, mu) -> Array:
        """Radiance toward ``mu`` times pi, shape ``(C, waves)`` and that of ``mu``."""

    def heat_flux(self, cover=None) -> Array:
        """Heat that leaves a unit of the surface into the half space above it.

        Args:
            cover: Part of each column, shape ``(C,)`` or ``(C, times)``. A third axis
                has the parts in rings of the disk round the observer, at Gauss nodes of
                the cosine. None gives every column by itself.

        Returns:
            Flux in the unit of the radiance times steradian, ``pi B`` for a black
            body, shape ``(C, waves)``. With a cover ``(waves,)`` or ``(times, waves)``.
        """
        flux = self._flux()
        if cover is None:
            return flux
        cover = jnp.asarray(cover, flux.dtype)
        if cover.ndim < 3:
            return jnp.einsum("c...,cw->...w", cover, flux)
        mu, w = gauss_legendre_rule(0, 1, cover.shape[-1])
        part = cover * jnp.asarray(2 * mu * w, flux.dtype)
        return jnp.einsum("ctr,cwr->tw", part, self._toward(jnp.asarray(mu)))


def _solved_lights(reflected, own):
    """Names of the lights whose arrays are there."""
    solved = {"own": own, "reflected": reflected}
    return tuple(name for name, value in solved.items() if value is not None)


def _mix(columns, cover):
    """Mix the columns along the first axis by their part of the face."""
    if cover is None:
        return columns
    cover = jnp.asarray(cover, columns.dtype)
    spare = columns.ndim - cover.ndim
    return jnp.sum(cover.reshape(cover.shape + (1,) * spare) * columns, 0)


class Response(AbstractResponse):
    """What columns of layers over a ground send out, for every pair of directions.

    Made by ``respond``. Every array starts with one entry for each column, ``C``, and
    the wavelengths come next. A planet whose face is a mix of the columns is read with
    ``cover``, the part of the face under each of them.

    Attributes:
        matrices: Azimuth terms of the reflection factor on the direction nodes,
            without light scattered once, (C, waves, n, n, n), or None if the light of
            the star was not asked for.
        depth: Layer depths after the cut of the forward peak, (C, waves, layers).
        keep: Factor by which the cut scaled each depth, (C, waves, layers).
        share: Share of each layer's uncut depth scattered by each kind,
            (C, waves, kinds, layers).
        moments: Legendre moments of each kind, (C, order, kinds, waves or 1).
        heat: Radiance that leaves the top toward each direction node, in the unit of
            the radiance that was given, (C, waves, n), or None without heat.
    """

    matrices: Array | None
    depth: Array
    keep: Array
    share: Array
    moments: Array
    heat: Array | None = None

    @property
    def lights(self) -> tuple[str, ...]:
        """The lights that were solved."""
        return _solved_lights(self.matrices, self.heat)

    def _solved(self):
        """What a read of the star's light takes, for a map over the columns."""
        if self.matrices is None:
            raise ValueError(_NO_STARLIGHT)
        return self.matrices, self.depth, self.keep, self.share, self.moments

    @eqx.filter_jit
    def reflection_factor(self, mu, mu0, cos_azimuth, cover=None) -> Array:
        """Reflection factor at single places.

        Args:
            mu: Cosine of the angle from the normal to the observer, (places,).
            mu0: Cosine of the angle from the normal to the star, (places,).
            cos_azimuth: Cosine of the azimuth between the ways to the star and
                to the observer, (places,).
            cover: Part of each column, (C,) or (C, places), or None for every column
                by itself.

        Returns:
            ``r``, one for a matte white surface, shape ``(C, places, waves)``, and
            without ``C`` if a cover is given.
        """
        solved = self._solved()
        dtype = self.matrices.dtype
        mu, mu0, cos_azimuth = jnp.broadcast_arrays(
            *(jnp.atleast_1d(jnp.asarray(a, dtype)) for a in (mu, mu0, cos_azimuth))
        )
        # At the limb the way through a layer has no end, and the limit is finite.
        mu, mu0 = (jnp.maximum(x, jnp.finfo(dtype).eps) for x in (mu, mu0))
        n = self.matrices.shape[-1]
        nodes = gauss_legendre_rule(0, 1, n)[0]
        a, b = _interpolation(nodes, mu), _interpolation(nodes, mu0)
        basis = _azimuth_basis(cos_azimuth, n)
        sines = jnp.sqrt((1 - mu**2) * (1 - mu0**2))
        cos_angle = -(mu * mu0 + sines * cos_azimuth)
        legendre = _legendre(cos_angle, self.moments.shape[1])

        def of_column(column):
            matrices, depth, keep, share, moments = column

            def at_wave(i):
                many = jnp.einsum("pm,pi,mij,pj->p", basis, a, matrices[i], b)
                phase = _phase(legendre, moments, i)
                return many + _once(phase, share[i], depth[i], keep[i], mu, mu0)

            return jax.lax.map(at_wave, jnp.arange(len(depth)), batch_size=_BATCH).T

        return _mix(jax.lax.map(of_column, solved), cover)

    @eqx.filter_jit
    def contrast_curve(self, phase_angle_rad, cover=None) -> Array:
        """Contrast of a planet of ``Rp = a`` at each phase angle and wavelength.

        Args:
            phase_angle_rad: Star-planet-observer phase angles [rad], any shape.
            cover: Part of each column, shape ``(C,)``, or ``(C,)`` and the shape of
                the phase angles if it changes. For a map a :class:`PlaceParts`.
                None gives every column by itself.

        Returns:
            Shape ``(C,) + phase_angle_rad.shape + (waves,)``, and without ``C`` if a
            cover is given. A matte white ball gives 2/3 of Lambert's phase function.
            Multiply by ``(Rp / a)**2``.
        """
        solved = self._solved()
        angle = jnp.asarray(phase_angle_rad, self.matrices.dtype)
        flat = _before_new(angle.reshape(-1))
        n = self.matrices.shape[-1]
        nodes = gauss_legendre_rule(0, 1, n)[0]
        mapped = isinstance(cover, PlaceParts)
        count = round(cover.coarse.shape[-1] ** 0.5) if mapped else _PLACES
        shape = len(self.matrices), flat.size, -1
        # A column weighs at every place as much as the cover has of it there.
        whole = jnp.ones((*shape[:2], 1), angle.dtype)
        here, finely = (
            (jnp.asarray(part, angle.dtype).reshape(shape) for part in cover)
            if mapped
            else (whole, whole)
        )

        def integrated(at_phase):
            """Integrate over the disk what is linear in the matrices.

            Args:
                at_phase: A phase angle, and the parts ``(C, places)`` there.

            Returns:
                Shape ``(C, n, n, n)``.
            """
            phase, part = at_phase
            mu, mu0, cos_azimuth, solid = _disk(phase, 2 * count)
            return jnp.einsum(
                "cq,qm,qi,qj->cmij",
                part * solid * mu * mu0 / jnp.pi,
                _azimuth_basis(cos_azimuth, n),
                _interpolation(nodes, mu),
                _interpolation(nodes, mu0),
            )

        kernel = jax.lax.map(integrated, (flat, finely.swapaxes(0, 1)), batch_size=16)
        kernel = kernel.swapaxes(0, 1)  # (C, phases, n, n, n)
        disk = partial(_disk, count=count)
        mu, mu0, _, solid = jax.vmap(disk)(flat)  # (phases, places)
        weight = solid * mu * mu0 / jnp.pi
        weights = weight * here
        # The scattering angle is the same at every place of the disk.
        legendre = _legendre(-jnp.cos(flat), self.moments.shape[1])
        # Each wavelength holds phases x places x layers: fewer at a time for
        # many phases.
        batch = max(1, _BATCH * 12 // max(weight.size // 64, 12))

        def of_column(column):
            (matrices, depth, keep, share, moments), weight, kernel = column

            # The reverse slope reads a batch again, and keeps nothing of its places.
            @jax.checkpoint
            def at_wave(i):
                many = jnp.einsum("pmij,mij->p", kernel, matrices[i])
                phase = _phase(legendre, moments, i)[:, None, :]
                single = _once(phase, share[i], depth[i], keep[i], mu, mu0)
                return many + jnp.sum(weight * single, -1)

            curve = jax.lax.map(at_wave, jnp.arange(len(depth)), batch_size=batch)
            return curve.T.reshape((*angle.shape, -1))

        curves = jax.lax.map(of_column, (solved, weights, kernel))
        return curves.sum(0) if mapped else _mix(curves, cover)

    def radiance(self, mu, cover=None) -> Array:
        """Heat that a place sends toward the observer.

        Args:
            mu: Cosine of the angle from the normal to the observer, (places,).
            cover: As in :meth:`reflection_factor`.

        Returns:
            Radiance in the unit that was given, shape ``(C, places, waves)``, and
            without ``C`` if a cover is given.
        """
        toward = self._toward(jnp.atleast_1d(jnp.asarray(mu))) / jnp.pi
        return _mix(toward.swapaxes(1, 2), cover)

    def _toward(self, mu) -> Array:
        """The heat between its direction nodes."""
        heat = self._heat()
        nodes = gauss_legendre_rule(0, 1, heat.shape[-1])[0]
        weights = _interpolation(nodes, mu.astype(heat.dtype))
        return jnp.pi * jnp.einsum("pn,cwn->cwp", weights, heat)

    def _flux(self) -> Array:
        """Integral of the radiance over the directions."""
        heat = self._heat()
        mu, w = gauss_legendre_rule(0, 1, heat.shape[-1])
        return heat @ jnp.asarray(2 * np.pi * mu * w, heat.dtype)

    def _heat(self):
        """The heat, if it was asked for."""
        if self.heat is None:
            raise ValueError(_NO_HEAT)
        return self.heat


def _phase(legendre, moments, i):
    """Each kind's phase function at wavelength ``i``, shape angle + (kinds,).

    Args:
        legendre: Legendre polynomials at the scattering angles, angle + (order,).
        moments: Moments of each kind, (order, kinds, waves or 1).
        i: The wavelength.
    """
    moments = moments[..., i if moments.shape[-1] > 1 else 0]
    degree = jnp.arange(moments.shape[0], dtype=moments.dtype)
    return legendre @ ((2 * degree + 1)[:, None] * moments)


class _Column(eqx.Module):
    """The layers of one or of all columns, wavelengths before layers.

    The shapes are those of one column. The heat is None if none is asked for.

    Attributes:
        depth: ``(waves, layers)``.
        share: ``(waves, kinds, layers)``.
        moments: ``(order, kinds, waves or 1)``.
        ground: ``(waves,)``.
        heat: ``(waves, layers)``.
        ground_heat: ``(waves,)``.
    """

    depth: Array
    share: Array
    moments: Array
    ground: Array
    heat: Array | None
    ground_heat: Array | None

    def at(self, i):
        """Give the values of one wavelength.

        Args:
            i: Its index.

        Returns:
            Depth, share, moments and ground, and the heat of both if there is any.
        """
        k = i if self.moments.shape[-1] > 1 else 0
        own = () if self.heat is None else (self.heat[i], self.ground_heat[i])
        return self.depth[i], self.share[i], self.moments[..., k], self.ground[i], *own


def _as_columns(depth, share, moments, ground, heat, ground_heat):
    """Give the arguments of :func:`respond` one precision and one order of axes."""
    require_float64("A solve with directions")
    if (heat is None) != (ground_heat is None):
        raise ValueError("give the heat of the layers and of the ground together")
    # The widest float, which the line above made float64.
    dtype = jax.dtypes.canonicalize_dtype(float)
    depth, share, moments, ground = (
        jnp.asarray(a, dtype) for a in (depth, share, moments, ground)
    )
    if moments.ndim == 3:
        moments = moments[..., None]
    sizes = len(depth), depth.shape[-1]
    if heat is not None:
        heat = jnp.broadcast_to(jnp.asarray(heat, dtype), depth.shape)
        heat = jnp.moveaxis(heat, -1, 1)
        ground_heat = jnp.broadcast_to(jnp.asarray(ground_heat, dtype), sizes)
    return _Column(
        jnp.moveaxis(depth, -1, 1),
        jnp.moveaxis(share, -1, 1),
        moments,
        jnp.broadcast_to(ground, sizes),
        heat,
        ground_heat,
    )


def _each_column(solve, columns: _Column, starlight: bool):
    """Solve one column after the other, and keep only what they answer."""
    if len(columns.depth) == 1:
        one = solve(jax.tree.map(lambda x: x[0], columns))
        solved = jax.tree.map(lambda x: x[None], one)
    else:
        # The reverse slope solves a column again, or it would hold all of them.
        solved = jax.lax.map(jax.checkpoint(solve), columns)
    matrices, depth, keep, heat = solved
    return Response(
        matrices if starlight else None,
        depth,
        keep,
        columns.share,
        columns.moments,
        heat,
    )


def _scaled(column: _Column, directions):
    """Depths after the cut of the forward peak, and the factor of the cut."""
    _, cut = _cut(column.moments, directions)
    cut = jnp.broadcast_to(cut, (len(cut), len(column.depth)))
    keep = 1 - jnp.einsum("kw,wkl->wl", cut, column.share)
    return keep * column.depth, keep


def _solve_all(column: _Column, directions, starlight):
    """Solve every wavelength of a column."""

    def at_wave(i):
        *layers, ground = column.at(i)[:4]
        both = [None, None]
        if starlight:
            both[0] = _matrices(*layers, ground, directions)[0]
        if column.heat is not None:
            both[1] = _heat(*column.at(i), directions)
        return both

    waves = jnp.arange(len(column.depth))
    matrices, heat = jax.lax.map(jax.checkpoint(at_wave), waves, batch_size=_BATCH)
    return matrices, *_scaled(column, directions), heat


# A loop outside of a compiled function is a new program at every call.
@eqx.filter_jit
def respond(
    depth,
    share,
    moments,
    ground,
    heat=None,
    ground_heat=None,
    *,
    directions: int,
    starlight: bool = True,
) -> Response:
    """Solve columns of layers over a matte ground, once for all phase angles.

    Args:
        depth: Optical depth of each layer, top first, shape (columns, layers, waves).
        share: Share of each layer's depth that each kind of scatterer scatters,
            shape (columns, kinds, layers, waves). The sum over kinds is the single
            scattering albedo, between 0 and 1.
        moments: Legendre moments ``chi_l`` of each kind's phase function
            ``sum_l (2 l + 1) chi_l P_l(cos)``, with ``chi_0 = 1``, shape
            (columns, order, kinds) or (columns, order, kinds, waves). Moments past
            ``order`` are zero; give enough for the series to reach the phase function.
        ground: Albedo of the ground, shape (columns, waves).
        heat: Radiance of a black body at the temperature of each layer, in any unit,
            shape (columns, layers, waves), or None for the light of the star alone.
        ground_heat: The same for the ground, shape (columns, waves).
        directions: Gauss directions per hemisphere, also the number of azimuth
            terms. At least 2.
        starlight: Whether the light of the star is solved. Without it only the heat is.

    Returns:
        A :class:`Response`.

    Raises:
        hwoutils.precision.PrecisionError: If float64 is not enabled.
    """
    columns = _as_columns(depth, share, moments, ground, heat, ground_heat)
    return _each_column(
        lambda column: _solve_all(column, directions, starlight), columns, starlight
    )


def _shares_of_solved(absorbed, turning, rest, count):
    """Choose the points of a section to solve, and mix every point from them.

    With the scattering held, what a column sends back is a sum over the paths of the
    light, each dimmed by ``exp`` of the absorption along it. So two columns are alike
    by the mean, over paths, of what both let through together. Paths that turn round
    in one layer and cross those above it at slants of an exponential law give
    ``1 / (1 + slant (a + b))``. Columns are taken one by one, each time the one that
    those before it say least about, and a mix of the solved answers is the least
    squares estimate of all others.

    Args:
        absorbed: Absorption on the way down to each layer, (layers, points).
        turning: Share of the light that turns round in each layer, (layers,).
        rest: All else in which two columns differ, each of order one, (what, points).
        count: How many points are solved.

    Returns:
        The chosen points ``(count,)``, and the weight of each of them in every
        point, ``(points, count)``.
    """

    def alike(absorbed, rest, j):
        smooth = jnp.exp(-((rest - rest[:, j, None]) ** 2).sum(0) / 8)
        both = absorbed + absorbed[:, j, None]
        return smooth * (turning @ (1 / (1 + _SLANT * both)))

    fixed = jax.lax.stop_gradient((absorbed, rest))

    def choose(state, i):
        left, known = state
        j = jnp.argmax(left)
        column = alike(*fixed, j) - known[:, j] @ known
        column = column / jnp.sqrt(jnp.maximum(left[j], _RIDGE))
        return (jnp.maximum(left - column**2, 0.0), known.at[i].set(column)), j

    start = jax.lax.stop_gradient(turning) @ (1 / (1 + 2 * _SLANT * fixed[0]))
    known = jnp.zeros((count, start.size), start.dtype)
    _, chosen = jax.lax.scan(choose, (start, known), jnp.arange(count))
    # Compared again in the backward pass, which else would keep every layer.
    each = jax.checkpoint(lambda j: alike(absorbed, rest, j))
    likeness = jax.lax.map(each, chosen)  # (count, points)
    among = likeness[:, chosen] + _RIDGE * jnp.eye(count, dtype=start.dtype)
    return chosen, jax.scipy.linalg.solve(among, likeness, assume_a="pos").T


def _sections(waves: int):
    """Points of every section, (sections, points). The last ones may overlap."""
    count = -(-waves // _SECTION)
    size = -(-waves // count)
    first = np.linspace(0, waves - size, count).round().astype(int)
    return first[:, None] + np.arange(size)


def _mixed(column: _Column, points, count, relative_heat=None):
    """Points to solve in every section and their weights in all the others.

    Args:
        column: The layers.
        points: From :func:`_sections`.
        count: How many points are solved in each section.
        relative_heat: None to compare the light of the star. Else the heat of the
            layers ``(waves, layers)`` and of the ground ``(waves,)``, of order one.

    Returns:
        The solved points ``(sections, count)``, and the weights
        ``(sections, points, count)``.
    """
    waves = len(column.depth)
    first = column.moments[min(1, len(column.moments) - 1)]
    straight = 1 - first if len(column.moments) > 1 else 0 * first + 1
    straight = jnp.broadcast_to(straight, (len(straight), waves))
    depth = column.depth.T
    scattered = depth * jnp.einsum("wkl,kw->lw", column.share, straight)
    absorbed = depth * (1 - column.share.sum(1)).T
    place = jnp.linspace(-1.0, 1.0, points.shape[1])

    def section(at):
        turned = scattered[:, at].mean(1)
        above = jnp.cumsum(turned)
        # Inside a cloud the way is longer than down and up again.
        ways = [
            jnp.cumsum(absorbed[:, at] * w[:, None], 0)
            for w in (1 + 0 * above, 1 + above)
        ]
        turned = turned / jnp.where(above[-1] > 0, above[-1], 1.0)
        turning = jnp.append(turned, 0.05 + 0.3 * jnp.exp(-above[-1]))
        turning = jnp.tile(turning / turning.sum() / 2, 2)
        if relative_heat is not None:
            # Heat counts from where it comes, half of the weight.
            air, ground = relative_heat
            way = ways[0]
            born = (
                absorbed[:, at] * air[at].T * jnp.exp(-1.66 * (way - absorbed[:, at]))
            )
            below = (1 - column.ground[at]) * ground[at] * jnp.exp(-1.66 * way[-1])
            born = jnp.append(born.mean(1), below.mean())
            born = born / jnp.where(born.sum() > 0, born.sum(), 1.0)
            turning = (turning + jnp.append(born, 0 * born)) / 2
        ways = [jnp.concatenate([way, way[-1:]]) for way in ways]
        thick = jnp.log1p(scattered[:, at].sum(0))
        rest = jnp.stack([place, 2 * column.ground[at], thick])
        return _shares_of_solved(jnp.concatenate(ways), turning, rest, count)

    chosen, weights = jax.lax.map(section, jnp.asarray(points))
    return jnp.take_along_axis(jnp.asarray(points), chosen, 1), weights


def _spread(points, values, waves):
    """Put the values of overlapping sections on the whole spectrum."""
    whole = jnp.zeros((waves, *values.shape[2:]), values.dtype)
    return whole.at[points].set(values)


def _mix_starlight(column: _Column, points, directions):
    """Azimuth terms of every wavelength, from those of a few."""
    solved, weights = _mixed(column, points, _SOLVED)

    def at_wave(i):
        return _matrices(*column.at(i)[:4], directions)[0]

    exact = jax.lax.map(jax.checkpoint(at_wave), solved.ravel(), batch_size=_BATCH)
    exact = exact.reshape(*solved.shape, *exact.shape[1:])
    mixed = jnp.einsum("cps,csmij->cpmij", weights, exact)
    return _spread(points, mixed, len(column.depth))


def _mix_heat(column: _Column, points, directions):
    """Radiance of every wavelength: what is easy exactly, and the rest from a few.

    Heat that is not scattered is exact in every direction. The scattered rest is
    solved in two directions at every wavelength and read on a straight line in ``mu``.
    What that misses is small, and is mixed from wavelengths with all directions.
    """
    nodes, two = (gauss_legendre_rule(0, 1, n)[0] for n in (directions, 2))
    ahead = jnp.asarray((nodes - two[0]) / (two[1] - two[0]), column.depth.dtype)

    @jax.checkpoint
    def easy(i):
        layers = column.at(i)
        rest = _heat(*layers, 2) - _heat_unscattered(*layers, 2)
        straight = rest[0] + ahead * (rest[1] - rest[0])
        return _heat_unscattered(*layers, directions) + straight

    @jax.checkpoint
    def exact(i):
        return _heat(*column.at(i), directions)

    waves = len(column.depth)
    near = jax.lax.map(easy, jnp.arange(waves), batch_size=_BATCH)
    # Errors are mixed relative to the hottest layer, or a steep Planck law would count.
    hottest = jnp.maximum(column.heat.max(1), column.ground_heat)
    hottest = jax.lax.stop_gradient(jnp.where(hottest > 0, hottest, 1.0))
    relative = column.heat / hottest[:, None], column.ground_heat / hottest
    solved, weights = _mixed(column, points, _SOLVED_HEAT, relative)
    flat = solved.ravel()
    missed = jax.lax.map(exact, flat, batch_size=_BATCH) - near[flat]
    missed = (missed / hottest[flat, None]).reshape(*solved.shape, -1)
    mixed = jnp.einsum("cps,csn->cpn", weights, missed)
    return near + _spread(points, mixed, waves) * hottest[:, None]


@eqx.filter_jit
def respond_spectrum(
    depth,
    share,
    moments,
    ground,
    heat=None,
    ground_heat=None,
    *,
    directions: int,
    starlight: bool = True,
) -> Response:
    """Solve a spectrum: as :func:`respond`, for wavelengths in order on a fine grid.

    A grid that resolves the lines of a gas has a hundred thousand points, and their
    columns differ in little but the depth of the gas. In each section of the spectrum
    192 points are solved for the light of the star and 384 for the heat, and all others
    are mixed from them. Light scattered once is exact at every point, as in
    :func:`respond`, and so is heat that is not scattered. Up to 384 wavelengths are
    all solved.

    Args:
        depth: As in :func:`respond`, with the wavelengths in order.
        share: As in :func:`respond`. What scatters may change along the spectrum as
            smoothly as the scattering of a gas or a cloud does.
        moments: As in :func:`respond`.
        ground: As in :func:`respond`.
        heat: As in :func:`respond`.
        ground_heat: As in :func:`respond`.
        directions: As in :func:`respond`.
        starlight: As in :func:`respond`.

    Returns:
        A :class:`Response`.
    """
    columns = _as_columns(depth, share, moments, ground, heat, ground_heat)
    waves = columns.depth.shape[1]
    points = _sections(waves)

    def solve(column):
        if waves <= 2 * _SOLVED:
            return _solve_all(column, directions, starlight)
        return (
            _mix_starlight(column, points, directions) if starlight else None,
            *_scaled(column, directions),
            None if heat is None else _mix_heat(column, points, directions),
        )

    return _each_column(solve, columns, starlight)


class EvenResponse(AbstractResponse):
    """What columns send out, solved in two streams, one up and one down.

    Made by ``respond_evenly``. The light of the star comes evenly from all sides, so
    the spectrum is the same at every phase angle.

    Attributes:
        reflectivity: Share of even light that comes back, ``(C, waves)``, or None.
        flux: Heat that leaves, in the unit of the radiance times steradian,
            ``(C, waves)``, or None.
    """

    reflectivity: Array | None
    flux: Array | None

    @property
    def lights(self) -> tuple[str, ...]:
        """The lights that were solved."""
        return _solved_lights(self.reflectivity, self.flux)

    def contrast_curve(self, phase_angle_rad, cover=None) -> Array:
        """The share that comes back, as a matte ball shows it at a phase.

        Args:
            phase_angle_rad: See :meth:`AbstractResponse.contrast_curve`.
            cover: See there.

        Returns:
            See there.
        """
        if self.reflectivity is None:
            raise ValueError(_NO_STARLIGHT)
        # A plane layer in even light is a spherical albedo (Seager 2010, Eq. 3.36).
        albedo = spherical_to_geometric_albedo(self.reflectivity)
        angle = jnp.asarray(phase_angle_rad, albedo.dtype)
        phase = lambert_phase(angle)
        if isinstance(cover, PlaceParts):
            # Every place is matte, so its part of the light is its mu mu0.
            cover = cover.fine
            disk = partial(_disk, count=round(cover.shape[-1] ** 0.5))
            mu, mu0, _, solid = jax.vmap(disk)(_before_new(angle.reshape(-1)))
            weight = (solid * mu * mu0).reshape(cover.shape[1:])
            cover = jnp.sum(cover * weight, -1) / jnp.sum(weight, -1)
        waves = (slice(None), *(None,) * phase.ndim)
        return _mix(albedo[waves] * phase[..., None], cover)

    def _flux(self) -> Array:
        """The heat, if it was asked for."""
        if self.flux is None:
            raise ValueError(_NO_HEAT)
        return self.flux

    def _toward(self, mu) -> Array:
        """The same toward every direction."""
        return jnp.broadcast_to(self._flux()[..., None], (*self.flux.shape, *mu.shape))


def _two_streams(depth, albedo, g):
    """Reflection and transmission of layers in the hemispheric-mean two streams.

    The coefficients are regular where nothing is lost. The transfer matrix squares to
    ``(a^2 - b^2) I``; its exponential is divided by ``cosh(x)``, with ``x`` the depth
    times ``sqrt(a^2 - b^2)``, and ``tanh(x) / x`` and ``1 / cosh(x)`` are smooth in
    ``x^2``. Toon et al. (1989), J. Geophys. Res. 94, 16287, Table 1.
    """
    a, b = 2 - albedo * (1 + g), albedo * (1 - g)
    square = 4 * (1 - albedo) * (1 - albedo * g) * depth**2
    small = square < jnp.finfo(depth.dtype).eps ** (1 / 3)
    x = jnp.sqrt(jnp.where(small, 1.0, square))
    t = jnp.where(small, 1 + square * (-1 / 3 + 2 * square / 15), jnp.tanh(x) / x)
    decay = jnp.exp(-x)
    sech = jnp.where(
        small, 1 + square * (-0.5 + 5 * square / 24), 2 * decay / (1 + decay**2)
    )
    down = 1 + a * depth * t
    return b * depth * t / down, sech / down


def _add_streams(reflection, transmission, ground, emitted, ground_emitted):
    """Share of even light that comes back, and heat that leaves, from the ground up."""

    def add(below, layer):
        back, up = below
        r, t, e = layer
        between = t / (1 - r * back)
        return (r + t * between * back, e + between * (up + e * back)), None

    layers = reflection, transmission, emitted
    (back, up), _ = jax.lax.scan(add, (ground, ground_emitted), layers, reverse=True)
    return back, up


def _asymmetry(numerator, scattered):
    """A mean over what scatters, and zero where nothing does, with its slope."""
    some = scattered > 0
    return jnp.where(some, numerator / jnp.where(some, scattered, 1.0), 0.0)


def _even_reflection(depth, share, first, second, ground):
    """Share of even light that one column sends back at one wavelength.

    Args:
        depth: Depth of each layer, ``(layers,)``.
        share: Share of it that each kind scatters, ``(kinds, layers)``.
        first: First moment of each kind, ``(kinds,)``.
        second: The second moment.
        ground: Albedo of the ground.

    Returns:
        The share.
    """
    albedo = share.sum(0)
    layers = _two_streams(depth, albedo, _asymmetry(first @ share, albedo))
    return _add_streams(*layers, ground, jnp.zeros_like(depth), 0.0 * ground)[0]


def _even_heat(depth, share, first, second, ground, heat, ground_heat):
    """Heat that leaves one column at one wavelength, in radiance times steradian.

    Args:
        depth: As in :func:`_even_reflection`.
        share: See there.
        first: See there.
        second: See there.
        ground: See there.
        heat: Black-body radiance of each layer, ``(layers,)``.
        ground_heat: That of the ground.

    Returns:
        The flux.
    """
    albedo, cut = share.sum(0), second @ share
    scaled, rest = (1 - cut) * depth, albedo - cut
    r, t = _two_streams(
        scaled, rest / (1 - cut), _asymmetry((first - second) @ share, rest)
    )
    below = (1 - ground) * ground_heat
    streams = _add_streams(r, t, ground, (1 - r - t) * heat, below)[1]
    absorbs = (1 - albedo) / (1 - cut)

    def direct(mu, w):
        """Flux of the heat that is not scattered, over pi."""
        toward = _unscattered(scaled, absorbs, ground, heat, ground_heat, mu, w)
        return toward @ (2 * mu * w)

    alone = direct(np.array([0.5]), np.array([1.0]))
    return jnp.pi * (direct(*gauss_legendre_rule(0, 1, 6)) + streams - alone)


def in_pieces(solve, waves: int, *arrays):
    """Map a function over pieces of a spectrum, which keeps few of its arrays.

    The reverse slope of a piece computes it again, so that what the function makes of
    its arguments is held for one piece at a time.

    Args:
        solve: Takes the numbers of some wavelengths, and the arrays there. All that it
            returns has the wavelengths last.
        waves: Number of wavelengths.
        *arrays: Arrays, or trees of them, with the wavelengths last.

    Returns:
        What ``solve`` returns, for all wavelengths.
    """
    pieces = -(-waves // _PIECE)
    missing = -waves % pieces

    def cut(x):
        # The pieces first, and the last one filled up with its last value.
        filled = jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, missing)], mode="edge")
        return jnp.moveaxis(filled.reshape(*x.shape[:-1], pieces, -1), -2, 0)

    def join(x):
        return jnp.moveaxis(x, 0, -2).reshape(*x.shape[1:-1], -1)[..., :waves]

    whole = jnp.arange(waves), *arrays
    solved = jax.lax.map(
        jax.checkpoint(lambda piece: solve(*piece)), jax.tree.map(cut, whole)
    )
    return jax.tree.map(join, solved)


@eqx.filter_jit
def respond_evenly(
    depth, share, moments, ground, heat=None, ground_heat=None, *, starlight=True
) -> EvenResponse:
    """Solve columns of layers in two streams, hundreds of times faster.

    All wavelengths are solved at once: cut a long spectrum with :func:`in_pieces`.
    Heat that is not scattered is exact, as in :func:`respond`. Only the scattered rest
    is that of two streams, whose layers let the forward peak of their scattering pass.

    Args:
        depth: As in :func:`respond`.
        share: As in :func:`respond`.
        moments: As in :func:`respond`.
        ground: As in :func:`respond`.
        heat: As in :func:`respond`.
        ground_heat: As in :func:`respond`.
        starlight: As in :func:`respond`.

    Returns:
        An :class:`EvenResponse`.
    """
    if moments.ndim == 3:
        moments = moments[..., None]
    # The first two moments; a series that is shorter ends with zeros.
    first, second = jnp.pad(moments, ((0, 0), (0, 3), (0, 0), (0, 0)))[:, 1:3].swapaxes(
        0, 1
    )
    columns = len(depth)
    ground = jnp.broadcast_to(ground, (columns, depth.shape[-1]))

    def at_wave(i):
        kinds = 0 if moments.shape[-1] == 1 else i
        lit = depth[..., i], share[..., i], first[..., kinds], second[..., kinds]
        back = own = None
        if starlight:
            back = jax.vmap(_even_reflection)(*lit, ground[:, i])
        if heat is not None:
            own = jax.vmap(_even_heat)(
                *lit, ground[:, i], heat[..., i], ground_heat[:, i]
            )
        return back, own

    solved = jax.vmap(at_wave)(jnp.arange(depth.shape[-1]))
    return EvenResponse(*(None if x is None else x.T for x in solved))


def _unit(x):
    """Vectors of length one along the last axis."""
    return x / jnp.linalg.norm(x, axis=-1, keepdims=True)


def _frame(geometry):
    """Axes in the turning planet, each ``(K, T, 1, 3)``.

    The first points at the observer, the second away from it in the plane that holds
    the star, and the third completes them. Exactly at full and at new phase the second
    is any, and the light of a map has no slope there that one can trust.
    """
    observer = geometry.body_direction(geometry.observer_direction)
    star = geometry.body_direction(geometry.star_direction)
    across = star - jnp.sum(star * observer, -1, keepdims=True) * observer
    # With the star behind the observer or the planet every direction across will do.
    size = jnp.sum(across**2, -1, keepdims=True)
    some = size > jnp.finfo(size.dtype).eps
    least = jnp.eye(3, dtype=size.dtype)[jnp.argmin(jnp.abs(observer), -1)]
    across = _unit(jnp.where(some, across, jnp.cross(observer, least)))
    axes = observer, across, jnp.cross(observer, across)
    return tuple(axis[:, :, None] for axis in axes)


def _lit_cover(cover, geometry, count):
    """Parts of a map at the places of the lit disk, ``(columns, K, T, count ** 2)``."""
    ahead, across, up = _frame(geometry)
    flat = _before_new(geometry.phase_rad.reshape(-1))
    places = jax.vmap(partial(_lit_places, count=count))(flat)
    shape = *geometry.phase_rad.shape, -1, 1
    longitude, y = (x.reshape(shape) for x in places[:2])
    flat = jnp.cos(longitude) * ahead + jnp.sin(longitude) * across
    flat = jnp.sqrt(1 - y**2) * flat
    return (cover.at(flat + y * up) + cover.at(flat - y * up)) / 2


def _seen_cover(cover, geometry):
    """Mean parts of a map in rings of the seen disk, ``(columns, K, T, rings)``."""
    ahead, across, up = _frame(geometry)
    mu = jnp.asarray(gauss_legendre_rule(0, 1, cover.places)[0])[:, None, None]
    turns = 4 * cover.places
    angle = jnp.asarray(2 * np.pi * np.arange(turns) / turns)[:, None]
    ring = jnp.cos(angle) * across[..., None, :] + jnp.sin(angle) * up[..., None, :]
    return cover.at(mu * ahead[..., None, :] + jnp.sqrt(1 - mu**2) * ring).mean(-1)


def read_response(response, nu_grid, wavelength_nm, geometry, lights, cover):
    """Read a solve at the wavelengths, phases and times of some planets.

    Args:
        response: The solve, on ``nu_grid``.
        nu_grid: Static wavenumber grid [cm^-1].
        wavelength_nm: Wavelengths [nm], ``(W,)``.
        geometry: Geometry of the ``K`` planets at ``T`` times.
        lights: The lights that are wanted.
        cover: The cover of the columns, or None for one column.

    Returns:
        Contrast and photon flux density [ph/s/m^2/nm], each ``(W, K, T)`` or None.
    """
    radius = geometry.Rp_Rearth[:, None] * Rearth2AU
    shape = geometry.phase_rad.shape
    even = None
    if cover is None:
        even = jnp.ones((1, shape[1]))
    elif cover.even:
        even = cover.shares(geometry.time_d)

    def read(spectra, scale):
        values = read_wavenumbers(spectra, nu_grid.values, wavelength_nm, spectra.dtype)
        return jnp.moveaxis(values * scale[..., None], -1, 0)

    contrast, flux = None, None
    if "reflected" in lights:
        if even is None:
            counts = cover.places, 2 * cover.places
            parts = PlaceParts(*(_lit_cover(cover, geometry, n) for n in counts))
        else:
            parts = jnp.broadcast_to(even[:, None], (len(even), *shape))
        contrast = read(
            response.contrast_curve(geometry.phase_rad, parts),
            (radius / geometry.star_planet_distance_AU) ** 2,
        )
    if "own" in lights:
        if even is None:
            parts = _seen_cover(cover, geometry)
            flat = parts.reshape(len(parts), -1, parts.shape[-1])
            spectra = response.heat_flux(flat).reshape(*shape, -1)
        else:
            spectra = response.heat_flux(even)[None]  # one planet of each kind
        flux = read(
            jnp.broadcast_to(spectra, (len(radius), *spectra.shape[1:])),
            (radius / (geometry.dist_pc * pc2AU)) ** 2,
        )
    return contrast, flux
