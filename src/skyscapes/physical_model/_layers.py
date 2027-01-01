"""Light that a stack of scattering layers over a matte ground sends back.

Plane-parallel matrix method on ``n`` Gauss directions per hemisphere, one set of
matrices for each Fourier term in azimuth. One solve serves every phase angle:
``reflect`` returns the matrices and ``Reflection.contrast_curve`` reads them at
each place of the disk.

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

from dataclasses import replace
from math import factorial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils import linalg
from hwoutils.precision import require_float64
from hwoutils.quadrature import gauss_legendre_rule
from jax.scipy.linalg import solve_triangular
from jaxtyping import Array
from scipy.special import lpmv

# Places on the lit and seen part of the disk: along longitude and along latitude.
_PLACES = 8
# Wavelengths solved at a time; bounds the memory of a solve and of its slope.
_BATCH = 100
# Wavelengths that are solved in one section of a spectrum, and the most it holds.
_SOLVED, _SECTION = 192, 8192
# Mean way through a layer, in depths, of the light that turns round below it.
_SLANT = 4.0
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


def _matrices(depth, share, moments, ground, n):
    """Solve one wavelength.

    Args:
        depth: Layer depths, top first, shape (layers,).
        share: Share of each layer's depth scattered by each kind, (kinds, layers).
        moments: Legendre moments of each kind's phase function, (order, kinds).
        ground: Albedo of the matte ground, scalar.
        n: Directions per hemisphere.

    Returns:
        Azimuth terms of the reflection factor without light scattered once,
        ``(n, n, n)``; the scaled depths ``(layers,)``; and the factor
        ``1 - share . cut`` of each layer, ``(layers,)``.
    """
    dtype = depth.dtype
    terms, orders = n, 2 * n
    mu, w = gauss_legendre_rule(0, 1, n)
    degree, azimuth = np.arange(orders), np.arange(terms)
    odd = jnp.asarray(((degree[None, :] + azimuth[:, None]) % 2), dtype)
    X = jnp.asarray(_associated_legendre(mu, terms, orders) * np.sqrt(w / mu), dtype)
    stream = jnp.asarray(mu, dtype)
    diagonal = jnp.diag(1 / stream)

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

    # Light scattered once at the nodes, to be taken out of the matrices.
    air = 1 / stream[:, None] + 1 / stream[None, :]
    above = jnp.cumulative_sum(scaled[:-1], include_initial=True)
    seen = jnp.exp(-air * above[:, None, None]) * -jnp.expm1(
        -air * scaled[:, None, None]
    )
    once = jnp.sum((E - F) / 2 / air * seen, axis=1)  # (terms, n, n)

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

    total = jax.vmap(stack)(jnp.arange(terms), reflection, transmission)
    return (total - once) / (2 * jnp.outer(v, v)), scaled, keep


def _disk(phase_angle_rad):
    """Places on the lit and seen part of the disk (Horak 1950).

    Returns ``mu``, ``mu0``, the cosine of the azimuth between the ways to the
    star and to the observer, and the solid angle of each place.
    """
    x, wx = np.polynomial.legendre.leggauss(_PLACES)
    # Sine of latitude, one half of the planet.
    y, wy = gauss_legendre_rule(0, 1, _PLACES)
    x, y = (a.ravel() for a in np.meshgrid(x, y, indexing="ij"))
    weight = 2 * np.outer(wx, wy).ravel()
    dtype = phase_angle_rad.dtype
    x, y, weight = (jnp.asarray(a, dtype) for a in (x, y, weight))
    # Longitude from the place under the observer.
    half = (jnp.pi - phase_angle_rad) / 2
    longitude = phase_angle_rad / 2 + half * x
    c = jnp.sqrt(1 - y * y)
    mu = c * jnp.cos(longitude)
    mu0 = c * jnp.cos(longitude - phase_angle_rad)
    across = jnp.sqrt((1 - mu**2) * (1 - mu0**2))
    cos_azimuth = jnp.clip((jnp.cos(phase_angle_rad) - mu * mu0) / across, -1.0, 1.0)
    return mu, mu0, cos_azimuth, half * weight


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


class Reflection(eqx.Module):
    """What a stack of layers over a ground sends back, for every pair of directions.

    Made by ``reflect``. The wavelength axis comes first in the stored arrays.

    Attributes:
        matrices: Azimuth terms of the reflection factor on the direction nodes,
            without light scattered once, (waves, n, n, n).
        depth: Layer depths after the cut of the forward peak, (waves, layers).
        keep: Factor by which the cut scaled each depth, (waves, layers).
        share: Share of each layer's uncut depth scattered by each kind,
            (waves, kinds, layers).
        moments: Legendre moments of each kind, (order, kinds, waves or 1).
        cover: None for one column. For a planet of two parts, the share of its
            disk under the first; the arrays above then start with an axis of
            length 2.
    """

    matrices: Array
    depth: Array
    keep: Array
    share: Array
    moments: Array
    cover: Array | None = None

    def _mixed(self, read):
        """``read`` each of the two columns and mix by their shares of the disk."""
        one, two = (
            read(jax.tree.map(lambda x, i=i: x[i], replace(self, cover=None)))
            for i in (0, 1)
        )
        return self.cover * one + (1 - self.cover) * two

    def _phase(self, legendre, i):
        """Each kind's phase function at wavelength ``i``, shape angle + (kinds,)."""
        moments = self.moments[..., i if self.moments.shape[-1] > 1 else 0]
        degree = jnp.arange(moments.shape[0], dtype=moments.dtype)
        return legendre @ ((2 * degree + 1)[:, None] * moments)

    @eqx.filter_jit
    def reflection_factor(self, mu, mu0, cos_azimuth) -> Array:
        """Reflection factor at single places, shape (places, waves).

        Args:
            mu: Cosine of the angle from the normal to the observer, (places,).
            mu0: Cosine of the angle from the normal to the star, (places,).
            cos_azimuth: Cosine of the azimuth between the ways to the star and
                to the observer, (places,).

        Returns:
            ``r``, one for a matte white surface, shape ``(places, waves)``.
        """
        if self.cover is not None:
            return self._mixed(lambda r: r.reflection_factor(mu, mu0, cos_azimuth))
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
        legendre = _legendre(cos_angle, self.moments.shape[0])

        def at_wave(i):
            many = jnp.einsum("pm,pi,mij,pj->p", basis, a, self.matrices[i], b)
            single = _once(
                self._phase(legendre, i),
                self.share[i],
                self.depth[i],
                self.keep[i],
                mu,
                mu0,
            )
            return single + many

        waves = jnp.arange(self.matrices.shape[0])
        return jax.lax.map(at_wave, waves, batch_size=_BATCH).T

    @eqx.filter_jit
    def contrast_curve(self, phase_angle_rad) -> Array:
        """Contrast of a planet of ``Rp = a`` at each phase angle and wavelength.

        Args:
            phase_angle_rad: Star-planet-observer phase angles [rad], any shape.

        Returns:
            Shape ``phase_angle_rad.shape + (waves,)``. A matte white ball gives
            2/3 of Lambert's phase function. Multiply by ``(Rp / a)**2``.
        """
        if self.cover is not None:
            return self._mixed(lambda r: r.contrast_curve(phase_angle_rad))
        angle = jnp.asarray(phase_angle_rad, self.matrices.dtype)
        # At new phase the lit disk has no width, and its places no direction.
        limit = jnp.pi - jnp.sqrt(jnp.finfo(angle.dtype).eps)
        flat = jnp.clip(angle.reshape(-1), 0.0, limit)
        n = self.matrices.shape[-1]
        nodes = gauss_legendre_rule(0, 1, n)[0]
        mu, mu0, cos_azimuth, solid = jax.vmap(_disk)(flat)  # (phases, places)
        weight = solid * mu * mu0 / jnp.pi
        # The disk integral is linear in the matrices: integrate the geometry once.
        kernel = jnp.einsum(
            "pq,pqm,pqi,pqj->pmij",
            weight,
            _azimuth_basis(cos_azimuth, n),
            _interpolation(nodes, mu),
            _interpolation(nodes, mu0),
        )
        # The scattering angle is the same at every place of the disk.
        legendre = _legendre(-jnp.cos(flat), self.moments.shape[0])

        def at_wave(i):
            many = jnp.einsum("pmij,mij->p", kernel, self.matrices[i])
            single = _once(
                self._phase(legendre, i)[:, None, :],
                self.share[i],
                self.depth[i],
                self.keep[i],
                mu,
                mu0,
            )
            return many + jnp.sum(weight * single, -1)

        waves = jnp.arange(self.matrices.shape[0])
        # Each wavelength holds phases x places x layers: fewer at a time for
        # many phases.
        batch = max(1, _BATCH * 12 // max(flat.size, 12))
        # The reverse slope reads a batch again, and keeps nothing of its places.
        curve = jax.lax.map(jax.checkpoint(at_wave), waves, batch_size=batch)
        return curve.T.reshape((*angle.shape, -1))


def _as_columns(dtau, share, moments, ground):
    """Give the arguments of :func:`reflect` one precision and one order of axes."""
    require_float64("A reflected-light solve with directions")
    # The widest float, which the line above made float64.
    dtype = jax.dtypes.canonicalize_dtype(float)
    dtau, share, moments, ground = (
        jnp.asarray(a, dtype) for a in (dtau, share, moments, ground)
    )
    if moments.ndim == 2:
        moments = moments[..., None]
    ground = jnp.broadcast_to(ground, (dtau.shape[1],))
    return dtau, jnp.moveaxis(share, -1, 0), moments, ground  # (waves, kinds, layers)


# A loop outside of a compiled function is a new program at every call.
@eqx.filter_jit
def reflect(dtau, share, moments, ground, directions: int) -> Reflection:
    """Solve a stack of layers over a matte ground, once for all phase angles.

    Args:
        dtau: Optical depth of each layer, top first, shape (layers, waves).
        share: Share of each layer's depth that each kind of scatterer scatters,
            shape (kinds, layers, waves). The sum over kinds is the single
            scattering albedo, between 0 and 1.
        moments: Legendre moments ``chi_l`` of each kind's phase function
            ``sum_l (2 l + 1) chi_l P_l(cos)``, with ``chi_0 = 1``, shape
            (order, kinds) or (order, kinds, waves). Moments past ``order`` are
            zero; give enough for the series to reach the phase function.
        ground: Albedo of the ground, shape (waves,).
        directions: Gauss directions per hemisphere, also the number of azimuth
            terms. At least 2.

    Returns:
        A :class:`Reflection`.

    Raises:
        hwoutils.precision.PrecisionError: If float64 is not enabled.
    """
    dtau, share, moments, ground = _as_columns(dtau, share, moments, ground)

    def at_wave(i):
        k = i if moments.shape[-1] > 1 else 0
        return _matrices(dtau[:, i], share[i], moments[..., k], ground[i], directions)

    matrices, depth, keep = jax.lax.map(
        jax.checkpoint(at_wave), jnp.arange(ground.size), batch_size=_BATCH
    )
    return Reflection(matrices, depth, keep, share, moments)


def _shares_of_solved(absorbed, turning, rest):
    """Choose the columns of a section to solve, and mix every point from them.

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

    Returns:
        The chosen points ``(solved,)``, and the weight of each of them in every
        point, ``(points, solved)``.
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
    known = jnp.zeros((_SOLVED, start.size), start.dtype)
    _, chosen = jax.lax.scan(choose, (start, known), jnp.arange(_SOLVED))
    # Compared again in the backward pass, which else would keep every layer.
    each = jax.checkpoint(lambda j: alike(absorbed, rest, j))
    likeness = jax.lax.map(each, chosen)  # (solved, points)
    among = likeness[:, chosen] + _RIDGE * jnp.eye(_SOLVED, dtype=start.dtype)
    return chosen, jax.scipy.linalg.solve(among, likeness, assume_a="pos").T


@eqx.filter_jit
def reflect_spectrum(dtau, share, moments, ground, directions: int) -> Reflection:
    """Solve a spectrum: as :func:`reflect`, for wavelengths in order on a fine grid.

    A grid that resolves the lines of a gas has a hundred thousand points, and their
    columns differ in little but the depth of the gas. In each section of the spectrum
    192 columns are solved, and all others are mixed from them. Light scattered once
    is exact at every point, as in :func:`reflect`. Up to 384 wavelengths are all
    solved.

    Args:
        dtau: As in :func:`reflect`, with the wavelengths in order.
        share: As in :func:`reflect`. What scatters may change along the spectrum as
            smoothly as the scattering of a gas or a cloud does.
        moments: As in :func:`reflect`.
        ground: As in :func:`reflect`.
        directions: As in :func:`reflect`.

    Returns:
        A :class:`Reflection`.
    """
    waves = jnp.shape(dtau)[1]
    if waves <= 2 * _SOLVED:
        return reflect(dtau, share, moments, ground, directions)
    dtau, share, moments, ground = _as_columns(dtau, share, moments, ground)
    count = -(-waves // _SECTION)
    size = -(-waves // count)
    # Sections of one size. The last ones overlap by the points that are missing.
    points = np.linspace(0, waves - size, count).round().astype(int)[:, None]
    points = points + np.arange(size)
    place = jnp.linspace(-1.0, 1.0, size)

    straight = 1 - (
        moments[1] if len(moments) > 1 else 0 * moments[0]
    )  # (kinds, waves)
    scattered = dtau * jnp.einsum(
        "wkl,kw->lw", share, jnp.broadcast_to(straight, (share.shape[1], waves))
    )
    absorbed = dtau * (1 - share.sum(1)).T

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
        ways = [jnp.concatenate([way, way[-1:]]) for way in ways]
        turning = turning / turning.sum() / len(ways)
        return _shares_of_solved(
            jnp.concatenate(ways),
            jnp.tile(turning, len(ways)),
            jnp.stack([place, 2 * ground[at], jnp.log1p(scattered[:, at].sum(0))]),
        )

    chosen, weights = jax.lax.map(section, jnp.asarray(points))
    solved = jnp.take_along_axis(jnp.asarray(points), chosen, 1).ravel()
    exact = reflect(
        dtau[:, solved],
        jnp.moveaxis(share[solved], 0, -1),
        moments[..., solved] if moments.shape[-1] > 1 else moments,
        ground[solved],
        directions,
    ).matrices
    exact = exact.reshape(count, _SOLVED, *exact.shape[1:])
    mixed = jnp.einsum("cps,csmij->cpmij", weights, exact)
    matrices = jnp.zeros((waves, *mixed.shape[2:])).at[points].set(mixed)
    _, cut = _cut(moments, directions)
    keep = 1 - jnp.einsum(
        "kw,wkl->wl", jnp.broadcast_to(cut, (share.shape[1], waves)), share
    )
    return Reflection(matrices, keep * dtau.T, keep, share, moments)
