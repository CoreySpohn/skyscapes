"""Uniform cubic B-splines on static, evenly spaced breakpoints."""

import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostGrid
from hwoutils.numerics import is_uniform
from jaxtyping import Array


def as_host_grid(values) -> HostGrid:
    """Return a ``HostGrid`` unchanged, or build one from concrete values.

    Args:
        values: A ``HostGrid`` or a concrete 1-D array-like.

    Returns:
        The static host grid.
    """
    return values if isinstance(values, HostGrid) else HostGrid(values)


def check_uniform_breakpoints(coordinates, what: str) -> None:
    """Require at least two strictly increasing, evenly spaced breakpoints.

    The test is on host float64 values at the float32 roundoff of the
    largest coordinate, so it gives the same answer in both precisions.

    Args:
        coordinates: Breakpoints in the spline coordinate, host 1-D array.
        what: Name of the breakpoints for the error message.

    Raises:
        ValueError: If the breakpoints are too few, not increasing or uneven.
    """
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.size < 2 or np.any(np.diff(coordinates) <= 0):
        raise ValueError(f"{what} must be strictly increasing, at least two")
    if not is_uniform(coordinates):
        raise ValueError(f"{what} must be evenly spaced")


def cardinal_cubic(s: Array, coefficients: Array) -> Array:
    """Sum of cardinal cubic B-splines at ``s``, in units of the breakpoint spacing.

    With ``M = coefficients.shape[-1] - 3`` intervals on breakpoints ``0..M``,
    coefficient ``k`` multiplies the cubic B-spline supported on
    ``[k - 3, k + 1]``: every basis function that is nonzero inside ``[0, M]``,
    which sum to one there. ``s`` is clipped to ``[0, M]``, so the spline is
    continued as a constant outside its breakpoints; the interval index is
    clipped too, so ``s`` that rounds onto the last breakpoint reads the last
    interval.

    Args:
        s: Spline coordinate in breakpoint spacings from the first breakpoint,
            any shape.
        coefficients: Coefficients, shape ``(M + 3,)``.

    Returns:
        Spline values, the shape of ``s``.
    """
    intervals = coefficients.shape[-1] - 3
    zero = jnp.zeros_like(s)
    s = jnp.clip(s, zero, zero + intervals)
    index = jnp.clip(jnp.floor(s), zero, zero + (intervals - 1))
    t = s - index
    index = index.astype(np.int32)
    u = 1.0 - t
    basis = (
        u * u * u / 6.0,
        (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0,
        (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0,
        t * t * t / 6.0,
    )
    return sum(coefficients[index + k] * basis[k] for k in range(4))


def cardinal_cubic_values(s: float, n_coefficients: int) -> np.ndarray:
    """Host values of every cardinal cubic basis function at one coordinate.

    Args:
        s: Spline coordinate in breakpoint spacings, clipped as in
            :func:`cardinal_cubic`.
        n_coefficients: Number of basis functions, ``M + 3``.

    Returns:
        Float64 array of the basis values, shape ``(n_coefficients,)``.
    """
    intervals = n_coefficients - 3
    s = min(max(float(s), 0.0), float(intervals))
    index = min(int(np.floor(s)), intervals - 1)
    t = s - index
    values = np.zeros(n_coefficients)
    values[index : index + 4] = (
        (1.0 - t) ** 3 / 6.0,
        (3.0 * t**3 - 6.0 * t**2 + 4.0) / 6.0,
        (-3.0 * t**3 + 3.0 * t**2 + 3.0 * t + 1.0) / 6.0,
        t**3 / 6.0,
    )
    return values


def difference_matrix(n_coefficients: int, order: int) -> np.ndarray:
    """Host matrix of ``order``-th differences of ``n_coefficients`` coefficients.

    Args:
        n_coefficients: Number of coefficients.
        order: Difference order, at least one and below ``n_coefficients``.

    Returns:
        Float64 array, shape ``(n_coefficients - order, n_coefficients)``.

    Raises:
        ValueError: If the order is out of range.
    """
    if not 1 <= order < n_coefficients:
        raise ValueError(f"order must be in [1, {n_coefficients - 1}]")
    return np.diff(np.eye(n_coefficients), n=order, axis=0)
