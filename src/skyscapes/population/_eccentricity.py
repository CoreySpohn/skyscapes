"""Eccentricity distributions of planet populations, as `priorities` records."""

import priorities

_KIPPING_A = 0.867
_KIPPING_B = 3.03


def kipping_eccentricity(e_max=None):
    """Kipping (2013) Beta(0.867, 3.03) eccentricity distribution.

    Args:
        e_max: Upper cut of the eccentricity, or ``None`` for no cut. A cut
            conditions the Beta law on ``e <= e_max`` through
            `priorities.TruncatedDistribution`.

    Returns:
        A `priorities.Beta`, or a `priorities.TruncatedDistribution` of it when
        `e_max` is given.
    """
    beta = priorities.Beta(_KIPPING_A, _KIPPING_B)
    return beta if e_max is None else priorities.TruncatedDistribution(beta, high=e_max)


def rayleigh_eccentricity(scale, e_max=1.0):
    """Rayleigh eccentricity distribution of mode `scale`.

    Args:
        scale: Mode of the density (0.049 is the value of Van Eylen and Albrecht,
            2015, ApJ 808, 126, for small planets in multi-planet systems).
        e_max: Upper cut of the eccentricity. The law itself has no end, and orbits
            are closed below 1.

    Returns:
        A `priorities.TruncatedDistribution` of a `priorities.Rayleigh`.
    """
    return priorities.TruncatedDistribution(priorities.Rayleigh(scale), high=e_max)
