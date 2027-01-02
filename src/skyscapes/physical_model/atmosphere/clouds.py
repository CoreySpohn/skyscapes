"""Clouds, and what each part of the air adds to the layers."""

from __future__ import annotations

from abc import abstractmethod
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf
from jax.scipy.special import log_ndtr
from jaxtyping import Array

from .gases import require_one_number

# A cloud of liquid water in visible light: it loses nothing and scatters ahead.
DEFAULT_CLOUD_SSA = 1.0
DEFAULT_CLOUD_ASYMMETRY_G = 0.85
# Standard deviation of a cloud in log10(P): two thirds of it lie within a factor of 2
# of the pressure of the deck.
DEFAULT_CLOUD_LOG_SIGMA = 0.3
# Moments of a cloud's Henyey-Greenstein function, g^l. The series of 256 terms
# gives the light straight back, which is hardest, to 1e-4 of itself at g = 0.93 and
# to 4 percent at g = 0.95.
N_CLOUD_MOMENTS = 256


class Contribution(NamedTuple):
    """What one part of the air adds to every layer.

    Attributes:
        dtau_total: Optical depth, shape ``(layers, waves)``.
        dtau_scatter: The part of it that scatters, or None for what only absorbs.
        moments: Legendre moments ``chi_l`` of the phase function
            ``sum_l (2 l + 1) chi_l P_l(cos)`` of that scattering, ``chi_0 = 1``,
            shape ``(order,)``, or ``(order, waves)`` if they change with wavelength.
            Moments past ``order`` are zero, and ``chi_1`` is the asymmetry ``g``.
    """

    dtau_total: Array
    dtau_scatter: Array | None
    moments: Array


def _parts_in_layers(
    edges_bar: Array, ground_bar: Array, log_deck_bar: Array, log_sigma: float
) -> Array:
    """Part of a cloud in every layer: a bell in log pressure that ends at the ground.

    The integral of the bell over each layer, over that above the ground. In logarithms,
    so that a deck far above or far below the layers stays whole in the nearest one.
    """
    ends = (jnp.log10(jnp.minimum(edges_bar, ground_bar)) - log_deck_bar) / log_sigma
    low, high = ends[:-1], ends[1:]
    # The bell is even: read both ends in the tail where its integral is small.
    flip = low > 0
    low, high = jnp.where(flip, -high, low), jnp.where(flip, -low, high)
    log_high = log_ndtr(high)
    gap = log_high - log_ndtr(low)
    filled = gap > 0  # not below the ground
    log_part = log_high + jnp.log(-jnp.expm1(-jnp.where(filled, gap, 1.0)))
    return jax.nn.softmax(jnp.where(filled, log_part, -jnp.inf))


class AbstractClouds(eqx.Module, strict=True):
    """The clouds of one place."""

    @abstractmethod
    def compute(self, edges_bar: Array, ground_bar: Array, n_waves: int):
        """What the clouds add to every layer.

        Args:
            edges_bar: Pressures between the layers [bar], ``(layers + 1,)``.
            ground_bar: Pressure at the ground [bar]; layers below it are empty.
            n_waves: Number of wavelengths.

        Returns:
            A :class:`Contribution`, or None for no cloud.
        """

    def part(self, at: Array, waves: int):
        """The same clouds at some points of the wavenumber grid.

        Args:
            at: Which points, whole numbers.
            waves: Number of points of the whole grid.

        Returns:
            Clouds whose values for each wavelength are those at these points.
        """
        return self


class NoCloud(AbstractClouds):
    """A clear sky."""

    def compute(self, edges_bar: Array, ground_bar: Array, n_waves: int) -> None:
        """Nothing.

        Args:
            edges_bar: Unused.
            ground_bar: Unused.
            n_waves: Unused.
        """
        return None


class GrayCloud(AbstractClouds):
    """One deck that is the same at every wavelength.

    Its depth is a bell in log pressure around the deck, cut at the ground. All of it
    stays above the ground wherever the deck is. Keep a fit from putting the deck below
    the ground: the whole cloud is then pressed into the last of the air.

    Attributes:
        log_pressure_bar: Log10 of the pressure of the deck [bar].
        log_opt_depth: Log10 of its whole optical depth, absorption and scattering
            together.
        ssa: Part of that depth that scatters, 1 by default. Static.
        g: Asymmetry of its Henyey-Greenstein phase function. Static.
        log_sigma: Standard deviation of the bell in log10(P). Static.
    """

    log_pressure_bar: Array = eqx.field(converter=as_float_leaf)
    log_opt_depth: Array = eqx.field(converter=as_float_leaf)
    ssa: float = eqx.field(static=True, default=DEFAULT_CLOUD_SSA)
    g: float = eqx.field(static=True, default=DEFAULT_CLOUD_ASYMMETRY_G)
    log_sigma: float = eqx.field(static=True, default=DEFAULT_CLOUD_LOG_SIGMA)

    def __check_init__(self):
        """One planet, one deck."""
        require_one_number(self, "log_pressure_bar", "log_opt_depth")

    def compute(
        self, edges_bar: Array, ground_bar: Array, n_waves: int
    ) -> Contribution:
        """The deck.

        Args:
            edges_bar: Pressures between the layers [bar], ``(layers + 1,)``.
            ground_bar: Pressure at the ground [bar].
            n_waves: Number of wavelengths.

        Returns:
            Its :class:`Contribution`.
        """
        depth = _deck(self, edges_bar, ground_bar, n_waves)
        g = jnp.asarray(self.g, dtype=depth.dtype)
        return Contribution(depth, self.ssa * depth, g ** jnp.arange(N_CLOUD_MOMENTS))


class MieCloud(AbstractClouds):
    """One deck whose scattering changes with wavelength, as of drops of known size.

    Compute the share that scatters and the asymmetry beforehand, for a condensate and
    the sizes of its particles. The optical depth is the same at every wavelength, and
    the phase function is that of Henyey and Greenstein at the asymmetry given.

    Attributes:
        log_pressure_bar: See :class:`GrayCloud`.
        log_opt_depth: See :class:`GrayCloud`.
        ssa_grid: Scattering over extinction on the wavenumber grid, ``(waves,)``.
        g_grid: Asymmetry there, ``(waves,)``.
        condensate: Name of what the drops are made of, for the reader.
        rg_um: Geometric mean radius of the particles [um], for the reader.
        sigmag: Geometric standard deviation of their sizes, for the reader.
        log_sigma: See :class:`GrayCloud`.
    """

    log_pressure_bar: Array = eqx.field(converter=as_float_leaf)
    log_opt_depth: Array = eqx.field(converter=as_float_leaf)
    ssa_grid: Array = eqx.field(converter=as_float_leaf)
    g_grid: Array = eqx.field(converter=as_float_leaf)
    condensate: str = eqx.field(static=True, default="H2O")
    rg_um: float = eqx.field(static=True, default=10.0)
    sigmag: float = eqx.field(static=True, default=2.0)
    log_sigma: float = eqx.field(static=True, default=DEFAULT_CLOUD_LOG_SIGMA)

    def __check_init__(self):
        """One planet, one deck."""
        require_one_number(self, "log_pressure_bar", "log_opt_depth")

    def compute(
        self, edges_bar: Array, ground_bar: Array, n_waves: int
    ) -> Contribution:
        """The deck.

        Args:
            edges_bar: Pressures between the layers [bar], ``(layers + 1,)``.
            ground_bar: Pressure at the ground [bar].
            n_waves: Number of wavelengths.

        Returns:
            Its :class:`Contribution`, with moments for each wavelength.
        """
        depth = _deck(self, edges_bar, ground_bar, n_waves)
        order = jnp.arange(N_CLOUD_MOMENTS)
        moments = self.g_grid[None, :] ** order[:, None]
        return Contribution(depth, self.ssa_grid * depth, moments)

    def part(self, at: Array, waves: int) -> MieCloud:
        """The same cloud at some points of the wavenumber grid.

        Args:
            at: Which points, whole numbers.
            waves: Number of points of the whole grid.

        Returns:
            The cloud there.

        Raises:
            ValueError: If the cloud was made for another grid.
        """
        grids = self.ssa_grid, self.g_grid
        if any(grid.shape != (waves,) for grid in grids):
            raise ValueError(
                f"the grids of the cloud have {[g.shape for g in grids]} values, and "
                f"the spectrum has {waves} points"
            )
        return eqx.tree_at(
            lambda c: (c.ssa_grid, c.g_grid), self, tuple(grid[at] for grid in grids)
        )


def _deck(cloud, edges_bar, ground_bar, n_waves) -> Array:
    """Optical depth of a deck in every layer, ``(layers, waves)``."""
    parts = _parts_in_layers(
        edges_bar, ground_bar, cloud.log_pressure_bar, cloud.log_sigma
    )
    depth = 10.0**cloud.log_opt_depth * parts
    return jnp.broadcast_to(depth[:, None], (parts.size, n_waves))
