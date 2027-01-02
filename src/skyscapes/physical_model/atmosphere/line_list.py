"""Cross-sections of a gas from the lines of HITRAN, summed anew in every layer.

ExoJAX sums lines in two ways. Its ``OpaPremodit`` tabulates them once against lower
energy and width, which pays for lists of billions of lines. The width of a line then
depends on temperature and pressure only. HITRAN has at most some hundred thousand lines
for a gas and a band, and to sum those in each layer takes less time and memory than to
read the table. It also leaves each line its own width, which depends on how much of the
gas there is. So this module goes ExoJAX's other way, the modified discrete integral
transform (Kawahara et al. 2022, ApJS 258, 31, Sec. 2.1.2), with a profile that suits
lines narrower than the grid.
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from exojax.database.core.broadening import gamma_hitran, normalized_doppler_sigma
from exojax.database.core.line_strength import line_strength
from exojax.utils.constants import Patm, Tref_original
from exojax.utils.instfunc import resolution_eslog
from jaxtyping import Array
from scipy.fft import next_fast_len

# Lines this far beyond the ends of the grid [cm^-1] are read too, for their wings. With
# 100 the light of an Earth beside its bands of water depends on where the grid ends, by
# 16 parts per thousand at 1.8 um. With 600 it is 5 at most, and 50 with ten times the
# water.
REACH_CM = 600.0
# Largest step between the widths that are convolved, in the natural logarithm, and the
# least number of them. Smaller steps change the light of an Earth in the water band at
# 940 nm by 0.5 parts per thousand, and that of a bar of CO2 at 1.6 um by 2.
_WIDTH_STEP, _LEAST_WIDTHS = 0.25, 8
# A line between two points of the grid is shared by both. Over all places between them
# that adds this much to the variance of the line, in squared steps of the grid.
_SHARING_VARIANCE = 1.0 / 6.0


def wavenumber_range(nu_grid: np.ndarray) -> tuple[float, float]:
    """Range of the lines that a grid needs.

    Args:
        nu_grid: Wavenumbers of the grid [cm^-1], ascending.

    Returns:
        Lowest and highest wavenumber [cm^-1].
    """
    first, last = float(nu_grid[0]), float(nu_grid[-1])
    return max(first - REACH_CM, first / 2), last + REACH_CM


def _all_widths(width: np.ndarray) -> np.ndarray:
    """Give a line that is listed with a width of zero the median of the others."""
    width = np.asarray(width)
    known = width > 0
    return np.where(known, width, np.median(width[known]))


def _wings_of_repeats(n_points: int) -> np.ndarray:
    """Fourier transform of what the repeats of a line add to the grid.

    A discrete Fourier transform repeats every line after ``2 * n_points`` steps. The
    wings of all of them, ``width / (pi x**2)`` each, have a closed sum.
    """
    period = 2 * n_points
    angle = np.pi * np.fft.fftfreq(period)
    angle[0] = 1.0
    added = 1.0 / np.sin(angle) ** 2 - 1.0 / angle**2
    added[0] = 1.0 / 3.0
    return np.fft.rfft(added * np.pi / period**2).real


class LineListOpacity(eqx.Module):
    """Cross-sections of one gas, summed over its lines at the state of each layer.

    Every line has a Voigt profile, by the rules of HITRAN:

    - Its strength follows the temperature with the partition sum of its isotopologue.
    - Its Lorentz width is ``pressure * (296 K / temperature)**n_air`` times
      ``share * gamma_self + (1 - share) * gamma_air``, where ``share`` is the part of
      the molecules in the layer that are the gas itself. All others broaden as air.
    - Its place moves by ``delta_air * pressure``.
    - Its Doppler width is that of the mean molar mass, at most 5 percent off for a rare
      isotopologue.

    Left out are the mixing of close lines and the continuum of water.

    A line is shared by the two points of the grid beside it, and by the two nearest
    widths of a small set, so that strength and strength times width are both kept. The
    variance that sharing between points adds is taken off the Doppler width, down to
    zero. A cross-section is never negative.

    Attributes:
        wide_grid: Wavenumbers [cm^-1] in even steps of the logarithm at which the lines
            are summed. They reach :data:`REACH_CM` beyond the grid that is asked for.
        place: Of each line without pressure, in steps of the grid from its first point.
        steps_per_bar: Shift of each line, in steps of the grid.
        nu_lines: Wavenumber of each line [cm^-1].
        log_strength: Natural logarithm of the strength at 296 K [cm].
        lower_energy: Energy of the lower state [cm^-1].
        exponent: ``n_air``.
        width_air: Lorentz half width in air [cm^-1/atm].
        width_self: Lorentz half width in the pure gas [cm^-1/atm].
        isotopologue: Row of ``partition_sum`` for each line.
        partition_temperature: Temperatures [K], one row for each isotopologue.
        partition_sum: Partition sums there.
        molmass: Mean molar mass of the gas [g/mol].
        repeats: Fourier transform of what the repeats of a line add beside it, for a
            Lorentz width of one step.
        resolution: Sampling resolving power of the grid.
        n_before: Points of ``wide_grid`` before the grid that is asked for.
        n_nu: Points of the grid that is asked for.
        n_widths: Number of widths that are convolved.
    """

    wide_grid: Array
    place: Array
    steps_per_bar: Array
    nu_lines: Array
    log_strength: Array
    lower_energy: Array
    exponent: Array
    width_air: Array
    width_self: Array
    isotopologue: Array
    partition_temperature: Array
    partition_sum: Array
    repeats: Array
    molmass: float = eqx.field(static=True)
    resolution: float = eqx.field(static=True)
    n_before: int = eqx.field(static=True)
    n_nu: int = eqx.field(static=True)
    n_widths: int = eqx.field(static=True)

    def __init__(self, lines, nu_grid: np.ndarray):
        """Take what the sum needs from a list of lines.

        Args:
            lines: An activated ``MdbHitran`` of ExoJAX, which reaches from
                ``wavenumber_range(nu_grid)[0]`` to ``[1]``.
            nu_grid: Wavenumber grid [cm^-1] in even steps of the logarithm.
        """
        self.resolution = float(resolution_eslog(np.asarray(nu_grid)))
        low, high = wavenumber_range(nu_grid)
        self.n_nu = len(nu_grid)
        self.n_before = math.ceil(self.resolution * math.log(nu_grid[0] / low))
        after = math.ceil(self.resolution * math.log(high / nu_grid[-1]))
        n_wide = next_fast_len(self.n_before + self.n_nu + after)
        steps = np.arange(n_wide) - self.n_before
        wide = nu_grid[0] * np.exp(steps / self.resolution)
        nu = np.asarray(lines.nu_lines)
        self.wide_grid, self.nu_lines = jnp.asarray(wide), jnp.asarray(nu)
        self.place = jnp.asarray(np.log(nu / wide[0]) * self.resolution)
        shift = np.asarray(lines.delta_air) / Patm
        self.steps_per_bar = jnp.asarray(shift / nu * self.resolution)
        self.log_strength = jnp.log(jnp.asarray(lines.line_strength_ref_original))
        self.lower_energy = jnp.asarray(lines.elower)
        self.exponent = jnp.asarray(lines.n_air)
        air, own = _all_widths(lines.gamma_air), _all_widths(lines.gamma_self)
        self.width_air, self.width_self = jnp.asarray(air), jnp.asarray(own)
        _, rows = np.unique(np.asarray(lines.isoid), return_inverse=True)
        self.isotopologue = jnp.asarray(rows)
        self.partition_temperature = jnp.asarray(lines.T_gQT)
        self.partition_sum = jnp.asarray(lines.gQT)
        self.molmass = float(lines.molmass)
        self.repeats = jnp.asarray(_wings_of_repeats(n_wide))
        span = max(math.log(np.max(w) / np.min(w)) for w in (air, own))
        self.n_widths = max(math.ceil(span / _WIDTH_STEP) + 1, _LEAST_WIDTHS)

    @eqx.filter_jit
    def xsmatrix(self, temperature: Array, pressure: Array, share: Array) -> Array:
        """Cross-section of the gas in every layer.

        Args:
            temperature: Layer temperatures [K], shape ``(n_layers,)``.
            pressure: Layer pressures [bar], shape ``(n_layers,)``.
            share: Part of the molecules in each layer that are this gas, 0 to 1, shape
                ``(n_layers,)``.

        Returns:
            Cross-section [cm^2/molecule], shape ``(n_layers, n_nu)``.
        """
        # One layer at a time, or the memory grows by the number of layers.
        return jax.lax.map(
            lambda layer: self._layer(*layer), (temperature, pressure, share)
        )

    def _layer(self, temperature, pressure, share):
        """Cross-section [cm^2/molecule] in one layer, shape ``(n_nu,)``."""
        sums = jax.vmap(jnp.interp, (None, 0, 0))
        table = self.partition_temperature, self.partition_sum
        growth = sums(temperature, *table) / sums(Tref_original, *table)
        strength = line_strength(
            temperature,
            self.log_strength,
            self.nu_lines,
            self.lower_energy,
            growth[self.isotopologue],
            Tref_original,
        )
        # Widths are in steps of the grid from here on.
        width = gamma_hitran(
            pressure,
            temperature,
            share * pressure,
            self.exponent,
            self.width_air,
            self.width_self,
        ) * (self.resolution / self.nu_lines)
        doppler = normalized_doppler_sigma(temperature, self.molmass, self.resolution)
        variance = jnp.maximum(doppler**2 - _SHARING_VARIANCE, 0.0)

        n_wide = self.wide_grid.shape[0]
        place = self.place + self.steps_per_bar * pressure
        index = jnp.clip(jnp.floor(place), 0, n_wide - 2).astype(int)
        after = jnp.clip(place - index, 0.0, 1.0)
        widths = jnp.geomspace(jnp.min(width), jnp.max(width), self.n_widths)
        below = jnp.clip(jnp.searchsorted(widths, width) - 1, 0, self.n_widths - 2)
        step = widths[below + 1] - widths[below]
        # Lines that are all as wide leave no step between the widths.
        wider = (width - widths[below]) / jnp.where(step > 0, step, 1.0)

        def wave(of_lines):
            """Fourier transform of a sum over lines, shared between the points."""
            points = jnp.zeros(n_wide).at[index].add(of_lines * (1.0 - after))
            points = points.at[index + 1].add(of_lines * after)
            return jnp.fft.rfft(points, 2 * n_wide)

        # A Voigt profile has the Fourier transform exp(-width q - variance q**2 / 2).
        # Cut at the highest frequency of the grid it rings, and a narrow line is
        # negative at every second point. With 2 sin(q / 2) for q it is positive at all
        # points and keeps its area, its variance and its far wings.
        q = 2.0 * jnp.sin(jnp.pi * jnp.fft.rfftfreq(2 * n_wide))

        # One width at a time, and the reverse slope sums it again, so that neither
        # keeps an array for each width.
        @jax.checkpoint
        def add(total, one):
            here = (below == one) * (1.0 - wider) + (below + 1 == one) * wider
            return total + wave(strength * here) * jnp.exp(-widths[one] * q), None

        total, _ = jax.lax.scan(add, jnp.zeros_like(q) * 1j, jnp.arange(self.n_widths))
        total = total - wave(strength * width) * self.repeats
        profile = jnp.fft.irfft(total * jnp.exp(-variance * q**2 / 2), 2 * n_wide)
        wide = jnp.maximum(profile[:n_wide], 0.0) * self.resolution / self.wide_grid
        return wide[self.n_before : self.n_before + self.n_nu]
