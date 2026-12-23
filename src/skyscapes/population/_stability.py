"""Which planets of a system keep their distance, and where a place is free.

Two planets on circular orbits are too close when they are less than a set
number of mutual Hill radii apart. The rule goes from the heaviest planet to the
lightest, by mass: a planet stands if no heavier planet that stands is too
close to it. Eccentricities are not used.

A lighter planet never matters to a heavier one. So the chance F that a place is
free for a planet depends on heavier planets only. Planets drawn at the published
rate over F, of which those stay whose place is free, have the published rate.
F is a table, made by ``tools/build_free_places.py`` for the published rates.
"""

import math
from functools import cache
from importlib import resources
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import Mearth2kg, Msun2kg
from hwoutils.interpolation import interp_linear
from hwoutils.numerics import same
from hwoutils.precision import like

from ._tables import _M_BREAK_1, _M_SPLIT, _mass_scatter_width

_MASS_RATIO = Mearth2kg / Msun2kg


def _too_close(a1, mass1, a2, mass2, star_mass_Msun, mutual_hill_min):
    """Whether two circular orbits are closer than so many mutual Hill radii.

    The mutual Hill radius is ``(a1 + a2) / 2 * cbrt((m1 + m2) / (3 M))``, with
    planet masses in Earth masses here. Both sides are cubed, which saves the
    root. A number that is none counts as too close. Works on NumPy and JAX arrays.
    """
    apart = abs(a1 - a2) / (a1 + a2)
    pair = (mass1 + mass2) * _MASS_RATIO / (3 * star_mass_Msun)
    return ~(apart**3 >= (mutual_hill_min / 2) ** 3 * pair)


def _standing(a, mass_Mearth, present, star_mass_Msun, mutual_hill_min):
    """Mark the planets of one star that stand; planets of equal mass go by slot."""
    heavy_first = jnp.argsort(
        jnp.where(present, -mass_Mearth, like(jnp.inf, mass_Mearth)), stable=True
    )

    def settle(i, stands):
        k = heavy_first[i]
        near = _too_close(
            a, mass_Mearth, a[k], mass_Mearth[k], star_mass_Msun, mutual_hill_min
        )
        return stands.at[k].set(~jnp.any(stands & near))

    return jax.lax.fori_loop(
        0, jnp.sum(present), settle, jnp.zeros(present.shape, bool)
    )


class _FreePlaces(NamedTuple):
    """Chance that a place is free, and what it was made for.

    Attributes:
        chance: The chance F, shape (stellar masses, separations, planet masses).
        star_mass_Msun: Masses of the stars [solar masses].
        a_scaled_AU: Scaled separations ``a / sqrt(L)`` [AU].
        mass_Mearth: Planet masses [Earth masses].
        rate: The rates it was made for, in planets per star and cell.
        a_edges_AU: Cell edges of these rates in scaled separation [AU].
        mass_edges_Mearth: Cell edges of these rates in mass [Earth masses].
        mutual_hill_min: The distance it was made for, in mutual Hill radii.
    """

    chance: np.ndarray
    star_mass_Msun: np.ndarray
    a_scaled_AU: np.ndarray
    mass_Mearth: np.ndarray
    rate: np.ndarray
    a_edges_AU: np.ndarray
    mass_edges_Mearth: np.ndarray
    mutual_hill_min: np.ndarray


def _made_with():
    """The numbers beside the rates that the table depends on.

    They are the mass of the Earth in solar masses, the two masses where the
    scatter changes, and the scatter in mass below and above the first.
    """
    widths = _mass_scatter_width(np, np.array([_M_BREAK_1, _M_SPLIT]))
    return np.array([_MASS_RATIO, _M_BREAK_1, _M_SPLIT, *widths])


@cache
def _free_places():
    """Read the table, or refuse it if a number it depends on has changed since."""
    path = resources.files("skyscapes.population").joinpath("data", "free_places.npz")
    with path.open("rb") as file, np.load(file) as data:
        if not np.all(same(data["made_with"], _made_with())):
            raise ValueError(
                "free_places.npz was made with another scatter between mass and "
                "radius, or another mass of the Earth. Make it again with "
                "tools/build_free_places.py."
            )
        return _FreePlaces(*(data[name] for name in _FreePlaces._fields))


def _made_for_other(occurrence, mutual_hill_min):
    """The reason to refuse rates and distances that the table was not made for."""
    table = _free_places()
    message = (
        "Stable systems can be drawn for the rates of load_occurrence_table and "
        f"mutual_hill_min = {table.mutual_hill_min:g} only: the table of free "
        "places was made for these. stable=False works for all rates."
    )
    pairs = (
        (occurrence.rate, table.rate),
        (occurrence.a_edges_AU, table.a_edges_AU),
        (occurrence.mass_edges_Mearth, table.mass_edges_Mearth),
        (mutual_hill_min, table.mutual_hill_min),
    )
    if any(jnp.shape(ours) != made_for.shape for ours, made_for in pairs):
        raise ValueError(message)

    def differ(ours, made_for):
        # The table holds the rates in single precision, and nearly empty cells
        # carry the rounding of the largest rate.
        made_for = like(made_for, ours)
        allowed = 1e-6 * made_for + 1e-9 * made_for.max()
        return ~jnp.all(jnp.abs(ours - made_for) <= allowed)

    return {message: jnp.any(jnp.stack([differ(*pair) for pair in pairs]))}


def _star_mass_range():
    """Least and largest stellar mass of the table [solar masses]."""
    masses = _free_places().star_mass_Msun
    return masses[0], masses[-1]


def _chance_at_star(star_mass_Msun):
    """Chance that a place is free around one star, by separation and planet mass.

    Between two stars of the table it is read along ``M**(-1/3)``, the length of a
    Hill radius, in which it is nearly straight.
    """
    table = _free_places()
    return interp_linear(
        -(star_mass_Msun ** (-1 / 3)),
        -(table.star_mass_Msun ** (-1 / 3)),
        like(table.chance, star_mass_Msun),
        axis=0,
        tail="clamp",
    )


def _chance_at(chance, a_scaled_AU, mass_Mearth):
    """Read the chance of one star at separations and masses of equal shape (n,)."""
    table = _free_places()
    by_mass = interp_linear(
        jnp.log(a_scaled_AU), np.log(table.a_scaled_AU), chance, axis=0, tail="clamp"
    )
    return interp_linear(
        jnp.log(mass_Mearth),
        np.log(table.mass_Mearth),
        by_mass,
        axis=1,
        tail="clamp",
        pointwise=True,
    )


def _most_candidates():
    """Planets to draw around one star at most, before those that find no place go.

    Their number is Poisson. The bound is 12 standard deviations above its mean
    for the star with the fewest free places.
    """
    table = _free_places()
    mean = table.rate.sum() / table.chance.min()
    return math.ceil(mean + 12 * math.sqrt(mean))
