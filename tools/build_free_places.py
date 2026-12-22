"""Build the table of free places, with which stable systems are drawn.

A place at some separation from a star is free for a planet if no heavier planet
that stands is too close. The chance of that depends on heavier planets only. So
one sweep over many stars, from the heaviest planets to the lightest, gives it:
at each step the chance is counted over the stars, the next lighter planets are
drawn at the published rate over the chance, and those stand whose place is free.
What stands then has the published rate, and the next step can be counted.

The sweep is made for stars of several masses and writes
``population/data/free_places.npz``. It takes about half a minute for each. The
same seed gives the same table, bit for bit.

Usage: python tools/build_free_places.py
"""

from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from skyscapes.population._stability import _MASS_RATIO, _made_with, _too_close
from skyscapes.population._tables import _M_SPLIT, _grid, _mass_scatter_width

SEED, STARS = 0, 100_000
MUTUAL_HILL_MIN = 6.0
STAR_MASS_MSUN = np.array([0.5, 0.6, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0])
N_SEPARATIONS, N_MASSES = 101, 41
STEPS = 6  # of the sweep between two masses of the table
SLOTS = 48  # planets that can stand around one star
OUT = Path(__file__).resolve().parents[1] / "src/skyscapes/population/data"


def _rate_by_mass(rate, mass_edges, ln_mass):
    """Planets per star by separation cell and drawn mass, between ln_mass.

    Below 10 Earth radii a cell is named by its mean mass, and the masses scatter
    about it, up to the mean mass at 10 Earth radii. Each cell is read at four Gauss
    points.
    """
    points, weights = np.polynomial.legendre.leggauss(4)
    share = np.zeros((mass_edges.size - 1, ln_mass.size - 1))
    for j, (low, high) in enumerate(pairwise(np.log(mass_edges))):
        if (low + high) / 2 < np.log(_M_SPLIT):
            mean = (low + high) / 2 + points[:, None] * (high - low) / 2
            width = _mass_scatter_width(np, np.exp(mean))
            top = ndtr((np.log(_M_SPLIT) - mean) / width)
            below = np.minimum(ndtr((ln_mass - mean) / width) / top, 1)
            below[:, 0] = 0
            share[j] = weights / 2 @ np.diff(below, axis=1)
        else:
            share[j] = np.diff(np.clip(ln_mass, low, high)) / (high - low)
    return rate @ share


class _Systems:
    """The planets that stand so far, for many stars of one mass."""

    def __init__(self, stars, star_mass):
        self.star_mass = star_mass
        self.count = np.zeros(stars, int)
        self.a = np.full((stars, SLOTS), 1e300)  # an empty slot is nobody's neighbor
        self.mass = np.zeros((stars, SLOTS))

    def add(self, star, a, mass):
        """Let new planets stand, heavy first, each if its place is still free."""
        order = np.lexsort((-mass, star))
        star, a, mass = star[order], a[order], mass[order]
        rank = np.arange(star.size) - np.searchsorted(star, star, "left")
        for r in range(rank.max(initial=-1) + 1):
            now = np.flatnonzero(rank == r)
            who, used = star[now], self.count.max()
            others = self.a[who, :used], self.mass[who, :used]
            new = a[now, None], mass[now, None]
            taken = _too_close(*others, *new, self.star_mass, MUTUAL_HILL_MIN)
            now = now[~taken.any(axis=1)]
            who = star[now]
            self.a[who, self.count[who]] = a[now]
            self.mass[who, self.count[who]] = mass[now]
            self.count[who] += 1

    def share_free(self, places, mass):
        """Share of the stars at which each place is free for a planet of this mass.

        A planet at a1 takes the places from a1 (1 - q) / (1 + q) to
        a1 (1 + q) / (1 - q), where q is half the distance to keep, in units of the
        mean separation.
        """
        used = self.count.max()
        a, pair = self.a[:, :used], self.mass[:, :used] + mass
        q = MUTUAL_HILL_MIN / 2 * np.cbrt(pair * _MASS_RATIO / (3 * self.star_mass))
        left, right = a * (1 - q) / (1 + q), a * (1 + q) / (1 - q)
        order = np.argsort(left, axis=1)
        left = np.take_along_axis(left, order, 1)
        right = np.take_along_axis(right, order, 1)
        # Cut each interval where the ones before it end, so that none overlap.
        left[:, 1:] = np.maximum(left[:, 1:], np.maximum.accumulate(right, 1)[:, :-1])
        real = (right > left) & (left < places[-1])
        n = places.size + 1
        first = np.bincount(np.searchsorted(places, left[real], "right"), minlength=n)
        after = np.bincount(np.searchsorted(places, right[real], "left"), minlength=n)
        return 1 - np.cumsum(first - after)[:-1] / len(a)


def sweep(star_mass, rng, stars=STARS):
    """Chance that a place is free, by scaled separation and planet mass.

    Args:
        star_mass: Mass of the star [solar masses].
        rng: NumPy random generator.
        stars: Number of stars to count over.

    Returns:
        The separations [AU], the masses [Earth masses] and the chance, of shape
        ``(N_SEPARATIONS, N_MASSES)``.
    """
    rate, mass_edges, a_edges = _grid()
    lightest = mass_edges[0] * np.exp(-5 * _mass_scatter_width(np, mass_edges[0]))
    places = np.geomspace(a_edges[0], a_edges[-1], N_SEPARATIONS)
    fine = np.geomspace(lightest, mass_edges[-1], (N_MASSES - 1) * STEPS + 1)
    rate = _rate_by_mass(rate, mass_edges, np.log(fine))
    systems = _Systems(stars, star_mass)
    chance = np.ones((places.size, fine.size))
    for k in range(fine.size - 2, -1, -1):
        # Between two masses the chance goes on as it fell in the step before.
        top = chance[:, k + 1]
        fall = chance[:, min(k + 2, fine.size - 1)] - top
        least = 0.98 * min(top.min(), (top - fall).min())
        n = rng.poisson(rate[:, k] * stars / least)
        cell = np.repeat(np.arange(n.size), n)
        a = a_edges[cell] * (a_edges[cell + 1] / a_edges[cell]) ** rng.random(cell.size)
        down = rng.random(cell.size)
        node = np.log(a / places[0]) / np.log(places[1] / places[0])
        here = np.interp(node, np.arange(places.size), top)
        here -= down * np.interp(node, np.arange(places.size), fall)
        drawn = rng.random(cell.size) * here < least
        mass = fine[k + 1] * (fine[k] / fine[k + 1]) ** down
        star = rng.integers(stars, size=cell.size)
        systems.add(star[drawn], a[drawn], mass[drawn])
        chance[:, k] = systems.share_free(places, fine[k])
    print(
        f"{star_mass} solar masses: {systems.count.mean():.3f} planets per star, "
        f"published {rate.sum():.3f}; least chance {chance.min():.3f}"
    )
    return places, fine[::STEPS], chance[:, ::STEPS]


def main():
    """Write the table for all stellar masses."""
    rows = [
        sweep(star_mass, np.random.default_rng([SEED, row]))
        for row, star_mass in enumerate(STAR_MASS_MSUN)
    ]
    a_scaled, mass, _ = rows[0]
    rate, mass_edges, a_edges = _grid()
    np.savez_compressed(
        OUT / "free_places.npz",
        chance=np.stack([row[2] for row in rows]).astype(np.float16),
        star_mass_Msun=STAR_MASS_MSUN,
        a_scaled_AU=a_scaled,
        mass_Mearth=mass,
        rate=rate.astype(np.float32),
        a_edges_AU=a_edges,
        mass_edges_Mearth=mass_edges,
        mutual_hill_min=MUTUAL_HILL_MIN,
        made_with=_made_with(),
        seed=SEED,
        stars=STARS,
    )


if __name__ == "__main__":
    main()
