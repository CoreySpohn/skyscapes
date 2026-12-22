"""Which planets of a system keep their distance from heavier ones.

Two planets on circular orbits are too close when they are less than a set
number of mutual Hill radii apart. The rule goes from the heaviest planet to the
lightest, by mass: a planet stands if no heavier planet that stands is too
close to it. Eccentricities are not used.
"""

import jax
import jax.numpy as jnp
from hwoutils.constants import Mearth2kg, Msun2kg
from hwoutils.precision import like

_MASS_RATIO = Mearth2kg / Msun2kg


def _clearance(xp, pair_mass_Mearth, star_mass_Msun, mutual_hill_min):
    """Distance in ln(a) that two planets of this summed mass have to keep.

    The mutual Hill radius is ``(a1 + a2) / 2 * cbrt((m1 + m2) / (3 M))``. The
    distance is infinite where no two circles are far enough apart.
    """
    hill = xp.cbrt(pair_mass_Mearth * _MASS_RATIO / (3 * star_mass_Msun))
    return 2 * xp.arctanh(xp.minimum(mutual_hill_min / 2 * hill, 1.0))


def _standing(ln_a, mass_Mearth, present, star_mass_Msun, mutual_hill_min):
    """Mark the planets of one star that stand; planets of equal mass go by slot."""
    heavy_first = jnp.argsort(
        jnp.where(present, -mass_Mearth, like(jnp.inf, mass_Mearth)), stable=True
    )

    def settle(i, stands):
        k = heavy_first[i]
        keep = _clearance(
            jnp, mass_Mearth + mass_Mearth[k], star_mass_Msun, mutual_hill_min
        )
        taken = jnp.any(stands & (jnp.abs(ln_a - ln_a[k]) < keep))
        return stands.at[k].set(~taken)

    return jax.lax.fori_loop(
        0, jnp.sum(present), settle, jnp.zeros(present.shape, bool)
    )
