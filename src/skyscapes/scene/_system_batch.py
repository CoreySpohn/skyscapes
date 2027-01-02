"""Fixed padding of planet slots; NumPy is only a transient here."""

import equinox as eqx
import jax
import numpy as np
from hwoutils.constants import GM_SUN_AU3_PER_D2

# One circular, face-on 1 AU orbit, with zero phase and a fixed solar rate.
_PAD_ORBIT = dict(
    a_AU=np.asarray(1.0),
    n_rad_per_d=np.asarray(np.sqrt(GM_SUN_AU3_PER_D2)),
    ex=np.asarray(0.0),
    ey=np.asarray(0.0),
    quat=np.asarray([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0]),
    epoch_d=np.asarray(0.0),
)


def _says(node):
    """Whether an object names its fields that go by planet."""
    return hasattr(type(node), "planet_fields")


def _map_planets(change, node, count):
    """Change what has one entry for each planet, by what the object says it is.

    An object with planets names these fields in ``planet_fields``. Whatever it does not
    name, such as a table of kinds or of masses, stays as it is, whatever its length. In
    a named field objects that speak for themselves are asked in turn. A number that is
    given once for all planets stays too.
    """

    def visit(value):
        if _says(value):
            return _map_planets(change, value, count)
        return change(value) if np.ndim(value) and len(value) == count else value

    def named(node):
        fields = (getattr(node, name) for name in node.planet_fields)
        return [field for field in fields if field is not None]

    changed = [jax.tree.map(visit, field, is_leaf=_says) for field in named(node)]
    return eqx.tree_at(named, node, changed) if changed else node
