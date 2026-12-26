"""Line-of-sight integration of scattered light through a disk.

Coordinates are explicit east/north offsets in AU; sampling belongs to the caller.
The integrator owns ray coverage: Gauss-Legendre nodes cover the part of each
line of sight that a conservative height bound of the vertical law and the
cylinder of the surface density's outer radius leave, including edge-on views.
The physics lives in one private integrand callback that receives a
``DiskFrameSample``.

References:
    - Augereau, J.-C., Lagrange, A.-M., Mouillet, D., Papaloizou, J. C. B.,
      & Grorod, P. A. 1999, A&A, 348, 557 (the radiative transfer).
"""

import math
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import deg2rad
from hwoutils.leaves import is_concrete
from hwoutils.numerics import eps, safe_sqrt
from hwoutils.precision import like
from hwoutils.quadrature import gauss_legendre_rule
from jaxtyping import Array

# A vertical law is below exp(-16) = 1.1e-7 of its midplane value outside its
# height bound (4 e-folding heights for a Gaussian).
TAIL_TOLERANCE = math.exp(-16.0)

# Each pass shrinks the height bound to the radii the previous window reaches.
# Below the inclination where the window closes onto the chord the bound
# converges geometrically toward the tangent window of a linear flare.
_WINDOW_PASSES = 8

# A ray along which ln r changes by less than this keeps nodes that are even in depth.
_SLANTED = 0.1

# Radius, over the outer one, inside which nodes are even in y and not in ln r.
_CORE = 1e-3

# Node counts to choose from, and the error that decides, over the brightest ray of a
# disk seen edge-on. 64 is the least that resolves a thick layer at every tilt.
_NODE_COUNTS = (64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512)
_EDGE_ON_ERROR = 1e-3  # tol: algorithm, fraction of the brightest ray

HeightBounds = Callable[[Array, Array, float], Array]


def _sincos_deg(degrees, xp):
    """Reduce in degrees so supplementary angles share the same trig arguments."""
    quadrant = xp.rint(degrees / 90.0)
    angle = (degrees - 90.0 * quadrant) * deg2rad
    sine, cosine = xp.sin(angle), xp.cos(angle)
    quarter = (quadrant % 4).astype(np.int32)
    odd = (quarter % 2) == 1
    one = xp.asarray(1.0, dtype=sine.dtype)
    return (
        xp.where(quarter < 2, one, -one) * xp.where(odd, cosine, sine),
        xp.where((quarter == 0) | (quarter == 3), one, -one)
        * xp.where(odd, sine, cosine),
    )


def nodes_that_serve(surface_density, vertical) -> int:
    """Return the least node count that resolves a disk seen edge-on.

    The rays of :func:`los_integrate_scattered` lie in the midplane there and cross the
    whole disk, so a narrow ring is the shortest piece of them. Their light is summed on
    the host, isotropic and from the density along the line of nodes, with each count
    and with 8192 even steps. Tilted images of rings are then right to a few 1e-3 of
    their peak: the phase function and the layer cost a factor of up to about five.

    Args:
        surface_density: The ``AbstractSurfaceDensity`` of the disk.
        vertical: Its ``AbstractVerticalProfile``.

    Returns:
        The number of nodes, 64 to 512.

    Raises:
        ValueError: If a number of the disk is traced, or 512 nodes are too few.
    """
    if not is_concrete(surface_density, vertical):
        raise ValueError(
            "the number of nodes along a line of sight follows from the numbers of the "
            "disk, which a compiled function does not know: give n_los_nodes, or build "
            "the disk outside of it"
        )
    with jax.ensure_compile_time_eval():
        inner = float(surface_density.inner_radius_AU)
        outer = float(surface_density.outer_radius_AU)
        first = inner if inner > 0 else _CORE * outer
        log_r = np.linspace(math.log(first), math.log(outer), 8193)
        r = jnp.asarray(np.exp(log_r))
        light = surface_density(r, jnp.zeros_like(r)) / (vertical.height_AU(r) * r**2)
        light = np.abs(np.asarray(light))

    # The chart of los_integrate_scattered at 90 degrees, one row for each ray.
    x = np.concatenate([[0.0], np.exp(log_r[:-1:128])])[:, None]
    core = np.hypot(x, _CORE * outer)
    rim_t = np.arcsinh(np.sqrt(np.maximum(inner**2 - x**2, 0)) / core)
    reach = np.arcsinh(np.sqrt(outer**2 - x**2) / core) - rim_t

    def rays(nodes, weights):
        t = np.abs(nodes) * reach + rim_t
        there = np.interp(np.log(np.hypot(x, core * np.sinh(t))), log_r, light)
        return (there * core * np.cosh(t) * reach) @ weights

    steps = 8192
    truth = rays((2 * np.arange(steps) + 1) / steps - 1, np.full(steps, 2 / steps))
    most = _EDGE_ON_ERROR * truth.max()
    for n in _NODE_COUNTS:
        worst = np.abs(rays(*gauss_legendre_rule(-1, 1, n)) - truth).max()
        if worst <= most:
            return n
    raise ValueError(
        f"{n} nodes along a line of sight leave an error of "
        f"{worst / truth.max():.2g} of the brightest ray of this disk seen edge-on: "
        "its ring or a taper is too narrow for the space between inner_radius_AU and "
        "outer_radius_AU. Bring the radii closer to the ring, widen the taper, or give "
        "n_los_nodes to accept a number"
    )


class DiskFrameSample(eqx.Module):
    """Gauss-Legendre points along the lines of sight, in the disk frame.

    Every array has shape ``(n_nodes,) + sky_shape``: the node axis first, then
    the broadcast sky axes of the query offsets. The frame is centred on the
    star.

    Attributes:
        x_AU: In-plane coordinate along the line of nodes [AU], positive along
            sky (sin PA, cos PA) in (east, north).
        y_AU: In-plane coordinate perpendicular to the line of nodes [AU],
            positive toward the near half for inclinations below 90 degrees.
        z_AU: Height above the midplane [AU], positive toward the observer for
            inclinations below 90 degrees.
        distance_AU: Star-centred illumination distance [AU]. At the star itself
            (all offsets zero) it holds one, and every density vanishes there.
        scattering_cosine: Cosine of the scattering angle, one for light scattered
            straight toward the observer; zero at the star itself.
    """

    x_AU: Array
    y_AU: Array
    z_AU: Array
    distance_AU: Array
    scattering_cosine: Array


def los_integrate_scattered(
    integrand: Callable[[DiskFrameSample], Array],
    *,
    inclination_deg,
    position_angle_deg,
    east_AU,
    north_AU,
    outer_radius_AU,
    height_bounds: HeightBounds,
    n_nodes: int,
    inner_radius_AU=0.0,
    split: bool = False,
) -> Array:
    """Integrate scattered light along each line of sight through the disk.

    Private integration chart: (east, north, toward), with depth ``l``
    positive toward the observer (the negative of public sky z). The line of
    nodes is (sin(PA), cos(PA)) in (east, north), with astronomical position
    angle PA north through east. Inclination zero is face-on. With
    ``x = sin(PA) e + cos(PA) n`` and ``y0 = -cos(PA) e + sin(PA) n`` the disk
    frame is ``y = y0 cos(i) + l sin(i)`` and ``z = -y0 sin(i) + l cos(i)``.

    Coverage. The emitting region of a ray is the intersection of the slab
    ``|z| <= H`` with the cylinder ``x^2 + y^2 <= R^2`` of the surface
    density's outer radius ``R``. ``H`` comes from
    ``height_bounds(r_lo, r_hi, TAIL_TOLERANCE)``, conservative over the radii
    ``[r_lo, r_hi]`` the current window reaches: it starts from the whole
    chord and shrinks for a fixed number of passes, each conservative because
    the previous window holds every emitting point. Slab and chord are
    intersected in depth without dividing by a vanishing ``cos(i)`` or
    ``sin(i)``: within one float epsilon of zero that slab is open and the
    other bounds the ray, so the window is finite and differentiable through
    face-on and edge-on. There is no radial mask: densities vanish smoothly at
    their own support ends.

    Nodes. A Gauss-Legendre rule lies evenly in depth where the radius hardly changes
    along the window. Where it does, the rule lies evenly in ``t`` with ``dt = dy / r``,
    which stands still inside the inner radius: a ring keeps its share of the nodes
    however far out the disk ends.

    Args:
        integrand: Private, pure callback ``sample -> values`` with shape
            ``lead + (n_nodes,) + sky_shape``, ``lead`` any leading
            (wavelength) axes. It applies the density, the phase function and
            the inverse-square illumination.
        inclination_deg: Disk inclination [deg].
        position_angle_deg: Major-axis angle north through east [deg].
        east_AU: East offsets in AU, broadcastable with north_AU.
        north_AU: North offsets in AU, broadcastable with east_AU.
        outer_radius_AU: Outer radius of the surface density [AU]; nothing
            emits beyond it.
        height_bounds: Conservative height bound of the vertical law,
            ``(r_lo_AU, r_hi_AU, tail_tolerance) -> H_AU``.
        n_nodes: Number of Gauss-Legendre nodes (static).
        inner_radius_AU: Inner radius of the surface density [AU]; nothing emits
            inside it.
        split: Whether half of the nodes lie on each side of the midplane, for a
            vertical law with a kink there.

    Returns:
        Integral over depth [AU] of the integrand, shape ``lead + sky_shape``.
    """
    east, north = jnp.broadcast_arrays(jnp.asarray(east_AU), jnp.asarray(north_AU))
    dtype = jnp.result_type(
        east, north, inclination_deg, position_angle_deg, outer_radius_AU
    )
    east, north = east.astype(dtype), north.astype(dtype)
    outer = jnp.asarray(outer_radius_AU, dtype=dtype)
    inner = jnp.asarray(inner_radius_AU, dtype=dtype)
    sin_i, cos_i = _sincos_deg(jnp.asarray(inclination_deg, dtype=dtype), jnp)
    sin_pa, cos_pa = _sincos_deg(jnp.asarray(position_angle_deg, dtype=dtype), jnp)
    x = sin_pa * east + cos_pa * north
    y0 = -cos_pa * east + sin_pa * north

    # Branch guards come before any division, so derivatives stay finite.
    tiny = eps(dtype)
    open_chord = jnp.abs(sin_i) <= tiny
    open_slab = jnp.abs(cos_i) <= tiny
    safe_sin = jnp.where(open_chord, jnp.ones_like(sin_i), sin_i)
    safe_cos = jnp.where(open_slab, jnp.ones_like(cos_i), cos_i)
    chord_center = -y0 * cos_i / safe_sin
    chord_half = safe_sqrt(jnp.maximum(outer**2 - x**2, 0)) / jnp.abs(safe_sin)
    slab_center = y0 * sin_i / safe_cos

    def window(height):
        slab_half = height / jnp.abs(safe_cos)
        chord_lo, chord_hi = chord_center - chord_half, chord_center + chord_half
        slab_lo, slab_hi = slab_center - slab_half, slab_center + slab_half
        lo = jnp.where(
            open_chord,
            slab_lo,
            jnp.where(open_slab, chord_lo, jnp.maximum(chord_lo, slab_lo)),
        )
        hi = jnp.where(
            open_chord,
            slab_hi,
            jnp.where(open_slab, chord_hi, jnp.minimum(chord_hi, slab_hi)),
        )
        return lo, hi

    def reached_radii(lo, hi):
        y_lo, y_hi = y0 * cos_i + lo * sin_i, y0 * cos_i + hi * sin_i
        nearest = jnp.where(
            y_lo * y_hi <= 0,
            jnp.zeros_like(y_lo),
            jnp.minimum(jnp.abs(y_lo), jnp.abs(y_hi)),
        )
        farthest = jnp.maximum(jnp.abs(y_lo), jnp.abs(y_hi))
        r_lo = safe_sqrt(x**2 + nearest**2)
        r_hi = jnp.minimum(safe_sqrt(x**2 + farthest**2), outer)
        return jnp.minimum(r_lo, r_hi), r_hi

    height = height_bounds(jnp.minimum(jnp.abs(x), outer), outer, TAIL_TOLERANCE)
    for _ in range(_WINDOW_PASSES):
        reached = reached_radii(*window(height))
        height = jnp.minimum(height, height_bounds(*reached, TAIL_TOLERANCE))
    lo, hi = window(height)
    width = jnp.maximum(hi - lo, 0.0)

    # Along a ray that leaves its radius the light follows ln r: a ring is a short piece
    # of it on either side of the star, wherever the disk ends. Nodes even in t, with
    # dt = dy / r, are even in that sense, and t stands still in the hole of the disk.
    core = safe_sqrt(x**2 + (_CORE * outer) ** 2)
    rim_t = jnp.arcsinh(safe_sqrt(jnp.maximum(inner**2 - x**2, 0)) / core)

    def to_t(depth):
        y = y0 * cos_i + depth * sin_i
        side = jnp.where(y < 0, -1, 1)
        return side * jnp.maximum(jnp.arcsinh(side * y / core) - rim_t, 0)

    ends = lo, lo + width, slab_center
    t_ends = tuple(to_t(end) for end in ends)
    slanted = jnp.abs(t_ends[1] - t_ends[0]) > _SLANTED
    start, end, middle = (
        jnp.where(slanted, *pair) for pair in zip(t_ends, ends, strict=True)
    )

    # Half of the nodes on each side of the midplane, or all of them in one piece.
    half = n_nodes // 2 if split else 0
    rules = [gauss_legendre_rule(0, 1, n) for n in (half, n_nodes - half) if n]
    middle = jnp.clip(middle, jnp.minimum(start, end), jnp.maximum(start, end))
    middle = middle if half else start
    shape = (n_nodes,) + (1,) * width.ndim
    # Before the midplane the nodes count backwards from it.
    back = [rules[0][0] - 1] if half else []
    nodes = like(np.concatenate([*back, rules[-1][0]]), width).reshape(shape)
    weights = like(np.concatenate([r[1] for r in rules]), width).reshape(shape)
    after = (np.arange(n_nodes) >= half).reshape(shape)
    way = jnp.where(after, end - middle, middle - start) if half else end - start
    place, weights = middle + nodes * way, weights * way

    # y = core sinh and r = core cosh of t, put back by the hole.
    e = jnp.where(place < 0, place - rim_t, place + rim_t)
    e = core * jnp.exp(jnp.where(slanted, e, 0))
    rest, per_y = core**2 / e, 0.5 / safe_sin
    depth = jnp.where(slanted, (e - rest) * per_y + chord_center, place)
    weights = weights * jnp.where(slanted, (e + rest) * per_y, 1)

    y = y0 * cos_i + depth * sin_i
    z = -y0 * sin_i + depth * cos_i
    distance_sq = x * x + y * y + z * z
    distance = safe_sqrt(distance_sq)
    lit = distance_sq > 0
    safe_distance = jnp.where(lit, distance, jnp.ones_like(distance))
    sample = DiskFrameSample(
        x_AU=jnp.broadcast_to(x, depth.shape),
        y_AU=y,
        z_AU=z,
        distance_AU=safe_distance,
        scattering_cosine=jnp.where(lit, depth / safe_distance, jnp.zeros_like(depth)),
    )
    values = integrand(sample)
    return (values * weights).sum(axis=-(1 + width.ndim))
