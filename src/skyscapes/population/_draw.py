"""Draw planet populations for a set of stars from an occurrence-rate grid.

The draw follows the ExoVista planet generator, which draws from the Dulz et
al. (2020) occurrence rates and prunes by mutual Hill stability:

1. The planets of each planet bin are drawn for the whole star sample at once:
   ``round(rate * n_stars)`` planets per bin, placed in the bin's cells in
   proportion to the cell rates. The sample total is therefore fixed.
2. Each planet gets a scaled semi-major axis (log-uniform in its cell, times
   ``sqrt(L)`` of the host), a mass (log-uniform in its cell), a radius from the
   Chen and Kipping (2017) mean relation, a random host star, and uniform orbital
   angles; eccentricity follows the configured distribution (circular when none)
   and inclination is uniform in a configured range.
3. Planets of a star are sorted by semi-major axis. Wherever two neighbors are
   closer than `mutual_hill_min` mutual Hill radii the lighter one is removed
   (repeated until none is), then cells left short of their expected count are
   refilled on random stars and the stability pass runs again, until the total
   reaches the expected count or stalls. A star holds at most `max_planets`
   planets; the widest orbits are dropped beyond that.
4. Each planet gets a type from the ExoVista albedo list.

Because the refill places planets on random stars to conserve the sample total,
one call draws every star of a world together. It is a pure function of a key
and the star arrays with fixed output shapes, so ``jax.vmap`` over keys draws
many worlds and ``eqx.filter_jit`` compiles it once per number of stars. For
many worlds on one device, ``draw_populations`` (a ``lax.map`` over keys) is
the faster entry: the forced-count selection then stops at the first offer size
that is exact, which ``vmap`` cannot do and so sorts in full instead.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import priorities
from hwoutils.constants import AU2m, G, G_si, Mearth2kg, Msun2kg, d2s, deg2rad
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.precision import like
from jaxtyping import Array
from orbix.equations.orbit import state_vector_to_keplerian
from orbix.system import FrameOrbit, IsotropicInclination, from_axis_angle, rotate

from ..habitable_zone import HZ_INNER_EEID, HZ_OUTER_EEID
from ._tables import mass_to_radius

_ABSENT_A = 1.0e20  # sort key of an empty slot
_EARTH_MASSES_PER_SUN = 333000.0  # the generator's mass ratio for the Hill criterion
_NEW_PER_STAR = 48  # most planets one star can receive in one refill pass
_ISOTROPIC_INCLINATION = IsotropicInclination()  # radians, density sin(i)/2


class PopulationConfig(eqx.Module):
    """Settings of the draw; the defaults are the ExoVista generator's.

    Attributes:
        eccentricity: Eccentricity distribution of the planets, a
            `priorities.AbstractDistribution` such as `kipping_eccentricity()`, or
            ``None`` for circular orbits (the ExoVista default).
        inclination_rad: Distribution of the planet inclination to the system midplane
            in radians, a scalar `priorities.AbstractDistribution` such as
            ``priorities.TruncatedDistribution(IsotropicInclination(), high=0.1)``
            with `orbix.system.IsotropicInclination`, or ``None`` for coplanar
            orbits. The default is the ExoVista generator's, uniform on 0 to 5
            degrees.
        earth_candidate_probability: Probability that a planet inside the exoEarth
            candidate box is an exoEarth-candidate type.
        mutual_hill_min: Smallest allowed separation in mutual Hill radii.
        max_planets: Planet slots per star. At the published rates a star has
            more than the default with a chance of 3e-12.
        max_iterations: Refill passes before the draw stops.
        max_stalled: Passes without a gain in stable planets before it stops.
    """

    eccentricity: priorities.AbstractDistribution | None = None
    inclination_rad: priorities.AbstractDistribution | None = eqx.field(
        default_factory=lambda: priorities.Uniform(0.0, 5.0 * deg2rad)
    )
    earth_candidate_probability: Array = eqx.field(default=1.0, converter=as_float_leaf)
    mutual_hill_min: Array = eqx.field(default=6.0, converter=as_float_leaf)
    max_planets: int = eqx.field(static=True, default=40)
    max_iterations: int = eqx.field(static=True, default=200)
    max_stalled: int = eqx.field(static=True, default=50)

    def __check_init__(self):
        """Refuse an inclination distribution whose support exceeds ``[0, pi]``.

        Returns:
            None.
        """
        if self.inclination_rad is None:
            return
        low, high = self.inclination_rad.support()
        if not is_concrete(low, high):
            return
        if bool(jnp.any(low < 0.0)) or bool(jnp.any(high > math.pi)):
            raise ValueError("inclination_rad must have support within [0, pi]")


def _unit_uniform(key, shape, ref):
    """Draw on [0, 1) with bounds in the same precision as the output."""
    return jax.random.uniform(
        key, shape, dtype=ref.dtype, minval=like(0.0, ref), maxval=like(1.0, ref)
    )


def _draw_angle(key, shape, ref):
    """Draw an azimuth in radians at the working precision."""
    return priorities.Uniform(like(0.0, ref), like(math.tau, ref)).sample(key, shape)


def _draw_inclination(key, shape, ref):
    """Draw an isotropic inclination in radians at the working precision."""
    q = _unit_uniform(key, shape, ref)
    return _ISOTROPIC_INCLINATION.icdf(q)


def _draw_tilt(config, key, shape, ref):
    """Draw planet inclinations to the midplane [rad]; zero when coplanar."""
    if config.inclination_rad is None:
        return jnp.zeros(shape, dtype=ref.dtype)
    return config.inclination_rad.sample(key, shape)


class PlanetPopulation(eqx.Module):
    """One world's planets: `max_planets` slots per star, sorted by semi-major axis.

    Planet leaves have shape ``[n_stars, max_planets]``; an absent slot has
    ``present`` false and zero mass, radius and semi-major axis.

    Attributes:
        present: Whether the slot holds a planet.
        mass_Mearth: Planet mass in Earth masses.
        radius_Rearth: Planet radius in Earth radii.
        a_AU: Semi-major axis in AU.
        e: Eccentricity.
        inc_deg: Inclination to the system midplane.
        node_deg: Longitude of the ascending node in the midplane frame.
        argperi_deg: Argument of periapsis in the midplane frame.
        mean_anomaly_deg: Mean anomaly at the reference epoch.
        type_index: Index into `PlanetTypes` (the albedo spectrum), 0 if absent.
        midplane_inc_deg: ``[n_stars]`` inclination of the system midplane to the sky.
        midplane_position_angle_deg: ``[n_stars]`` major-axis position angle,
            north through east [deg].
    """

    present: jnp.ndarray
    mass_Mearth: jnp.ndarray
    radius_Rearth: jnp.ndarray
    a_AU: jnp.ndarray
    e: jnp.ndarray
    inc_deg: jnp.ndarray
    node_deg: jnp.ndarray
    argperi_deg: jnp.ndarray
    mean_anomaly_deg: jnp.ndarray
    type_index: jnp.ndarray
    midplane_inc_deg: jnp.ndarray
    midplane_position_angle_deg: jnp.ndarray


_PLANET_FIELDS = (
    "a_AU",
    "mass_Mearth",
    "radius_Rearth",
    "e",
    "inc_deg",
    "node_deg",
    "argperi_deg",
    "mean_anomaly_deg",
    "cell",
)


def earth_like(a_AU, radius_Rearth, luminosity_Lsun):
    """Whether a planet is an exoEarth candidate (``get_earth_like_planet_indices``).

    The scaled semi-major axis ``a / sqrt(L)`` lies in
    ``[HZ_INNER_EEID, HZ_OUTER_EEID)``
    and the radius in ``[0.8 / sqrt(a_scaled), 1.4)`` Earth radii (Stark et al.
    2019, the same box the ExoVista planet-type table uses for exoEarth candidates).

    Args:
        a_AU: Semi-major axis [AU].
        radius_Rearth: Planet radius [Earth radii].
        luminosity_Lsun: Host luminosity [solar luminosities].

    Returns:
        Boolean flag, true for an exoEarth candidate, broadcast over the inputs.
    """
    return _earth_like(a_AU, radius_Rearth, luminosity_Lsun, xp=jnp)


def _earth_like(a_AU, radius_Rearth, luminosity_Lsun, *, xp):
    """Evaluate the candidate box on host FITS values or traced population arrays."""
    a_scaled = a_AU / xp.sqrt(luminosity_Lsun)
    lower_r = 0.8 / xp.sqrt(a_scaled)
    return (
        (a_scaled >= HZ_INNER_EEID)
        & (a_scaled < HZ_OUTER_EEID)
        & (radius_Rearth >= lower_r)
        & (radius_Rearth < 1.4)
    )


def _sort_by_a(fields, present):
    """Order every slot array of every star by semi-major axis, empty slots last."""
    key = jnp.where(present, fields["a_AU"], like(_ABSENT_A, fields["a_AU"]))
    order = jnp.argsort(key, axis=1)
    take = lambda x: jnp.take_along_axis(x, order, axis=1)  # noqa: E731
    return jax.tree_util.tree_map(take, fields), take(present)


def _remove_unstable(a_AU, mass_Mearth, present, three_star_mass_Mearth, hill_min):
    """Mark planets removed until no pair is closer than `hill_min` mutual Hill radii.

    One star, slots sorted by semi-major axis. The first unstable pair loses its
    lighter member and the scan restarts, which is the generator's sweep.
    """
    if present.size < 2:
        return present
    slots = jnp.arange(present.size, dtype=jnp.int32)

    def inspect(alive):
        # Each live outer slot pairs with its nearest surviving predecessor.
        previous = jax.lax.cummax(jnp.where(alive, slots, -1), axis=0)[:-1]
        inner = jnp.maximum(previous, 0)
        both = (previous >= 0) & alive[1:]
        a_in, a_out = a_AU[inner], a_AU[1:]
        m_in, m_out = mass_Mearth[inner], mass_Mearth[1:]
        safe_m = jnp.where(both, m_in + m_out, like(1.0, mass_Mearth))
        hill = (
            2.0
            * (a_out - a_in)
            / (a_out + a_in)
            * (three_star_mass_Mearth / safe_m) ** (1.0 / 3.0)
        )
        bad = both & (hill < hill_min)
        k = jnp.argmax(bad)
        remove = jnp.where(m_out[k] > m_in[k], inner[k], slots[k + 1])
        return alive, jnp.any(bad), remove

    def remove_one(state):
        alive, _, remove = state
        return inspect(alive.at[remove].set(False))

    return jax.lax.while_loop(lambda state: state[1], remove_one, inspect(present))[0]


def _type_weights(types, config, a_scaled, radius):
    """Unnormalized eligible-type probabilities shared by both population laws."""
    r_lo = jnp.where(
        types.earth_candidate,
        types.radius_min_Rearth / jnp.sqrt(a_scaled)[..., None],
        types.radius_min_Rearth,
    )
    fits = (
        (r_lo < radius[..., None])
        & (radius[..., None] < types.radius_max_Rearth)
        & (types.a_min_AU < a_scaled[..., None])
        & (a_scaled[..., None] < types.a_max_AU)
    )
    any_candidate = jnp.any(fits & types.earth_candidate, axis=-1, keepdims=True)
    p_eec = like(config.earth_candidate_probability, types.weight)
    scale = jnp.where(types.earth_candidate, p_eec, 1.0 - p_eec)
    weight = types.weight * fits * jnp.where(any_candidate, scale, jnp.ones_like(scale))
    return weight


def _sample_types(key, types, config, a_scaled, radius, present):
    """Select types with the replica fallback and cumulative tie convention."""
    weight = _type_weights(types, config, a_scaled, radius)
    cum = jnp.cumsum(weight, axis=-1)
    draw = _unit_uniform(key, radius.shape, cum) * cum[..., -1]
    type_index = jnp.sum(cum < draw[..., None], axis=-1)
    fallback = types.names.index("Mars") if "Mars" in types.names else 0
    type_index = jnp.where(cum[..., -1] > 0.0, type_index, fallback)
    type_index = jnp.where(present, jnp.minimum(type_index, len(types.names) - 1), 0)
    return type_index


_OFFER_STEPS = (4, 16, 64)


def _first_in_bin_ladder(sort_key, per_bin_count, n_take, bin_entry, big):
    """Mark the first ``n_take[bin]`` entries of each bin by ``(sort_key, index)``.

    ``sort_key`` is ``[n_cells, n_stars]`` with every key of bin ``b`` inside
    ``[b, b + 0.5]`` and unused entries set to ``big``; ``per_bin_count`` counts
    the entries of each bin that hold a real key. Equal keys are ordered by flat
    index (cell, then star), the order of a stable full sort.

    The selection per bin is small, so each cell offers only its ``k`` smallest
    entries and the offers are ranked instead of every entry. The result is
    exact when no cell has all ``k`` offers inside the selection: an entry that
    was not offered then sits behind an offer that already ranks past the
    selection, and every offered entry is ranked against all that beats it.
    Otherwise the next, larger ``k`` is tried, and the last resort is the full
    stable sort (`_first_in_bin_full`). ``top_k`` keeps the lower index first
    among equal keys and the offer sort is stable, which keeps the tie order.
    """
    dtype = sort_key.dtype
    n_bins = n_take.shape[0]
    n_cells, n_stars = sort_key.shape

    def offers(k):
        negated, star = jax.lax.top_k(-sort_key, k)
        offer = -negated
        offer_bin = jnp.broadcast_to(bin_entry[:, :1], offer.shape)
        valid = offer < big
        order = jnp.argsort(offer.ravel())
        position = (
            jnp.zeros(offer.size, dtype=dtype)
            .at[order]
            .set(jnp.arange(offer.size, dtype=dtype))
        )
        n_valid = jax.ops.segment_sum(
            valid.astype(dtype).ravel(), offer_bin.ravel(), n_bins
        )
        rank = (
            position.reshape(offer.shape) - (jnp.cumsum(n_valid) - n_valid)[offer_bin]
        )
        chosen = valid & (rank < n_take[offer_bin])
        saturated = chosen[:, -1]
        cell = jnp.broadcast_to(jnp.arange(n_cells)[:, None], offer.shape)
        marked = jnp.zeros(sort_key.shape, bool).at[cell, star].set(chosen)
        return marked, ~jnp.any(saturated)

    def attempt(steps):
        if not steps or steps[0] >= n_stars:
            return _first_in_bin_full(sort_key, per_bin_count, n_take, bin_entry, big)
        marked, exact = offers(steps[0])
        return jax.lax.cond(exact, lambda: marked, lambda: attempt(steps[1:]))

    return attempt(_OFFER_STEPS)


def _first_in_bin_full(sort_key, per_bin_count, n_take, bin_entry, big):
    """The full stable sort that `_first_in_bin_ladder` falls back to."""
    first = jnp.cumsum(per_bin_count) - per_bin_count
    order = jnp.argsort(sort_key.ravel())
    position = (
        jnp.zeros(sort_key.size, dtype=sort_key.dtype)
        .at[order]
        .set(jnp.arange(sort_key.size, dtype=sort_key.dtype))
    )
    rank = position.reshape(sort_key.shape) - first[bin_entry]
    return rank < n_take[bin_entry]


@jax.custom_batching.custom_vmap
def _first_in_bin_arrays(sort_key, per_bin_count, n_take, bin_entry, big):
    return _first_in_bin_ladder(sort_key, per_bin_count, n_take, bin_entry, big)


@_first_in_bin_arrays.def_vmap
def _first_in_bin_batched(axis_size, in_batched, *args):
    # A batched predicate turns every rung of the ladder's cond into a select, so
    # the ladder would cost more than the sort it replaces; batch the sort itself.
    axes = tuple(0 if batched else None for batched in in_batched)
    return jax.vmap(_first_in_bin_full, in_axes=axes)(*args), True


def _first_in_bin(sort_key, per_bin_count, n_take, bin_entry, big):
    """`_first_in_bin_ladder`, with a plain full sort under `jax.vmap`."""
    return _first_in_bin_arrays(
        sort_key, per_bin_count, n_take, bin_entry, jnp.asarray(big, sort_key.dtype)
    )


def draw_population(key, occurrence, types, luminosity_Lsun, mass_Msun, config=None):
    """Draw one world's planets for the stars with the given luminosities and masses.

    Args:
        key: A JAX PRNG key.
        occurrence: The `OccurrenceTable` to draw from.
        types: The `PlanetTypes` that planets are assigned to.
        luminosity_Lsun: ``[n_stars]`` host luminosities in solar units.
        mass_Msun: ``[n_stars]`` host masses in solar masses.
        config: A `PopulationConfig`; the default is the ExoVista generator's.

    Returns:
        A `PlanetPopulation` with ``[n_stars, config.max_planets]`` planet leaves.
    """
    return _draw_population(
        key,
        occurrence,
        types,
        jnp.asarray(luminosity_Lsun),
        jnp.asarray(mass_Msun),
        config,
    )


# One module-level program per (shapes, static fields): an eager call used to build
# fresh while-loop closures and recompile on every call.
@eqx.filter_jit
def _draw_population(key, occurrence, types, luminosity_Lsun, mass_Msun, config):
    luminosity_Lsun, mass_Msun = jnp.asarray(luminosity_Lsun), jnp.asarray(mass_Msun)
    dtype = jnp.result_type(luminosity_Lsun, mass_Msun, occurrence.rate)
    luminosity_Lsun = jnp.asarray(luminosity_Lsun, dtype=dtype)
    if config is None:
        config = PopulationConfig(
            inclination_rad=priorities.Uniform(
                like(0.0, luminosity_Lsun), like(5.0 * deg2rad, luminosity_Lsun)
            )
        )
    n_stars = luminosity_Lsun.shape[0]
    n_slots = config.max_planets
    n_a, n_m = occurrence.rate.shape
    cap = math.ceil(1.25 * occurrence.total_rate * n_stars) + 64
    sqrt_l = jnp.sqrt(luminosity_Lsun)
    three_ms = 3.0 * jnp.asarray(mass_Msun, dtype=dtype) * _EARTH_MASSES_PER_SUN
    a_edges = occurrence.a_edges_AU
    m_edges = occurrence.mass_edges_Mearth

    key, k_pa, k_inc, k_flip, k_bin, k_type = jax.random.split(key, 6)
    midplane_pa = jnp.degrees(_draw_angle(k_pa, (n_stars,), luminosity_Lsun))
    midplane_inc = jnp.degrees(_draw_inclination(k_inc, (n_stars,), luminosity_Lsun))
    midplane_inc = jnp.where(
        _unit_uniform(k_flip, (n_stars,), luminosity_Lsun) < 0.5,
        midplane_inc - 180.0,
        midplane_inc,
    )

    # Expected planets per cell. Each (cell, star) entry is a Bernoulli trial at the
    # cell rate; every planet bin is then forced to hold round(rate * n_stars)
    # planets by switching on the entries with the largest random numbers or
    # switching off the hits with the smallest, as the generator does.
    n_cells = n_a * n_m
    bin_flat = occurrence.bin_id.ravel()
    covered = (bin_flat >= 0)[:, None]
    bin_entry = jnp.broadcast_to(
        jnp.where(bin_flat >= 0, bin_flat, 0)[:, None], (n_cells, n_stars)
    )
    rand = _unit_uniform(k_bin, (n_cells, n_stars), luminosity_Lsun)
    hit = (rand < occurrence.rate.ravel()[:, None]) & covered
    per_bin = lambda x: jax.ops.segment_sum(  # noqa: E731
        x.sum(axis=1).astype(dtype),
        jnp.where(bin_flat >= 0, bin_flat, 0),
        occurrence.n_bins,
    )
    target = jnp.round(
        per_bin(
            covered * occurrence.rate.ravel()[:, None] * jnp.ones(n_stars, dtype=dtype)
        )
    )
    # Each bin needs only one ranking: highest draws among all covered
    # entries for additions, or lowest draws among hits for removals.
    diff = target - per_bin(hit)
    delta = diff[bin_entry]
    adding = delta > 0
    eligible = (delta != 0) & jnp.where(adding, covered, hit)
    score = jnp.where(adding, 1.0 - rand, rand)
    big = like(occurrence.n_bins + 1.0, rand)
    sort_key = jnp.where(eligible, bin_entry.astype(dtype) + score * 0.5, big)
    chosen = _first_in_bin(sort_key, per_bin(eligible), jnp.abs(diff), bin_entry, big)
    hit = jnp.where(eligible & chosen, adding, hit)
    expected = hit.sum(axis=1).astype(dtype)
    n_expected = jnp.sum(expected)
    k = jnp.arange(cap, dtype=jnp.int32)

    empty = {
        name: jnp.zeros((n_stars, n_slots), dtype=dtype) for name in _PLANET_FIELDS
    }
    empty["a_AU"] = jnp.full((n_stars, n_slots), _ABSENT_A, dtype=dtype)
    empty["cell"] = jnp.full((n_stars, n_slots), -1, jnp.int32)
    present = jnp.zeros((n_stars, n_slots), bool)

    def refill(carry):
        key, fields, present, _, n_stalled, it = carry
        key, k_a, k_m, k_star, k_node, k_peri, k_anom, k_e, k_i = jax.random.split(
            key, 9
        )
        have = (
            jnp.zeros(n_a * n_m, dtype=dtype)
            .at[jnp.where(present, fields["cell"], 0).ravel()]
            .add(present.ravel().astype(dtype))
        )
        deficit = jnp.maximum(expected - have, 0.0)
        cum_def = jnp.cumsum(deficit)
        valid = k < cum_def[-1]
        cell = jnp.clip(jnp.searchsorted(cum_def, k, side="right"), 0, n_a * n_m - 1)
        ia, im = cell // n_m, cell % n_m
        star = jnp.clip(
            (_unit_uniform(k_star, (cap,), luminosity_Lsun) * n_stars).astype(
                jnp.int32
            ),
            0,
            n_stars - 1,
        )
        a_scaled = priorities.LogUniform(a_edges[ia], a_edges[ia + 1]).sample(k_a)
        mass = priorities.LogUniform(m_edges[im], m_edges[im + 1]).sample(k_m)
        new = {
            "a_AU": a_scaled * sqrt_l[star],
            "mass_Mearth": mass,
            "radius_Rearth": mass_to_radius(mass),
            "e": (
                jnp.zeros(cap, dtype=dtype)
                if config.eccentricity is None
                else config.eccentricity.sample(k_e, (cap,))
            ),
            "inc_deg": jnp.degrees(_draw_tilt(config, k_i, (cap,), luminosity_Lsun)),
            "node_deg": jnp.degrees(_draw_angle(k_node, (cap,), luminosity_Lsun)),
            "argperi_deg": jnp.degrees(_draw_angle(k_peri, (cap,), luminosity_Lsun)),
            "mean_anomaly_deg": jnp.degrees(
                _draw_angle(k_anom, (cap,), luminosity_Lsun)
            ),
            "cell": cell.astype(jnp.int32),
        }
        # Rank of each new planet among those landing on the same star.
        order = jnp.argsort(jnp.where(valid, star, n_stars), stable=True)
        sorted_star = jnp.where(valid, star, n_stars)[order]
        rank_sorted = k - jnp.searchsorted(sorted_star, sorted_star, side="left")
        rank = jnp.zeros(cap, jnp.int32).at[order].set(rank_sorted.astype(jnp.int32))
        keep = valid & (rank < _NEW_PER_STAR)
        row = jnp.where(keep, star, n_stars)
        merged, merged_present = (
            {},
            jnp.concatenate(
                [
                    present,
                    jnp.zeros((n_stars, _NEW_PER_STAR), bool)
                    .at[row, rank]
                    .set(True, mode="drop"),
                ],
                axis=1,
            ),
        )
        for name in _PLANET_FIELDS:
            fill = jnp.zeros((n_stars, _NEW_PER_STAR), fields[name].dtype)
            fill = fill.at[row, rank].set(
                new[name].astype(fields[name].dtype), mode="drop"
            )
            merged[name] = jnp.concatenate([fields[name], fill], axis=1)
        merged, merged_present = _sort_by_a(merged, merged_present)
        fields = {name: value[:, :n_slots] for name, value in merged.items()}
        present = merged_present[:, :n_slots]
        alive = jax.vmap(_remove_unstable, in_axes=(0, 0, 0, 0, None))(
            fields["a_AU"],
            fields["mass_Mearth"],
            present,
            three_ms,
            config.mutual_hill_min,
        )
        fields, present = _sort_by_a(fields, alive)
        n_stable = jnp.sum(present).astype(jnp.int32)
        previous = carry[3]
        n_stalled = jnp.where(n_stable <= previous, n_stalled + 1, 0)
        return key, fields, present, n_stable, n_stalled, it + 1

    def not_done(carry):
        _, _, _, n_stable, n_stalled, it = carry
        return (
            (n_stable < n_expected)
            & (n_stalled < config.max_stalled)
            & (it < config.max_iterations)
        )

    carry = (
        key,
        empty,
        present,
        jnp.zeros((), jnp.int32),
        jnp.zeros((), jnp.int32),
        jnp.zeros((), jnp.int32),
    )
    _, fields, present, _, _, _ = jax.lax.while_loop(not_done, refill, carry)

    # Planet types: those whose ranges contain the planet, by selection weight.
    a_scaled = fields["a_AU"] / sqrt_l[:, None]
    radius = fields["radius_Rearth"]
    type_index = _sample_types(k_type, types, config, a_scaled, radius, present)

    def masked(name):
        return jnp.where(present, fields[name], jnp.zeros_like(fields[name]))

    return PlanetPopulation(
        present=present,
        mass_Mearth=masked("mass_Mearth"),
        radius_Rearth=masked("radius_Rearth"),
        a_AU=masked("a_AU"),
        e=masked("e"),
        inc_deg=masked("inc_deg"),
        node_deg=masked("node_deg"),
        argperi_deg=masked("argperi_deg"),
        mean_anomaly_deg=masked("mean_anomaly_deg"),
        type_index=type_index,
        midplane_inc_deg=midplane_inc,
        midplane_position_angle_deg=(90.0 + midplane_pa) % like(360.0, midplane_pa),
    )


class SkyElements(eqx.Module):
    """Keplerian elements of every planet seen on the sky, at the reference epoch.

    Angles follow orbix: ``i_rad`` is the inclination to the sky plane, ``W_rad`` the
    position angle of the ascending node, ``w_rad`` the argument of periapsis and
    ``M0_rad`` the mean anomaly. Each leaf has shape ``[n_stars, max_planets]``.

    Attributes:
        a_AU: Semi-major axis.
        e: Eccentricity.
        i_rad: Inclination to the sky plane.
        W_rad: Position angle of the ascending node.
        w_rad: Argument of periapsis.
        M0_rad: Mean anomaly at the reference epoch.
        period_d: Orbital period in days (planet mass included in the total mass).
    """

    a_AU: Array = eqx.field(converter=as_float_leaf)
    e: Array = eqx.field(converter=as_float_leaf)
    i_rad: Array = eqx.field(converter=as_float_leaf)
    W_rad: Array = eqx.field(converter=as_float_leaf)
    w_rad: Array = eqx.field(converter=as_float_leaf)
    M0_rad: Array = eqx.field(converter=as_float_leaf)
    period_d: Array = eqx.field(converter=as_float_leaf)


def _sky_elements_one(
    a_AU, e, inc, node, peri, anom, mass_Mearth, star_mass_Msun, mid_inc, mid_pa
):
    total_mass = star_mass_Msun * Msun2kg + mass_Mearth * Mearth2kg
    orbit = FrameOrbit.from_classical(
        a_AU,
        e,
        inc,
        node,
        peri,
        anom,
        mu_AU3_per_d2=G * total_mass,
        epoch_d=like(0.0, a_AU),
    )
    r, v = orbit.to_cartesian()
    tilt = from_axis_angle(like([1.0, 0.0, 0.0], mid_inc), mid_inc)
    turn = from_axis_angle(like([0.0, 0.0, 1.0], mid_pa), mid_pa)

    def to_sky(vector):
        # The generator's midplane uses conventional Cartesian x/y ordering.
        vector = rotate(turn, rotate(tilt, vector[jnp.array([1, 0, 2])]))
        return vector * like([-1.0, 1.0, -1.0], vector)

    _, e_sky, i, big_w, w, m = state_vector_to_keplerian(
        to_sky(r) * AU2m, to_sky(v) * (AU2m / d2s), G_si * total_mass
    )
    return e_sky, i, big_w, w, m, orbit.period_d


def sky_elements(population, star_mass_Msun):
    """Sky-frame Keplerian elements of a `PlanetPopulation`.

    The planet state at the reference epoch is built in the system midplane
    frame, rotated by the midplane inclination and position angle in the
    generator's order and handed to orbix's state-vector conversion; this is the
    chain by which ExoVista writes planet states that skyscapes then reads back.
    Absent slots return finite filler values.

    Args:
        population: One world's `PlanetPopulation`.
        star_mass_Msun: ``[n_stars]`` host masses in solar masses.

    Returns:
        A ``SkyElements`` with the semi-major axis [AU], eccentricity,
        inclination, node, argument of periapsis and mean anomaly [rad] and
        the period [d], each of shape ``[n_stars, max_planets]``.
    """
    present = population.present
    star_mass_Msun = jnp.asarray(star_mass_Msun)

    one = jax.vmap(
        jax.vmap(_sky_elements_one, in_axes=(0, 0, 0, 0, 0, 0, 0, None, None, None)),
        in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    )
    e, i, big_w, w, m, period = one(
        jnp.where(present, population.a_AU, jnp.ones_like(population.a_AU)),
        population.e,
        population.inc_deg * deg2rad,
        population.node_deg * deg2rad,
        population.argperi_deg * deg2rad,
        population.mean_anomaly_deg * deg2rad,
        population.mass_Mearth,
        jnp.asarray(
            star_mass_Msun, dtype=jnp.result_type(star_mass_Msun, population.a_AU)
        ),
        population.midplane_inc_deg * deg2rad,
        (population.midplane_position_angle_deg - 90.0) * deg2rad,
    )
    return SkyElements(
        a_AU=population.a_AU,
        e=e,
        i_rad=i,
        W_rad=big_w,
        w_rad=w,
        M0_rad=m,
        period_d=period,
    )


def draw_populations(
    key, n_worlds, occurrence, types, luminosity_Lsun, mass_Msun, config=None
):
    """Draw `n_worlds` independent worlds, one after another to bound memory.

    Equivalent to calling `draw_population` with ``n_worlds`` split keys; the
    leaves of the result gain a leading world axis. Use ``eqx.filter_jit`` on a
    wrapper for repeated calls with the same number of stars.

    Args:
        key: A JAX PRNG key.
        n_worlds: Number of independent worlds.
        occurrence: The `OccurrenceTable` to draw from.
        types: The `PlanetTypes` that planets are assigned to.
        luminosity_Lsun: ``[n_stars]`` host luminosities in solar units.
        mass_Msun: ``[n_stars]`` host masses in solar masses.
        config: A `PopulationConfig`; None uses the ExoVista generator's.

    Returns:
        A `PlanetPopulation` whose leaves have shape
        ``[n_worlds, n_stars, config.max_planets]``.
    """
    keys = jax.random.split(key, n_worlds)
    return jax.lax.map(
        lambda k: draw_population(
            k, occurrence, types, luminosity_Lsun, mass_Msun, config
        ),
        keys,
    )
