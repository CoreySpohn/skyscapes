"""Planets that exist around a list of stars: their draws and their density."""

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import priorities
from hwoutils.constants import GM_SUN_AU3_PER_D2
from hwoutils.epoch import Epoch
from hwoutils.leaves import is_concrete, require_range
from hwoutils.precision import like, require_float64
from hwoutils.random import poisson
from optixstuff.spectral import Knots
from orbix.equations.orbit import mean_motion
from orbix.system import Body, SkyFrame, enclosed_mu, jacobi_to_barycentric
from orbix.system import System as DynamicsSystem
from orbix.system.frame_orbit import FrameOrbit

from ..physical_model import AbstractPhysicalModel, LambertianPhysicalModel
from ..scene import Planet, Scene
from ..scene.scene import _mask_dynamics
from ..scene.star import AbstractStar
from ._draw import (
    PopulationConfig,
    _draw_angle,
    _draw_tilt,
    _sample_types,
    _sky_elements,
    _type_weights,
    _unit_uniform,
    earth_like,
)
from ._stability import (
    _MASS_RATIO,
    _chance_at,
    _chance_at_star,
    _made_for_other,
    _most_candidates,
    _standing,
    _star_mass_range,
)
from ._tables import (
    OccurrenceTable,
    PlanetTypes,
    _draw_mass_and_radius,
    _mass_radius_log_density,
    _type_albedo,
)
from .orbit_law import OrbitLaw, eccentricity_term
from .orientation import IsotropicInclination


class HostStars(eqx.Module):
    """Hosts with stable identity, all leaves carrying one leading axis (S,).

    star_id is int32; mass_Msun, luminosity_Lsun and dist_pc have shape (S,).
    star supplies photometry only. Its numeric leaves, including any spectral
    coordinates, carry the same leading axis; a scalar leaf (such as the default
    ``flux_scale``) means the same value for every host and is broadcast to
    (S,). IDs must be unique and stable when selecting or reordering hosts: two
    stars with one ID get the same planets. Mass, luminosity and distance must be
    positive. Both are checked here where the values are known, and the second
    again where planets are drawn.

    Attributes:
        star_id: Unique, stable integer host identifiers, int32, shape ``(S,)``.
        mass_Msun: Host masses [solar masses], shape ``(S,)``.
        luminosity_Lsun: Host luminosities [solar luminosities], shape ``(S,)``.
        dist_pc: Distances to the hosts [pc], shape ``(S,)``.
        star: Photometric star whose numeric leaves carry the leading axis ``(S,)``.
    """

    star_id: jax.Array
    mass_Msun: jax.Array
    luminosity_Lsun: jax.Array
    dist_pc: jax.Array
    star: AbstractStar

    def __init__(self, star_id, mass_Msun, luminosity_Lsun, dist_pc, star):
        """Store the host arrays and broadcast scalar star leaves to (S,).

        Args:
            star_id: Unique, stable integer host identifiers that fit int32, shape
                ``(S,)``. A Gaia source ID does not: number the stars instead.
            mass_Msun: Host masses [solar masses], shape ``(S,)``.
            luminosity_Lsun: Host luminosities [solar luminosities], shape ``(S,)``.
            dist_pc: Distances to the hosts [pc], shape ``(S,)``.
            star: Photometric star; scalar numeric leaves broadcast to ``(S,)``.
        """
        require_range("star_id", star_id, -(2**31), 2**31 - 1)
        self.star_id = jnp.asarray(star_id, jnp.int32)
        self.mass_Msun = jnp.asarray(mass_Msun)
        self.luminosity_Lsun = jnp.asarray(luminosity_Lsun)
        self.dist_pc = jnp.asarray(dist_pc)
        n = self.star_id.shape[:1]
        self.star = jax.tree.map(
            lambda x: jnp.broadcast_to(x, n) if jnp.ndim(x) == 0 else x, star
        )

    def __check_init__(self):
        """Refuse wrong shapes and, where they are known, wrong values."""
        shape = self.star_id.shape
        if len(shape) != 1 or any(
            x.shape != shape
            for x in (self.mass_Msun, self.luminosity_Lsun, self.dist_pc)
        ):
            raise ValueError("HostStars scalar fields must have shape (S,)")
        if any(jnp.shape(x)[:1] != shape for x in jax.tree.leaves(self.star)):
            raise ValueError("HostStars.star leaves must have leading shape (S,)")
        for name in ("mass_Msun", "luminosity_Lsun", "dist_pc"):
            require_range(name, getattr(self, name), 0.0, open_low=True)
        if is_concrete(self.star_id):
            ids, count = np.unique(np.asarray(self.star_id), return_counts=True)
            if np.any(count > 1):
                raise ValueError(
                    f"star_id must be unique, and {ids[np.argmax(count > 1)]} is not. "
                    "Stars with one ID get the same planets."
                )


class _TypeReflector(AbstractPhysicalModel):
    """One spectral reflector class, distinguished by a per-planet type leaf.

    Attributes:
        type_index: Integer index of each planet's type into ``spectrum``.
        knots: Static wavelength grid of the linear albedo spectra [nm].
        spectrum: Geometric albedo spectra, shape ``(n_types, n_wavelengths)``.
    """

    type_index: jax.Array
    knots: Knots = eqx.field(static=True)
    spectrum: jax.Array

    def geometric_albedo(self, wavelength_nm):
        """Interpolate the selected type spectra at a scalar wavelength in nm.

        Args:
            wavelength_nm: A single wavelength [nm].

        Returns:
            Geometric albedo of each planet's type, dimensionless, with the
            shape of ``type_index``.
        """
        return _type_albedo(self.type_index, wavelength_nm, self.knots, self.spectrum)

    def contrast(
        self, phase_angle_rad, star_planet_distance_AU, wavelength_nm, Rp_Rearth
    ):
        """Use the existing Lambertian phase law with the type's spectral albedo.

        Args:
            phase_angle_rad: Star-planet-observer phase angle [rad].
            star_planet_distance_AU: Star-planet separation [AU].
            wavelength_nm: A single wavelength [nm].
            Rp_Rearth: Planet radius [Earth radii].

        Returns:
            Planet-to-star flux ratio, dimensionless.
        """
        return LambertianPhysicalModel(self.geometric_albedo(wavelength_nm)).contrast(
            phase_angle_rad, star_planet_distance_AU, wavelength_nm, Rp_Rearth
        )


def _relative_orbits(system):
    """Recover star-relative epoch states from one masked Jacobi system."""
    dynamics = _mask_dynamics(system.dynamics, system._chain_valid())
    r, v = dynamics.orbits.at_each(like(0.0, dynamics.orbits.a_AU))

    def relative(x):
        bary = jacobi_to_barycentric(
            x, dynamics.star.mass_Msun, dynamics.planets.mass_Msun
        )
        return (bary[1:] - bary[:1])[jnp.asarray(system.body_index)]

    mass = dynamics.planets.mass_Msun[jnp.asarray(system.body_index)]
    return relative(r), relative(v), mass


def _bound_orbits(scene):
    """Star-relative orbits: semi-major axes [AU], eccentricities, masses, and which.

    Masses are in Earth masses. The last is true for the slots that hold a bound
    planet. The others hold an orbit of 1 AU, 0.2 and one Earth mass.
    """
    r, v, mass_sun = _relative_orbits(scene)
    mu = GM_SUN_AU3_PER_D2 * (scene.star_mass_Msun + mass_sun)
    distance = jnp.linalg.norm(r, axis=-1)
    # Vis-viva a; orbix state_vector_to_keplerian is the reference, see
    # tests/test_state_vector_elements.py.
    energy = 2 / distance - jnp.sum(v * v, axis=-1) / mu
    bound = scene.valid & (energy > 0) & (mass_sun > 0)
    a_AU = 1 / jnp.where(bound, energy, jnp.ones_like(energy))
    vector = jnp.cross(v, jnp.cross(r, v)) / mu[:, None] - r / distance[:, None]
    vector = jnp.where(bound[:, None], vector, like([0.2, 0.0, 0.0], vector))
    mass = jnp.where(bound, mass_sun / _MASS_RATIO, jnp.ones_like(a_AU))
    return a_AU, jnp.linalg.norm(vector, axis=-1), mass, bound


def _of_star(per_star, system):
    """The value of each system's star, shape B; one entry serves every system."""
    if system.batch_shape:
        return jnp.broadcast_to(per_star, system.batch_shape)
    if per_star.shape != (1,):
        raise ValueError(
            f"One system has one star, and HostStars holds {per_star.size}. Pass the "
            "star of this system alone."
        )
    return per_star[0]


def _per_system(read, system, *per_star):
    """Map read(scene, values of its star) over the batch axes of a system."""
    for _ in system.batch_shape:
        read = jax.vmap(read)
    return read(system, *(_of_star(x, system) for x in per_star))


def _cell_of(x, edges):
    """Index of the cell that holds x, its width in ln(x), and whether there is one."""
    i = jnp.searchsorted(edges, x, side="right") - 1
    inside = (i >= 0) & (i < edges.size - 1)
    i = jnp.clip(i, 0, edges.size - 2)
    return i, jnp.log(edges[i + 1] / edges[i]), inside


def _require_dust_free(dust_free):
    """Require explicit consent to an unplaced scene without dust."""
    if not (isinstance(dust_free, bool | np.bool_) and dust_free):
        raise ValueError(
            "Population scenes have no disk or local zodi. Pass dust_free=True "
            "or build individual Scene objects with dust."
        )


@dataclass(frozen=True)
class _Messages:
    """Every message of a refusal, by number: for each text, one for each star."""

    texts: tuple[str, ...]
    stars: int

    def __getitem__(self, number):
        text, star = divmod(number, self.stars)
        return self.texts[text].format(star=f"Star {star} (counted from 0)")


def _refuse(x, reasons):
    """Return x, or refuse for the first reason that holds.

    reasons gives a flag for each text, or a flag for every star of the list. A text
    with ``{star}`` then names the first of them by its place. The refusal hangs on
    every array of x, so it also comes if only one of them is used.
    """
    reasons = {text: bad for text, bad in reasons.items() if jnp.size(bad)}
    stars = max(jnp.size(bad) for bad in reasons.values())
    bad = jnp.stack([jnp.broadcast_to(bad, (stars,)) for bad in reasons.values()])
    messages = _Messages(tuple(reasons), stars)
    return eqx.branched_error_if(x, jnp.any(bad), jnp.argmax(bad), messages)


def _not_positive(stars):
    """The reason to refuse stars without a positive mass, luminosity or distance."""
    values = jnp.stack([stars.mass_Msun, stars.luminosity_Lsun, stars.dist_pc])
    good = jnp.all((values > 0) & jnp.isfinite(values), axis=0)
    return {
        "{star} has a mass, a luminosity or a distance that is not a positive "
        "number.": ~good
    }


class OccurrencePopulation(eqx.Module):
    """The planets that exist around each star, as a Poisson process.

    The occurrence rates are rates of planets that exist. The number of planets
    of a star is Poisson with mean :meth:`rate`. Each planet is drawn on its own:
    log-uniform in scaled separation and mass inside a cell, with an isotropic
    orbit, an eccentricity from config.eccentricity (circular when None) and a
    type with the probabilities of the type table. Below 10 Earth radii the
    rates are published in radius. There the radius stays as drawn and the mass
    scatters about the mean mass at that radius, up to the mean mass at 10 Earth
    radii. Above, the mass stays and the radius scatters, down to 10 Earth radii.

    :meth:`log_intensity` is the density of single planets at these rates, and
    :meth:`log_prob` the probability density of the planets of a star, without the
    orientation of their orbits: the planets of a star share a plane.
    :meth:`hill_stable` tells which planets keep their distance, and
    :meth:`orbit_law` gives a fit the law of the orbit that the draws follow.

    The scenes are dust-free and unplaced. Keep HostStars alongside the
    scenes to identify each host. For a disk or local zodiacal light, build
    individual Scene objects with the desired sky coordinates and dust.

    epoch is static host metadata. Config integers and requested output
    shapes are static; use eqx.filter_jit for methods with integer arguments.

    Attributes:
        occurrence: Expected planets per star in (scaled semi-major axis, mass)
            cells.
        types: Planet types and their albedo spectra.
        config: Draw settings, including the eccentricity law and ``max_planets``.
        epoch: Epoch of the scenes drawn, static host metadata.
    """

    occurrence: OccurrenceTable
    types: PlanetTypes
    config: PopulationConfig
    epoch: Epoch = eqx.field(static=True)

    def rate(self, stars):
        """Expected planets per star, shape (S,).

        Args:
            stars: ``HostStars`` of length S.

        Returns:
            Expected planet count per host, shape ``(S,)``.
        """
        return jnp.broadcast_to(self.occurrence.rate.sum(), stars.star_id.shape)

    def log_rate(self, stars):
        """Log of the expected planets per star, shape (S,); zero rate gives -inf.

        Args:
            stars: ``HostStars`` of length S.

        Returns:
            Natural log of the expected planet count per host, shape ``(S,)``.
        """
        return jnp.log(self.rate(stars))

    def orbit_law(self, stars):
        """The law of the orbit of one planet, for a fit of the planets of a star.

        It is the part of :meth:`mark_log_density` that a planet's orbit carries:
        the separation of the occurrence table summed over mass, scaled by the
        square root of the luminosity, the eccentricity of config.eccentricity
        and an isotropic orientation with a uniform phase. So
        ``mark_log_density`` less ``orbit_law(stars).log_prob(orbit)`` is the
        log density of mass, radius and type at that separation. The law treats
        planets as independent: it knows nothing of the midplane that the
        planets of a drawn star share.

        The separation law is a mixture of one log-uniform per cell, which has no
        inverse CDF, so the law has no unit-cube map. Its support is the hull of
        the cells; a cell without planets inside it is not reported as a wall.

        Args:
            stars: ``HostStars`` of length S.

        Returns:
            An ``OrbitLaw`` with batch shape (S,).

        Raises:
            ValueError: If the eccentricity distribution is absent.
        """
        if self.config.eccentricity is None:
            raise ValueError(
                "config.eccentricity is None (circular orbits), which has no "
                "full-dimensional density; set an eccentricity distribution"
            )
        edges = self.occurrence.a_edges_AU
        scale = jnp.sqrt(stars.luminosity_Lsun)[:, None]
        cells = priorities.LogUniform(edges[:-1] * scale, edges[1:] * scale)
        logits = jnp.log(self.occurrence.rate.sum(axis=1))
        logits = jnp.broadcast_to(logits, (scale.shape[0], logits.shape[0]))
        return OrbitLaw(
            self.config.eccentricity, a_AU=priorities.Mixture(logits, cells)
        )

    def _not_rates(self):
        """The reason to refuse a table of rates that is none."""
        table = self.occurrence
        good = jnp.all((table.rate >= 0) & jnp.isfinite(table.rate))
        for edges in (table.a_edges_AU, table.mass_edges_Mearth):
            good &= jnp.all(jnp.diff(edges) > 0) & (edges[0] > 0)
        return {
            "The occurrence table holds rates that are negative or not a number, or "
            "cell edges that do not increase.": ~good
        }

    def _cumulative_rates(self):
        """Running sum of the planets per star over all cells; the last is the total."""
        return jnp.cumsum(self.occurrence.rate.ravel())

    def _draw_places(self, key, n, cumulative):
        """Draw scaled separations [AU], masses and radii of n planets on their own."""
        cell_key, a_key, mass_key, scatter_key = jax.random.split(key, 4)
        u = _unit_uniform(cell_key, (n,), cumulative) * cumulative[-1]
        cell = jnp.searchsorted(cumulative, u, side="right")
        # Without any rate every draw falls into the last cell, and none is used.
        cell = jnp.minimum(cell, cumulative.size - 1)
        ia, im = jnp.divmod(cell, self.occurrence.rate.shape[1])
        a_edges, m_edges = self.occurrence.a_edges_AU, self.occurrence.mass_edges_Mearth
        a_scaled = priorities.LogUniform(a_edges[ia], a_edges[ia + 1]).sample(a_key)
        named = priorities.LogUniform(m_edges[im], m_edges[im + 1]).sample(mass_key)
        return a_scaled, *_draw_mass_and_radius(scatter_key, named)

    def _draw_marks(self, key, places, luminosity):
        """Draw the other marks of planets at these places: orbits and types."""
        a_scaled, mass, radius = places
        shape = a_scaled.shape
        angle_key, ecc_key, inc_key, type_key = jax.random.split(key, 4)
        node, peri, anomaly = (
            _draw_angle(k, shape, a_scaled) for k in jax.random.split(angle_key, 3)
        )
        ecc = self.config.eccentricity
        return dict(
            a_AU=a_scaled * jnp.sqrt(luminosity),
            mass=mass,
            radius=radius,
            e=jnp.zeros_like(a_scaled) if ecc is None else ecc.sample(ecc_key, shape),
            i_rad=IsotropicInclination().sample(inc_key, shape, dtype=a_scaled.dtype),
            W_rad=node,
            w_rad=peri,
            M0_rad=anomaly,
            type_index=_sample_types(
                type_key,
                self.types,
                self.config,
                a_scaled,
                radius,
            ),
        )

    def _system(self, marks, valid, star, mass_msun, dist_pc, mid_inc=0.0, mid_pa=0.0):
        """Put star-relative mark states into the scene's Jacobi hierarchy."""
        mass = jnp.where(valid, marks["mass"] * _MASS_RATIO, like(0.0, marks["mass"]))
        elements = {
            name: marks[name]
            for name in ("a_AU", "e", "i_rad", "W_rad", "w_rad", "M0_rad")
        }
        epoch = like(0.0, mass)
        relative = FrameOrbit.from_classical(
            **elements,
            mu_AU3_per_d2=GM_SUN_AU3_PER_D2 * (mass_msun + mass),
            epoch_d=epoch,
        )
        r, v = relative.to_cartesian()
        inner_mass = mass_msun + jnp.concatenate(
            [jnp.zeros(1, dtype=mass.dtype), jnp.cumsum(mass)[:-1]]
        )

        def jacobi(x):
            weighted = mass[:, None] * x
            inner = jnp.concatenate(
                [
                    jnp.zeros((1, 3), dtype=weighted.dtype),
                    jnp.cumsum(weighted, axis=0)[:-1],
                ]
            )
            return x - inner / inner_mass[:, None]

        orbit = FrameOrbit.from_cartesian(
            jacobi(r),
            jacobi(v),
            mu_AU3_per_d2=enclosed_mu(mass_msun, mass),
            epoch_d=epoch,
        )
        return self._finish_system(
            orbit,
            marks["mass"],
            marks["radius"],
            marks["type_index"],
            valid,
            star,
            mass_msun,
            dist_pc,
            mid_inc,
            mid_pa,
        )

    def _finish_system(
        self,
        orbit,
        mass_earth,
        radius,
        label,
        valid,
        star,
        mass_msun,
        dist_pc,
        mid_inc=0.0,
        mid_pa=0.0,
    ):
        """Attach the host and photometry to a Jacobi orbit and pad unused slots."""
        mass = mass_earth * _MASS_RATIO
        dynamics = _mask_dynamics(
            DynamicsSystem(
                Body(mass_msun), Body(mass), orbit, SkyFrame(dist_pc, self.epoch)
            ),
            valid,
        )
        model = _TypeReflector(
            jnp.where(valid, label, 0),
            self.types.wavelength_nm,
            self.types.albedo,
        )
        return Scene(
            star,
            Planet(
                jnp.where(valid, radius, jnp.zeros_like(radius)),
                model,
                flux_scale=like(1.0, radius),
            ),
            dynamics,
            valid=valid,
            midplane_inc_deg=like(mid_inc, mass),
            midplane_position_angle_deg=(90.0 + like(mid_pa, mass)) % like(360.0, mass),
            dust_free=True,
        )

    def _draw_star(self, key, star, cumulative, stable):
        """Draw the marks of one star's planets, inner first.

        Returns the marks, which slots hold a planet, how many planets the star has,
        and whether more candidates were drawn than there was room for. A star with
        more planets than slots, or too many candidates, has to be refused.
        """
        slots = self.config.max_planets
        count_key, place_key, keep_key, mark_key = jax.random.split(key, 4)
        total, n = cumulative[-1], slots
        if stable:
            # Draw at the rate over the least chance F, then keep with least / F.
            chance = _chance_at_star(star.mass_Msun)
            total, n = total / chance.min(), max(slots, _most_candidates())
        count = poisson(count_key, total)
        places = self._draw_places(place_key, n, cumulative)
        a_scaled, mass, _ = places
        there = jnp.arange(n) < count
        if stable:
            u = _unit_uniform(keep_key, (n,), chance)
            there &= u * _chance_at(chance, a_scaled, mass) < chance.min()
            hill_min = self.config.mutual_hill_min
            there = _standing(a_scaled, mass, there, star.mass_Msun, hill_min)
        order = jnp.argsort(jnp.where(there, a_scaled, like(jnp.inf, a_scaled)))[:slots]
        planets = jnp.sum(there) if stable else count
        places = tuple(x[order] for x in places)
        marks = self._draw_marks(mark_key, places, star.luminosity_Lsun)
        return marks, there[order], planets, stable & (count > n)

    def _sample_star(self, key, star, cumulative, stable):
        """Draw the planets of one star and put them around a common midplane."""
        draw_key, plane_key, tilt_key = jax.random.split(key, 3)
        marks, valid, *counts = self._draw_star(draw_key, star, cumulative, stable)
        k_inc, k_pa = jax.random.split(plane_key)
        mid_inc = IsotropicInclination().sample(k_inc, dtype=star.mass_Msun.dtype)
        mid_pa = _draw_angle(k_pa, (), star.mass_Msun)
        # The planets share one isotropic midplane, each with its own tilt.
        tilt = _draw_tilt(self.config, tilt_key, valid.shape, star.mass_Msun)
        e, inc, node, peri, anomaly = jax.vmap(
            _sky_elements, in_axes=(0, 0, 0, 0, 0, 0, 0, None, None, None)
        )(
            marks["a_AU"],
            marks["e"],
            tilt,
            marks["W_rad"],
            marks["w_rad"],
            marks["M0_rad"],
            marks["mass"],
            star.mass_Msun,
            mid_inc,
            mid_pa,
        )
        marks.update(e=e, i_rad=inc, W_rad=node, w_rad=peri, M0_rad=anomaly)
        system = self._system(
            marks,
            valid,
            star.star,
            star.mass_Msun,
            star.dist_pc,
            jnp.degrees(mid_inc),
            jnp.degrees(mid_pa),
        )
        return system, *counts

    def sample(self, key, stars, n_worlds, *, stable: bool, dust_free: bool):
        """Draw the planets of every star in n_worlds independent worlds.

        Both ways give the published rates for every separation, mass, radius,
        orbit and type. The caller says which one.

        stable=False draws every planet on its own and removes none. The number
        of planets of a star is Poisson with mean :meth:`rate`, and
        :meth:`log_prob` is the density of these draws. Most systems then hold
        planets that are too close to each other: :meth:`hill_stable` marks them.
        A yield counts them, because the rates are those of planets that exist.

        stable=True draws systems in which every planet keeps its distance. They
        are for a study that needs several planets of one star at once. More
        planets are drawn where fewer places are free, and those that find no
        place go, from the heaviest to the lightest. The distance is that of
        circular orbits: eccentricities are not used for it. The number of
        planets of a star varies less than a Poisson number, with half its
        variance.
        These draws have no density here. They exist for the rates of
        :func:`load_occurrence_table`, for 6 mutual Hill radii, and for stars of
        0.5 to 2 solar masses. Around lighter stars the room runs out for the
        many small planets that the rates demand.

        The key of a star is fold_in(fold_in(key, world), star_id), so
        selecting or reordering stars, or asking for more worlds, leaves the
        planets of the others unchanged. n_worlds, the number of stars and
        config.max_planets set the shapes.

        Args:
            key: A JAX PRNG key.
            stars: ``HostStars`` of length S.
            n_worlds: Number of independent worlds, a static integer.
            stable: False for planets on their own, True for systems whose
                planets all keep their distance; static.
            dust_free: Pass the static value True to accept scenes without a
                disk, local zodi, sky coordinates or a stored host ID.

        Returns:
            Scenes with batch shape ``(n_worlds, S)`` and capacity
            ``config.max_planets``, planets sorted inner to outer.

        Raises:
            EquinoxRuntimeError: If a star has more planets than
                ``config.max_planets``, or no positive mass, luminosity and
                distance, or if a rate is not a number. With stable=True also if a
                star is too light or too heavy, or for other rates or another
                distance. The message names a star by its place in ``stars``.
        """
        _require_dust_free(dust_free)
        cumulative = self._cumulative_rates()

        def world(w):
            world_key = jax.random.fold_in(key, w)

            def one(star):
                star_key = jax.random.fold_in(world_key, star.star_id)
                return self._sample_star(star_key, star, cumulative, stable)

            return jax.lax.map(one, stars)

        systems, planets, too_many = jax.lax.map(world, jnp.arange(n_worlds))
        reasons = _not_positive(stars) | self._not_rates()
        if stable:
            reasons |= _made_for_other(self.occurrence, self.config.mutual_hill_min)
            low, high = _star_mass_range()
            inside = (stars.mass_Msun >= low) & (stars.mass_Msun <= high)
            reasons |= {
                f"{{star}} has a mass outside {low:g} to {high:g} solar masses, where "
                "stable systems can be drawn. Around lighter stars the room runs out "
                "for the many small planets of the published rates. stable=False "
                "works for every star.": ~inside,
                "{star} drew more candidates than there is room for, which should "
                "never happen. Draw again with another key.": jnp.any(too_many, 0),
            }
        slots = self.config.max_planets
        reasons |= {
            f"{{star}} has more planets than max_planets = {slots} slots. Draw again "
            "with more slots.": jnp.any(planets > slots, axis=0)
        }
        return _refuse(systems, reasons)

    def mark_sample(self, key, n, star, *, dust_free: bool):
        """Draw n one-planet Scenes, batch (n,), K=1.

        star must be a HostStars of length one. Each draw uses the exact
        isotropic single-planet marginal, including for zero midplane tilt.
        n is a static integer; the rate must be positive. The mean of any
        function over these draws, times :meth:`rate`, is its expected sum over
        the planets of the star. It has no noise from the number of planets.

        Args:
            key: A JAX PRNG key.
            n: Number of draws, a static integer.
            star: ``HostStars`` of length one.
            dust_free: Pass the static value True to accept scenes without a
                disk, local zodi, sky coordinates or a stored host ID.

        Returns:
            Scenes with batch shape ``(n,)`` and one planet slot each.
        """
        _require_dust_free(dust_free)
        if star.star_id.shape != (1,):
            raise ValueError("mark_sample requires HostStars of length one")
        cumulative = self._cumulative_rates()
        place_key, mark_key = jax.random.split(key)
        places = self._draw_places(place_key, n, cumulative)
        marks = self._draw_marks(mark_key, places, star.luminosity_Lsun[0])
        host = jax.tree.map(lambda x: x[0], star.star)
        planets = jax.vmap(
            lambda row: self._system(
                jax.tree.map(lambda x: x[None], row),
                jnp.ones(1, bool),
                host,
                star.mass_Msun[0],
                star.dist_pc[0],
            )
        )(marks)
        empty = {"mark_sample requires a positive total rate.": ~(cumulative[-1] > 0)}
        return _refuse(planets, _not_positive(star) | self._not_rates() | empty)

    def mark_read(self, system):
        """Read one planet as (relative orbit, mass_Mearth, radius_Rearth, label).

        Each returned scalar leaf has the scene batch shape B; the orbit
        quaternion has shape B + (4,). The state is at scene time zero.
        Padded entries have a finite orbit, zero mass and radius, and int32
        label zero.

        Args:
            system: A capacity-one scene, batched or not.

        Returns:
            A tuple of the star-relative orbit, the planet mass [Earth masses],
            the planet radius [Earth radii] and the int32 type label, each with
            the scene batch shape B.
        """
        if system.capacity != 1:
            raise ValueError("mark_read requires capacity one")

        def one(scene):
            r, v, mass = _relative_orbits(scene)
            orbit = FrameOrbit.from_cartesian(
                r[0],
                v[0],
                mu_AU3_per_d2=GM_SUN_AU3_PER_D2 * (scene.star_mass_Msun + mass[0]),
                epoch_d=like(0.0, r),
            )
            planet = scene.planets[0]
            label = jnp.where(scene.valid[0], planet.physical_model.type_index[0], 0)
            radius = jnp.where(scene.valid[0], planet.Rp_Rearth[0], 0.0)
            return orbit, mass[0] / _MASS_RATIO, radius, label.astype(jnp.int32)

        read = one
        for _ in system.batch_shape:
            read = jax.vmap(read)
        return read(system)

    def mark_build(
        self, star, orbit, mass_Mearth, radius_Rearth, label, *, dust_free: bool
    ):
        """Build capacity-one scenes with batch B from star-relative marks.

        star is a HostStars of length one; orbit scalar leaves, mass_Mearth,
        radius_Rearth and int32 label have shape B. The supplied orbit epoch is
        in days from the scene epoch. Stellar and planet masses set the dynamics
        rate.

        Args:
            star: ``HostStars`` of length one.
            orbit: Star-relative orbit with scalar leaves of batch shape B.
            mass_Mearth: Planet masses [Earth masses], shape B.
            radius_Rearth: Planet radii [Earth radii], shape B.
            label: Integer type index of each planet, shape B.
            dust_free: Pass the static value True to accept scenes without a
                disk, local zodi, sky coordinates or a stored host ID.

        Returns:
            Capacity-one scenes with batch shape B.
        """
        _require_dust_free(dust_free)
        if star.star_id.shape != (1,):
            raise ValueError("mark_build requires HostStars of length one")
        mass_Mearth, radius_Rearth = (
            jnp.asarray(mass_Mearth),
            jnp.asarray(radius_Rearth),
        )
        label = jnp.asarray(label, jnp.int32)
        shape = orbit.a_AU.shape
        if any(x.shape != shape for x in (mass_Mearth, radius_Rearth, label)):
            raise ValueError(
                "orbit, mass_Mearth, radius_Rearth and label must share batch shape B"
            )
        host = jax.tree.map(lambda x: x[0], star.star)

        def one(relative, mass, radius, index):
            # For one planet the relative and Jacobi frames coincide.
            mu = GM_SUN_AU3_PER_D2 * (star.mass_Msun[0] + mass * _MASS_RATIO)
            relative = eqx.tree_at(
                lambda o: o.n_rad_per_d, relative, mean_motion(relative.a_AU, mu)
            )
            return self._finish_system(
                jax.tree.map(lambda x: x[None], relative),
                mass[None],
                radius[None],
                index[None],
                jnp.ones(1, bool),
                host,
                star.mass_Msun[0],
                star.dist_pc[0],
            )

        build = one
        for _ in orbit.a_AU.shape:
            build = jax.vmap(build)
        planets = build(orbit, mass_Mearth, radius_Rearth, label)
        return _refuse(planets, _not_positive(star))

    def _planets_one(self, scene, luminosity):
        """Log density of planets without and with the orientation of their orbits.

        Both are per star, ln(a), eccentricity, Earth mass and Earth radius, with
        types counted. The second is also per dnu, as in :meth:`mark_log_density`.
        """
        a_AU, eccentricity, mass, bound = _bound_orbits(scene)
        planet, table = scene.planets[0], self.occurrence
        exists = bound & (planet.Rp_Rearth > 0)
        radius = jnp.where(exists, planet.Rp_Rearth, 1.0)
        a_scaled = a_AU / jnp.sqrt(luminosity)
        ia, a_width, in_a = _cell_of(a_scaled, table.a_edges_AU)
        named, in_cell = _mass_radius_log_density(mass, radius)
        im, m_width, in_m = _cell_of(named, table.mass_edges_Mearth)
        cell = table.rate[ia, im]
        weights = _type_weights(self.types, self.config, a_scaled, radius)
        index = planet.physical_model.type_index
        label = jnp.clip(index, 0, len(self.types.names) - 1).astype(jnp.int32)
        share = jnp.take_along_axis(weights, label[:, None], -1)[:, 0]
        log_e = self.config.eccentricity.log_prob(eccentricity)
        support = (
            (exists & in_a & in_m & (cell > 0) & (share > 0) & (index == label))
            & jnp.isfinite(in_cell)
            & jnp.isfinite(log_e)
        )
        logp = (
            jnp.log(jnp.where(cell > 0, cell, 1.0))
            - jnp.log(a_width * m_width)
            + jnp.where(support, in_cell, 0.0)
            + jnp.where(support, log_e, 0.0)
            + jnp.log(jnp.where(share > 0, share, 1.0) / weights.sum(axis=-1))
        )
        logp = jnp.where(support, logp, -jnp.inf)
        oriented = logp + eccentricity_term(eccentricity)
        return tuple(jnp.where(scene.valid, x, 0.0) for x in (logp, oriented))

    def _planets(self, name, system, stars):
        """Read :meth:`_planets_one` for a batch, in double precision only."""
        require_float64(f"OccurrencePopulation.{name}", self, system, stars)
        if self.config.eccentricity is None:
            raise ValueError(
                "config.eccentricity is None (circular orbits), which has no "
                "full-dimensional density; set an eccentricity distribution"
            )
        return _per_system(self._planets_one, system, stars.luminosity_Lsun)

    def mark_log_density(self, system, stars):
        """Log density of a planet's marks, B + (K,), against dnu dM dR and types.

        M is the mass in Earth masses, R the radius in Earth radii, and types
        are counted.

        dnu is the reference measure of ClassicalChart.log_volume: normalized
        Haar orientation measure times dex dey dln(a), no constant omitted.
        Write da=ln(a_hi/a_lo) for the cell in separation, p_mr for the density
        of mass and radius times the share of the cell, de=1/p_e with p_e the
        eccentricity density, p_t=type prob, and L for the mean anomaly.
        q(ln a,e,c,W,w,L,M,R,t) = p_mr*p_t/[da*de*2*(2*pi)^3].
        For x=(ln a,logit e,atanh c,W,w,L), q_x=q*e*(1-e)*(1-c*c).
        exp(ClassicalChart.log_volume(x))=e*e*(1-e)*(1-c*c)/(8*pi^2), the
        factor being the normalized Haar volume.
        Thus log p_nu=log q_x-log_volume=log q-log e+log(8*pi^2), which the
        code writes as the single term -log(2*pi*e). It is evaluated on the
        star-relative epoch orbit with mu=G*(system star mass + planet mass).
        At an eccentricity of exactly zero the density is infinite, and the
        term -log(e) is left out.

        This is the density of one planet. An isotropic midplane followed by an
        azimuthally uniform tilt has a rotation-invariant normal distribution; the
        unique invariant law on the sphere is uniform. Uniform periapsis and anomaly
        supply the remaining independent angles. This proof includes any fixed tilt,
        so any inclination distribution leaves this marginal nonsingular. The planets
        of one star share the midplane, so their densities do not multiply:
        :meth:`log_prob` leaves the orientation out. Circular orbits
        (config.eccentricity None) make the density singular and raise ValueError on
        the host, also at trace construction.

        Mass and radius scatter about the mean relation. Below 10 Earth radii
        the radius names the cell of the rate table, and the mass is log-normal
        at that radius, cut at the mean mass at 10 Earth radii. Above, the mass
        names the cell and the radius is log-normal at that mass, cut at 10.

        stars has length S matching the last batch axis, or length one to
        broadcast a single host across B. Padded slots return zero.

        Args:
            system: Scene or batched scene of capacity K.
            stars: ``HostStars`` of length S matching the last batch axis, or
                length one to broadcast a single host across B.

        Returns:
            Log mark density, shape ``B + (K,)``.

        Raises:
            PrecisionError: If x64 is disabled or the population, scene, or
                hosts use a working precision other than float64.
            ValueError: If the eccentricity distribution is absent.
        """
        _, planets = self._planets("mark_log_density", system, stars)
        total = self.occurrence.rate.sum()
        log_total = jnp.log(jnp.where(total > 0, total, 1.0))
        return jnp.where(system.valid, planets - log_total, 0.0)

    def log_intensity(self, system, stars):
        """Log of the planets per star and unit of each mark, B + (K,).

        It is :meth:`mark_log_density` plus :meth:`log_rate`, for single planets
        with the orientation of their orbits. Padded slots return zero.

        Args:
            system: Scene or batched scene of capacity K.
            stars: ``HostStars`` of length S matching the last batch axis, or
                length one to broadcast a single host across B.

        Returns:
            Log of the point-process intensity, shape ``B + (K,)``.

        Raises:
            PrecisionError: If x64 is disabled or the population, scene, or
                hosts use a working precision other than float64.
            ValueError: If the eccentricity distribution is absent.
        """
        return self._planets("log_intensity", system, stars)[1]

    def log_prob(self, system, stars):
        """Log density of the planets of each star, shape B.

        It is the density of the separations, eccentricities, masses, radii and
        types of ``sample(..., stable=False)``: the sum of their log rates over the
        planets, less :meth:`rate`. The orientation of the orbits is left out. The
        planets of one star share a plane, and the rates say nothing about it.

        The planets have no order: with n planets, the density per ln(a),
        eccentricity, Earth mass and Earth radius of each, integrated over all of
        them and divided by n!, is the probability of n planets.

        A factor on all rates that maximizes it over many stars is the number of
        planets over the number expected. Systems drawn with stable=True have
        another density, which is not known here, and nothing in a scene tells how
        it was drawn. For their single planets :meth:`log_intensity` holds.

        Args:
            system: Scene or batched scene of capacity K.
            stars: ``HostStars`` of length S matching the last batch axis, or
                length one to broadcast a single host across B.

        Returns:
            Log density of each system, shape B.

        Raises:
            PrecisionError: If x64 is disabled or the population, scene, or
                hosts use a working precision other than float64.
            ValueError: If the eccentricity distribution is absent.
        """
        planets, _ = self._planets("log_prob", system, stars)
        return planets.sum(axis=-1) - _of_star(self.rate(stars), system)

    def earth_like(self, system, stars):
        """Whether each planet is an exoEarth candidate, bool B + (K,).

        Applies :func:`earth_like` to the star-relative osculating semi-major
        axis at scene time zero, the planet radius and the host luminosity.
        stars has length S matching the last batch axis, or length one to
        broadcast. Padded and unbound slots return False.

        Args:
            system: Scene or batched scene of capacity K.
            stars: ``HostStars`` of length S matching the last batch axis, or
                length one to broadcast a single host across B.

        Returns:
            Boolean exoEarth-candidate flags, shape ``B + (K,)``.
        """

        def one(scene, luminosity):
            a_AU, _, _, bound = _bound_orbits(scene)
            radius = jnp.concatenate([p.Rp_Rearth for p in scene.planets])
            return bound & earth_like(a_AU, radius, luminosity)

        return _per_system(one, system, stars.luminosity_Lsun)

    def hill_stable(self, system):
        """Whether each planet keeps its distance from heavier ones, bool B + (K,).

        A planet stands if no heavier planet that stands is closer than
        config.mutual_hill_min mutual Hill radii. The rule goes from the
        heaviest planet to the lightest, by mass, and uses the star-relative
        semi-major axis at scene time zero. It is stated for circular orbits:
        eccentricities are not used. Padded and unbound slots return False.

        This is a statement about a drawn system and changes nothing in it.
        A yield counts every planet, flagged or not. The mass of the star is that of
        the scene.

        Args:
            system: Scene or batched scene of capacity K.

        Returns:
            Boolean flags, true for a planet that stands, shape ``B + (K,)``.
        """

        def one(scene):
            a_AU, _, mass, bound = _bound_orbits(scene)
            hill_min = self.config.mutual_hill_min
            return _standing(a_AU, mass, bound, scene.star_mass_Msun, hill_min)

        return _per_system(one, system)

    def type_albedo(self, system, wavelength_nm):
        """Geometric albedo, B + (K,), at scalar wavelength_nm; padding is zero.

        The scene's physical model also carries these spectra and the type
        index, so ordinary scene photometry uses the same albedo automatically.

        Args:
            system: Scene or batched scene of capacity K.
            wavelength_nm: A single wavelength [nm].

        Returns:
            Geometric albedo, dimensionless, shape ``B + (K,)``.
        """
        index = system.planets[0].physical_model.type_index
        albedo = self.types.geometric_albedo(index, wavelength_nm)
        return jnp.where(system.valid, albedo, jnp.zeros_like(albedo))
