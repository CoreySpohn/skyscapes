"""Planets that exist around a list of stars: their draws and their density."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import priorities
from hwoutils.constants import GM_SUN_AU3_PER_D2
from hwoutils.epoch import Epoch
from hwoutils.precision import like, require_float64
from optixstuff.spectral import Knots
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
    _draw_inclination,
    _draw_tilt,
    _sample_types,
    _sky_elements_one,
    _type_weights,
    _unit_uniform,
    earth_like,
)
from ._stability import (
    _MASS_RATIO,
    _chance_at,
    _chance_at_star,
    _check_made_for,
    _most_candidates,
    _standing,
    _star_mass_range,
)
from ._tables import (
    OccurrenceTable,
    PlanetTypes,
    _scatter_log_density,
    _scattered,
    _type_albedo,
)


class HostStars(eqx.Module):
    """Hosts with stable identity, all leaves carrying one leading axis (S,).

    star_id is int32; mass_Msun, luminosity_Lsun and dist_pc have shape (S,).
    star supplies photometry only. Its numeric leaves, including any spectral
    coordinates, carry the same leading axis; a scalar leaf (such as the default
    ``flux_scale``) means the same value for every host and is broadcast to
    (S,). IDs must be unique and stable when selecting or reordering hosts.
    Mass, luminosity and distance must be positive.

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
            star_id: Unique, stable integer host identifiers, shape ``(S,)``.
            mass_Msun: Host masses [solar masses], shape ``(S,)``.
            luminosity_Lsun: Host luminosities [solar luminosities], shape ``(S,)``.
            dist_pc: Distances to the hosts [pc], shape ``(S,)``.
            star: Photometric star; scalar numeric leaves broadcast to ``(S,)``.
        """
        self.star_id = jnp.asarray(star_id, jnp.int32)
        self.mass_Msun = jnp.asarray(mass_Msun)
        self.luminosity_Lsun = jnp.asarray(luminosity_Lsun)
        self.dist_pc = jnp.asarray(dist_pc)
        n = self.star_id.shape[:1]
        self.star = jax.tree.map(
            lambda x: jnp.broadcast_to(x, n) if jnp.ndim(x) == 0 else x, star
        )

    def __check_init__(self):
        """Validate static host shapes without inspecting traced values."""
        shape = self.star_id.shape
        if len(shape) != 1 or any(
            x.shape != shape
            for x in (self.mass_Msun, self.luminosity_Lsun, self.dist_pc)
        ):
            raise ValueError("HostStars scalar fields must have shape (S,)")
        if any(jnp.shape(x)[:1] != shape for x in jax.tree.leaves(self.star)):
            raise ValueError("HostStars.star leaves must have leading shape (S,)")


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
    """Star-relative semi-major axes [AU], masses [Earth masses], and which are bound.

    Slots without a bound planet hold ones.
    """
    r, v, mass_sun = _relative_orbits(scene)
    mu = GM_SUN_AU3_PER_D2 * (scene.star_mass_Msun + mass_sun)
    # Vis-viva a; orbix state_vector_to_keplerian is the reference, see
    # tests/test_state_vector_elements.py.
    energy = 2 / jnp.linalg.norm(r, axis=-1) - jnp.sum(v * v, axis=-1) / mu
    bound = scene.valid & (energy > 0) & (mass_sun > 0)
    a_AU = 1 / jnp.where(bound, energy, jnp.ones_like(energy))
    return a_AU, jnp.where(bound, mass_sun / _MASS_RATIO, jnp.ones_like(a_AU)), bound


def _of_star(per_star, system):
    """The value of each system's star, shape B; one entry serves every system."""
    if system.batch_shape:
        return jnp.broadcast_to(per_star, system.batch_shape)
    return per_star[0]


def _per_system(read, system, per_star):
    """Map read(scene, value of its star) over the batch axes of a system."""
    for _ in system.batch_shape:
        read = jax.vmap(read)
    return read(system, _of_star(per_star, system))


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


def _refuse_stars(x, bad, reason):
    """Return x, or refuse and name the first bad star by its place in the list."""
    messages = [f"Star {i} (counted from 0) {reason}" for i in range(bad.size)]
    return eqx.branched_error_if(x, jnp.any(bad), jnp.argmax(bad), messages)


class OccurrencePopulation(eqx.Module):
    """The planets that exist around each star, as a Poisson process.

    The occurrence rates are rates of planets that exist. The number of planets
    of a star is Poisson with mean :meth:`rate`. Each planet is drawn on its own:
    log-uniform in scaled separation and mass inside a cell, with an isotropic
    orbit, an eccentricity from config.eccentricity (circular when None) and a
    type with the probabilities of the type table. Below 10 Earth radii the
    rates are published in radius. There the radius stays as drawn and the mass
    scatters about the mean mass at that radius. Above, the mass stays and the
    radius scatters.

    :meth:`log_intensity` is the density of planets at these rates, and
    :meth:`log_prob` the probability density of the planets of a star.
    :meth:`hill_stable` tells which planets keep their distance.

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

    def _rates(self):
        rate = self.occurrence.rate
        return jnp.where(self.occurrence.bin_id >= 0, rate, jnp.zeros_like(rate))

    def rate(self, stars):
        """Expected planets per star, shape (S,).

        Args:
            stars: ``HostStars`` of length S.

        Returns:
            Expected planet count per host, shape ``(S,)``.
        """
        return jnp.broadcast_to(self._rates().sum(), stars.star_id.shape)

    def log_rate(self, stars):
        """Log of the expected planets per star, shape (S,); zero rate gives -inf.

        Args:
            stars: ``HostStars`` of length S.

        Returns:
            Natural log of the expected planet count per host, shape ``(S,)``.
        """
        return jnp.log(self.rate(stars))

    def _cumulative_rates(self):
        """Running sum of the planets per star over all cells; the last is the total."""
        return jnp.cumsum(self._rates().ravel())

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
        z = jax.random.normal(scatter_key, (n,), cumulative.dtype)
        return a_scaled, *_scattered(named, z)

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
            i_rad=_draw_inclination(inc_key, shape, a_scaled),
            W_rad=node,
            w_rad=peri,
            M0_rad=anomaly,
            type_index=_sample_types(
                type_key,
                self.types,
                self.config,
                a_scaled,
                radius,
                jnp.ones(shape, bool),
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
        )

    def _draw_star(self, key, star, cumulative, stable):
        """Draw the marks of one star's planets, inner first.

        Returns the marks, which slots hold a planet, and whether the slots ran
        out. A star with more planets than slots has to be refused.
        """
        slots = self.config.max_planets
        count_key, place_key, keep_key, mark_key = jax.random.split(key, 4)
        total, n = cumulative[-1], slots
        if stable:
            # Draw at the rate over the least chance F, then keep with least / F.
            chance = _chance_at_star(star.mass_Msun)
            total, n = total / chance.min(), _most_candidates()
        count = jax.random.poisson(count_key, total)
        places = self._draw_places(place_key, n, cumulative)
        a_scaled, mass, _ = places
        there = jnp.arange(n) < count
        if stable:
            u = _unit_uniform(keep_key, (n,), chance)
            there &= u * _chance_at(chance, a_scaled, mass) < chance.min()
            hill_min = self.config.mutual_hill_min
            there = _standing(a_scaled, mass, there, star.mass_Msun, hill_min)
        crowded = (count > n) | (jnp.sum(there) > slots)
        order = jnp.argsort(jnp.where(there, a_scaled, like(jnp.inf, a_scaled)))[:slots]
        places = tuple(x[order] for x in places)
        marks = self._draw_marks(mark_key, places, star.luminosity_Lsun)
        return marks, there[order], crowded

    def _sample_star(self, key, star, cumulative, stable):
        """Draw the planets of one star and put them around a common midplane."""
        draw_key, plane_key, tilt_key = jax.random.split(key, 3)
        marks, valid, crowded = self._draw_star(draw_key, star, cumulative, stable)
        k_inc, k_pa = jax.random.split(plane_key)
        mid_inc = _draw_inclination(k_inc, (), star.mass_Msun)
        mid_pa = _draw_angle(k_pa, (), star.mass_Msun)
        # The planets share one isotropic midplane, each with its own tilt.
        tilt = _draw_tilt(self.config, tilt_key, valid.shape, star.mass_Msun)
        e, inc, node, peri, anomaly, _ = jax.vmap(
            _sky_elements_one, in_axes=(0, 0, 0, 0, 0, 0, 0, None, None, None)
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
        return system, crowded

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
        place go, from the heaviest to the lightest. The number of planets of a
        star then varies less than a Poisson number, with half its variance.
        These draws have no density here. They exist for the rates of
        :func:`load_occurrence_table`, for 6 mutual Hill radii, and for stars of
        0.5 to 2 solar masses. Around lighter stars there is no room for all the
        planets that the rates demand.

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
                ``config.max_planets``. With stable=True also if a star is too
                light or too heavy, or for other rates or another distance. The
                message names a star by its place in ``stars``.
        """
        _require_dust_free(dust_free)
        if stable:
            hill_min = self.config.mutual_hill_min
            mass = _check_made_for(stars.mass_Msun, self.occurrence, hill_min)
            low, high = _star_mass_range()
            mass = _refuse_stars(
                mass,
                ~((mass >= low) & (mass <= high)),
                f"has a mass outside {low:g} to {high:g} solar masses, where stable "
                "systems can be drawn. Around lighter stars there is no room for "
                "all planets of the published rates. stable=False works for every "
                "star.",
            )
            stars = eqx.tree_at(lambda s: s.mass_Msun, stars, mass)
        cumulative = self._cumulative_rates()

        def world(w):
            world_key = jax.random.fold_in(key, w)

            def one(star):
                star_key = jax.random.fold_in(world_key, star.star_id)
                return self._sample_star(star_key, star, cumulative, stable)

            return jax.lax.map(one, stars)

        systems, crowded = jax.lax.map(world, jnp.arange(n_worlds))
        valid = _refuse_stars(
            systems.valid,
            jnp.any(crowded, axis=0),
            f"has more planets than max_planets = {self.config.max_planets} slots. "
            "Draw again with more slots.",
        )
        return eqx.tree_at(lambda s: s.valid, systems, valid)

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
        cumulative = eqx.error_if(
            cumulative,
            cumulative[-1] <= 0,
            "mark_sample requires a positive total rate",
        )
        place_key, mark_key = jax.random.split(key)
        places = self._draw_places(place_key, n, cumulative)
        marks = self._draw_marks(mark_key, places, star.luminosity_Lsun[0])
        host = jax.tree.map(lambda x: x[0], star.star)
        return jax.vmap(
            lambda row: self._system(
                jax.tree.map(lambda x: x[None], row),
                jnp.ones(1, bool),
                host,
                star.mass_Msun[0],
                star.dist_pc[0],
            )
        )(marks)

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
                lambda o: o.n_rad_per_d, relative, jnp.sqrt(mu / relative.a_AU**3)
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
        return build(orbit, mass_Mearth, radius_Rearth, label)

    def _density_one(self, system, luminosity):
        r, v, mass_sun = _relative_orbits(system)
        mu = GM_SUN_AU3_PER_D2 * (system.star_mass_Msun + mass_sun)
        distance = jnp.linalg.norm(r, axis=-1)
        energy = 2 / distance - jnp.sum(v * v, axis=-1) / mu
        a = 1 / jnp.where(energy > 0, energy, 1.0)
        evec = jnp.cross(v, jnp.cross(r, v)) / mu[:, None] - r / distance[:, None]
        evec = jnp.where(system.valid[:, None], evec, jnp.array([0.2, 0.0, 0.0]))
        eccentricity = jnp.linalg.norm(evec, axis=-1)
        m = mass_sun / _MASS_RATIO
        radius = system.planets[0].Rp_Rearth
        exists = (m > 0) & (radius > 0)
        m, radius = jnp.where(exists, m, 1.0), jnp.where(exists, radius, 1.0)
        scaled = a / jnp.sqrt(luminosity)
        table = self.occurrence
        rates = self._rates()
        ia, a_width, in_a = _cell_of(scaled, table.a_edges_AU)
        # A mass and a radius can come from a planet named by either of the two.
        nominal, scatter, drawn = _scatter_log_density(m, radius)
        im, m_width, in_m = _cell_of(nominal, table.mass_edges_Mearth)
        cell = rates[ia, im]
        possible = drawn & in_m & (cell > 0)
        found = jnp.any(possible, axis=0)
        log_cell = jax.scipy.special.logsumexp(
            jnp.log(jnp.where(possible, cell, 1.0)) - jnp.log(m_width) + scatter,
            axis=0,
            where=possible | ~found,
        ) - jnp.log(a_width)
        weights = _type_weights(self.types, self.config, scaled, radius)
        total = weights.sum(axis=-1)
        index = system.planets[0].physical_model.type_index
        fallback = self.types.names.index("Mars") if "Mars" in self.types.names else 0
        prob = jnp.take_along_axis(
            weights,
            jnp.clip(index, 0, len(self.types.names) - 1).astype(jnp.int32)[:, None],
            -1,
        )[:, 0]
        prob = jnp.where(
            total > 0, prob / jnp.where(total > 0, total, 1.0), index == fallback
        )
        ecc_logp = self.config.eccentricity.log_prob(eccentricity)
        support = (
            in_a
            & found
            & exists
            & (energy > 0)
            & jnp.isfinite(ecc_logp)
            & (index == index.astype(jnp.int32))
            & (index >= 0)
            & (index < len(self.types.names))
            & (prob > 0)
        )
        safe_e = jnp.where(eccentricity > 0, eccentricity, 1.0)
        logp = (
            log_cell
            - jnp.log(rates.sum())
            - jnp.log(safe_e)
            + jnp.where(jnp.isfinite(ecc_logp), ecc_logp, 0.0)
            - jnp.log(2 * jnp.pi)
            + jnp.log(jnp.where(prob > 0, prob, 1.0))
        )
        return jnp.where(system.valid, jnp.where(support, logp, -jnp.inf), 0.0)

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
        code writes as the single term -log(2*pi). It is evaluated on the
        star-relative epoch orbit with mu=G*(system star mass + planet mass).

        An isotropic midplane followed by an azimuthally uniform tilt has
        a rotation-invariant normal distribution; the unique invariant law
        on the sphere is uniform. Uniform periapsis and anomaly supply the
        remaining independent angles. This proof includes any fixed tilt,
        so any inclination distribution leaves this marginal nonsingular.
        Circular orbits (config.eccentricity None) make it singular and raise
        ValueError on the host, also at trace construction.

        Mass and radius scatter about the mean relation. Below 10 Earth radii
        the radius names the cell of the rate table and the mass is log-normal
        at that radius; above, the mass names the cell and the radius is
        log-normal at that mass. Where both can give the same mass and radius,
        p_mr is their sum.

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
        require_float64("OccurrencePopulation.mark_log_density", self, system, stars)
        if self.config.eccentricity is None:
            raise ValueError(
                "config.eccentricity is None (circular orbits), which has no "
                "full-dimensional density; set an eccentricity distribution"
            )
        return _per_system(self._density_one, system, stars.luminosity_Lsun)

    def log_intensity(self, system, stars):
        """Log of the planets per star and unit of each mark, B + (K,).

        It is :meth:`mark_log_density` plus :meth:`log_rate`. Padded slots
        return zero.

        Args:
            system: Scene or batched scene of capacity K.
            stars: ``HostStars`` of length S matching the last batch axis, or
                length one to broadcast a single host across B.

        Returns:
            Log of the point-process intensity, shape ``B + (K,)``.

        Raises:
            PrecisionError: If x64 is disabled or the population, scene, or
                hosts use a working precision other than float64.
        """
        require_float64("OccurrencePopulation.log_intensity", self, system, stars)
        log_rate = _of_star(self.log_rate(stars), system)
        value = self.mark_log_density(system, stars) + log_rate[..., None]
        return jnp.where(system.valid, value, 0.0)

    def log_prob(self, system, stars):
        """Log density of the planets of each star, shape B.

        The sum of :meth:`log_intensity` over the planets, less :meth:`rate`.
        It is the exact density of ``sample(..., stable=False)``, for planets
        in any order. A factor on all rates that maximizes it over many stars
        is the number of planets over the number expected. Systems drawn with
        stable=True have another density, which is not known here. For their
        single planets :meth:`log_intensity` holds.

        Args:
            system: Scene or batched scene of capacity K.
            stars: ``HostStars`` of length S matching the last batch axis, or
                length one to broadcast a single host across B.

        Returns:
            Log density of each system, shape B.

        Raises:
            PrecisionError: If x64 is disabled or the population, scene, or
                hosts use a working precision other than float64.
        """
        planets = self.log_intensity(system, stars).sum(axis=-1)
        return planets - _of_star(self.rate(stars), system)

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
            a_AU, _, bound = _bound_orbits(scene)
            radius = jnp.concatenate([p.Rp_Rearth for p in scene.planets])
            return bound & earth_like(a_AU, radius, luminosity)

        return _per_system(one, system, stars.luminosity_Lsun)

    def hill_stable(self, system, stars):
        """Whether each planet keeps its distance from heavier ones, bool B + (K,).

        A planet stands if no heavier planet that stands is closer than
        config.mutual_hill_min mutual Hill radii. The rule goes from the
        heaviest planet to the lightest, by mass, and uses the star-relative
        semi-major axis at scene time zero. It is stated for circular orbits:
        eccentricities are not used. Padded and unbound slots return False.

        This is a statement about a drawn system and changes nothing in it.
        A yield counts every planet, flagged or not.

        Args:
            system: Scene or batched scene of capacity K.
            stars: ``HostStars`` of length S matching the last batch axis, or
                length one to broadcast a single host across B.

        Returns:
            Boolean flags, true for a planet that stands, shape ``B + (K,)``.
        """

        def one(scene, star_mass):
            a_AU, mass, bound = _bound_orbits(scene)
            hill_min = self.config.mutual_hill_min
            return _standing(a_AU, mass, bound, star_mass, hill_min)

        return _per_system(one, system, stars.mass_Msun)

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
