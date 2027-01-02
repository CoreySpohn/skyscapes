"""The Scene: star, planets, disk and local zodi, over one orbix system."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import wraps
from inspect import signature
from numbers import Integral
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import G, Msun2kg, arcsec2rad, pc2m
from hwoutils.conversions import days_to_years, mas_to_arcsec
from hwoutils.epoch import Epoch
from hwoutils.leaves import as_float_leaf, is_concrete, is_traced
from hwoutils.precision import float_dtype, host_build, like
from hwoutils.provenance import DIGEST_WORDS
from jaxtyping import Array, ArrayLike
from optixstuff.spectral import Quadrature, Resolution, SpectralTable, spectral_breaks
from orbix.equations import state_vector_to_keplerian
from orbix.kepler import Markley
from orbix.system import Body, Ephemeris, SkyFrame
from orbix.system import System as DynamicsSystem

from .._repr import indent
from .._tables import ProductTable, is_table
from ..disk import AbstractDisk
from ..geometry import _from_ephemeris, _observables
from ..physical_model import lambert_phase
from . import _system_batch
from ._system_batch import _PAD_ORBIT
from .field import FieldGalaxies, FieldSources
from .local_zodi import AbstractLocalZodi
from .planet import AbstractPlanet
from .sources import Sources, _quadrature_stamps, _scene_words
from .star import AbstractStar, _NodeStar

_DEFAULT_EPOCH = Epoch()

# tol: judged, solar masses. A faint companion star is lighter, and Venus and the Earth
# with their masses in Earth masses are heavier.
_HEAVIEST_PLANET_MSUN = 0.5
_NO_ORDER = (
    "a compiled function cannot see which planet is the innermost, since {} is traced. "
    "Give order, the indices of the planets from the innermost outward: order=(1, 0) "
    "if the second of two is the inner one"
)


class SpectralRead(NamedTuple):
    """A scene-relative owner path and the table reduced for that owner.

    Attributes:
        path: Path relative to the scene, in model-path syntax.
        table: Spectrum or product whose knots determine the rule.
    """

    path: str
    table: SpectralTable


class _SceneEphemeris(Ephemeris):
    """Chain-order states with body indices for planets in scene order.

    ``scene_planet_indices`` has shape ``(K_total,)`` and indexes the body
    axis of all inherited observables; body zero is always the star.

    Attributes:
        scene_planet_indices: Integer indices of the scene's planets on the body
            axis, in scene order, shape ``(K_total,)``.
    """

    scene_planet_indices: Array


def _time_axis(ephemeris: Ephemeris) -> Ephemeris:
    """Keep a singleton observation axis for an ephemeris solved at a scalar."""
    if ephemeris.dist_pc.ndim or ephemeris.position_AU.ndim not in (2, 3):
        raise ValueError("expected one ephemeris with a single time axis")
    if ephemeris.position_AU.ndim == 2:
        return eqx.tree_at(
            lambda e: (e.position_AU, e.velocity_AU_per_d),
            ephemeris,
            replace_fn=lambda state: state[:, None, :],
        )
    return ephemeris


@jax.jit
def lambertian_from_area(
    ephemeris: Ephemeris, albedo_area_AU2: ArrayLike
) -> tuple[Array, Array, Array]:
    """Read reflected light directly from geometric albedo times radius squared.

    Args:
        ephemeris: Unbatched orbix states for T dates, with the star first.
            A scene ephemeris selects the planets in scene order.
        albedo_area_AU2: One area per planet in AU squared, shape (K,).
            A single planet also accepts a scalar.

    Returns:
        Separation in arcseconds, linear contrast and an all-true validity
        mask, each (K, T). A bare ephemeris has no padding metadata.
    """
    ephemeris = _time_axis(ephemeris)
    count = ephemeris.position_AU.shape[0] - 1
    area = jnp.atleast_1d(like(albedo_area_AU2, ephemeris.dist_pc))
    if area.shape != (count,):
        raise ValueError("albedo_area_AU2 must specify one area per planet")
    indices = (
        ephemeris.scene_planet_indices
        if isinstance(ephemeris, _SceneEphemeris)
        else jnp.arange(1, count + 1)
    )
    distance, phase, _, _ = _observables(ephemeris, indices)
    contrast = area[:, None] * lambert_phase(phase) / distance**2
    return (
        ephemeris.separation_arcsec(indices, 0),
        contrast,
        jnp.ones_like(contrast, dtype=bool),
    )


def _known_planet_mass(mass_Msun, *, xp=jnp):
    """Use zero mass for a nonfinite or nonpositive catalogue value."""
    mass = xp.asarray(mass_Msun)
    return xp.where(xp.isfinite(mass) & (mass > 0), mass, 0.0)


_state_to_keplerian = jax.jit(jax.vmap(state_vector_to_keplerian))


def _state_a_e(position_AU, velocity_AU_per_d, mu_AU3_per_d2):
    """Return osculating semimajor axis [AU] and eccentricity in host float64.

    Args:
        position_AU: Star-relative positions [AU], with Cartesian components last.
        velocity_AU_per_d: Star-relative velocities [AU/day], same shape.
        mu_AU3_per_d2: Gravitational parameter G (M_star + m) [AU^3/day^2]
            for each planet.

    Returns:
        Semimajor axes and eccentricities from the orbix state-vector conversion.
    """

    def build(r, v, mu):
        shape = r.shape[:-1]
        a, e, *_ = _state_to_keplerian(
            jnp.asarray(r).reshape(-1, 3),
            jnp.asarray(v).reshape(-1, 3),
            jnp.asarray(np.broadcast_to(mu, shape)).reshape(-1),
        )
        return np.asarray(a).reshape(shape), np.asarray(e).reshape(shape)

    return host_build(
        build,
        np.asarray(position_AU, dtype=np.float64),
        np.asarray(velocity_AU_per_d, dtype=np.float64),
        np.asarray(mu_AU3_per_d2, dtype=np.float64),
        what="osculating elements",
    )


def _require_distinct_days(time_d):
    """Refuse host dates that the working precision cannot tell apart."""
    if isinstance(time_d, jax.Array) or is_traced(time_d):
        return
    days = np.sort(np.atleast_1d(np.asarray(time_d, dtype=np.float64)))
    merged = (np.diff(days) > 0) & (np.diff(days.astype(float_dtype())) == 0)
    if np.any(merged):
        raise ValueError(
            f"dates near day {days[..., 1:][merged][0]:g} are too close to tell "
            "apart in 32 bits; turn on 64 bits, or give the scene an epoch near them"
        )


def _one_wavelength(wavelength_nm):
    """A wavelength without an axis, and a refusal of several."""
    if np.size(wavelength_nm) != 1:
        raise ValueError("need one wavelength; use contrast_cube")
    return wavelength_nm.reshape(()) if np.ndim(wavelength_nm) else wavelength_nm


def _batch_method(method):
    """Check the dates and apply an unbatched reader over each leading scene axis."""
    parameters = signature(method)

    @wraps(method)
    def dispatch(self, *args, **kwargs):
        bound = parameters.bind(self, *args, **kwargs)
        _require_distinct_days(bound.arguments["time_d"])
        if not self.batch_shape:
            return method(self, *args, **kwargs)
        bound.apply_defaults()
        options = dict(bound.arguments)
        options.pop("self")
        # Only the sampled tables use dates relative to their first sample.
        # Orbits, planet spin and source timestamps use scene days.
        time = jnp.asarray(options.pop("time_d"))
        paired = time.ndim != 1
        if paired and time.shape[:-1] != self.batch_shape:
            raise ValueError("time_d must have shape (T,) or B + (T,)")
        has_ephemeris = "ephemeris" in options
        ephemeris = options.pop("ephemeris", None)

        def read(scene, dates, solved):
            extra = dict(ephemeris=solved) if has_ephemeris else {}
            return method(scene, time_d=dates, **options, **extra)

        scene_axes = jax.tree.map(
            lambda x: 0 if eqx.is_array(x) and x.ndim else None, self
        )
        for _ in self.batch_shape:
            read = jax.vmap(
                read,
                in_axes=(
                    scene_axes,
                    0 if paired else None,
                    0 if ephemeris is not None else None,
                ),
            )
        return read(self, time, ephemeris)

    dispatch.__doc__ = (
        method.__doc__
        + "\n\n    Batch axes B prefix outputs; times are (T,) or B + (T,)."
    )
    return dispatch


def _mask_dynamics(dynamics, chain_valid):
    """Replace inactive mass/orbit leaves before any orbital arithmetic."""
    orbit = jax.tree_util.tree_map_with_path(
        lambda path, x: jnp.where(
            chain_valid[:, None] if x.ndim == 2 else chain_valid,
            x,
            jnp.asarray(_PAD_ORBIT[path[-1].name], dtype=x.dtype),
        ),
        dynamics.orbits,
    )
    mass = dynamics.planets.mass_Msun
    return eqx.tree_at(
        lambda d: (d.planets.mass_Msun, d.orbits),
        dynamics,
        (jnp.where(chain_valid, mass, jnp.zeros_like(mass)), orbit),
    )


@eqx.filter_jit
def _masked_solve(dynamics, chain_valid, time_d, solver):
    """Fuse masking with the solve, including when called eagerly."""
    return _mask_dynamics(dynamics, chain_valid).solve(time_d, solver=solver)


class Scene(eqx.Module):
    """Everything in the field of view: star, planets, disk and local zodi.

    All ``time_d`` arguments are plain arrays of days from the scene epoch,
    ``dynamics.frame.epoch``. Convert absolute dates on the host with
    ``scene.epoch.days(jd=...)`` before passing offsets to JAX. The read-only
    ``epoch`` property returns ``dynamics.frame.epoch``. In 32 bits a date is
    rounded to one part in 17 million, by up to 42 seconds near day 10000, and
    different dates on the host that would become one are refused. Then turn on
    64 bits or give the scene an epoch near the data.

    Attributes:
        star: Host star (``AbstractStar``).
        planets: Variable-length tuple of ``Planet``.
        dynamics: Orbix Jacobi chain, declared inner to outer.
        valid: Boolean B + (K,) mask; defaults to all True. Batched scenes
            contain exactly one stacked Planet group and no disk. Every
            array leaf carries the batch axes; a wavelength grid is static and
            shared.
        disk: Optional extended source, the only exozodi (``AbstractDisk | None``):
            an ExoVista disk, a parametric disk, or an analytic exozodi model
            such as ``skyscapes.disk.AYOExozodi``.
        local_zodi: Optional local (solar-system) zodiacal light, any
            :class:`~skyscapes.scene.AbstractLocalZodi` model. Unbatched scenes only.
        midplane_inc_deg: Disk midplane inclination [deg] in [0, 180],
            with 0 face-on (the default). Together with ``midplane_position_angle_deg``,
            it is the one live orientation of the disk and of the visualization
            outlines in the right-handed (east, north, away) sky frame; parametric
            disks carry no orientation of their own and the scene passes these to
            every disk read. ``AYOExozodi`` is round and reads neither, so an
            inclination set beside it changes nothing. Both are array leaves,
            so a fit can free them.
            ``io.from_exovista`` preserves the FITS star header's I. Planet
            orbits and loaded disk images already carry their own geometry.
        midplane_position_angle_deg: Major-axis position angle north through
            east [deg]. ExoVista headers map to (90 + PA) modulo 360.
        body_index: Static permutation mapping flattened scene planet indices to
            zero-based chain planet indices. Defaults to the identity.
        dust_free: That a missing ``disk`` or ``local_zodi`` is meant. A scene
            without one of them and without this word holds no dust either, but
            code that turns a scene into measured light may refuse it, since the
            dust is most of the background of a small planet.
        field_sources: Optional unbound point sources, background stars and
            compact galaxies (:class:`~skyscapes.scene.FieldSources`). Their light
            is rendered off axis like a planet's and is not scaled by the host
            star's ``flux_scale``. Unbatched scenes only; the host sky frame
            must then carry a proper motion.
        field_galaxies: Optional resolved background galaxies with Sersic
            profiles (:class:`~skyscapes.scene.FieldGalaxies`). Their light belongs
            to the field and not to the exozodi, and the host star's
            ``flux_scale`` does not scale it. Unbatched scenes only; the host sky
            frame must carry a proper motion.
    """

    star: AbstractStar
    planets: tuple[AbstractPlanet, ...]
    dynamics: DynamicsSystem
    valid: Array
    disk: AbstractDisk | None = None
    local_zodi: AbstractLocalZodi | None = None
    midplane_inc_deg: Array = eqx.field(default_factory=lambda: jnp.asarray(0.0))
    midplane_position_angle_deg: Array = eqx.field(
        default_factory=lambda: jnp.asarray(0.0)
    )
    body_index: tuple[int, ...] = eqx.field(static=True, default=())
    dust_free: bool = eqx.field(static=True, default=False)
    field_sources: FieldSources | None = None
    field_galaxies: FieldGalaxies | None = None

    def photon_radiance(self, wavelength_nm, time_d, *, grid, star=None):
        """Disk photon radiance on grid, using the scene's midplane angles.

        A scene without a disk returns an image of zero radiance.
        Batched scenes exclude disks and local zodi.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.
            time_d: Observation time, scalar days from the scene epoch.
            grid: Sky pixel grid on which the radiance is sampled.
            star: Star the disk is rendered against; None uses the scene's star.
                A band-rule route passes ``Sources.node_star(w, q)``, so a disk
                defined relative to the star carries the star's node-effective
                value instead of its point sample.

        Returns:
            An ``Image`` of disk photon radiance [ph s^-1 m^-2 nm^-1 sr^-1]
            on ``grid``. Its ``.data`` has shape ``wavelength_nm.shape + grid.shape``.
        """
        from .._dtype import _working_dtype
        from ..disk.base import _sky_coordinates, radiance_image

        dtype = _working_dtype(
            wavelength_nm,
            time_d,
            self.dist_pc,
            self.midplane_inc_deg,
            self.midplane_position_angle_deg,
            *jax.tree.leaves((self.disk, self.star if star is None else star)),
        )
        east, north = _sky_coordinates(grid, dtype)
        return radiance_image(
            self.photon_radiance_at(wavelength_nm, time_d, east, north, star=star),
            grid,
        )

    def photon_radiance_at(
        self, wavelength_nm, time_d, east_arcsec, north_arcsec, *, star=None
    ) -> Array:
        """Disk photon radiance in photons/s/m^2/nm/sr at the given sky offsets.

        Axes of wavelength_nm precede the broadcast shape of the supplied
        east/north offsets. Positions are in arcseconds and time_d is scalar
        days from the scene epoch. No disk gives zero.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.
            time_d: Observation time, scalar days from the scene epoch.
            east_arcsec: Sky offsets east of the star [arcsec].
            north_arcsec: Sky offsets north of the star [arcsec], broadcast with
                ``east_arcsec``.
            star: Star the disk is rendered against; None uses the scene's star.
                A read vectorised over a band rule's nodes passes
                ``Sources.node_star()`` with ``wavelength_nm`` the rule's nodes.

        Returns:
            Disk photon radiance [ph s^-1 m^-2 nm^-1 sr^-1], shape
            ``wavelength_nm.shape`` followed by the broadcast offset shape.
        """
        if self.disk is None:
            sky_shape = jnp.broadcast_shapes(
                jnp.shape(east_arcsec), jnp.shape(north_arcsec)
            )
            return jnp.zeros(
                jnp.shape(wavelength_nm) + sky_shape,
                dtype=jnp.result_type(jnp.asarray(wavelength_nm), self.dist_pc),
            )
        disk = self.disk
        if isinstance(star, _NodeStar):
            # A node star holds band-rule values and no knots: calibrate once
            # against the scene's full star and render with the fixed level.
            disk = disk.calibrated_against(
                star=star, weight_star=self.star, dist_pc=self.dist_pc
            )
        return disk.photon_radiance_at(
            wavelength_nm,
            time_d,
            east_arcsec,
            north_arcsec,
            star=self.star if star is None else star,
            dist_pc=self.dist_pc,
            inclination_deg=self.midplane_inc_deg,
            position_angle_deg=self.midplane_position_angle_deg,
        )

    @property
    def n_planets(self) -> int:
        """Total number of planets across all composed ``Planet`` modules."""
        return sum(p.n_planets for p in self.planets)

    def only_planet(self, planet: int):
        """Return the planets' module and the orbits, with what is one planet's alone.

        Args:
            planet: Its place among the planets of the scene, a fixed number.

        Returns:
            The module that holds it and the orbits, in which each value that goes by
            planet is that of this one.

        Raises:
            ValueError: The scene is a stack of systems.
        """
        if self.batch_shape:
            raise ValueError("only_planet takes one system: map over a stack with vmap")
        within = [(group, k) for group in self.planets for k in range(group.n_planets)]
        group, k = within[planet]
        row = self.body_index[planet]
        orbit = jax.tree.map(lambda x: x[row], self.dynamics.orbits)
        alone = _system_batch._map_planets(lambda x: x[k], group, group.n_planets)
        return alone, orbit

    @property
    def requires_observer(self) -> bool:
        """Whether something behind the star shifts with the place of the telescope."""
        return self.field_sources is not None or self.field_galaxies is not None

    def field_light_components(self) -> tuple[str, ...]:
        """Names of the field components that carry light.

        A component whose slots are all padded (``valid`` False) carries none and
        is left out. A component whose ``valid`` is traced cannot be read on the
        host, so it counts as carrying light and is included.

        Returns:
            Names among ``"field_sources"`` and ``"field_galaxies"``, in that order.
        """
        return tuple(
            name
            for name in ("field_sources", "field_galaxies")
            if (component := getattr(self, name)) is not None
            and (
                is_traced(component.valid) or bool(np.any(np.asarray(component.valid)))
            )
        )

    def __init__(
        self,
        star,
        planets,
        dynamics,
        disk=None,
        midplane_inc_deg=0.0,
        midplane_position_angle_deg=0.0,
        *,
        local_zodi=None,
        body_index=None,
        valid=None,
        field_sources=None,
        field_galaxies=None,
        dust_free=False,
    ):
        """Compose photometry and a fixed Jacobi hierarchy.

        ``body_index[j]`` is the zero-based chain planet for flattened scene
        planet j. It is structural metadata, never inferred during a solve.

        Args:
            star: Host star.
            planets: One ``Planet`` or a sequence of them, in scene order.
            dynamics: Orbix Jacobi chain of the star and planets, inner to outer.
            disk: Optional extended source, or None.
            midplane_inc_deg: Disk midplane inclination [deg], 0 face-on.
            midplane_position_angle_deg: Disk major-axis position angle north
                through east [deg].
            local_zodi: Optional local zodiacal light model, or None.
            body_index: Chain planet index for each flattened scene planet; None
                uses the identity.
            valid: Boolean mask of real planet slots, shape ``B + (K,)``; None
                marks all valid.
            field_sources: Optional unbound point sources, or None.
            field_galaxies: Optional resolved background galaxies, or None.
            dust_free: That a missing disk or local zodi is meant.
        """
        self.dust_free = bool(dust_free)
        self.star = star
        self.planets = (
            (planets,) if isinstance(planets, AbstractPlanet) else tuple(planets)
        )
        self.dynamics = dynamics
        shape = dynamics.planets.mass_Msun.shape
        self.valid = (
            jnp.ones(shape, dtype=bool)
            if valid is None
            else jnp.asarray(valid, dtype=bool)
        )
        self.disk = disk
        self.local_zodi = local_zodi
        self.field_sources = field_sources
        self.field_galaxies = field_galaxies
        self.midplane_inc_deg = as_float_leaf(midplane_inc_deg)
        self.midplane_position_angle_deg = as_float_leaf(midplane_position_angle_deg)
        self.body_index = (
            tuple(range(self.n_planets)) if body_index is None else tuple(body_index)
        )

    def __check_init__(self):
        """Validate body counts and the static scene-to-chain permutation."""
        count = self.n_planets
        if self.dynamics.planets.mass_Msun.shape != (*self.batch_shape, count):
            raise ValueError("Photometric planet count must match dynamics bodies")
        if self.valid.shape != (*self.batch_shape, count):
            raise ValueError("valid must have shape B + (K,)")
        if self.batch_shape and (
            len(self.planets) != 1
            or self.disk is not None
            or self.local_zodi is not None
            or self.field_sources is not None
            or self.field_galaxies is not None
        ):
            raise ValueError(
                "Batched scenes require one stacked Planet group, no disk, no "
                "local zodi and no field sources or galaxies"
            )
        if (
            len(self.body_index) != count
            or any(
                not isinstance(i, Integral) or isinstance(i, bool)
                for i in self.body_index
            )
            or sorted(self.body_index) != list(range(count))
        ):
            raise ValueError("body_index must be an integer permutation of the planets")

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """Leading scene axes, determined statically from stellar mass shape."""
        return self.dynamics.star.mass_Msun.shape

    @property
    def capacity(self) -> int:
        """Static number of planet slots, including the padded tail."""
        return self.dynamics.planets.mass_Msun.shape[-1]

    def _chain_valid(self):
        inverse = tuple(self.body_index.index(i) for i in range(self.capacity))
        return self.valid[jnp.asarray(inverse, dtype=int)]

    def _masked_dynamics(self):
        """Remove every padded dynamical derivative before the orbital solve."""
        return _mask_dynamics(self.dynamics, self._chain_valid())

    @classmethod
    def from_classical(
        cls,
        star,
        planets,
        *,
        star_mass_Msun,
        planet_mass_Msun,
        dist_pc,
        a_AU,
        e,
        i_rad,
        W_rad,
        w_rad,
        M0_rad,
        epoch_d=0.0,
        epoch=_DEFAULT_EPOCH,
        ra_deg=None,
        dec_deg=None,
        pm_east_mas_per_yr=None,
        pm_north_mas_per_yr=None,
        order=None,
        valid=None,
        disk=None,
        midplane_inc_deg=0.0,
        midplane_position_angle_deg=0.0,
        local_zodi=None,
        field_sources=None,
        field_galaxies=None,
        dust_free=False,
    ):
        """Build a Jacobi chain from elements and masses in scene planet order.

        ``order`` lists scene planet indices in inner-to-outer chain order.
        With None, a stable host sort of concrete semi-major axes supplies it;
        traced axes of several planets require an explicit order. Unknown (nonfinite or
        nonpositive) planet masses become zero here. Scalars broadcast to the
        flattened planet count. ``epoch_d`` and observation ``time_d`` are
        days from the scene epoch. ``epoch`` is host-side SkyFrame metadata;
        convert absolute dates once with ``scene.epoch.days(jd=...)`` before
        transferring the resulting offsets to JAX. ``ra_deg`` and ``dec_deg``
        place the scene on the sky (ICRS degrees, both or neither); without
        them the scene is unplaced.

        Worlds with different planet counts each compile their own orbit solve.
        To compile it once, pad the elements of every world to a common
        capacity ``K`` and mark the real slots with ``valid``. The default
        ``order`` sorts the real planets by semi-major axis and puts the padded
        slots last, because their fill is far outside any real orbit, so the
        real planets may be listed in any order. Padded slots carry no mass, so
        real planets keep their unpadded positions, and padded slots have
        finite positions and gradients::

            pad = lambda x, fill: np.concatenate([x, np.full(K - len(x), fill)])
            scene = Scene.from_classical(
                star,
                Planet(jnp.ones(K), LambertianPhysicalModel(Ag=jnp.full(K, 0.3))),
                star_mass_Msun=mass,
                planet_mass_Msun=pad(mass_p, 0.0),
                dist_pc=dist,
                a_AU=pad(a, 1e3),
                e=pad(e, 0.0),
                i_rad=pad(i, 0.0),
                W_rad=pad(W, 0.0),
                w_rad=pad(w, 0.0),
                M0_rad=pad(M0, 0.0),
                valid=np.arange(K) < len(a),
            )

        Padded planets sit last in ``positions`` and the other per-planet
        outputs.

        Args:
            star: Host star.
            planets: One ``Planet`` or a sequence of them, in scene order.
            star_mass_Msun: Stellar mass [solar masses].
            planet_mass_Msun: Scalar or scene-order planet masses [solar masses],
                shape ``(K_total,)``. Active masses must be at most 0.5. The
                constructor checks this limit only when the masses are concrete.
            dist_pc: Distance to the system [pc].
            a_AU: Semi-major axes [AU]; a scalar or shape ``(K_total,)``.
            e: Eccentricities, dimensionless; a scalar or shape ``(K_total,)``.
            i_rad: Inclinations [rad]; a scalar or shape ``(K_total,)``.
            W_rad: Position angles, north through east, of the node at which the
                planet moves away from the observer [rad]; a scalar or shape
                ``(K_total,)``.
            w_rad: Arguments of periapsis of the planets' orbits, not of the star's
                [rad]; a scalar or shape ``(K_total,)``. Papers on radial velocities
                often give the star's, and the two differ by 180 degrees.
            M0_rad: Mean anomalies at ``epoch_d`` [rad]; a scalar or shape
                ``(K_total,)``.
            epoch_d: Epoch of the elements, days from the scene epoch.
            epoch: Scene reference epoch, host-side metadata.
            ra_deg: Right ascension [deg, ICRS], or None for an unplaced scene.
            dec_deg: Declination [deg, ICRS], or None for an unplaced scene.
            pm_east_mas_per_yr: Proper motion of the system east, including
                cos(dec) [mas/yr, ICRS], or None; given with ``pm_north_mas_per_yr``.
            pm_north_mas_per_yr: Proper motion of the system north [mas/yr], or None.
            order: Scene planet indices in inner-to-outer chain order, such as (1, 0)
                if the second of two planets is the inner one; None sorts by
                semi-major axis. Inside ``jax.jit``, ``vmap`` or ``grad`` over
                ``a_AU``, several planets need it stated.
            valid: Boolean mask of real planet slots, shape ``(K_total,)`` in
                scene order; None marks all valid. Inactive slots enter the
                chain with zero mass, whatever ``planet_mass_Msun`` holds.
            disk: Optional extended source, or None.
            midplane_inc_deg: Disk midplane inclination [deg], 0 face-on.
            midplane_position_angle_deg: Disk major-axis position angle north
                through east [deg].
            local_zodi: Optional local zodiacal light model, or None.
            field_sources: Optional unbound point sources, or None.
            field_galaxies: Optional resolved background galaxies, or None.
            dust_free: That a missing disk or local zodi is meant.

        Returns:
            The assembled scene.
        """
        planets = (planets,) if isinstance(planets, AbstractPlanet) else tuple(planets)
        count = sum(p.n_planets for p in planets)
        for name, value in dict(
            planet_mass_Msun=planet_mass_Msun,
            a_AU=a_AU,
            e=e,
            i_rad=i_rad,
            W_rad=W_rad,
            w_rad=w_rad,
            M0_rad=M0_rad,
            epoch_d=epoch_d,
        ).items():
            if np.shape(value) not in ((), (1,), (count,)):
                raise ValueError(
                    f"{name} has the shape {np.shape(value)} for {count} planets: give "
                    "one number for all, or one for each"
                )
        if order is None and count == 1:
            order = (0,)
        if order is None:
            if not is_concrete(a_AU):
                raise ValueError(_NO_ORDER.format("a_AU"))
            sizes = np.broadcast_to(np.asarray(a_AU), (count,))
            order = tuple(int(i) for i in np.argsort(sizes, kind="stable"))

        def build_dynamics(star_body, planet_bodies, frame, indices):
            elements = {
                name: jnp.broadcast_to(jnp.asarray(value), (count,))[indices]
                for name, value in dict(
                    a_AU=a_AU,
                    e=e,
                    i_rad=i_rad,
                    W_rad=W_rad,
                    w_rad=w_rad,
                    M0_rad=M0_rad,
                    epoch_d=epoch_d,
                ).items()
            }
            return DynamicsSystem.from_classical(
                star_body, planet_bodies, frame, **elements
            )

        return cls._assemble(
            star,
            planets,
            order=order,
            count=count,
            star_mass_Msun=star_mass_Msun,
            planet_mass_Msun=planet_mass_Msun,
            frame=SkyFrame(
                dist_pc,
                epoch,
                ra_deg,
                dec_deg,
                pm_east_mas_per_yr,
                pm_north_mas_per_yr,
            ),
            valid=valid,
            build_dynamics=build_dynamics,
            disk=disk,
            local_zodi=local_zodi,
            midplane_inc_deg=midplane_inc_deg,
            midplane_position_angle_deg=midplane_position_angle_deg,
            field_sources=field_sources,
            field_galaxies=field_galaxies,
            dust_free=dust_free,
        )

    @classmethod
    def from_cartesian(
        cls,
        star,
        planets,
        *,
        star_mass_Msun,
        planet_mass_Msun,
        dist_pc,
        position_AU,
        velocity_AU_per_d,
        epoch_d=0.0,
        epoch=_DEFAULT_EPOCH,
        ra_deg=None,
        dec_deg=None,
        pm_east_mas_per_yr=None,
        pm_north_mas_per_yr=None,
        order=None,
        valid=None,
        disk=None,
        midplane_inc_deg=0.0,
        midplane_position_angle_deg=0.0,
        local_zodi=None,
        field_sources=None,
        field_galaxies=None,
        dust_free=False,
    ):
        """Build a Jacobi chain from one snapshot in the (east, north, away) frame.

        Each planet must have a bound, nonradial state relative to the barycenter
        of the bodies interior to it in chain order.

        Args:
            star: Host star.
            planets: One Planet or a sequence in scene order.
            star_mass_Msun: Stellar mass [solar masses].
            planet_mass_Msun: Scalar or scene-order planet masses [solar masses].
                Unknown or nonpositive masses contribute zero. Active masses must
                be at most 0.5. The constructor checks this limit only when the
                masses are concrete.
            dist_pc: Distance to the system [pc].
            position_AU: Positions [AU] in any common origin, shape (1 + K, 3).
                Concrete snapshots are centered on the host before narrowing.
                Traced inputs must already resolve the star-planet offsets.
                Row zero is the star, followed by the K planets in scene order.
            velocity_AU_per_d: Velocities [AU/day] in the same frame and row order.
            epoch_d: Scalar snapshot time in days from the scene epoch.
            epoch: Scene reference epoch.
            ra_deg: Optional right ascension [deg, ICRS].
            dec_deg: Optional declination [deg, ICRS], supplied with ra_deg.
            pm_east_mas_per_yr: Optional proper motion of the system east,
                including cos(dec) [mas/yr, ICRS], supplied with the north one.
            pm_north_mas_per_yr: Optional proper motion of the system north [mas/yr].
            order: Scene planet indices in inner-to-outer chain order. The default
                stably sorts by bound star-relative osculating semimajor axis.
                Traced states or masses of several planets require an explicit order.
            valid: Boolean mask in scene order. Inactive slots carry zero mass.
            disk: Optional extended source.
            midplane_inc_deg: Disk midplane inclination [deg], zero face-on.
            midplane_position_angle_deg: Disk major-axis angle north through east [deg].
            local_zodi: Optional local zodiacal light model.
            field_sources: Optional unbound point sources.
            field_galaxies: Optional resolved background galaxies.
            dust_free: That a missing disk or local zodi is meant.

        Returns:
            The assembled scene with planets in their input order.

        Raises:
            ValueError: The state shapes or permutation are invalid, or automatic
                ordering encounters traced inputs or an unbound star-relative state.
        """
        planets = (planets,) if isinstance(planets, AbstractPlanet) else tuple(planets)
        count = sum(p.n_planets for p in planets)
        expected = (count + 1, 3)
        if np.shape(position_AU) != expected or np.shape(velocity_AU_per_d) != expected:
            raise ValueError(
                f"Cartesian positions and velocities must have shape {expected}"
            )

        def centered(values):
            # Concrete host inputs can resolve offsets smaller than one float32 ULP
            # of the common position or velocity. Keep that origin out of JAX.
            if not is_concrete(values):
                values = jnp.asarray(values)
            else:
                values = np.asarray(values, dtype=np.float64)
            return values - values[0]

        position = centered(position_AU)
        velocity = centered(velocity_AU_per_d)
        inputs = (position_AU, velocity_AU_per_d, star_mass_Msun, planet_mass_Msun)
        if order is None and count == 1 and not is_concrete(inputs):
            order = (0,)
        if order is None:
            if not is_concrete(inputs):
                raise ValueError(_NO_ORDER.format("a state or a mass"))
            masses = _known_planet_mass(
                np.asarray(planet_mass_Msun, dtype=np.float64), xp=np
            )
            mu = (G * Msun2kg) * (np.asarray(star_mass_Msun, dtype=np.float64) + masses)
            a, _ = _state_a_e(position[1:], velocity[1:], mu)
            if np.any(~np.isfinite(a) | (a <= 0)):
                raise ValueError(
                    "Automatic order requires bound star-relative states "
                    "with finite positive semimajor axes"
                )
            order = np.argsort(a, kind="stable")

        def build_dynamics(star_body, planet_bodies, frame, indices):
            rows = jnp.concatenate((jnp.zeros(1, dtype=int), indices + 1))
            return DynamicsSystem.from_cartesian(
                star_body,
                planet_bodies,
                frame,
                position_AU=like(position, position_AU)[rows],
                velocity_AU_per_d=like(velocity, velocity_AU_per_d)[rows],
                epoch_d=epoch_d,
            )

        return cls._assemble(
            star,
            planets,
            order=order,
            count=count,
            star_mass_Msun=star_mass_Msun,
            planet_mass_Msun=planet_mass_Msun,
            frame=SkyFrame(
                dist_pc,
                epoch,
                ra_deg,
                dec_deg,
                pm_east_mas_per_yr,
                pm_north_mas_per_yr,
            ),
            valid=valid,
            build_dynamics=build_dynamics,
            disk=disk,
            local_zodi=local_zodi,
            midplane_inc_deg=midplane_inc_deg,
            midplane_position_angle_deg=midplane_position_angle_deg,
            field_sources=field_sources,
            field_galaxies=field_galaxies,
            dust_free=dust_free,
        )

    @classmethod
    def _assemble(
        cls,
        star,
        planets,
        *,
        order,
        count,
        star_mass_Msun,
        planet_mass_Msun,
        frame,
        valid,
        build_dynamics,
        **appearance,
    ):
        """Apply a chain permutation and mass mask, retaining scene-order appearance."""
        order = tuple(order)
        if (
            len(order) != count
            or any(not isinstance(i, Integral) or isinstance(i, bool) for i in order)
            or sorted(order) != list(range(count))
        ):
            raise ValueError("order must be an integer permutation of the planets")
        indices = jnp.asarray(order, dtype=int)
        masses = jnp.broadcast_to(_known_planet_mass(planet_mass_Msun), (count,))
        if valid is not None:
            # Inactive slots carry no mass into the enclosed mass that sets the
            # orbit rates; masking before the sort keeps scene order.
            valid_slots = jnp.asarray(valid, dtype=bool)
            if valid_slots.shape != (count,):
                raise ValueError("valid must have shape (K_total,)")
            masses = jnp.where(valid_slots, masses, 0.0)
        if is_concrete(masses) and count and jnp.max(masses) > _HEAVIEST_PLANET_MSUN:
            raise ValueError(
                f"planet_mass_Msun is in solar masses, and {float(jnp.max(masses)):g} "
                "is a star: the Earth has 3.0e-6 and Jupiter 9.5e-4"
            )
        masses = masses[indices]
        dynamics = build_dynamics(Body(star_mass_Msun), Body(masses), frame, indices)
        inverse = tuple(order.index(i) for i in range(count))
        return cls(
            star, planets, dynamics, valid=valid, body_index=inverse, **appearance
        )

    @property
    def sky_frame(self) -> SkyFrame:
        """Where and when the scene is seen, owned by the dynamics."""
        return self.dynamics.frame

    @property
    def dist_pc(self):
        """Observer distance [pc], owned by the dynamics sky frame."""
        return self.dynamics.frame.dist_pc

    @property
    def epoch(self) -> Epoch:
        """Host-side scene epoch, owned by the dynamics sky frame."""
        return self.dynamics.frame.epoch

    @property
    def ra_deg(self):
        """Right ascension [deg, ICRS], or None for an unplaced scene."""
        return self.dynamics.frame.ra_deg

    @property
    def dec_deg(self):
        """Declination [deg, ICRS], or None for an unplaced scene."""
        return self.dynamics.frame.dec_deg

    @property
    def star_mass_Msun(self):
        """Stellar mass [solar masses], owned by the dynamics star."""
        return self.dynamics.star.mass_Msun

    @property
    def star_radius_m(self):
        """Radius of the star [m], from its apparent diameter and its distance."""
        diameter_arcsec = self.star.angular_diameter_arcsec(self.dist_pc)
        return 0.5 * diameter_arcsec * arcsec2rad * self.dist_pc * pc2m

    @property
    def planet_mass_Msun(self):
        """Planet masses [solar masses] in flattened scene order."""
        return self.dynamics.planets.mass_Msun[
            ..., jnp.asarray(self.body_index, dtype=int)
        ]

    @_batch_method
    def ephemeris(self, time_d: Array, *, solver=None) -> _SceneEphemeris:
        """Solve once with Markley by default and retain scene-order body indices.

        ``time_d`` is days from the scene epoch.

        The returned orbix Ephemeris stores ``(K_total+1, T, 3)`` states
        in chain order. Its ``scene_planet_indices`` array addresses the
        planets in scene order. Pass this object as ``ephemeris=`` to any
        geometry consumer to reuse the solve; dates must match that solve.
        ``solver`` accepts an orbix.kepler strategy. Stored orbit rates follow
        orbix semantics: editing masses changes barycentric weights, not rates.
        All bodies are given at the same time. The time that the light of a planet
        takes beyond that of its star, up to minutes, is not subtracted.

        Args:
            time_d: Observation times, days from the scene epoch.
            solver: Optional ``orbix.kepler`` strategy; None uses Markley.

        Returns:
            The solved ephemeris, with ``scene_planet_indices`` in scene order.
        """
        solved = _masked_solve(
            self.dynamics,
            self._chain_valid(),
            time_d,
            Markley() if solver is None else solver,
        )
        return _SceneEphemeris(
            solved.position_AU,
            solved.velocity_AU_per_d,
            self.dynamics.frame.dist_pc,
            jnp.asarray(self.body_index, dtype=int) + 1,
        )

    @_batch_method
    def positions(self, time_d: Array, *, ephemeris=None) -> Array:
        """Star-relative (east, north) offsets in arcsec, north up, ``(2, K_total, T)``.

        ``time_d`` is days from the scene epoch.

        Args:
            time_d: Observation times, days from the scene epoch, shape ``(T,)``.
            ephemeris: Optional ephemeris from :meth:`ephemeris` solved at these
                dates; None solves it here.

        Returns:
            Offsets [arcsec] of each planet from the star, shape ``(2, K_total, T)``.
        """
        eph = self.ephemeris(time_d) if ephemeris is None else ephemeris
        return jnp.stack(eph.offset_arcsec(eph.scene_planet_indices, 0), axis=0)

    @_batch_method
    def position_angles(self, time_d: Array, *, ephemeris=None) -> Array:
        """Position angles east of north in ``[0, 360)``, ``(K_total, T)``.

        ``time_d`` is days from the scene epoch.

        Args:
            time_d: Observation times, days from the scene epoch, shape ``(T,)``.
            ephemeris: Optional ephemeris from :meth:`ephemeris` solved at these
                dates; None solves it here.

        Returns:
            Position angles [deg], shape ``(K_total, T)``.
        """
        eph = self.ephemeris(time_d) if ephemeris is None else ephemeris
        return eph.position_angle_deg(eph.scene_planet_indices, 0)

    @_batch_method
    def star_reflex(self, time_d: Array, *, ephemeris=None) -> Array:
        """Stellar (east, north) barycentric offsets [arcsec], ``(2, T)``.

        ``time_d`` is days from the scene epoch.

        The Jacobi chain includes interior planets in each orbit's reference
        mass and centre; it is a Kepler hierarchy, without mutual perturbations.

        Args:
            time_d: Observation times, days from the scene epoch, shape ``(T,)``.
            ephemeris: Optional ephemeris from :meth:`ephemeris` solved at these
                dates; None solves it here.

        Returns:
            Stellar offsets (east, north) [arcsec], shape ``(2, T)``.
        """
        eph = self.ephemeris(time_d) if ephemeris is None else ephemeris
        return jnp.stack(eph.offset_arcsec(0, "barycenter"), axis=0)

    def field_offsets(self, time_d, observer, *, ephemeris=None) -> Array:
        """Star-relative (east, north) offsets of the field sources [arcsec].

        ``time_d`` is days from the scene epoch. With ``dt`` in Julian years,
        the host's parallax ``plx_h``, the observer's parallax factor ``P`` in
        AU (``SkyFrame.parallax_factor`` of the observer's barycentric position)
        and the star's reflex about the system barycentre, each source ``j`` is
        at::

            offset_j(t) = offset_j + (pm_j - pm_host) dt + (plx_j - plx_h) P(t)
                          - reflex(t)

        The proper motion and parallax of the host belong to the sky frame; the
        relative motion is computed here, never stored. The result is relative
        to the host star, the frame of :meth:`positions`. This is the first-order
        tangent-plane form; ``ra_deg`` and ``dec_deg`` are the host's and shared
        by every source.

        The observer's coverage is not checked here, so the read can run under
        ``jit``: a tabulated observer (``orbix.observatory.PrecomputedObserver``)
        gives NaN offsets at a time outside its table. Check concrete times on
        the host first with ``observer.require_covers(scene.epoch, time_d, name)``.

        Args:
            time_d: Observation times, days from the scene epoch, scalar or ``(T,)``.
            observer: Trajectory of the telescope that sees the scene
                (``orbix.observatory.AbstractObserver``). The scene does not
                store it: it belongs to the observatory or the measurement.
            ephemeris: Optional ephemeris from :meth:`ephemeris` solved at these
                dates; None solves it here.

        Returns:
            Offsets [arcsec], shape ``(2, F, T)``. These are what the sky shows
            at ``time_d``, not the stored barycentric offset: at ``time_d = 0``
            they already include the parallax shift on the epoch date and
            minus the star's reflex. A padded slot sits at
            ``-pm_host dt - plx_host P - reflex`` (finite) and contributes
            exactly zero light where it is read.

        Raises:
            TypeError: If ``observer`` is not an ``AbstractObserver``.
            ValueError: If the scene has no field sources, the sky frame has no
                proper motion, or the scene is unplaced.
        """
        if self.field_sources is None:
            raise ValueError("this scene has no field sources")
        tracks = self._field_tracks(self.field_sources, time_d, observer, ephemeris)
        return jnp.moveaxis(tracks, -1, 0)

    def field_galaxy_offsets(self, time_d, observer, *, ephemeris=None) -> Array:
        """Star-relative (east, north) centres of the field galaxies [arcsec].

        The centre of a galaxy moves exactly as a field point source does
        (:meth:`field_offsets`), with the galaxy's own proper motion and
        parallax, usually zero. The observer's coverage is not checked, as in
        :meth:`field_offsets`.

        Args:
            time_d: Observation times, days from the scene epoch, scalar or ``(T,)``.
            observer: Trajectory of the telescope that sees the scene
                (``orbix.observatory.AbstractObserver``). The scene does not
                store it: it belongs to the observatory or the measurement.
            ephemeris: Optional ephemeris from :meth:`ephemeris` solved at these
                dates; None solves it here.

        Returns:
            Centres [arcsec], shape ``(2, G, T)``. A padded slot moves as in
            :meth:`field_offsets`, to ``-pm_host dt - plx_host P - reflex``
            (finite), and is masked where it is read.

        Raises:
            TypeError: If ``observer`` is not an ``AbstractObserver``.
            ValueError: If the scene has no field galaxies, the sky frame has no
                proper motion, or the scene is unplaced.
        """
        if self.field_galaxies is None:
            raise ValueError("this scene has no field galaxies")
        tracks = self._field_tracks(self.field_galaxies, time_d, observer, ephemeris)
        return jnp.moveaxis(tracks, -1, 0)

    def field_galaxy_radiance(self, flux, centres_arcsec, *, grid):
        """Photon radiance of the field galaxies on a sky grid.

        Each galaxy contributes its total photon flux density times its unit
        profile (:meth:`FieldGalaxies.surface_density`) sampled at the pixel
        centres of ``grid``; the sum over galaxies is returned. The profile is
        point-sampled, and a point sample of a cuspy profile makes the sampled
        total depend on where the centre falls within a cell (by tens of
        percent for a compact n = 4 galaxy). Each galaxy's samples are therefore
        scaled by one factor so that their sum, integrated over the pixels,
        equals the analytic flux inside the grid's footprint
        (:meth:`FieldGalaxies.footprint_fraction`): the total is independent of
        the centre's sub-cell phase and of the sampling, and only the shape of
        the core keeps a sampling error. The factor is capped at 10, which
        bounds a galaxy so compact that no sample falls on it (such a galaxy is
        a point source). It is differentiable in every leaf and zero on padded
        slots. It is not part of :meth:`photon_radiance`, which is the disk's
        and is labelled exozodi.

        Args:
            flux: Node photon flux density of each galaxy
                (``Sources.field_galaxies`` at one node) [ph s^-1 m^-2 nm^-1],
                shape ``(G,)``.
            centres_arcsec: Galaxy centres east and north of the host star at
                the observation time, from :meth:`field_galaxy_offsets` at one
                time [arcsec], shape ``(2, G)``.
            grid: Sky pixel grid on which the radiance is sampled.

        Returns:
            Image of the photon radiance [ph s^-1 m^-2 nm^-1 sr^-1] on ``grid``.
        """
        from ..disk.base import _sky_coordinates, radiance_image

        galaxies = self.field_galaxies
        east, north = _sky_coordinates(grid, jnp.result_type(centres_arcsec, flux))
        density = galaxies.surface_density(
            east, north, centres_arcsec[0], centres_arcsec[1]
        )
        sampled = jnp.sum(density, axis=(-2, -1)) * grid.cell_area("sr")
        # The footprint needs two centres to infer each step. Subdivision
        # keeps its edges fixed without changing the density samples above.
        if min(grid.shape) == 1:
            east, north = _sky_coordinates(grid.refined(2), east.dtype)
        target = galaxies.footprint_fraction(
            east, north, centres_arcsec[0], centres_arcsec[1]
        )
        positive = sampled > 0
        factor = jnp.where(
            positive, jnp.minimum(target / jnp.where(positive, sampled, 1.0), 10.0), 1.0
        )
        scaled = jnp.einsum("g,g,gyx->yx", flux, factor, density)
        return radiance_image(scaled, grid)

    def background_track(
        self,
        time_d,
        observer,
        *,
        pm_mas_per_yr=(0.0, 0.0),
        parallax_mas=0.0,
        ephemeris=None,
    ) -> Array:
        """How far a source behind the star has moved against it, in arcsec.

        A point that follows this track from visit to visit is a star behind the target
        and no planet. Added to one trial place, the same for all dates, it gives the
        place at each date, to be compared with that of an orbit::

            track = scene.background_track(days, observer)
            places = place + track  # (T, 2), one for each visit

        The trial place is that of ``FieldSources``: relative to the barycenter of the
        system at the scene epoch, as seen from the barycenter of the solar system. A
        source that an image shows at ``seen`` on day ``d`` has the trial place
        ``seen - scene.background_track(d, observer)[0]``. So the track is not zero at
        the epoch: it holds the parallax of that date and the reflex of the star.

        Args:
            time_d: Days from the scene epoch, scalar or ``(T,)``.
            observer: Where the telescope is
                (``orbix.observatory.AbstractObserver``).
            pm_mas_per_yr: The source's own proper motion (east, north), shape
                ``(..., 2)``, with the cos(dec) factor in east.
            parallax_mas: Its own parallax, shape ``(...)``.
            ephemeris: Optional ephemeris from :meth:`ephemeris` solved at these
                dates; None solves it here.

        Returns:
            East and north, shape ``(..., T, 2)``.

        Raises:
            TypeError: If ``observer`` is not an ``AbstractObserver``.
            ValueError: If the star has no proper motion or no place on the sky, or if
                the observer's trajectory does not hold a date. Traced dates cannot be
                checked, and give NaN there.
        """
        track = self._background_track(
            time_d, observer, pm_mas_per_yr, parallax_mas, ephemeris
        )
        if is_concrete((observer, time_d)):
            what = "the track of a source behind the star"
            observer.require_covers(self.epoch, time_d, what)
        return track

    def _background_track(self, time_d, observer, pm_mas_per_yr, parallax_mas, eph):
        """Return the track, NaN at a date that the observer's trajectory lacks."""
        frame = self.sky_frame
        if frame.pm_east_mas_per_yr is None:
            raise ValueError(
                "field sources need the host proper motion: build the scene with "
                "pm_east_mas_per_yr= and pm_north_mas_per_yr= (zero is a value to "
                "give, not a default)"
            )
        if frame.ra_deg is None:
            raise ValueError(
                "field sources move by parallax along the sightline, but the scene "
                "has no sky position; build it with ra_deg= and dec_deg="
            )
        time = jnp.atleast_1d(jnp.asarray(time_d))
        factor_AU = jnp.stack(frame.parallax_factor(time, observer), axis=-1)
        host = jnp.stack((frame.pm_east_mas_per_yr, frame.pm_north_mas_per_yr))
        pm = jnp.asarray(pm_mas_per_yr)[..., None, :] - host
        parallax = jnp.asarray(parallax_mas)[..., None, None] - frame.parallax_mas
        moved = pm * days_to_years(time)[:, None] + parallax * factor_AU
        return mas_to_arcsec(moved) - self.star_reflex(time, ephemeris=eph).T

    def _field_tracks(self, field, time_d, observer, ephemeris=None) -> Array:
        """Offsets ``(F, T, 2)`` of any stacked group with the field leaves."""
        pm = jnp.stack((field.pm_east_mas_per_yr, field.pm_north_mas_per_yr), axis=-1)
        at = jnp.stack((field.east_arcsec, field.north_arcsec), axis=-1)
        return at[:, None] + self._background_track(
            time_d, observer, pm, field.parallax_mas, ephemeris
        )

    @_batch_method
    def star_radial_velocity(self, time_d: Array, *, ephemeris=None) -> Array:
        """Stellar barycentric radial velocity [m/s], positive receding, ``(T,)``.

        ``time_d`` is days from the scene epoch.

        Read the Jacobi ephemeris without adding a systemic velocity.

        Args:
            time_d: Observation times, days from the scene epoch, shape ``(T,)``.
            ephemeris: Optional ephemeris from :meth:`ephemeris` solved at these
                dates; None solves it here.

        Returns:
            Radial velocity [m/s], shape ``(T,)``.
        """
        eph = self.ephemeris(time_d) if ephemeris is None else ephemeris
        return eph.radial_velocity_m_per_s(0, "barycenter")

    def _geometry(self, time_d, ephemeris=None):
        """Keep the original time coordinates for legacy spectral tables."""
        if jnp.ndim(time_d) == 0:
            # Host dates stay there: what they count from is subtracted before rounding.
            host = not (isinstance(time_d, jax.Array) or is_traced(time_d))
            time_d = (np if host else jnp).atleast_1d(time_d)
        eph = self.ephemeris(time_d) if ephemeris is None else ephemeris
        return _from_ephemeris(self, time_d, _time_axis(eph))

    def _planet_groups(self, geometry):
        """Prepare each model once, with the geometry and the scale of its planets."""
        start = 0
        for planet in self.planets:
            stop = start + planet.n_planets
            group = geometry._group(slice(start, stop))
            mask = group.present

            def fill(x, mask=mask):
                # A mask on the output cannot undo NaNs in a host derivative.
                present = mask.reshape((mask.size,) + (1,) * (x.ndim - 1))
                idle = jnp.where(mask.any(), x[jnp.argmax(mask)], jnp.ones_like(x))
                return jnp.where(present, x, jax.lax.stop_gradient(idle))

            model = planet.physical_model
            if mask.size:
                model = _system_batch._map_planets(fill, model, mask.size)
            model = model.at_geometry(group)
            # An idle slot must stay inside a phase table's domain.
            low, high = model._phase_limits_rad
            phase = group.phase_rad
            phase = jnp.where(mask[:, None], phase, like((low + high) / 2, phase))
            group = replace(group, phase_rad=phase)
            yield model, group, jnp.where(mask, planet.flux_scale, 0)
            start = stop

    def _photometry(self, wavelength_nm, time_d, ephemeris, read):
        """Read every model with ``read(model, geometry)``, shape (K, T) + wavelengths.

        ``time_d`` is days from the scene epoch.
        """
        record = self._geometry(time_d, ephemeris)
        values = []
        for i, (model, group, scale) in enumerate(self._planet_groups(record)):
            try:
                value = read(model, group)
            except ValueError as error:
                raise ValueError(f"planets[{i}]: {error}") from error
            values.append(value * scale.reshape(scale.shape + (1,) * (value.ndim - 1)))
        if values:
            result = jnp.concatenate(values, axis=0)
        else:
            dtype = jnp.result_type(jnp.asarray(wavelength_nm), self.dist_pc)
            shape = 0, jnp.size(time_d), *jnp.shape(wavelength_nm)
            result = jnp.empty(shape, dtype=dtype)
        valid = self.valid.reshape(self.valid.shape + (1,) * (result.ndim - 1))
        return jnp.where(valid, result, jnp.zeros_like(result)) * valid

    @_batch_method
    def contrasts(
        self, wavelength_nm: Array, time_d: Array, *, ephemeris=None
    ) -> Array:
        """All light of each planet over that of the star, at one wavelength.

        A point read: right for a monochromatic question and for a smooth
        contrast. A band quantity under a rough star (a thermal planet's
        contrast, any band integral) comes from :meth:`sources`.

        Args:
            wavelength_nm: A single wavelength [nm].
            time_d: Observation times, days from the scene epoch, shape ``(T,)``.
            ephemeris: Optional ephemeris from :meth:`ephemeris` solved at these
                dates; None solves it here.

        Returns:
            Planet-to-star flux ratio, dimensionless, shape ``(K_total, T)``.
        """
        wave = _one_wavelength(wavelength_nm)
        return self._photometry(
            wave, time_d, ephemeris, lambda m, g: m.contrast(wave, g, self.star)
        )

    @_batch_method
    def reflected_contrasts(
        self, wavelength_nm: Array, time_d: Array, *, ephemeris=None
    ) -> Array:
        """Light of the star that each planet sends back, over that of the star.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.
            time_d: Observation times, days from the scene epoch, shape ``(T,)``.
            ephemeris: Optional scene ephemeris solved at these dates.

        Returns:
            Contrast, shape ``(K_total, T) + wavelength_nm.shape``.

        Raises:
            ValueError: If a planet has no reflected light, or one that cannot be told
                from its own.
        """
        return self._photometry(
            wavelength_nm,
            time_d,
            ephemeris,
            lambda m, g: m.reflected_contrast(wavelength_nm, g),
        )

    @_batch_method
    def own_flux_densities(
        self, wavelength_nm: Array, time_d: Array, *, ephemeris=None
    ) -> Array:
        """Light that each planet makes itself, at the observer.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.
            time_d: Observation times, days from the scene epoch, shape ``(T,)``.
            ephemeris: Optional scene ephemeris solved at these dates.

        Returns:
            Photon flux density [ph s^-1 m^-2 nm^-1], shape
            ``(K_total, T) + wavelength_nm.shape``.

        Raises:
            ValueError: If a planet has no light of its own, or one that cannot be told
                from the light of its star.
        """
        return self._photometry(
            wavelength_nm,
            time_d,
            ephemeris,
            lambda m, g: m.own_flux_density(wavelength_nm, g),
        )

    @_batch_method
    def contrast_cube(
        self, wavelengths_nm: Array, time_d: Array, *, ephemeris=None
    ) -> Array:
        """Per-planet contrast at each wavelength, shape ``(W, K_total, T)``.

        Args:
            wavelengths_nm: Wavelengths [nm], shape ``(W,)``.
            time_d: Observation times in days from the scene epoch, shape ``(T,)``.
            ephemeris: Optional scene ephemeris solved at these dates.

        Returns:
            Planet-to-star flux ratio, dimensionless, shape ``(W, K_total, T)``.
        """
        values = self._photometry(
            wavelengths_nm,
            time_d,
            ephemeris,
            lambda m, g: m.contrast(wavelengths_nm, g, self.star),
        )
        return jnp.moveaxis(values, -1, 0)

    def spectral_breaks_nm(self) -> np.ndarray:
        """Union of stellar, planetary, disk and local-zodi wavelength breaks [nm].

        Returns:
            Sorted breakpoint wavelengths [nm] on the host.
        """
        models = (self.star, *self.planets)
        if self.disk is not None:
            models = (*models, self.disk)
        if self.local_zodi is not None:
            models = (*models, self.local_zodi)
        if self.field_sources is not None:
            models = (*models, self.field_sources.spectrum)
        if self.field_galaxies is not None:
            models = (*models, self.field_galaxies.spectrum)
        return spectral_breaks(*models)

    def spectral_reads(self) -> tuple[SpectralRead, ...]:
        """Enumerate the static tables used to build the science rules.

        A tabulated planet reads its product with the live star. A smooth
        star supplies no cached values, so it contributes no read of its own.

        Returns:
            Scene-relative paths and their tables, in scene order. Owners
            sharing one grid retain distinct paths.
        """
        reads = []
        if is_table(self.star):
            reads.append(SpectralRead("star", self.star))
        for i, planet in enumerate(self.planets):
            model = planet.physical_model
            if model._tabulated:
                reads.append(
                    SpectralRead(
                        f"planets[{i}].physical_model", ProductTable(model, self.star)
                    )
                )
        if is_table(self.local_zodi):
            reads.append(SpectralRead("local_zodi", self.local_zodi))
        for name in ("field_sources", "field_galaxies"):
            field = getattr(self, name)
            if field is not None and is_table(field.spectrum):
                reads.append(SpectralRead(f"{name}.spectrum", field.spectrum))
        return tuple(reads)

    def spectral_tables(self) -> tuple[SpectralTable, ...]:  # noqa: DOC201, RUF100
        """Return the tables from ``Scene.spectral_reads()``."""
        return tuple(read.table for read in self.spectral_reads())

    def resolution(self, science: Quadrature) -> Resolution:
        """Build science and stellar calibration rules on the host.

        Args:
            science: Full science quadrature, including all bands.

        Returns:
            A resolution for every science table, with one additional
            star-only quadrature per distinct disk calibration band when
            the star is tabulated.
        """
        main = Resolution.build(science, *self.spectral_tables())
        if not is_table(self.star):
            return main
        return Resolution.merge(
            main,
            *(
                Resolution.build(Quadrature.build((band,)), self.star)
                for band in self.calibration_bands()
            ),
        )

    def sources(
        self,
        quadrature: Quadrature,
        resolution: Resolution,
        time_d: ArrayLike,
        *,
        ephemeris=None,
    ) -> Sources:
        """Read every source once on the nodes of a band rule.

        The star, each planet and the local zodi return node-effective values
        through their own node methods: summed with the rule's weights and a
        response at the nodes, each gives the band integral of the source
        times the response, exact in a tabulated spectrum and to the rule's
        degree in the response. Build the resolution on the host with
        ``scene.resolution(quadrature)``. A tabulated source without a rule
        raises at trace time. Times are days from the
        scene epoch. Batch axes B prefix the outputs; times are ``(T,)`` or
        ``B + (T,)``.

        Args:
            quadrature: Band rule from ``optixstuff.spectral.Quadrature.build``.
            resolution: Operators for the scene's tables on ``quadrature``.
            time_d: Observation times in days from the scene epoch. An unbatched
                scene accepts a scalar or shape ``(T,)``.
            ephemeris: Optional ephemeris from :meth:`ephemeris` solved at these
                dates; None solves it here.

        Returns:
            The node-effective values of every source, with a length-one time
            axis for a scalar observation. The record stamps the band rule and
            carries the digests of the star, the frame and the local zodi, so
            ``skyscapes.scene.check_sources`` can later refuse another scene or
            rule; the digests of a traced scene are unknown.
        """
        read = self._read_sources(quadrature, resolution, time_d, ephemeris=ephemeris)
        words = jnp.asarray(_scene_words(self))
        return eqx.tree_at(
            lambda r: r.scene_digests,
            read,
            jnp.broadcast_to(words, (*self.batch_shape, *words.shape)),
        )

    @_batch_method
    def _read_sources(
        self,
        quadrature: Quadrature,
        resolution: Resolution,
        time_d: ArrayLike,
        *,
        ephemeris=None,
    ) -> Sources:
        """Read every source on the nodes of a band rule, without the scene digests."""
        dist_pc = self.dynamics.frame.dist_pc
        unscaled, scale, planets = self._node_star_and_planets(
            quadrature, resolution, self._geometry(time_d, ephemeris)
        )
        zodi = None
        if self.local_zodi is not None:
            zodi = jax.vmap(
                lambda t: self.local_zodi.node_radiance(
                    quadrature, resolution, self.sky_frame, t
                ),
                out_axes=-1,
            )(jnp.atleast_1d(time_d))
        field = None
        if self.field_sources is not None:
            field = self.field_sources.node_flux_density(
                quadrature, resolution, jnp.atleast_1d(time_d), dist_pc=dist_pc
            )
        galaxies = None
        if self.field_galaxies is not None:
            galaxies = self.field_galaxies.node_flux_density(
                quadrature, resolution, jnp.atleast_1d(time_d), dist_pc=dist_pc
            )
        luminosity = getattr(self.star, "luminosity_Lsun", None)
        bands = self.calibration_bands()
        return Sources(
            times_d=jnp.atleast_1d(like(time_d, dist_pc)),
            scene_digests=jnp.zeros((3, DIGEST_WORDS), dtype=jnp.uint32),
            built_at=_quadrature_stamps(quadrature),
            unscaled_star=unscaled,
            star_scale=scale,
            planets=planets,
            local_zodi=zodi,
            star_diameter_arcsec=jnp.asarray(
                self.star.angular_diameter_arcsec(dist_pc)
            ),
            star_luminosity_Lsun=None
            if luminosity is None
            else like(luminosity, dist_pc),
            calibration=self._calibration(resolution, bands, dist_pc),
            calibration_bands=bands,
            field_sources=field,
            field_galaxies=galaxies,
        )

    def _node_star_and_planets(self, quadrature, resolution, geometry):
        """Unscaled node star (W, Q, T), its scale and node planet flux (W, Q, K, T)."""
        time_d = geometry.time_d
        unscaled = self.star._node_flux_density(
            quadrature, resolution, time_d, dist_pc=self.dynamics.frame.dist_pc
        )
        scale = jnp.asarray(self.star.flux_scale)
        planets = self._node_planets(quadrature, resolution, geometry, scale * unscaled)
        return unscaled, scale, planets

    def _node_planets(self, quadrature, resolution, geometry, star):
        """Node planet flux (W, Q, K, T) under the node star (W, Q, T), with scales."""
        values = []
        for model, group, planet_scale in self._planet_groups(geometry):
            value = model.node_photon_flux_density(
                quadrature, resolution, group, star=self.star, star_nodes=star
            )
            values.append(value * planet_scale[:, None])
        nodes = quadrature.nodes_nm
        planets = (
            jnp.concatenate(values, axis=2)
            if values
            else jnp.zeros((*nodes.shape, 0, star.shape[-1]), dtype=star.dtype)
        )
        valid = self.valid[:, None]
        return jnp.where(valid, planets, jnp.zeros_like(planets)) * valid

    def calibration_bands(self) -> tuple:
        """Return the calibration band of each bolometric-rule disk, on the host.

        A disk under the default band rule does not read the star to calibrate
        and contributes nothing. :meth:`resolution` builds a separate rule
        for the tabulated star in each of these bands.

        Returns:
            Each distinct ``optixstuff.spectral.Band``, in scene order.
        """
        if self.disk is None:
            return ()
        return tuple(dict.fromkeys(self.disk.calibration_bands()))

    def _calibration(self, resolution, bands, dist_pc):
        """Band mean of the unscaled star in each calibration band, shape ``(C,)``.

        A smooth star is averaged with its own Gauss rule; a tabulated star is
        reduced by the operator of the calibration quadrature the resolution
        holds for the band, at the scene epoch, like every other star read.
        """
        if not bands:
            return jnp.zeros((0,), dtype=dist_pc.dtype)
        if not is_table(self.star):
            return jnp.stack(
                [
                    self.star.calibration_flux_density(band, 0.0, dist_pc=dist_pc)
                    for band in bands
                ]
            )
        values = []
        for band in bands:
            # Not the rule of an exposure in the same band: that one holds the filter.
            rules = (q for q in resolution.quadratures if q.factor_nm is None)
            rule = next((q for q in rules if q.bands == (band,)), None)
            if rule is None:
                raise LookupError(
                    f"no calibration quadrature for {band}: build the Resolution "
                    "with Quadrature.build((band,)) for each band of "
                    "Scene.calibration_bands() beside the exposure's quadrature"
                )
            node_values = self.star._node_flux_density(
                rule, resolution, jnp.zeros(1, dtype=dist_pc.dtype), dist_pc=dist_pc
            )
            values.append(rule.mean(node_values)[0, 0])
        return jnp.stack(values)

    @_batch_method
    def band_contrasts(
        self,
        quadrature: Quadrature,
        time_d: Array,
        *,
        resolution: Resolution,
        transmission: Callable | None = None,
        ephemeris=None,
    ) -> Array:
        """Ratio of integrated planet and star photons, shape ``(W, K_total, T)``.

        Build the resolution on the host with ``scene.resolution(quadrature)``.
        The sources are read once, so a tabulated star or planet is
        integrated exactly without declaring its knots as breaks, and every
        band must lie inside every source table: ``Resolution.build`` refuses a
        band that leaves one, naming the table and its end. A scene with no
        table takes an empty ``Resolution()``. The optional photon-counting
        response is evaluated on all ``(W, Q)`` wavelength nodes and must
        broadcast to that shape. Each finite-width band must transmit nonzero
        stellar flux. A monochromatic channel returns the model contrast
        directly, including for a reflected spectrum at a stellar zero, and an
        opaque response there has undefined contrast. Times are days from the
        scene epoch.

        Args:
            quadrature: Host-built quadrature giving the band nodes [nm] and
                weights.
            time_d: Observation times, days from the scene epoch, shape ``(T,)``.
            resolution: Operators for the scene's tables on ``quadrature``, from
                ``scene.resolution(quadrature)``.
            transmission: Optional photon-counting response evaluated on the
                ``(W, Q)`` node wavelengths [nm]; it must broadcast to that
                shape.
            ephemeris: Optional ephemeris from :meth:`ephemeris` solved at these
                dates; None solves it here.

        Returns:
            Band-integrated planet-to-star photon ratio, dimensionless, shape
            ``(W, K_total, T)``.
        """
        wave = quadrature.nodes_nm
        mono = tuple(band.width_nm == 0 for band in quadrature.bands)
        if any(mono):
            contrast = self.contrast_cube(wave[:, 0], time_d, ephemeris=ephemeris)
            if transmission is not None:
                response = jnp.broadcast_to(transmission(wave), wave.shape)[:, 0]
                contrast = jnp.where(response[:, None, None] > 0, contrast, jnp.nan)
            if all(mono):
                return contrast

        unscaled, scale, planet = self._node_star_and_planets(
            quadrature, resolution, self._geometry(time_d, ephemeris)
        )
        star = scale * unscaled
        if transmission is not None:
            throughput = jnp.broadcast_to(transmission(wave), wave.shape)
            planet = planet * throughput[..., None, None]
            star = star * throughput[..., None]
        total = quadrature.integrate(star)[:, None, :]
        if any(mono):
            mask = jnp.asarray(mono)[:, None, None]
            ratio = quadrature.integrate(planet) / jnp.where(mask, 1.0, total)
            return jnp.where(mask, contrast, ratio)
        return quadrature.integrate(planet) / total

    @_batch_method
    def planet_flux_densities(
        self, wavelength_nm: Array, time_d: Array, *, ephemeris=None
    ) -> Array:
        """All light of each planet at the observer, at one wavelength.

        A point read, like :meth:`contrasts`; band quantities come from
        :meth:`sources`.

        Args:
            wavelength_nm: A single wavelength [nm].
            time_d: Observation times, days from the scene epoch, shape ``(T,)``.
            ephemeris: Optional ephemeris from :meth:`ephemeris` solved at these
                dates; None solves it here.

        Returns:
            Planet photon flux density at the observer [ph s^-1 m^-2 nm^-1],
            shape ``(K_total, T)``.
        """
        wave = _one_wavelength(wavelength_nm)
        return self._photometry(
            wave,
            time_d,
            ephemeris,
            lambda m, g: m.photon_flux_density(wave, g, self.star),
        )

    def __repr__(self) -> str:
        """Tree-shaped summary: star + planets + disk + midplane geometry.

        Returns:
            A multi-line text summary.
        """
        if self.batch_shape:
            return (
                f"Scene(batch_shape={self.batch_shape}, capacity={self.capacity}, "
                f"star={type(self.star).__name__}, "
                f"model={type(self.planets[0].physical_model).__name__})"
            )
        n_modules = len(self.planets)
        n_total = self.n_planets
        lines = [
            (
                f"Scene(n_planet_modules={n_modules}, "
                f"K_total={n_total}, "
                f"midplane: i={self.midplane_inc_deg:.2f} deg, "
                f"PA={self.midplane_position_angle_deg:.2f} deg)"
            ),
            indent("star: " + repr(self.star)),
            indent("dynamics: " + repr(self.dynamics)),
            f"  body_index: {self.body_index}",
        ]
        for i, p in enumerate(self.planets):
            lines.append(indent(f"planet[{i}]:"))
            lines.append(indent(repr(p), prefix="    "))
        if self.disk is not None:
            lines.append(indent("disk: " + repr(self.disk)))
        else:
            lines.append("  disk: None")
        if self.local_zodi is not None:
            lines.append(indent("local_zodi: " + repr(self.local_zodi)))
        else:
            lines.append("  local_zodi: None")
        if self.field_sources is not None:
            lines.append(
                f"  field_sources: {type(self.field_sources.spectrum).__name__}, "
                f"capacity={self.field_sources.capacity}"
            )
        if self.field_galaxies is not None:
            lines.append(
                f"  field_galaxies: {type(self.field_galaxies.spectrum).__name__}, "
                f"capacity={self.field_galaxies.capacity}"
            )
        return "\n".join(lines)
