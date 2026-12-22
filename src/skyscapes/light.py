"""Light at the telescope before throughput or band weights."""

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.constants import d2s
from hwoutils.leaves import as_float_leaf, optional
from hwoutils.precision import require_float64
from jax import Array
from numpy.polynomial.legendre import leggauss
from optixstuff.grids import PixelGrid
from orbix.system import SkyFrame

from .disk._cells import integrate_disk
from .scene import Scene as System
from .scene._system_batch import _per_planet


class Sources(eqx.Module):
    """Window means for a star and its planet slots, star first.

    The axes are source S and wavelength Q. Offsets are (S, 2) east and
    north of the star. Diameters are (S,) in arcsec, zero for points.
    Flux is (S, Q) in photons/s/m^2/nm. Skip absent slots before combining
    optical status, even though their flux and coordinates are zero.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    present: Array
    offset_arcsec: Array
    diameter_arcsec: Array
    flux: Array


class Scene(eqx.Module):
    """A photometric system on its own epoch, optionally with a survey ID.

    Wrap a skyscapes.scene.Scene. Reads take one system, a vector of
    wavelengths in nm, and scalar times in seconds from its epoch.
    Map over stacked systems with jax.vmap. Field objects require an
    observer and cannot be included in these observer-free reads.

    An AYO disk needs a central hole because its projected inverse-square
    law has infinite total flux at the origin. Supply its inner radius in
    AU for a point star. For a resolved star the visible disk starts at
    the larger of the stellar limb and the specified inner radius.
    """

    system: System
    star_id: Array | None = None
    ayo_inner_radius_AU: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf)
    )

    def __check_init__(self):
        """Reject light that cannot be located without an observer."""
        if self.system.requires_observer:
            raise ValueError("Field sources and galaxies need an observer")

    @classmethod
    def sample(
        cls,
        population,
        key,
        stars,
        n_worlds,
        *,
        ra_deg,
        dec_deg,
        disk,
        local_zodi,
        ayo_inner_radius_AU=None,
    ) -> "Scene":
        """Draw planets and install the supplied dust and pointing on every host.

        Use an OccurrencePopulation and HostStars. The returned axes are
        (world, host). Scalar dust leaves are shared, vectors have one value
        per host. For tables supply both leading axes explicitly. Use None
        for an absent component. The planet law and its host keys are unchanged.
        """
        systems = population.sample(key, stars, n_worlds, dust_free=True)
        shape = systems.batch_shape

        def expand(x):
            if jnp.ndim(x) < 2:
                return jnp.broadcast_to(x, shape)
            return jnp.broadcast_to(x, shape + x.shape[2:])

        def place(system, star_id, ra, dec, dust, zodi, radius):
            frame = SkyFrame(system.dist_pc, system.epoch, ra, dec)
            dynamics = eqx.tree_at(lambda d: d.frame, system.dynamics, frame)
            placed = System(
                system.star,
                system.planets,
                dynamics,
                disk=dust,
                local_zodi=zodi,
                midplane_inc_deg=system.midplane_inc_deg,
                midplane_position_angle_deg=system.midplane_position_angle_deg,
                valid=system.valid,
                body_index=system.body_index,
            )
            return cls(placed, star_id, radius)

        sky = (stars.star_id, ra_deg, dec_deg, disk, local_zodi, ayo_inner_radius_AU)
        return jax.vmap(jax.vmap(place))(systems, *jax.tree.map(expand, sky))

    def _nodes(self, nodes_nm, *times_s):
        nodes = as_float_leaf(nodes_nm)
        require_float64("Scene light", self, nodes, times_s)
        if self.system.batch_shape or any(jnp.ndim(t) for t in times_s):
            raise ValueError("Use vmap over systems or times")
        if nodes.ndim != 1 or not nodes.size:
            raise ValueError("nodes_nm must be a nonempty vector")
        return nodes

    def sources(self, nodes_nm, start_s, stop_s) -> Sources:
        """Average each offset and spectrum over a uniform exposure.

        Five Gauss points share one orbital solve. A zero duration is an
        instantaneous read. These are separate time averages. Subdivide
        the exposure if motion across the PSF matters.
        """
        nodes = self._nodes(nodes_nm, start_s, stop_s)
        system = self.system
        duration = eqx.error_if(
            jnp.asarray(stop_s - start_s), stop_s < start_s, "Reversed source window"
        )
        points, weights = leggauss(5)
        times = (start_s + duration * jnp.asarray((points + 1) / 2)) / d2s
        mean = jnp.asarray(weights / 2)
        star = system.star
        stellar = jax.vmap(
            lambda t: star.photon_flux_density(nodes, t, dist_pc=system.dist_pc)
        )(times)
        diameter = star.angular_diameter_arcsec(system.dist_pc)
        valid = system.valid
        # A final mask cannot undo NaN gradients from unused model parameters.
        groups = []
        start = 0
        for planet in system.planets:
            count = planet.n_planets
            present = valid[start : start + count]

            def fill(path, x, count=count, present=present):
                if not count or not _per_planet(path, x, count):
                    return x
                mask = present.reshape((count,) + (1,) * (x.ndim - 1))
                # Keep a physical row for parameters such as temperature.
                first = x[jnp.argmax(present)]
                fallback = jnp.where(jnp.isfinite(x), x, jnp.ones_like(x))
                idle = jnp.where(present.any(), first, fallback)
                return jnp.where(mask, x, jax.lax.stop_gradient(idle))

            groups.append(jax.tree_util.tree_map_with_path(fill, planet))
            start += count
        system = eqx.tree_at(lambda s: s.planets, system, tuple(groups))
        eph = system.ephemeris(times)
        offsets = system.positions(times, ephemeris=eph)
        planets = jax.vmap(
            lambda w: system.planet_flux_densities(w, times, ephemeris=eph)
        )(nodes)
        return Sources(
            ("star", *(f"planet[{i}]" for i in range(system.n_planets))),
            jnp.concatenate((jnp.ones(1, bool), valid)),
            jnp.vstack(
                (jnp.zeros(2), jnp.where(valid[:, None], (offsets @ mean).T, 0))
            ),
            jnp.concatenate((diameter[None], jnp.zeros_like(valid, dtype=nodes.dtype))),
            jnp.vstack(
                (mean @ stellar, jnp.where(valid[:, None], (planets @ mean).T, 0))
            ),
        )

    def cell_flux(self, nodes_nm, time_s, cells: PixelGrid, roll_deg) -> Array:
        """Integrate disk photons/s/m^2/nm on detector cells, shape (Q, ny, nx).

        The grid is in arcsec. Roll is the angle of +y from north through
        east, with east to the left at zero roll. Only the disk enters here.
        """
        nodes = self._nodes(nodes_nm, time_s, roll_deg)
        if cells.unit != "arcsec" or cells.orientation is not None:
            raise ValueError("Use a detector grid in arcsec without a sky orientation")
        return integrate_disk(
            self.system, nodes, time_s / d2s, cells, roll_deg, self.ayo_inner_radius_AU
        )

    def background(self, nodes_nm, time_s) -> Array:
        """Return local zodiacal radiance (Q,) in photons/s/m^2/nm/sr."""
        nodes = self._nodes(nodes_nm, time_s)
        zodi = self.system.local_zodi
        if zodi is None:
            return jnp.zeros_like(nodes)
        return zodi.photon_radiance(nodes, self.system.sky_frame, time_s / d2s)
