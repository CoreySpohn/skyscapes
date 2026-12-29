"""Scattered photon radiance on caller-owned sky grids."""

from abc import abstractmethod

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array
from optixstuff.exposure import Pointing
from optixstuff.grids import Image, Measure, PixelGrid
from optixstuff.light import Lattice

from .._dtype import _working_dtype
from .._flux_scale import check_flux_scale
from .._on_sky import on_sky

_POINTS_AT_A_TIME = 4096
"""About how many sky positions a disk is read at together, to bound the memory."""


def check_sky_grid(grid):
    """Require angular sampling with an explicit detector-to-sky orientation.

    Args:
        grid: Sky grid to validate; it must have unit ``"arcsec"`` and a
            ``SkyOrientation``.
    """
    if grid.unit != "arcsec" or grid.orientation is None:
        raise ValueError("disk grid must be arcsec with a SkyOrientation")


def _sky_coordinates(grid, dtype):
    """Read the caller's sky grid at the radiance reader's working dtype."""
    check_sky_grid(grid)
    return grid.orientation.detector_to_sky(*grid.coordinates(dtype=dtype))


def at_the_middle(means):
    """Turn means over cells into the values in their middles.

    The mean over a cell of width p differs from the value in its middle by p**2 / 24
    times the curvature, which the second difference of the neighbors takes off.

    Args:
        means: Values with one more cell than wanted on every side, (..., y, x).

    Returns:
        Values in the middles, without the outer cells.
    """
    here = means[..., 1:-1, 1:-1]
    beside = means[..., 1:-1, 2:] + means[..., 1:-1, :-2]
    beside = beside + means[..., 2:, 1:-1] + means[..., :-2, 1:-1]
    return here - (beside - 4 * here) / 24


def radiance_image(data, grid):
    """Name wavelength axes and the radiance unit, without pixel integration.

    Args:
        data: Photon radiance [ph s^-1 m^-2 nm^-1 sr^-1], shape
            ``wavelength_shape + grid.shape``.
        grid: Sky grid whose pixels the last two axes of ``data`` sample.

    Returns:
        Image of ``data`` on ``grid`` with a per-steradian density measure.
    """
    return Image(
        data,
        grid,
        ("wavelength",)
        if data.ndim == 3
        else tuple(f"wavelength_{i}" for i in range(data.ndim - 2)),
        measure=Measure.density("sr"),
        quantity="ph s^-1 m^-2 nm^-1",
    )


class AbstractDisk(eqx.Module):
    """Extended scattered light queried at sky coordinates.

    Values are photon radiance per steradian, independent of pixel area.
    Call ``Image.integrated()`` to integrate over the sky pixels.
    Times are scalar days from the scene epoch; wavelengths have any shape.
    The disk orientation is not a leaf of the disk: a scene owns it
    (``Scene.midplane_inc_deg``, ``Scene.midplane_position_angle_deg``) and every
    read takes ``inclination_deg`` and ``position_angle_deg`` as keyword arguments.

    ``flux_scale`` is a dimensionless factor, default one, on the disk's own
    radiance, applied once in :meth:`photon_radiance_at`; a concrete disk
    implements :meth:`_photon_radiance_at` and never sees it. A disk defined
    relative to the star also follows ``star.flux_scale`` (it reads the star's
    flux). The image is linear in it, and jointly linear in the planet and disk
    scales at a fixed star scale. A parametric disk's scale is exactly
    degenerate with its ``amplitude.level``. It is checked finite, not positive.

    Attributes:
        flux_scale: Dimensionless scalar factor on the disk's own radiance, applied
            once in :meth:`photon_radiance_at`. Concrete disks default it to one.
    """

    flux_scale: eqx.AbstractVar[Array]

    def __check_init__(self):
        """Require a finite ``flux_scale``."""
        check_flux_scale(self.flux_scale)

    def spectral_breaks_nm(self) -> np.ndarray:
        """Wavelength breaks in the disk scattering spectrum [nm].

        Returns:
            1-D array of wavelength breaks [nm]; empty here, and overridden by disks
            with a tabulated spectrum.
        """
        return np.empty(0)

    def linear_coefficients(self) -> tuple:
        """Key paths of the leaves the image is affine in, in stable packing order.

        With geometry, calibration and every scale fixed, the image is
        ``b + A(w)`` in these leaves ``w``. ``flux_scale`` is never one of them.

        Returns:
            A tuple of key paths (tuples of ``jax.tree_util`` keys) from this
            disk; empty here, and overridden by disks with a linear block.
        """
        return ()

    def calibration_bands(self) -> tuple:
        """Bands over which the disk's calibration averages the host star, on the host.

        Returns:
            A tuple of ``optixstuff.spectral.Band``; empty here, and overridden by
            a parametric disk calibrated under the bolometric luminosity rule.
        """
        return ()

    def calibrated_against(self, *, star, weight_star, dist_pc):
        """Return the disk with its surface-brightness level fixed as a density level.

        A scene route reads the disk against a node star, which holds band-rule
        values and no knots, so a chromatic calibration cannot weight its band
        by that star. The scene calibrates once against the full star it owns
        and renders the returned disk, which reads no star to calibrate.

        Args:
            star: Star the disk is rendered against (a node star).
            weight_star: The scene's own full star, weighting a chromatic band.
            dist_pc: Distance of the system from the observer [pc].

        Returns:
            This disk; overridden by disks with a surface-brightness amplitude.
        """
        return self

    def photon_radiance(
        self,
        wavelength_nm,
        time_d,
        *,
        star,
        dist_pc,
        inclination_deg,
        position_angle_deg,
        grid: PixelGrid,
    ) -> Image:
        """Return an Image with shape ``wavelength_nm.shape + grid.shape``.

        ``grid`` must have unit arcsec and a SkyOrientation. The image has
        a per-steradian density measure and quantity ph s^-1 m^-2 nm^-1.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.
            time_d: Scalar time in days from the scene epoch.
            star: Host star, supplying the photon flux that the disk scatters.
            dist_pc: Distance of the system from the observer [pc].
            inclination_deg: Disk midplane inclination [deg]; zero is face-on.
            position_angle_deg: Disk major-axis position angle, north through
                east [deg]. A stored cube or an azimuthally symmetric disk
                accepts both and ignores them.
            grid: Sky grid on which to evaluate the radiance.

        Returns:
            An ``Image`` of photon radiance [ph s^-1 m^-2 nm^-1 sr^-1].
            Its ``.data`` has shape ``wavelength_nm.shape + grid.shape``.
        """
        dtype = _working_dtype(
            wavelength_nm,
            time_d,
            dist_pc,
            inclination_deg,
            position_angle_deg,
            *jax.tree.leaves((self, star)),
        )
        east, north = _sky_coordinates(grid, dtype)
        data = self.photon_radiance_at(
            wavelength_nm,
            time_d,
            east,
            north,
            star=star,
            dist_pc=dist_pc,
            inclination_deg=inclination_deg,
            position_angle_deg=position_angle_deg,
        )
        return radiance_image(data, grid)

    def photon_radiance_at(
        self,
        wavelength_nm,
        time_d,
        east_arcsec,
        north_arcsec,
        *,
        star,
        dist_pc,
        inclination_deg,
        position_angle_deg,
    ) -> Array:
        """Photon radiance in photons/s/m^2/nm/sr at the supplied sky offsets.

        Wavelength axes precede the broadcast shape of east_arcsec and
        north_arcsec. time_d is scalar days from the scene epoch. The result is
        ``flux_scale`` times the model's own radiance.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.
            time_d: Scalar time in days from the scene epoch.
            east_arcsec: Sky offsets of the query points toward east of the star
                [arcsec]; broadcast against ``north_arcsec``.
            north_arcsec: Sky offsets of the query points toward north of the star
                [arcsec].
            star: Host star, supplying the photon flux that the disk scatters.
            dist_pc: Distance of the system from the observer [pc].
            inclination_deg: Disk midplane inclination [deg]; zero is face-on.
            position_angle_deg: Disk major-axis position angle, north through
                east [deg]. A stored cube or an azimuthally symmetric disk
                accepts both and ignores them.

        Returns:
            Photon radiance [ph s^-1 m^-2 nm^-1 sr^-1], shape
            ``wavelength_nm.shape + broadcast(east_arcsec, north_arcsec).shape``.
        """
        return self.flux_scale * self._photon_radiance_at(
            wavelength_nm,
            time_d,
            east_arcsec,
            north_arcsec,
            star=star,
            dist_pc=dist_pc,
            inclination_deg=inclination_deg,
            position_angle_deg=position_angle_deg,
        )

    def light_on_lattice(
        self,
        wavelength_nm,
        time_d,
        lattice: Lattice,
        cells: PixelGrid,
        pointing: Pointing,
        *,
        star,
        dist_pc,
        inclination_deg,
        position_angle_deg,
        magnification=None,
    ) -> Array:
        """Put this disk's light on the points of a lattice, as an optic takes it.

        The disk is read once in the middle of each cell and counts as a point there.
        Over something smooth the sum of such samples has almost no error. A disk with
        an edge sharper than 0.1 lambda/D needs finer cells or its own integral, and
        overrides this.

        Args:
            wavelength_nm: Wavelengths [nm], shape (Q,).
            time_d: Scalar time in days from the scene epoch.
            lattice: Points of the optic, in arcsec from the optical axis.
            cells: Cells on the axes of the points, all inside the room of the lattice.
            pointing: Where the star lands, and the roll at this instant.
            star: Host star.
            dist_pc: Distance of the system from the observer [pc].
            inclination_deg: Disk midplane inclination [deg].
            position_angle_deg: Disk major-axis position angle [deg].
            magnification: Factor s by which the axes of the points show angles on
                the sky larger than they are, or None for 1. The sky at an angle u
                is at s u on the points, and ``pointing`` stays an angle on the sky.

        Returns:
            Photons/s/m^2/nm on each point, shape
            ``(Q, *lattice.grid.shape)``.
        """
        area_sr = cells.cell_area("sr")
        if magnification is not None:
            area_sr = area_sr / magnification**2
        east, north = on_sky(*cells.coordinates(), pointing, magnification)

        @jax.checkpoint
        def row(at):
            return self.photon_radiance_at(
                wavelength_nm,
                time_d,
                *at,
                star=star,
                dist_pc=dist_pc,
                inclination_deg=inclination_deg,
                position_angle_deg=position_angle_deg,
            )

        together = max(1, _POINTS_AT_A_TIME // cells.shape[1])
        radiance = jax.lax.map(row, (east, north), batch_size=together)
        light = jnp.moveaxis(radiance, 0, -2) * area_sr
        return lattice.deposit_cells(light, cells)

    @abstractmethod
    def _photon_radiance_at(
        self,
        wavelength_nm,
        time_d,
        east_arcsec,
        north_arcsec,
        *,
        star,
        dist_pc,
        inclination_deg,
        position_angle_deg,
    ) -> Array:
        """Unscaled photon radiance; the hook a concrete disk implements."""
