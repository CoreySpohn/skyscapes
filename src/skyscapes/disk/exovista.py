"""Stored host-relative pixel contrasts with explicit native sky geometry."""

import functools

import equinox as eqx
import interpax
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.kernels import not_a_knot_operator
from hwoutils.leaves import as_bulk_leaf, as_float_leaf, is_concrete
from hwoutils.map_coordinates import map_coordinates
from hwoutils.precision import like
from jaxtyping import Array
from optixstuff.grids import PixelGrid, SkyOrientation
from optixstuff.spectral import Knots, as_knots

from .._tables import checked_wavelength
from .base import AbstractDisk, check_sky_grid

_cached_operator = functools.lru_cache(maxsize=16)(not_a_knot_operator)

_PIXELS_AT_A_TIME = 4096


class ExovistaDisk(AbstractDisk):
    """Wavelength-interpolated contrast cube on a native PixelGrid.

    contrast_cube holds F_pixel/Phi_star, shape (n_wave, ny, nx). Since
    F_pixel = L * Omega_native and Omega_native = native_grid.cell_area("sr");
    L = contrast_cube * Phi_star / Omega_native.
    Wavelengths outside the stored knots are refused.
    Spatial sampling is bilinear, with zero extension of the native samples.
    There is no target pixel area factor. Geometry is baked into the cube;
    system angles are ignored. ``flux_scale`` is a dimensionless factor on the
    radiance, default one; see :class:`~skyscapes.disk.AbstractDisk`.

    The cube is the only stored representation and a live leaf. The cubic
    spline between wavelengths is a fixed linear operator of the cube (the
    knots are static), applied to the cube on each call, so ``eqx.tree_at`` on
    ``contrast_cube`` reaches the image. The wavelength knots are a static
    grid, not a parameter, and must be concrete when the disk is built.

    Attributes:
        native_grid: Sky grid of the stored cube, in arcsec with a
            ``SkyOrientation``. Static.
        knots: Wavelength grid of the cube [nm], a static ``Knots``.
        contrast_cube: Host-relative contrast of each pixel (pixel flux over host
            flux, dimensionless), shape ``(n_wave, ny, nx)``. A declared bulk
            field: a float32 array given to the constructor stays float32
            under x64 and is promoted where it is read, and any other input
            becomes the active dtype. The ExoVista loader reads the float32
            cube from disk and casts it to the active dtype.
        flux_scale: Dimensionless scalar factor on the radiance, default one.
    """

    native_grid: PixelGrid = eqx.field(static=True)
    knots: Knots = eqx.field(static=True, converter=as_knots)
    contrast_cube: Array = eqx.field(converter=as_bulk_leaf)
    flux_scale: Array = eqx.field(converter=as_float_leaf)

    def __init__(self, native_grid, wavelengths_nm, contrast_cube, flux_scale=1.0):
        """Store the native geometry, the static knots and the cube.

        Args:
            native_grid: Sky grid of the stored cube, in arcsec with a
                ``SkyOrientation``.
            wavelengths_nm: 1-D wavelength knots of the cube [nm]; must be concrete.
            contrast_cube: Host-relative contrast of each pixel (dimensionless), shape
                ``(len(wavelengths_nm), ny, nx)``.
            flux_scale: Dimensionless scalar factor on the radiance; default one.
        """
        self.flux_scale = flux_scale
        self.native_grid = native_grid
        self.knots = wavelengths_nm
        self.contrast_cube = contrast_cube

    @property
    def wavelengths_nm(self) -> np.ndarray:
        """Static wavelength knots of the cube [nm]."""
        return self.knots.nm

    def spectral_breaks_nm(self) -> np.ndarray:
        """Wavelength breaks of the stored contrast cube [nm].

        Returns:
            1-D array of the wavelength knots of the stored cube [nm].
        """
        return self.wavelengths_nm

    def __check_init__(self):
        """Validate the declared disk inputs."""
        check_sky_grid(self.native_grid)
        if self.contrast_cube.shape != (
            len(self.wavelengths_nm),
            *self.native_grid.shape,
        ):
            raise ValueError("contrast_cube must match wavelengths and native_grid")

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
    ):
        """Photon radiance in photons/s/m^2/nm/sr from the stored contrast cube.

        The cube already carries its geometry: ``inclination_deg`` and
        ``position_angle_deg`` are accepted and ignored.
        """
        east, north = jnp.broadcast_arrays(east_arcsec, north_arcsec)
        grid = self.native_grid
        pixels = grid.unit_to_pixel(*grid.orientation.sky_to_detector(east, north))
        wave, planes = self._lit_planes(wavelength_nm, time_d, star, dist_pc)

        def at_wavelength(plane):
            return map_coordinates(
                plane, (pixels.y, pixels.x), order=1, cval=like(0.0, plane)
            )

        flux = jax.vmap(at_wavelength)(planes)
        return flux.reshape(wave.shape + east.shape) / grid.cell_area("sr")

    def light_on_lattice(
        self,
        wavelength_nm,
        time_d,
        lattice,
        cells,
        pointing,
        *,
        star,
        dist_pc,
        inclination_deg,
        position_angle_deg,
        magnification=None,
    ) -> Array:
        """Put the light of each pixel on the lattice from the middle of the pixel.

        The picture is not read between its pixels, and ``cells`` are not used. A pixel
        holds the mean over its area, which the second difference of its neighbors
        turns into the light at its middle. Pixels wider than half a cycle of the
        lattice's cutoff say too little about where their light is, and are refused.
        See :meth:`AbstractDisk.light_on_lattice` for the arguments.
        """
        grid = self.native_grid
        widest = np.hypot(*np.asarray(grid.basis)).max()
        finest = 0.5 / lattice.cutoff
        if magnification is not None:
            # The finest detail of the telescope, as an angle on the sky.
            finest = finest / magnification
        if is_concrete(finest) and widest > finest:
            raise ValueError(
                f"the picture has pixels of {widest:.3g} arcsec, and this telescope "
                f"needs pixels of {float(finest):.3g} arcsec or less"
            )
        if not is_concrete(finest):
            wavelength_nm = eqx.error_if(
                wavelength_nm,
                widest > finest,
                "the picture has too wide pixels for a telescope of this size",
            )
        wave, planes = self._lit_planes(wavelength_nm, time_d, star, dist_pc)
        light = self.flux_scale * planes
        # The picture is dark around its edge.
        light = jnp.pad(light, ((0, 0), (2, 2), (2, 2)))
        here = light[:, 1:-1, 1:-1]
        beside = light[:, 1:-1, 2:] + light[:, 1:-1, :-2]
        beside = beside + light[:, 2:, 1:-1] + light[:, :-2, 1:-1]
        light = here - (beside - 4 * here) / 24

        x, y = grid.padded(1).coordinates()
        east, north = grid.orientation.detector_to_sky(x, y)
        x, y = SkyOrientation(pointing.roll_deg).sky_to_detector(east, north)
        places = jnp.stack([jnp.ravel(x), jnp.ravel(y)], axis=-1)
        if pointing.offset_xy_arcsec is not None:
            places = places + pointing.offset_xy_arcsec
        if magnification is not None:
            places = places * magnification
        light = light.reshape(len(wave), -1)

        # A block of pixels at a time: each takes a weight for every row of points.
        count = -(-places.shape[0] // _PIXELS_AT_A_TIME) * _PIXELS_AT_A_TIME
        spare = count - places.shape[0]
        places = jnp.pad(places, ((0, spare), (0, 0)))
        light = jnp.pad(light, ((0, 0), (0, spare)))

        @jax.checkpoint
        def add(total, block):
            at, values = block
            return total + lattice.deposit(values, at)[0], None

        blocks = (
            places.reshape(-1, _PIXELS_AT_A_TIME, 2),
            jnp.moveaxis(light.reshape(len(wave), -1, _PIXELS_AT_A_TIME), 1, 0),
        )
        dark = jnp.zeros((len(wave), *lattice.grid.shape), light.dtype)
        return jax.lax.scan(add, dark, blocks)[0]

    def _lit_planes(self, wavelength_nm, time_d, star, dist_pc):
        """Return the wavelengths, and the star's light off each stored pixel at them.

        The planes have the shape (Q, y, x). The star is multiplied by the spline
        between the knots and not by the contrast that it gives at a wavelength.
        """
        cube = self.contrast_cube
        dtype = jnp.result_type(jnp.asarray(wavelength_nm), cube, self.flux_scale)
        wave = jnp.asarray(wavelength_nm, dtype=dtype)
        weights = star.photon_flux_density_times(
            self._spline_weights,
            wave,
            time_d,
            dist_pc=dist_pc,
            breaks_nm=self.knots.nm,
            degree=3,
        )
        weights = weights.reshape(-1, len(self.knots)).astype(dtype)
        return wave, jnp.einsum("qm,myx->qyx", weights, cube.astype(dtype))

    def _spline_weights(self, wavelength_nm):
        """Return the weight of each plane of the cube at checked wavelengths."""
        wave = checked_wavelength(wavelength_nm, self.knots, "ExovistaDisk")
        knots = self.knots.array(wave.dtype)
        operator = like(_cached_operator(self.knots), knots)

        def at_wavelength(wave):
            index = jnp.clip(
                jnp.searchsorted(knots, wave, side="right") - 1,
                0,
                knots.size - 2,
            )
            segment = jax.lax.dynamic_slice_in_dim(knots, index, 2)
            rows = operator[index]
            # The spline weights are shared by every pixel. The planes are combined
            # once, before the linear spatial interpolation.
            # The wavelength is checked before mapping. Asking PPoly to mask
            # invalid queries here would add a default-precision NaN.
            polynomial = interpax.PPoly.construct_fast(rows[:, None], segment, True)
            return polynomial(wave).reshape(-1)

        weights = jax.vmap(at_wavelength)(wave.reshape(-1))
        return weights.reshape(*wave.shape, -1)
