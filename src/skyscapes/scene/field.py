"""Unbound sources in the field of view: background stars and galaxies."""

from __future__ import annotations

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2rad
from hwoutils.leaves import as_float_leaf, is_traced
from jaxtyping import Array
from numpy.polynomial.legendre import leggauss
from optixstuff.grids import SkyOrientation

from .star import AbstractStar


def _column(values, n, size):
    """A ``(size,)`` float column holding ``values`` (length ``n``) then zeros."""
    out = jnp.zeros(size)
    if values is None:
        return out
    return out.at[:n].set(jnp.broadcast_to(jnp.asarray(values), (n,)))


def _stack_spectra(spectra, size):
    """Stack apparent spectra on a leading axis, padding with the first one."""
    padded = spectra + (spectra[0],) * (size - len(spectra))
    return jax.tree.map(
        lambda *leaves: jnp.stack([as_float_leaf(x) for x in leaves]), *padded
    )


def _node_values(spectrum, valid, quadrature, resolution, time_d, dist_pc):
    """Node flux density of stacked spectra, ``(W, Q, F, T)``, zero where invalid."""
    values = eqx.filter_vmap(
        lambda s: s.node_flux_density(quadrature, resolution, time_d, dist_pc=dist_pc)
    )(spectrum)
    values = jnp.moveaxis(values, 0, 2)
    return jnp.where(valid[:, None], values, jnp.zeros_like(values))


def _check_stack(owner, names, valid, spectrum, builder):
    """Require ``(F,)`` leaves, a stacked scale and an apparent spectrum."""
    shape = jnp.shape(valid)
    if len(shape) != 1:
        raise ValueError(f"valid must have shape (F,), got {shape}")
    for name in names:
        if jnp.shape(getattr(owner, name)) != shape:
            raise ValueError(
                f"{name} must have shape {shape}, got {jnp.shape(getattr(owner, name))}"
            )
    if jnp.shape(spectrum.flux_scale) != shape:
        raise ValueError(
            f"spectrum.flux_scale must have shape {shape}: stack the spectra "
            f"with {type(owner).__name__}.{builder}"
        )
    if not spectrum.apparent_spectrum:
        raise ValueError(
            f"{type(spectrum).__name__} dilutes its spectrum by the "
            "observer distance, which is the host's, not the source's; "
            "give the apparent spectrum as a Star or FlatStar"
        )


class FieldSources(eqx.Module):
    """``F`` stacked point sources that are not bound to the host star.

    Every array leaf has a leading axis of the capacity ``F``; ``valid`` marks
    the real slots and a padded slot (False) contributes no light. The offsets
    are the barycentric, parallax-free sky offsets from the host system's
    barycentre at the scene epoch, east and north, as seen from the solar
    system barycentre. The proper motion and parallax are the source's own,
    absolute; the motion relative to the host is computed where it is read
    (``Scene.field_offsets``), never stored.

    A fit frees whole arrays. One star of several is fitted by giving the others a
    prior as narrow as a fixed number.

    The amplitude of a source is ``spectrum.flux_scale``. The spectrum is an
    apparent one (flux at the observer): a tabulated ``Star`` or a ``FlatStar``
    whose array leaves carry the leading ``F`` axis, all on one knot grid. A
    model that dilutes its spectrum by distance is refused.

    Attributes:
        east_arcsec: East offset at the scene epoch [arcsec], shape ``(F,)``.
        north_arcsec: North offset at the scene epoch [arcsec], shape ``(F,)``.
        pm_east_mas_per_yr: Absolute proper motion along east including the
            cos(dec) factor [mas/yr], shape ``(F,)``.
        pm_north_mas_per_yr: Absolute proper motion along north [mas/yr],
            shape ``(F,)``.
        parallax_mas: Absolute parallax [mas], shape ``(F,)``; zero is a source
            at infinity.
        spectrum: Stacked apparent spectra, leaves with a leading ``(F,)`` axis.
        valid: Boolean mask of real slots, shape ``(F,)``.
    """

    east_arcsec: Array = eqx.field(converter=as_float_leaf)
    north_arcsec: Array = eqx.field(converter=as_float_leaf)
    pm_east_mas_per_yr: Array = eqx.field(converter=as_float_leaf)
    pm_north_mas_per_yr: Array = eqx.field(converter=as_float_leaf)
    parallax_mas: Array = eqx.field(converter=as_float_leaf)
    spectrum: AbstractStar
    valid: Array = eqx.field(converter=jnp.asarray)

    def __check_init__(self):
        """Require ``(F,)`` leaves and an apparent spectrum."""
        _check_stack(
            self,
            (
                "east_arcsec",
                "north_arcsec",
                "pm_east_mas_per_yr",
                "pm_north_mas_per_yr",
                "parallax_mas",
            ),
            self.valid,
            self.spectrum,
            "from_sources",
        )

    @property
    def capacity(self) -> int:
        """Static number of slots ``F``, including the padded tail."""
        return int(self.valid.shape[0])

    @classmethod
    def from_sources(
        cls,
        *,
        east_arcsec,
        north_arcsec,
        spectra,
        pm_east_mas_per_yr=None,
        pm_north_mas_per_yr=None,
        parallax_mas=None,
        capacity=None,
    ):
        """Stack sources, padding to a capacity with masked slots.

        Args:
            east_arcsec: East offsets at the scene epoch [arcsec], length ``n``.
            north_arcsec: North offsets at the scene epoch [arcsec], length ``n``.
            spectra: ``n`` apparent spectra of one class on one knot grid.
            pm_east_mas_per_yr: Absolute proper motion east [mas/yr]; None is
                zero (a source at rest).
            pm_north_mas_per_yr: Absolute proper motion north [mas/yr]; None is
                zero.
            parallax_mas: Absolute parallax [mas]; None is zero (a source at
                infinity).
            capacity: Number of slots ``F`` at least ``n``; None uses ``n``.
                Padded slots are invalid and carry no light.

        Returns:
            The stacked sources.
        """
        spectra = tuple(spectra)
        n = len(spectra)
        if n == 0:
            raise ValueError("give at least one spectrum")
        size = n if capacity is None else int(capacity)
        if size < n:
            raise ValueError(f"capacity {size} is below the {n} sources given")

        column = partial(_column, n=n, size=size)
        spectrum = _stack_spectra(spectra, size)
        return cls(
            east_arcsec=column(east_arcsec),
            north_arcsec=column(north_arcsec),
            pm_east_mas_per_yr=column(pm_east_mas_per_yr),
            pm_north_mas_per_yr=column(pm_north_mas_per_yr),
            parallax_mas=column(parallax_mas),
            spectrum=spectrum,
            valid=jnp.arange(size) < n,
        )

    def node_flux_density(self, quadrature, resolution, time_d, *, dist_pc) -> Array:
        """Node-effective photon flux density of every source, zero where invalid.

        Args:
            quadrature: Band rule from ``optixstuff.spectral.Quadrature.build``.
            resolution: ``optixstuff.spectral.Resolution`` built with the
                scene's tables.
            time_d: Observation times, days from the scene epoch, shape ``(T,)``.
            dist_pc: Observer distance [pc], ignored by an apparent spectrum.

        Returns:
            Values with each source's ``flux_scale`` [ph s^-1 m^-2 nm^-1], shape
            ``(W, Q, F, T)``.
        """
        return _node_values(
            self.spectrum, self.valid, quadrature, resolution, time_d, dist_pc
        )


_SERSIC_MIN_INDEX = 0.5


def sersic_b(n):
    """Sersic constant ``b_n`` with ``Gamma(2n) = 2 gamma(2n, b_n)``.

    Uses the asymptotic expansion of Ciotti and Bertin (1999, A&A 352, 447,
    eq. 18)::

        b_n = 2n - 1/3 + 4/(405 n) + 46/(25515 n^2) + 131/(1148175 n^3)
              - 2194697/(30690717750 n^4)

    ``b_n`` is the constant at which the profile encloses half of its light
    inside ``R_e``. The series is asymptotic in ``1/n``: the enclosed fraction
    at ``R_e`` is 0.5 to within 1.3e-4 at ``n = 0.5``, 1.3e-5 at ``n = 1`` and
    1e-6 from ``n = 2`` (tested against the incomplete gamma function). The
    normalisation does not depend on that accuracy, which only moves the
    radius that encloses half of the light.

    Args:
        n: Sersic index, at least 0.5.

    Returns:
        ``b_n``, the shape of ``n``.
    """
    n = jnp.asarray(n)
    return (
        2 * n
        - 1.0 / 3.0
        + 4.0 / (405.0 * n)
        + 46.0 / (25515.0 * n**2)
        + 131.0 / (1148175.0 * n**3)
        - 2194697.0 / (30690717750.0 * n**4)
    )


def _sersic(x, index, radius_arcsec, axis_ratio):
    """Profile of unit light per arcsec^2 at elliptical radii ``x`` over ``R_e``."""
    b = sersic_b(index)
    log_density = (
        -jnp.log(2 * jnp.pi * index * radius_arcsec**2 * axis_ratio)
        + 2 * index * jnp.log(b)
        - jax.scipy.special.gammaln(2 * index)
        - b * x ** (1.0 / index)
    )
    return jnp.exp(log_density)


_CORE_CELLS = 4.0  # tol: algorithm, radius of the core of a galaxy that is integrated
_CORE_RINGS, _CORE_ANGLES = 12, 16  # tol: algorithm, points in that core


class FieldGalaxies(eqx.Module):
    """``G`` stacked resolved galaxies with Sersic surface-brightness profiles.

    Every array leaf has a leading axis of the capacity ``G``; ``valid`` marks
    the real slots and a padded slot (False) contributes no light. The centre
    track is the one of :class:`FieldSources`: barycentric offsets at the scene
    epoch plus the galaxy's own proper motion and parallax (usually zero),
    read by ``Scene.field_galaxy_offsets``.

    The profile is ``I(r) = I_e exp(-b_n [(r / R_e)^(1/n) - 1])`` in the
    elliptical radius ``r = sqrt(u^2 + (v / q)^2)``, with ``u`` along the major
    axis and ``v`` along the minor axis, ``q`` the axis ratio and ``R_e`` the
    effective radius along the major axis. The total flux is the spectrum's
    flux density: ``I_e`` is fixed so that the profile integrates over the
    whole sky plane to one, ``2 pi n R_e^2 q e^(b_n) b_n^(-2n) Gamma(2n) I_e =
    1`` (Graham and Driver 2005, PASA 22, 118, eq. 2 and 4), and the spectrum
    is multiplied by it. The integral is over all radii; light beyond a
    detector's field is part of the total and is not renormalised away.

    The spectrum is apparent, as for field sources. Only the amplitude
    ``spectrum.flux_scale`` scales the galaxy; the host star's does not.

    ``half_light_radius_arcsec`` is the Sersic effective radius along the
    major axis; the circularized radius of the same ellipse is
    ``R_e sqrt(q)``. The values ``half_light_radius_arcsec``, ``sersic_index``
    and ``axis_ratio`` are validated only when concrete, not when traced, so a
    fit that frees them should bound them (``R_e > 0``, ``q`` in (0, 1] and
    ``n >= 0.5``, where the ``b_n`` expansion holds); a traced value outside
    those bounds gives a wrong or nonfinite profile without an error.

    An optic takes a galaxy from :meth:`light_on_lattice`, of any radius, a point
    included. The rest of this is about images on a grid of pixels.

    A renderer samples the profile at pixel centres. ``Scene.field_galaxy_radiance``
    then scales each galaxy's samples so that their sum is the analytic flux
    inside the grid's footprint, which makes the total flux independent of the
    centre's sub-cell phase (within 1 percent for ``n`` of 1 and 4 and ``R_e``
    of 4 and 8 pixels of the sampling grid, where the raw point samples of the
    ``n = 4`` galaxy at 4 pixels range from 0.96 to 6.8 times the flux). The
    shape of the core keeps a sampling error: against a rendering sampled 16
    times finer, the peak of the rendered image differs by 0.2 percent for
    ``n = 1`` at one source cell of ``R_e`` and 0.1 percent for ``n = 4`` at two
    source cells with the 4 times refined sampling of ``coronagraphoto``, and
    the error grows as ``R_e`` falls below one source cell. A galaxy whose
    ``R_e`` is below about half a source cell is a point source for the
    coronagraph: give it as a :class:`FieldSources` entry. No error is raised
    for it, because the radius may be a traced value.

    Attributes:
        east_arcsec: East offset of the centre at the scene epoch [arcsec], ``(G,)``.
        north_arcsec: North offset of the centre at the scene epoch [arcsec], ``(G,)``.
        pm_east_mas_per_yr: Absolute proper motion east including cos(dec)
            [mas/yr], ``(G,)``.
        pm_north_mas_per_yr: Absolute proper motion north [mas/yr], ``(G,)``.
        parallax_mas: Absolute parallax [mas], ``(G,)``; zero is infinity.
        half_light_radius_arcsec: Effective radius along the major axis
            [arcsec], ``(G,)``, positive.
        sersic_index: Sersic index ``n``, ``(G,)``, at least 0.5.
        axis_ratio: Minor over major axis, ``(G,)``, in (0, 1].
        position_angle_deg: Position angle of the major axis, north through
            east [deg], ``(G,)``; it is periodic with period 180.
        spectrum: Stacked apparent total flux density, leaves with a leading
            ``(G,)`` axis.
        valid: Boolean mask of real slots, ``(G,)``.
    """

    east_arcsec: Array = eqx.field(converter=as_float_leaf)
    north_arcsec: Array = eqx.field(converter=as_float_leaf)
    pm_east_mas_per_yr: Array = eqx.field(converter=as_float_leaf)
    pm_north_mas_per_yr: Array = eqx.field(converter=as_float_leaf)
    parallax_mas: Array = eqx.field(converter=as_float_leaf)
    half_light_radius_arcsec: Array = eqx.field(converter=as_float_leaf)
    sersic_index: Array = eqx.field(converter=as_float_leaf)
    axis_ratio: Array = eqx.field(converter=as_float_leaf)
    position_angle_deg: Array = eqx.field(converter=as_float_leaf)
    spectrum: AbstractStar
    valid: Array = eqx.field(converter=jnp.asarray)

    def __check_init__(self):
        """Require ``(G,)`` leaves, an apparent spectrum and a valid profile."""
        _check_stack(
            self,
            (
                "east_arcsec",
                "north_arcsec",
                "pm_east_mas_per_yr",
                "pm_north_mas_per_yr",
                "parallax_mas",
                "half_light_radius_arcsec",
                "sersic_index",
                "axis_ratio",
                "position_angle_deg",
            ),
            self.valid,
            self.spectrum,
            "from_galaxies",
        )
        leaves = (
            self.half_light_radius_arcsec,
            self.sersic_index,
            self.axis_ratio,
        )
        if not any(is_traced(x) for x in leaves):
            self._check_profile(*(np.asarray(x) for x in leaves))

    @staticmethod
    def _check_profile(radius, index, ratio):
        """Refuse a nonpositive radius, a small index or a bad axis ratio."""
        if not np.all(radius > 0):
            raise ValueError("half_light_radius_arcsec must be positive")
        if not np.all(index >= _SERSIC_MIN_INDEX):
            raise ValueError(
                f"sersic_index must be at least {_SERSIC_MIN_INDEX}, where the "
                "b_n expansion holds"
            )
        if not np.all((ratio > 0) & (ratio <= 1)):
            raise ValueError("axis_ratio must lie in (0, 1]")

    @property
    def capacity(self) -> int:
        """Static number of slots ``G``, including the padded tail."""
        return int(self.valid.shape[0])

    @classmethod
    def from_galaxies(
        cls,
        *,
        east_arcsec,
        north_arcsec,
        half_light_radius_arcsec,
        spectra,
        sersic_index=1.0,
        axis_ratio=1.0,
        position_angle_deg=0.0,
        pm_east_mas_per_yr=None,
        pm_north_mas_per_yr=None,
        parallax_mas=None,
        capacity=None,
    ):
        """Stack galaxies, padding to a capacity with masked slots.

        Args:
            east_arcsec: East offsets of the centres at the scene epoch [arcsec],
                length ``n``.
            north_arcsec: North offsets of the centres [arcsec], length ``n``.
            half_light_radius_arcsec: Effective radii along the major axis
                [arcsec], scalar or length ``n``.
            spectra: ``n`` apparent total spectra of one class on one knot grid.
            sersic_index: Sersic indices, scalar or length ``n``; default 1.
            axis_ratio: Minor over major axis, scalar or length ``n``; default 1.
            position_angle_deg: Major-axis position angle north through east
                [deg], scalar or length ``n``; default 0.
            pm_east_mas_per_yr: Absolute proper motion east [mas/yr]; None is zero.
            pm_north_mas_per_yr: Absolute proper motion north [mas/yr]; None is
                zero.
            parallax_mas: Absolute parallax [mas]; None is zero.
            capacity: Number of slots ``G`` at least ``n``; None uses ``n``.
                Padded slots are invalid, carry no light and hold a round
                unit-radius exponential profile so that no value is singular.

        Returns:
            The stacked galaxies.
        """
        spectra = tuple(spectra)
        n = len(spectra)
        if n == 0:
            raise ValueError("give at least one spectrum")
        size = n if capacity is None else int(capacity)
        if size < n:
            raise ValueError(f"capacity {size} is below the {n} galaxies given")
        column = partial(_column, n=n, size=size)

        def shape_column(values, pad):
            return column(values) + jnp.where(jnp.arange(size) < n, 0.0, pad)

        return cls(
            east_arcsec=column(east_arcsec),
            north_arcsec=column(north_arcsec),
            pm_east_mas_per_yr=column(pm_east_mas_per_yr),
            pm_north_mas_per_yr=column(pm_north_mas_per_yr),
            parallax_mas=column(parallax_mas),
            half_light_radius_arcsec=shape_column(half_light_radius_arcsec, 1.0),
            sersic_index=shape_column(sersic_index, 1.0),
            axis_ratio=shape_column(axis_ratio, 1.0),
            position_angle_deg=column(position_angle_deg),
            spectrum=_stack_spectra(spectra, size),
            valid=jnp.arange(size) < n,
        )

    def node_flux_density(self, quadrature, resolution, time_d, *, dist_pc) -> Array:
        """Node-effective total photon flux density, zero where invalid.

        Args:
            quadrature: Band rule from ``optixstuff.spectral.Quadrature.build``.
            resolution: ``optixstuff.spectral.Resolution`` built with the
                scene's tables.
            time_d: Observation times, days from the scene epoch, shape ``(T,)``.
            dist_pc: Observer distance [pc], ignored by an apparent spectrum.

        Returns:
            Total flux with each galaxy's ``flux_scale`` [ph s^-1 m^-2 nm^-1],
            shape ``(W, Q, G, T)``.
        """
        return _node_values(
            self.spectrum, self.valid, quadrature, resolution, time_d, dist_pc
        )

    def surface_density(
        self, east_arcsec, north_arcsec, centre_east_arcsec, centre_north_arcsec
    ) -> Array:
        """Unit-flux Sersic profile of every galaxy at sky points [sr^-1].

        The values integrate to one over the sky plane (in steradians); the
        galaxy's photon flux density times it is the photon radiance.
        Padded slots read zero.

        Args:
            east_arcsec: Sky points east of the host star [arcsec], any shape.
            north_arcsec: Sky points north of the host star [arcsec], broadcast
                with ``east_arcsec``.
            centre_east_arcsec: Centres east of the host star [arcsec], ``(G,)``.
            centre_north_arcsec: Centres north of the host star [arcsec], ``(G,)``.

        Returns:
            Profiles [sr^-1], shape ``(G,)`` followed by the broadcast sky shape.
        """
        east = jnp.asarray(east_arcsec)
        north = jnp.asarray(north_arcsec)
        sky = jnp.broadcast_shapes(east.shape, north.shape)

        def lift(x):
            return jnp.reshape(x, x.shape + (1,) * len(sky))

        dtype = jnp.result_type(east, north, self.half_light_radius_arcsec)
        d_east = east - lift(jnp.asarray(centre_east_arcsec, dtype))
        d_north = north - lift(jnp.asarray(centre_north_arcsec, dtype))
        angle = jnp.deg2rad(lift(self.position_angle_deg))
        major = d_east * jnp.sin(angle) + d_north * jnp.cos(angle)
        minor = -d_east * jnp.cos(angle) + d_north * jnp.sin(angle)
        radius = lift(self.half_light_radius_arcsec)
        ratio = lift(self.axis_ratio)
        # The elliptical radius over R_e; the floor keeps the gradient finite
        # at a centre pixel, where r^(1/n) has an infinite slope for n > 1.
        r2 = (major**2 + (minor / ratio) ** 2) / radius**2
        x = jnp.sqrt(jnp.maximum(r2, jnp.finfo(r2.dtype).tiny))
        density = _sersic(x, lift(self.sersic_index), radius, ratio) / arcsec2rad**2
        return jnp.where(lift(self.valid), density, 0.0)

    def light_on_lattice(
        self, flux, centers_arcsec, lattice, cells, pointing, magnification=None
    ) -> Array:
        """Put the light of the galaxies on the points of a lattice.

        A profile is read once in the middle of each cell, as a disk is. Its core is
        too steep for that: inside an ellipse of about four cells the cells hold a
        smooth bowl with the value and the slope of the profile at the edge, and what
        the profile has above the bowl is integrated on rings and put where it is. With
        cells of 0.125 lambda/D the image is right to 1e-4 of its peak, for an index of
        1 to 4, an axis ratio of 0.2 to 1 and a radius of 0.25 lambda/D or more. The
        total is not forced: light beyond the cells is left out, and nothing stands in
        for it.

        Args:
            flux: Photons/s/m^2/nm of each galaxy at each wavelength, shape (G, Q).
            centers_arcsec: Centers (east, north) of the star, shape (G, 2).
            lattice: Points of the optic, in arcsec from the optical axis.
            cells: Cells on the axes of the points, all inside the room of the lattice.
            pointing: Where the star lands, and the roll at this instant.
            magnification: As in ``AbstractDisk.light_on_lattice``.

        Returns:
            Photons/s/m^2/nm on each point, shape (Q, *lattice.grid.shape).
        """
        size = 1.0 if magnification is None else magnification
        x, y = (axis / size for axis in cells.coordinates())
        if pointing.offset_xy_arcsec is not None:
            aim = pointing.offset_xy_arcsec
            x, y = x - aim[0], y - aim[1]
        east, north = SkyOrientation(pointing.roll_deg).detector_to_sky(x, y)
        area = cells.pixel_area / size**2
        # Nodes in the fourth root of the radius: there a cusp is close to a polynomial.
        nodes, weights = leggauss(_CORE_RINGS)
        nodes, weights = (nodes + 1) / 2, weights / 2
        turn = 2 * np.pi * (np.arange(_CORE_ANGLES) + 0.5) / _CORE_ANGLES

        def add(total, galaxy):
            """Add one galaxy."""
            shape, (center_east, center_north), light, valid = galaxy
            radius, index, ratio, angle_deg = shape
            along = jnp.sin(jnp.deg2rad(angle_deg)), jnp.cos(jnp.deg2rad(angle_deg))
            d_east, d_north = east - center_east, north - center_north
            major = d_east * along[0] + d_north * along[1]
            minor = -d_east * along[1] + d_north * along[0]
            squared = (major**2 + (minor / ratio) ** 2) / radius**2

            edge = _CORE_CELLS * jnp.sqrt(area / ratio) / radius
            at_edge = _sersic(edge, index, radius, ratio)
            slope = -sersic_b(index) / index * edge ** (1 / index) / (2 * edge**2)

            def bowl(square):
                return at_edge * (1 + slope * (square - edge**2))

            outside = squared > edge**2
            far = jnp.sqrt(jnp.where(outside, squared, edge**2))
            density = _sersic(far, index, radius, ratio)
            density = jnp.where(outside, density, bowl(squared))
            onto = lattice.deposit_cells(density * area, cells)

            ring = edge * nodes**4
            above = _sersic(ring, index, radius, ratio) - bowl(ring**2)
            above = above * weights * 4 * edge * nodes**3 * ring * radius**2 * ratio
            above = above * 2 * np.pi / _CORE_ANGLES
            u = radius * ring[:, None] * jnp.cos(turn)
            v = radius * ratio * ring[:, None] * jnp.sin(turn)
            places = pointing.detector_offsets_arcsec(
                center_east + u * along[0] - v * along[1],
                center_north + u * along[1] + v * along[0],
                parity=-1,
            )
            places = size * jnp.stack([jnp.ravel(place) for place in places], axis=-1)
            core, _ = lattice.deposit(jnp.repeat(above, _CORE_ANGLES), places)
            onto = jnp.where(valid, onto + core, 0.0)
            return total + light[:, None, None] * onto, None

        shapes = (
            self.half_light_radius_arcsec,
            self.sersic_index,
            self.axis_ratio,
            self.position_angle_deg,
        )
        dark = jnp.zeros((jnp.shape(flux)[1], *lattice.grid.shape))
        galaxies = shapes, jnp.asarray(centers_arcsec), jnp.asarray(flux), self.valid
        return jax.lax.scan(jax.checkpoint(add), dark, galaxies)[0]

    def footprint_fraction(
        self, east_grid, north_grid, centre_east_arcsec, centre_north_arcsec
    ) -> Array:
        """Analytic fraction of each galaxy's flux inside a pixel grid's footprint.

        ``east_grid`` and ``north_grid`` are the sky coordinates of the pixel
        centres of a grid (shape ``(ny, nx)``), which are linear in the pixel
        index; the footprint is the box of the pixel edges. For each of 128
        equally spaced angles in the galaxy's own elliptical frame, the ray from
        the centre crosses the box between two elliptical radii, and the flux
        in that interval is a difference of regularised incomplete gamma
        functions ``P(2n, b_n x^(1/n))``. The mean over angles is the enclosed
        fraction: exactly one for a galaxy well inside, below one for a galaxy
        cut by the edge. The angular rule is a midpoint rule; its error is
        confined to galaxies cut by the edge and is under 1e-3 of the flux.

        Args:
            east_grid: East coordinates of the pixel centres [arcsec], ``(ny, nx)``.
            north_grid: North coordinates of the pixel centres [arcsec], ``(ny, nx)``.
            centre_east_arcsec: Centres east of the host star [arcsec], ``(G,)``.
            centre_north_arcsec: Centres north of the host star [arcsec], ``(G,)``.

        Returns:
            Enclosed fractions in [0, 1], shape ``(G,)``; padded slots are zero.
        """
        ny, nx = east_grid.shape
        origin = jnp.stack([east_grid[0, 0], north_grid[0, 0]])
        step_x = jnp.stack([east_grid[0, 1] - origin[0], north_grid[0, 1] - origin[1]])
        step_y = jnp.stack([east_grid[1, 0] - origin[0], north_grid[1, 0] - origin[1]])
        inverse = jnp.linalg.inv(jnp.stack([step_x, step_y], axis=1))
        angle = jnp.deg2rad(self.position_angle_deg)
        major = jnp.stack([jnp.sin(angle), jnp.cos(angle)], axis=-1)  # (G, 2)
        minor = jnp.stack([-jnp.cos(angle), jnp.sin(angle)], axis=-1)
        phi = (jnp.arange(128) + 0.5) * (2 * jnp.pi / 128)
        # Sky displacement per unit elliptical radius, (G, 128, 2), in pixels.
        direction = (
            self.half_light_radius_arcsec[:, None, None]
            * (
                jnp.cos(phi)[None, :, None] * major[:, None, :]
                + self.axis_ratio[:, None, None]
                * jnp.sin(phi)[None, :, None]
                * minor[:, None, :]
            )
        ) @ inverse.T
        start = (
            jnp.stack([centre_east_arcsec, centre_north_arcsec], axis=-1) - origin
        ) @ inverse.T  # (G, 2) pixel coordinates of the centre
        low = jnp.asarray([-0.5, -0.5], start.dtype)
        high = jnp.asarray([nx - 0.5, ny - 0.5], start.dtype)
        big = jnp.asarray(1e30, start.dtype)
        moving = direction != 0
        safe = jnp.where(moving, direction, 1.0)
        t_low = jnp.clip((low - start[:, None, :]) / safe, -big, big)
        t_high = jnp.clip((high - start[:, None, :]) / safe, -big, big)
        inside = (start[:, None, :] >= low) & (start[:, None, :] <= high)
        near = jnp.where(
            moving, jnp.minimum(t_low, t_high), jnp.where(inside, -big, big)
        )
        far = jnp.where(
            moving, jnp.maximum(t_low, t_high), jnp.where(inside, big, -big)
        )
        x_in = jnp.maximum(jnp.max(near, axis=-1), 0.0)
        x_out = jnp.min(far, axis=-1)
        index = self.sersic_index[:, None]
        b = sersic_b(index)

        def enclosed(x):
            # P(2n, b x^(1/n)), with the zero radius kept off the infinite
            # slope of x^(1/n) so that the gradient stays finite.
            positive = x > 0
            value = jax.scipy.special.gammainc(
                2 * index, b * jnp.where(positive, x, 1.0) ** (1.0 / index)
            )
            return jnp.where(positive, value, 0.0)

        along = jnp.where(x_out > x_in, enclosed(x_out) - enclosed(x_in), 0.0)
        return jnp.where(self.valid, jnp.mean(along, axis=-1), 0.0)
