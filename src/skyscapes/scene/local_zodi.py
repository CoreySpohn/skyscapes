"""Local (solar-system) zodiacal photon radiance, with physics delegated to zodi."""

from __future__ import annotations

from abc import abstractmethod
from typing import Literal, final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import zodi
from hwoutils.constants import MJD_ZERO_JD, um2nm
from hwoutils.conversions import (
    ab_mag_per_arcsec2_to_w_per_nm_per_m2_per_sr,
    um_to_nm,
    w_per_nm_per_m2_to_photons_per_nm_per_m2,
)
from hwoutils.interpolation import interp_linear
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import like
from jax import Array
from optixstuff.spectral import Knots, as_knots, digest_knots
from orbix.observatory import ecliptic_pointing
from orbix.system import SkyFrame
from zodi.tables import TABLE19_WAVELENGTH_UM

from .._dtype import _working_dtype
from .._flux_scale import check_flux_scale
from .._tables import check_held, read_table


class AbstractLocalZodi(eqx.Module):
    """Local background radiance in ph s^-1 m^-2 nm^-1 sr^-1.

    The model is given where and when the scene is seen, the scene's
    :class:`~orbix.system.SkyFrame` and the time in days from its epoch, and
    derives whatever it needs from them. Every implementation preserves the
    wavelength array's shape.

    ``flux_scale`` is a dimensionless factor, default one, on the local zodi
    alone: it does not scale the star, the planets or the disk. The instrument's
    own ``flux_scale`` also multiplies this light.

    Attributes:
        flux_scale: Dimensionless factor on the local zodi alone, default one.
            It is checked finite, not positive.
    """

    @abstractmethod
    def spectral_breaks_nm(self) -> np.ndarray:
        """Return the model's spectral breakpoints in nm as a host array.

        Returns:
            Breakpoint wavelengths [nm], a NumPy array on the host.
        """

    flux_scale: eqx.AbstractVar[Array]

    def __check_init__(self):
        """Require a finite ``flux_scale``."""
        check_flux_scale(self.flux_scale)

    def photon_radiance(
        self, wavelength_nm: Array, sky_frame: SkyFrame, time_d: Array
    ) -> Array:
        """Photon radiance at wavelengths in nm, times ``flux_scale``.

        No integration is done. ``flux_scale`` is applied here, once; a concrete
        model implements :meth:`_photon_radiance` and never sees it.

        Args:
            wavelength_nm: Wavelengths [nm].
            sky_frame: The scene's sky frame: position, distance and epoch. A
                model that depends on the sightline raises a ``ValueError``
                when the frame has no position (an unplaced scene).
            time_d: Observation time, days from ``sky_frame.epoch``.

        Returns:
            Photon radiance [ph s^-1 m^-2 nm^-1 sr^-1], with the shape of
            ``wavelength_nm``.
        """
        return self.flux_scale * self._photon_radiance(wavelength_nm, sky_frame, time_d)

    @abstractmethod
    def _photon_radiance(
        self, wavelength_nm: Array, sky_frame: SkyFrame, time_d: Array
    ) -> Array:
        """Unscaled photon radiance; the hook a concrete model implements."""

    def node_radiance(
        self, quadrature, resolution, sky_frame: SkyFrame, time_d: Array
    ) -> Array:
        """Node-effective photon radiance on a band rule's nodes, with ``flux_scale``.

        The default samples the nodes. The sum is not exact. It converges fast
        where the radiance is smooth between the edges of the rule, which holds
        for ``AYOZodi`` and ``LeinertZodi`` when they are declared to
        ``Quadrature.build``, so that the knots of Table 19 are piece edges. A
        rule that was not told of them is less accurate, by less than one
        percent for two nodes per piece.

        Args:
            quadrature: Band rule from ``optixstuff.spectral.Quadrature.build``.
            resolution: ``optixstuff.spectral.Resolution`` built for the rule;
                only a tabulated model reads it.
            sky_frame: The scene's sky frame.
            time_d: Observation time, scalar days from ``sky_frame.epoch``.

        Returns:
            Photon radiance [ph s^-1 m^-2 nm^-1 sr^-1], shape ``(W, Q)``.
        """
        return self.photon_radiance(quadrature.nodes_nm, sky_frame, time_d)


@final
class AYOZodi(AbstractLocalZodi):
    """Fixed 23 AB mag/arcsec^2 at 550 nm with Table 19 spectral color.

    The default is the local zodi of Stark et al. (2014), 23 in V. It is close to the
    median over nearby target stars on good days. The ecliptic at 90 degrees from the
    Sun is 22, which some exposure-time comparisons take: pass it by hand for those.

    The sky frame and time are accepted and ignored. The reference magnitude
    parameter sets the fixed apparent brightness; zodi owns the color model.

    Attributes:
        surface_brightness_mag_arcsec2: Apparent surface brightness at the
            reference wavelength [AB mag arcsec^-2].
        reference_wavelength_nm: Wavelength at which the brightness applies [nm].
        flux_scale: Dimensionless factor on the local zodi alone, default one.
    """

    surface_brightness_mag_arcsec2: Array = eqx.field(
        default=23.0, converter=as_float_leaf
    )
    reference_wavelength_nm: Array = eqx.field(default=550.0, converter=as_float_leaf)
    flux_scale: Array = eqx.field(default=1.0, converter=as_float_leaf, kw_only=True)

    def spectral_breaks_nm(self) -> np.ndarray:
        """Table 19 color breakpoints [nm]; the spectrum is piecewise in them.

        Returns:
            Breakpoint wavelengths [nm], a NumPy array on the host.
        """
        return um_to_nm(TABLE19_WAVELENGTH_UM)

    def _photon_radiance(
        self, wavelength_nm: Array, sky_frame: SkyFrame, time_d: Array
    ) -> Array:
        """Photon radiance per sr; the sightline is ignored, wavelength-shaped."""
        wave = jnp.asarray(wavelength_nm)
        mag = zodi.ayo_default_ab_mag(
            wave,
            mag_v=like(self.surface_brightness_mag_arcsec2, wave),
            reference_wavelength_nm=like(self.reference_wavelength_nm, wave),
        )
        radiance_w = ab_mag_per_arcsec2_to_w_per_nm_per_m2_per_sr(mag, wave)
        return w_per_nm_per_m2_to_photons_per_nm_per_m2(radiance_w, wave)


@final
class LeinertZodi(AbstractLocalZodi):
    """Sightline-dependent Leinert radiance anchored on absolute Table 19.

    The ecliptic latitude and the helioecliptic longitude (target minus Sun)
    follow from the frame's position and the time through
    :func:`orbix.observatory.ecliptic_pointing`. The absolute scale comes from
    ``zodi.specific_intensity`` with ``anchor='table19'``; there is no
    adjustable reference magnitude. At (longitude=90, latitude=0) the V-band
    brightness is approximately 22 AB mag/arcsec^2; AYO's rounded 22-mag
    normalization differs slightly from the absolute table value.

    The brightness depends on where the Sun is, so the scene needs a date: an
    ``epoch``, or absolute Julian dates as ``time_d`` when the epoch is left at day
    zero. A date before 1858 is refused as a missing one.

    Attributes:
        flux_scale: Dimensionless factor on the local zodi alone, default one.
    """

    flux_scale: Array = eqx.field(default=1.0, converter=as_float_leaf, kw_only=True)

    def spectral_breaks_nm(self) -> np.ndarray:
        """Table 19 color breakpoints [nm]; the spectrum is piecewise in them.

        Returns:
            Breakpoint wavelengths [nm], a NumPy array on the host.
        """
        return um_to_nm(TABLE19_WAVELENGTH_UM)

    def _photon_radiance(
        self, wavelength_nm: Array, sky_frame: SkyFrame, time_d: Array
    ) -> Array:
        """Photon radiance per sr, converted from zodi's per-micron output."""
        if sky_frame.ra_deg is None:
            raise ValueError(
                "LeinertZodi depends on the sightline, but the scene has no sky "
                "position; build it with Scene.from_classical(..., ra_deg=, "
                "dec_deg=) or use a sightline-independent model such as AYOZodi"
            )
        epoch = sky_frame.epoch
        first_d = float(epoch.days(jd=MJD_ZERO_JD))
        if first_d > 0:  # the epoch is no date, so the time has to be one
            time_d = jnp.asarray(time_d)
            time_d = eqx.error_if(
                time_d,
                jnp.any(time_d < first_d),
                "LeinertZodi depends on where the Sun is, but the scene has no date; "
                "build it with Scene.from_classical(..., epoch=Epoch(jd)) or use a "
                "model without a date such as AYOZodi",
            )
        latitude_deg, longitude_deg = ecliptic_pointing(
            sky_frame.ra_deg, sky_frame.dec_deg, epoch, time_d
        )
        return (
            zodi.specific_intensity(
                longitude_deg,
                latitude_deg,
                jnp.asarray(wavelength_nm),
                photon_units=True,
                anchor="table19",
            )
            / um2nm
        )


@final
class PrecomputedZodi(AbstractLocalZodi):
    """Tabulated photon radiance supplied in per-steradian units.

    ``held`` says what the numbers are. ``"linear"``: points of a curve, one at
    each wavelength, with a straight line between two of them. ``"bins"``: each
    is the mean over wavelength of the photon radiance over one bin, in the unit
    of the table, and the wavelengths are the edges, one more than the numbers.

    The sky frame and time are accepted and ignored. Values outside the
    supplied wavelength support are NaN.

    The table is an ``optixstuff.spectral.SpectralTable``: its wavelengths are
    a static ``Knots``, and :meth:`node_radiance` reduces the table on a band
    rule with the operator a ``Resolution`` holds for it.

    Attributes:
        knots: Wavelengths of the table [nm], increasing, static: the points, or
            the edges of the bins.
        radiance_phot_per_s_m2_nm_sr: Photon radiance at the points or in the
            bins [ph s^-1 m^-2 nm^-1 sr^-1].
        flux_scale: Dimensionless factor on the local zodi alone.
        held: ``"linear"`` or ``"bins"``, static.
    """

    knots: Knots = eqx.field(static=True, converter=as_knots)
    radiance_phot_per_s_m2_nm_sr: Array = eqx.field(converter=as_float_leaf)
    flux_scale: Array = eqx.field(converter=as_float_leaf)
    held: str = eqx.field(static=True)

    def __init__(
        self,
        wavelengths_nm: Array,
        radiance_phot_per_s_m2_nm_sr: Array,
        flux_scale: Array | float = 1.0,
        *,
        held: Literal["linear", "bins"] | None = None,
    ):
        """Store a photon radiance table in ph s^-1 m^-2 nm^-1 sr^-1.

        Args:
            wavelengths_nm: Wavelengths of the table [nm], increasing: a
                ``Knots`` or a concrete host array, kept in float64. The points,
                or the edges of the bins.
            radiance_phot_per_s_m2_nm_sr: Photon radiance at the points or in
                the bins [ph s^-1 m^-2 nm^-1 sr^-1], 1D.
            flux_scale: Dimensionless factor on the local zodi alone, default one.
            held: ``"linear"`` or ``"bins"``. It must be given.
        """
        self.flux_scale = flux_scale
        self.knots = wavelengths_nm
        self.radiance_phot_per_s_m2_nm_sr = radiance_phot_per_s_m2_nm_sr
        check_held(
            held,
            len(self.knots),
            self.radiance_phot_per_s_m2_nm_sr.shape[-1],
            "PrecomputedZodi",
        )
        self.held = held

    @property
    def knot_digest(self) -> str:
        """Digest of the static knots and ``held``."""
        return digest_knots(self.knots, self.held)

    @property
    def spectral_degree(self) -> int:
        """Polynomial degree between knots: 1 points, 0 bins."""
        return 1 if self.held == "linear" else 0

    @property
    def wavelengths_nm(self) -> np.ndarray:
        """The table wavelengths [nm], float64 host data (read-only)."""
        return self.knots.nm

    def spectral_breaks_nm(self) -> np.ndarray:
        """Return the tabulated radiance wavelengths in nm on the host.

        Returns:
            The table wavelengths [nm], a NumPy array of shape ``(N,)``.
        """
        return self.knots.nm

    def _photon_radiance(
        self, wavelength_nm: Array, sky_frame: SkyFrame, time_d: Array
    ) -> Array:
        """Photon radiance per sr; the sightline is ignored, wavelength-shaped."""
        radiance = self.radiance_phot_per_s_m2_nm_sr
        dtype = _working_dtype(wavelength_nm, radiance, self.flux_scale)
        wave = jnp.asarray(wavelength_nm, dtype=dtype)
        return read_table(
            self.held, self.knots.array(dtype), radiance, wave, points=_points
        )

    def spectral_interpolant(self):
        """Return the read of a radiance table on the knots.

        Returns:
            A function ``f(values, wavelength_nm)``, linear in values of one
            entry per knot; the entry at the last edge of a bin table is not read.
        """
        knots = self.spectral_breaks_nm()
        held = self.held

        def interpolant(values, wavelength_nm):
            dtype = _working_dtype(wavelength_nm, values)
            return read_table(
                held,
                jnp.asarray(knots, dtype=dtype),
                jnp.asarray(values, dtype=dtype),
                jnp.asarray(wavelength_nm, dtype=dtype),
                points=_clamped_points,
            )

        return interpolant

    def node_radiance(
        self, quadrature, resolution, sky_frame: SkyFrame, time_d: Array
    ) -> Array:
        """Node-effective radiance from this table's operator, times ``flux_scale``.

        Args:
            quadrature: Band rule from ``optixstuff.spectral.Quadrature.build``.
            resolution: ``optixstuff.spectral.Resolution`` holding a rule for
                this table on ``quadrature``.
            sky_frame: The scene's sky frame; ignored.
            time_d: Observation time, days from ``sky_frame.epoch``; ignored.

        Returns:
            Photon radiance [ph s^-1 m^-2 nm^-1 sr^-1], shape ``(W, Q)``.
        """
        rule = resolution.rule(quadrature, self)
        if rule.kind == "table":
            table = self.radiance_phot_per_s_m2_nm_sr
            if self.held == "bins":
                # The operator takes one value per knot and never reads the last.
                table = jnp.concatenate((table, table[-1:]))
            values = rule.apply(table)
        else:
            points = quadrature.nodes_nm if rule.kind == "identity" else rule.fine_nm
            values = rule.apply(self._photon_radiance(points, sky_frame, time_d))
        return self.flux_scale * values


def _points(wavelength_nm, knots, radiance):
    """Straight lines between the points of a radiance table, NaN outside."""
    outside = jnp.asarray(jnp.nan, dtype=wavelength_nm.dtype)
    return interp_linear(wavelength_nm, knots, radiance, left=outside, right=outside)


def _clamped_points(wavelength_nm, knots, radiance):
    """Straight lines between the points, the end values outside."""
    return interp_linear(wavelength_nm, knots, radiance)
