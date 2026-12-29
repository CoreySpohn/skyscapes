"""ParametricDisk: a scattered-light disk composed of typed components.

The radiance integrand is ``level Sigma(x, y) Z(z; r) s(lambda) Phi(mu) / d^2``
along each line of sight: a surface density, a unit-integral vertical law, a
relative spectrum and a phase function anchored at 90 degrees, under a typed
amplitude. Units: Phi is dimensionless with ``Phi(90 deg) = 1`` and ``s`` is one
at its reference wavelength, so ``level Sigma s`` is the differential
scattering optical depth at 90 degrees per steradian [sr^-1]: the level carries
the sr^-1, Sigma is dimensionless and Z is in AU^-1. The 1 / (4 pi) that a
sphere-normalized phase carries sits in the level: a conversion to dust mass
must not drop it.

Compose the components directly for a new model. Two builders stay as the
documented routes for named parametrizations: :func:`from_augereau`, because the
Augereau et al. (1999) law is the literature convention for scattered-light disk
fits (it holds the algebra that turns its parameters into a two-power surface
density and a vertical law), and :func:`from_exovista`, which ingests an ExoVista
disk component. Their density levels take the ``"parametric-disk"`` profile id.

References:
    - Augereau, J.-C., Lagrange, A.-M., Mouillet, D., Papaloizou, J. C. B.,
      & Grorod, P. A. 1999, A&A, 348, 557.
    - Stark, C. C. 2022, AJ, 163, 105.
"""

import math
from dataclasses import replace
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import pc2AU
from hwoutils.conversions import arcsec_to_au
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.precision import like
from jax.tree_util import GetAttrKey
from jaxtyping import Array
from optixstuff.spectral import Band, spectral_breaks
from zodi import AbstractDustAmplitude, DensityDust, SurfaceBrightnessDust

from ._los import (
    DiskFrameSample,
    _sincos_deg,
    los_integrate_scattered,
    nodes_that_serve,
)
from ._phase import henyey_greenstein
from .amplitude import (
    as_leaf_amplitude,
    calibration_band,
    check_amplitude,
    density_level,
)
from .base import AbstractDisk
from .phase import (
    AbstractPhaseFunction,
    AnchoredHenyeyGreensteinPhase,
    ChromaticAnchoredHenyeyGreensteinPhase,
)
from .spectrum import (
    AbstractScatteringSpectrum,
    HenyeyGreensteinAlbedoSpectrum,
    TabulatedScatteringSpectrum,
)
from .surface_density import (
    AbstractSurfaceDensity,
    ExovistaRadialProfile,
    TwoPowerLawRadialProfile,
    cylindrical_radius,
)
from .vertical import (
    AbstractVerticalProfile,
    GaussianVerticalProfile,
    PowerExponentialVerticalProfile,
)

# Azimuths of the face-on calibration mean: the trapezoid rule on N equally
# spaced azimuths is exact for azimuthal harmonics of order below N.
_CALIBRATION_AZIMUTHS = 8


class ParametricDisk(AbstractDisk):
    """Scattered-light disk composed of a surface density, vertical law and phase.

    The scene owns the orientation: every read takes ``inclination_deg`` and
    ``position_angle_deg``. The line-of-sight integrator covers the cylinder of
    ``surface_density.outer_radius_AU`` with the vertical law's conservative
    height bound, and computes the geometry and density once per sky point;
    wavelength enters only through the phase and the spectrum.

    Units and calibration. ``level Sigma s(lambda)`` is the differential
    scattering optical depth at 90 degrees per steradian [sr^-1], the unit
    behind the profile id ``"parametric-disk"``: Phi is dimensionless with
    ``Phi(90 deg) = 1`` (the sr^-1 a sphere-normalized phase carries is in the
    level, so a dust-mass conversion must keep its 4 pi), ``s`` is one at its
    reference wavelength, Sigma is dimensionless and
    Z carries AU^-1. A ``DensityDust`` level is that multiplier directly. A
    ``SurfaceBrightnessDust`` level is calibrated on the face-on azimuthal mean
    of the disk at the reference radius (eight azimuths, exact for azimuthal
    structure below order eight), so a dipole does not move it; over a
    calibration band the observable is the band mean of the stellar photon
    flux times the disk response, integrated on cells between the response's
    and a tabulated star's knots. A direct read against a node star is refused;
    a scene route calibrates once against the scene's own star
    (``calibrated_against``) and renders with that density level. The amplitude is
    required; a fit freezes its level.

    Attributes:
        surface_density: Sigma(x, y) in the disk plane, with its outer radius.
        vertical: Unit-integral vertical law with conservative height bounds.
        phase: Phase function anchored at 90 degrees.
        amplitude: Typed density or calibrated surface-brightness amplitude.
        spectrum: Relative scattering spectrum, one at its reference
            wavelength; ``None`` is gray.
        n_los_nodes: Static number of Gauss-Legendre nodes per line of sight.
            ``None`` chooses it when the disk is built, 64 to 512, from the widths of
            its surface density: rings are then right to a few 1e-3 of their peak at
            every tilt. The number stays when a value of the finished disk is changed,
            so a fit that may narrow the ring, and a disk built from traced values,
            state the number: about 2.5 ln(outer / inner radius) times the steeper
            slope of the narrowest ring, at least 64. Slopes of 20 between 0.5 and 12
            AU are wrong by 0.2 at 64 nodes and by 0.003 at 192. Float64 images
            converge to about 1e-7 of their peak, the vertical tail the window drops
            (``TAIL_TOLERANCE``).
        flux_scale: Dimensionless factor on the radiance, default one; exactly
            degenerate with ``amplitude.level``.
        zero_point_jy: Calibration zero point [Jy]. Required for Vega bands
            other than V at 550 nm. Static.
        calibration_band: Optional ``optixstuff.spectral.Band`` the calibration
            averages over, centred on the passband's center. ``None`` uses a
            506 to 594 nm top hat for Johnson V. Static.
        profile_id: Class-level identifier, ``"parametric-disk"``.
    """

    surface_density: AbstractSurfaceDensity
    vertical: AbstractVerticalProfile
    phase: AbstractPhaseFunction
    amplitude: AbstractDustAmplitude = eqx.field(converter=as_leaf_amplitude)
    spectrum: AbstractScatteringSpectrum | None = eqx.field(default=None, kw_only=True)
    n_los_nodes: int | None = eqx.field(static=True, default=None, kw_only=True)
    flux_scale: Array = eqx.field(default=1.0, converter=as_float_leaf, kw_only=True)
    zero_point_jy: float | None = eqx.field(static=True, default=None, kw_only=True)
    calibration_band: Band | None = eqx.field(static=True, default=None, kw_only=True)

    profile_id: ClassVar[str] = "parametric-disk"

    def __post_init__(self):
        """Choose the number of nodes where none is given."""
        if self.n_los_nodes is None:
            self.n_los_nodes = nodes_that_serve(self.surface_density, self.vertical)

    def __check_init__(self):
        """Validate the node count and the amplitude."""
        if self.n_los_nodes < 1:
            raise ValueError("n_los_nodes must be positive")
        check_amplitude(self.amplitude, self)

    def spectral_breaks_nm(self) -> np.ndarray:
        """Union of the phase and spectrum wavelength knots [nm].

        Returns:
            1-D array of wavelength breaks [nm]; empty for a gray disk.
        """
        parts = (self.phase,) if self.spectrum is None else (self.phase, self.spectrum)
        return spectral_breaks(*parts)

    def calibration_bands(self) -> tuple:
        """Return the calibration band when the amplitude uses the bolometric rule.

        Returns:
            A one-element tuple of ``optixstuff.spectral.Band``, or an empty tuple.
        """
        if (
            isinstance(self.amplitude, SurfaceBrightnessDust)
            and self.amplitude.luminosity_rule == "bolometric"
        ):
            return (calibration_band(self.amplitude, self),)
        return ()

    def linear_coefficients(self) -> tuple:
        """Key paths of the coefficient block the image is affine in.

        With geometry, calibration, spectrum, phase and scales fixed the image
        is ``b + A(w)`` in the surface density's linear coefficients ``w``.
        Under a surface-brightness amplitude the level is recalibrated from the
        density, so the disk returns none.

        Returns:
            Key paths prefixed by ``GetAttrKey("surface_density")``, in stable
            packing order; empty under a surface-brightness amplitude.
        """
        if not isinstance(self.amplitude, DensityDust):
            return ()
        prefix = (GetAttrKey("surface_density"),)
        return tuple(
            prefix + path for path in self.surface_density.linear_coefficients()
        )

    def calibrated_against(self, *, star, weight_star, dist_pc):
        """Fix a surface-brightness level as a density level against the full star.

        Args:
            star: Star the disk is rendered against (a node star); read for the
                bolometric luminosity rule.
            weight_star: The scene's own full star, whose photon spectrum
                weights a chromatic response over the calibration band.
            dist_pc: Distance of the system from the observer [pc].

        Returns:
            The disk with a ``DensityDust`` amplitude at the calibrated level;
            the disk itself under a density amplitude.
        """
        if not isinstance(self.amplitude, SurfaceBrightnessDust):
            return self
        level = density_level(
            self.amplitude, self, star=star, weight_star=weight_star, dist_pc=dist_pc
        )
        density = DensityDust(
            level=level,
            profile_id=self.profile_id,
            calibration_id=self.amplitude.calibration_id,
        )
        return replace(self, amplitude=density)

    def _scattered_integral(
        self,
        wavelength_nm,
        east_AU,
        north_AU,
        inclination_deg,
        position_angle_deg,
    ):
        """Unit-level integral times spectrum, shape ``wave.shape + sky_shape``."""
        wave = jnp.asarray(wavelength_nm)
        integral = self._gray_integral(
            wave, east_AU, north_AU, inclination_deg, position_angle_deg
        )
        if self.spectrum is None:
            return integral
        color = self.spectrum(wave)
        return integral * color.reshape(wave.shape + (1,) * (integral.ndim - wave.ndim))

    def _gray_integral(
        self, wave, east_AU, north_AU, inclination_deg, position_angle_deg
    ):
        """Unit-level integral of a disk without a spectrum of its own."""
        sky_shape = jnp.broadcast_shapes(jnp.shape(east_AU), jnp.shape(north_AU))
        phase_wave = wave.reshape(wave.shape + (1,) * (1 + len(sky_shape)))

        def integrand(sample: DiskFrameSample) -> Array:
            r_AU = cylindrical_radius(sample.x_AU, sample.y_AU)
            density = self.surface_density(sample.x_AU, sample.y_AU)
            density = density * self.vertical(sample.z_AU, r_AU)
            phase = self.phase(sample.scattering_cosine, sample, phase_wave)
            return density * phase / sample.distance_AU**2

        integral = los_integrate_scattered(
            integrand,
            inclination_deg=inclination_deg,
            position_angle_deg=position_angle_deg,
            east_AU=east_AU,
            north_AU=north_AU,
            outer_radius_AU=self.surface_density.outer_radius_AU,
            height_bound=self.vertical.height_bound,
            n_nodes=self.n_los_nodes,
            inner_radius_AU=self.surface_density.inner_radius_AU,
            split=not self.vertical.smooth,
        )
        return jnp.broadcast_to(integral, wave.shape + sky_shape)

    def _face_on_reference_integral(self, wavelength_nm, radius_AU):
        """Face-on azimuthal mean of the unit-level integral at one radius."""
        angles = 2.0 * np.pi * np.arange(_CALIBRATION_AZIMUTHS) / _CALIBRATION_AZIMUTHS
        east = radius_AU * like(np.cos(angles), radius_AU)
        north = radius_AU * like(np.sin(angles), radius_AU)
        zero = like(0.0, radius_AU)
        integral = self._scattered_integral(wavelength_nm, east, north, zero, zero)
        return jnp.mean(integral, axis=-1)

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
        """Photon radiance in photons/s/m^2/nm/sr from the composed disk.

        Calibration uses the star at epoch zero; rendering follows its photon
        spectrum at time_d.
        """
        east, north = jnp.broadcast_arrays(east_arcsec, north_arcsec)
        east_AU, north_AU = arcsec_to_au(east, dist_pc), arcsec_to_au(north, dist_pc)
        wave = jnp.asarray(
            wavelength_nm,
            dtype=jnp.result_type(jnp.asarray(wavelength_nm), self.flux_scale),
        )
        level = density_level(self.amplitude, self, star=star, dist_pc=dist_pc)
        integral = self._gray_integral(
            wave, east_AU, north_AU, inclination_deg, position_angle_deg
        )
        flux = self._scattered_flux(wave, time_d, star, dist_pc)
        flux = flux.reshape(wave.shape + (1,) * east.ndim)
        return level * (dist_pc * pc2AU) ** 2 * flux * integral

    def _scattered_flux(self, wave, time_d, star, dist_pc):
        """Return the star's flux times the spectrum of the dust, as one product."""
        if self.spectrum is None:
            return star.photon_flux_density(wave, time_d, dist_pc=dist_pc)
        return star.photon_flux_density_times(
            self.spectrum,
            wave,
            time_d,
            dist_pc=dist_pc,
            breaks_nm=self.spectrum.spectral_breaks_nm(),
        )

    def light_on_lattice(
        self, wavelength_nm, time_d, lattice, cells, pointing, **scene
    ) -> Array:
        """Put this disk's light on the points, with its spectrum taken up once.

        The rows of cells share the product of star and dust. See
        :meth:`AbstractDisk.light_on_lattice` for the arguments.
        """
        disk = self
        if self.spectrum is not None:
            star, dist_pc = scene["star"], scene["dist_pc"]
            disk = self.calibrated_against(star=star, weight_star=None, dist_pc=dist_pc)
            disk = replace(disk, spectrum=None)
            scene["star"] = star.tinted(
                self.spectrum,
                jnp.asarray(wavelength_nm),
                time_d,
                dist_pc=dist_pc,
                breaks_nm=self.spectrum.spectral_breaks_nm(),
            )
        return super(ParametricDisk, disk).light_on_lattice(
            wavelength_nm, time_d, lattice, cells, pointing, **scene
        )


def thin_disk_scattering_cosine_range(inclination_deg):
    """Range of scattering cosines a thin disk's midplane presents.

    A midplane point at azimuth ``phi`` from the line of nodes scatters at
    ``mu = sin(i) sin(phi)``, so ``mu`` spans ``[-|sin i|, |sin i|]``. The
    range the data measure depends on the mask and the signal, which
    inference computes.

    Args:
        inclination_deg: Disk inclination [deg]; zero is face-on.

    Returns:
        ``(lowest, highest)`` scattering cosines.
    """
    sin_i, _ = _sincos_deg(jnp.asarray(inclination_deg), jnp)
    reach = jnp.abs(sin_i)
    return -reach, reach


def _host(value, name):
    """A concrete host float64 array of a constructor input."""
    if not is_concrete(value):
        raise TypeError(f"{name} must be concrete: a constructor reads it on the host")
    return np.asarray(value, dtype=np.float64)


def _ported_amplitude(amplitude, factor):
    """Carry an amplitude across a change of unit profile.

    A density level is multiplied by the factor relating the two unit
    profiles and must already carry the ``"parametric-disk"`` profile id (the
    disk refuses any other); a surface-brightness level is a calibration of
    the image and is unchanged.
    """
    if isinstance(amplitude, DensityDust):
        return replace(amplitude, level=amplitude.level * factor)
    return amplitude


def from_augereau(
    *,
    sma_AU,
    alpha_in,
    alpha_out,
    ksi0_AU,
    gamma,
    beta,
    rmin_AU,
    rmax_AU,
    taper_width_AU,
    wavelengths_nm,
    g_HG_grid,
    Ag_grid,
    amplitude,
    reference_wavelength_nm,
    n_los_nodes=None,
    flux_scale=1.0,
    zero_point_jy=None,
    calibration_band=None,
) -> ParametricDisk:
    """Build the parametric disk of an Augereau et al. (1999) scattered-light model.

    The Augereau density ``(x^(-2 a_in) + x^(-2 a_out))^(-1/2)
    exp(-(|z| / h)^gamma)`` with ``x = r / sma`` and ``h = ksi0 x^beta``
    integrates over height to ``2 h Gamma(1 + 1/gamma)`` times the radial law,
    so the surface density is a two-power law with both slopes shifted by
    ``beta``; it has an interior peak only when the shifted slopes straddle
    zero. Its sphere-normalized Henyey-Greenstein phase with albedo-like
    ``Ag`` becomes the phase anchored at 90 degrees times the spectrum
    ``Ag(lambda) HG(0; g(lambda))``, kept between the knots: a gray ``g`` gives
    a gray anchored phase and ``Ag`` as the spectrum, a chromatic ``g`` gives
    the chromatic phase and the albedo spectrum. A density level is multiplied
    by ``Ag HG(0; g)`` at the reference wavelength, the vertical factor
    ``2 ksi0 Gamma(1 + 1/gamma)`` at ``sma`` and the peak value of the shifted
    law. The hard ``rmin``/``rmax`` edges become C2 ramps of
    ``taper_width_AU`` inside them.

    Args:
        sma_AU: Reference radius of the Augereau law [AU].
        alpha_in: Inner slope of the volume density (positive).
        alpha_out: Outer slope of the volume density (negative).
        ksi0_AU: Vertical e-folding height at ``sma_AU`` [AU].
        gamma: Vertical exponent (2 is Gaussian).
        beta: Flaring index.
        rmin_AU: Inner support end [AU].
        rmax_AU: Outer support end [AU].
        taper_width_AU: Width of the C2 support ramps [AU], positive.
        wavelengths_nm: Wavelength knots of ``g_HG_grid`` and ``Ag_grid`` [nm].
        g_HG_grid: Henyey-Greenstein asymmetry at each knot.
        Ag_grid: Albedo-like scaling at each knot.
        amplitude: ``DensityDust`` of profile ``"parametric-disk"`` or a
            ``SurfaceBrightnessDust``.
        reference_wavelength_nm: Wavelength at which the spectrum is one [nm].
        n_los_nodes: Gauss-Legendre nodes per line of sight; ``None`` chooses them
            as :class:`ParametricDisk` does.
        flux_scale: Dimensionless factor on the radiance, default one.
        zero_point_jy: Calibration zero point [Jy]. Required for Vega bands
            other than V at 550 nm.
        calibration_band: Optional calibration ``Band``.

    Returns:
        The equivalent ``ParametricDisk``.

    Raises:
        ValueError: If the shifted slopes give no interior peak.
    """
    sma, a_in, a_out, ksi0, gamma, beta = (
        float(_host(v, n))
        for v, n in (
            (sma_AU, "sma_AU"),
            (alpha_in, "alpha_in"),
            (alpha_out, "alpha_out"),
            (ksi0_AU, "ksi0_AU"),
            (gamma, "gamma"),
            (beta, "beta"),
        )
    )
    inner, outer = a_in + beta, a_out + beta
    if not inner > 0 > outer:
        raise ValueError(
            f"alpha_in + beta = {inner} and alpha_out + beta = {outer} do not "
            "straddle zero: the surface density has no interior peak"
        )
    log_peak = math.log(-inner / outer) / (2.0 * (inner - outer))
    peak_radius = sma * math.exp(log_peak)
    log_peak_value = -0.5 * np.logaddexp(
        -2.0 * inner * log_peak, -2.0 * outer * log_peak
    )
    vertical_factor = 2.0 * ksi0 * math.gamma(1.0 + 1.0 / gamma)

    g_grid = _host(g_HG_grid, "g_HG_grid")
    if np.all(g_grid == g_grid[0]):
        phase = AnchoredHenyeyGreensteinPhase(g=g_grid[:1])
        spectrum = TabulatedScatteringSpectrum(
            wavelengths_nm, Ag_grid, reference_wavelength_nm
        )
        forward = henyey_greenstein(0.0, float(g_grid[0]))
    else:
        phase = ChromaticAnchoredHenyeyGreensteinPhase(wavelengths_nm, g_HG_grid)
        spectrum = HenyeyGreensteinAlbedoSpectrum.from_phase(
            phase, Ag_grid, reference_wavelength_nm
        )
        forward = 1.0
    reference = jnp.asarray([reference_wavelength_nm])
    at_reference = spectrum._unnormalized(reference)[0] * forward
    factor = at_reference * vertical_factor * math.exp(log_peak_value)

    if gamma == 2.0:
        vertical = GaussianVerticalProfile(ksi0, beta, sma)
    else:
        vertical = PowerExponentialVerticalProfile(ksi0, beta, sma, gamma)
    surface_density = TwoPowerLawRadialProfile(
        peak_radius_AU=peak_radius,
        inner_slope=inner,
        outer_slope=outer,
        inner_radius_AU=rmin_AU,
        outer_radius_AU=rmax_AU,
        taper_width_AU=taper_width_AU,
    )
    return ParametricDisk(
        surface_density=surface_density,
        vertical=vertical,
        phase=phase,
        amplitude=_ported_amplitude(amplitude, factor),
        spectrum=spectrum,
        n_los_nodes=n_los_nodes,
        flux_scale=flux_scale,
        zero_point_jy=zero_point_jy,
        calibration_band=calibration_band,
    )


def from_exovista(
    *,
    r0_AU,
    dror,
    rinner_AU,
    hor,
    eta,
    g0,
    g1,
    g2,
    w0,
    w1,
    w2,
    rmin_AU,
    rmax_AU,
    taper_width_AU,
    wavelengths_nm,
    Ag_grid,
    amplitude,
    reference_wavelength_nm,
    n_los_nodes=None,
    flux_scale=1.0,
    zero_point_jy=None,
    calibration_band=None,
) -> ParametricDisk:
    """Build the parametric disk of one ExoVista disk component (Stark 2022).

    ExoVista's radial law becomes :class:`ExovistaRadialProfile`, one at
    ``r0``; its unit-integral Gaussian of standard deviation ``hor r`` becomes
    a :class:`GaussianVerticalProfile` of e-folding height ``sqrt(2) hor r``;
    its three-term Henyey-Greenstein mixture becomes the anchored mixture with
    weights relative to the heaviest term, and ``Ag`` the spectrum. A density
    level is multiplied by ``Ag`` and the mixture at 90 degrees, both at the
    reference wavelength. The hard ``rmin``/``rmax`` edges become C2 ramps of
    ``taper_width_AU`` inside them.

    Args:
        r0_AU: Ring centre [AU].
        dror: Fractional ring half-width.
        rinner_AU: Radius of the cubic inner ramp [AU].
        hor: Gaussian standard deviation of height over radius.
        eta: Drag to collision timescale ratio of the inward decay.
        g0: Asymmetry of the first Henyey-Greenstein term.
        g1: Asymmetry of the second term.
        g2: Asymmetry of the third term.
        w0: Weight of the first term.
        w1: Weight of the second term.
        w2: Weight of the third term.
        rmin_AU: Inner support end [AU].
        rmax_AU: Outer support end [AU].
        taper_width_AU: Width of the C2 support ramps [AU], positive.
        wavelengths_nm: Wavelength knots of ``Ag_grid`` [nm].
        Ag_grid: Albedo-like scaling at each knot.
        amplitude: ``DensityDust`` of profile ``"parametric-disk"`` or a
            ``SurfaceBrightnessDust``.
        reference_wavelength_nm: Wavelength at which the spectrum is one [nm].
        n_los_nodes: Gauss-Legendre nodes per line of sight; ``None`` chooses them
            as :class:`ParametricDisk` does.
        flux_scale: Dimensionless factor on the radiance, default one.
        zero_point_jy: Calibration zero point [Jy]. Required for Vega bands
            other than V at 550 nm.
        calibration_band: Optional calibration ``Band``.

    Returns:
        The equivalent ``ParametricDisk``.
    """
    g = _host([g0, g1, g2], "g")
    weights = _host([w0, w1, w2], "weights")
    order = np.argsort(-weights, kind="stable")
    g, weights = g[order], weights[order]
    if weights[0] <= 0:
        raise ValueError("the Henyey-Greenstein weights need a positive term")
    phase = AnchoredHenyeyGreensteinPhase(g=g, weights=weights[1:] / weights[0])
    spectrum = TabulatedScatteringSpectrum(
        wavelengths_nm, Ag_grid, reference_wavelength_nm
    )
    at_ninety = float(np.sum(weights * np.asarray(henyey_greenstein(0.0, g))))
    reference = jnp.asarray([reference_wavelength_nm])
    factor = spectrum._unnormalized(reference)[0] * at_ninety

    r0 = float(_host(r0_AU, "r0_AU"))
    vertical = GaussianVerticalProfile(
        e_folding_height_AU=math.sqrt(2.0) * hor * r0,
        flaring_index=1.0,
        height_radius_AU=r0,
    )
    surface_density = ExovistaRadialProfile(
        r0_AU=r0_AU,
        dror=dror,
        rinner_AU=rinner_AU,
        eta=eta,
        inner_radius_AU=rmin_AU,
        outer_radius_AU=rmax_AU,
        taper_width_AU=taper_width_AU,
    )
    return ParametricDisk(
        surface_density=surface_density,
        vertical=vertical,
        phase=phase,
        amplitude=_ported_amplitude(amplitude, factor),
        spectrum=spectrum,
        n_los_nodes=n_los_nodes,
        flux_scale=flux_scale,
        zero_point_jy=zero_point_jy,
        calibration_band=calibration_band,
    )
