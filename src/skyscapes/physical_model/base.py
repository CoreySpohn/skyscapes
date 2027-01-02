"""What light a planet sends: that of its star, sent back, and its own.

A model of a planet gives one or both of two lights, and names them in ``lights``.

- ``"reflected"``: light of the star that the planet sends back. It goes with the star,
  so it is a **contrast**, the ratio to the flux of the star.
- ``"own"``: light that the planet makes. It knows nothing of the star, so it is a
  **flux** at the observer.

Where the planet stands, how large it is and how far away the observer is come in one
:class:`~skyscapes.geometry.Geometry`. A ``Scene`` makes it from the orbits. Without a
scene, ``Geometry.at_phase`` makes one.

A model writes one method, ``_read``, for both lights. Everything else here follows from
it: the sum of the lights, their ratio to the star, and the integral over a band.
"""

from abc import abstractmethod
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array
from optixstuff.spectral import digest_knots

from .._tables import ProductTable, product_key
from ..geometry import Geometry

LIGHTS = ("own", "reflected")


def as_lights(names) -> tuple[str, ...]:
    """Put the names of some lights in one order, each once.

    Args:
        names: Names out of ``LIGHTS``.

    Returns:
        The names, sorted.

    Raises:
        ValueError: If there is none, or an unknown one.
    """
    names = tuple(sorted(set(names)))
    if not names or set(names) - set(LIGHTS):
        raise ValueError(f"lights are one or both of {LIGHTS}, got {names}")
    return names


def star_flux(star, wavelength_nm, geometry: Geometry) -> Array:
    """Light of the star at the observer.

    Args:
        star: The star.
        wavelength_nm: Wavelengths [nm], ``(W,)``.
        geometry: Geometry with the times and the distance.

    Returns:
        Photon flux density [ph s^-1 m^-2 nm^-1], ``(W, T)``.
    """
    return jax.vmap(
        lambda nm: jnp.broadcast_to(
            star.photon_flux_density(nm, geometry.time_d, dist_pc=geometry.dist_pc),
            geometry.time_d.shape,
        )
    )(jnp.asarray(wavelength_nm))


class AbstractPhysicalModel(eqx.Module):
    """The light of a planet against wavelength, phase and time.

    The parameters of a simple model have one entry for each planet, shape ``(K,)``.

    A model with a ``knots`` attribute (an ``optixstuff.spectral.Knots`` on a
    static field, or a property over static data) is a tabulated spectrum. Its
    ``knot_digest`` is computed from those knots and the class's interpolation
    (``spectral_degree`` between knots) whenever it is read, so the operator
    that integrates it can be found inside a traced program and the digest can
    never go stale; it is None for a model without knots. A composite reports
    the union of its parts.

    Attributes:
        lights: Which lights the model has, of ``"reflected"`` and ``"own"``.
        planet_fields: Names of the fields that have one entry for each planet along
            their first axis, or that hold models. A scene picks planets out of these,
            and never out of a table that the planets share.
        spectral_degree: Polynomial degree of the spectrum between knots.
    """

    lights: eqx.AbstractVar[tuple[str, ...]]
    planet_fields: eqx.AbstractClassVar[tuple[str, ...]]
    spectral_degree: ClassVar[int] = 1
    _knot_method: ClassVar[str] = "linear"

    @abstractmethod
    def _read(
        self, wavelength_nm: Array, geometry: Geometry, lights: tuple[str, ...]
    ) -> tuple[Array | None, Array | None]:
        """Read the lights that are asked for, a subset of those of the model.

        Args:
            wavelength_nm: Wavelengths [nm], shape ``(W,)``, on the host if they were
                given there.
            geometry: Geometry of the ``K`` planets at ``T`` times.
            lights: The lights that are wanted.

        Returns:
            What goes with the star, as a contrast, and what does not, as a photon flux
            density at the observer [ph/s/m^2/nm]. Each of shape ``(W, K, T)``, or None.
        """

    def at_geometry(self, geometry: Geometry) -> "AbstractPhysicalModel":
        """Take from the geometry what the model does not state, such as gravity.

        Called once before any light is read.

        Args:
            geometry: Geometry of the planets, from a ``Scene``.

        Returns:
            The model. One that needs nothing returns itself.
        """
        return self

    def _lights(self, wavelength_nm, geometry, lights):
        """Both parts with the wavelengths last, ``(K, T)`` and their shape."""
        wave = wavelength_nm
        if not isinstance(wave, jax.Array):
            wave = np.asarray(wave, float)
        parts = self._read(wave.reshape(-1), geometry, lights)
        shape = (*geometry.phase_rad.shape, *wave.shape)
        return tuple(
            None if part is None else jnp.moveaxis(part, 0, -1).reshape(shape)
            for part in parts
        )

    def _require(self, light: str) -> None:
        """Refuse a light that the model does not have."""
        if light not in self.lights:
            have = " and ".join(sorted(self.lights))
            raise ValueError(
                f"{type(self).__name__} has no {light} light, only {have} light"
            )

    def reflected_contrast(self, wavelength_nm: Array, geometry: Geometry) -> Array:
        """Light of the star that the planets send back, over that of the star.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.
            geometry: Geometry of the ``K`` planets at ``T`` times.

        Returns:
            Contrast, shape ``(K, T) + wavelength_nm.shape``.

        Raises:
            ValueError: If the model has no reflected light.
        """
        self._require("reflected")
        return self._lights(wavelength_nm, geometry, ("reflected",))[0]

    def own_flux_density(self, wavelength_nm: Array, geometry: Geometry) -> Array:
        """Light that the planets make themselves, at the observer.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.
            geometry: Geometry of the ``K`` planets at ``T`` times.

        Returns:
            Photon flux density [ph s^-1 m^-2 nm^-1], shape
            ``(K, T) + wavelength_nm.shape``.

        Raises:
            ValueError: If the model has no light of its own.
        """
        self._require("own")
        return self._lights(wavelength_nm, geometry, ("own",))[1]

    def photon_flux_density(
        self, wavelength_nm: Array, geometry: Geometry, star=None
    ) -> Array:
        """All light of the planets at the observer.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.
            geometry: Geometry of the ``K`` planets at ``T`` times.
            star: The star. A model with own light alone does not need it.

        Returns:
            Photon flux density [ph s^-1 m^-2 nm^-1], shape
            ``(K, T) + wavelength_nm.shape``.
        """
        contrast, flux = self._lights(wavelength_nm, geometry, self.lights)
        if contrast is None:
            return flux
        contrast = contrast * self._star(star, wavelength_nm, geometry)
        return contrast if flux is None else contrast + flux

    def contrast(self, wavelength_nm: Array, geometry: Geometry, star=None) -> Array:
        """All light of the planets over that of the star.

        Args:
            wavelength_nm: Wavelengths [nm], any shape.
            geometry: Geometry of the ``K`` planets at ``T`` times.
            star: The star. A model with reflected light alone does not need it.

        Returns:
            Planet-to-star flux ratio, shape ``(K, T) + wavelength_nm.shape``.
        """
        contrast, flux = self._lights(wavelength_nm, geometry, self.lights)
        if flux is None:
            return contrast
        flux = flux / self._star(star, wavelength_nm, geometry)
        return flux if contrast is None else contrast + flux

    def _star(self, star, wavelength_nm, geometry):
        """Flux of the star, shape ``(T,)`` and that of the wavelengths."""
        if star is None:
            raise ValueError(f"{type(self).__name__} needs the star here")
        wave = jnp.asarray(wavelength_nm)
        flux = star_flux(star, wave.reshape(-1), geometry)
        return jnp.moveaxis(flux, 0, -1).reshape(*geometry.time_d.shape, *wave.shape)

    @property
    def knot_digest(self) -> str | None:
        """Digest of the static knots and the interpolation, or None."""
        if not self._tabulated:
            return None
        return digest_knots(self.knots, self._knot_method)

    @property
    def _tabulated(self) -> bool:
        """Whether the model declares static knots."""
        return getattr(self, "knots", None) is not None

    @property
    def _phase_limits_rad(self):
        """Lowest and highest phase angle the model reads [rad]."""
        return 0.0, np.pi

    def spectral_breaks_nm(self) -> np.ndarray:
        """The knots of a tabulated model [nm]; an analytic one declares none.

        Returns:
            1-D array of wavelength breaks [nm], read from static data only.
        """
        return self.knots.nm if self._tabulated else np.empty(0)

    def node_photon_flux_density(
        self, quadrature, resolution, geometry: Geometry, *, star, star_nodes: Array
    ) -> Array:
        """Node-effective planet photon flux density [ph s^-1 m^-2 nm^-1].

        The values on the band rule's nodes whose weighted sum with a response
        of degree below a piece's order is the band integral of the planet's
        flux times that response. A model without knots returns its contrast
        at the nodes times ``star_nodes``, and its own flux there, exact to that degree
        for smooth spectra under any star. A model that declares knots evaluates its
        flux on the fine grid of the operator ``resolution`` holds for its
        knots and the star's, and reduces it, exact in both tables.

        Args:
            quadrature: Band rule from ``optixstuff.spectral.Quadrature.build``.
            resolution: ``optixstuff.spectral.Resolution`` from
                ``scene.resolution(quadrature)``.
            geometry: Geometry of the ``K`` planets at ``T`` times.
            star: Host ``AbstractStar``.
            star_nodes: The host star's node-effective photon flux density on
                ``quadrature``, times its ``flux_scale``, shape ``(W, Q, T)``.

        Returns:
            Node-effective photon flux density, shape ``(W, Q, K, T)``.
        """
        if self._tabulated:
            rule = self._product_rule(quadrature, resolution, star)
            points = quadrature.nodes_nm if rule.kind == "identity" else rule.fine_nm
            flux = self.photon_flux_density(points, geometry, star)
            return rule.apply(jnp.moveaxis(flux, (0, 1), (-2, -1)))
        contrast, flux = (
            None if part is None else jnp.moveaxis(part, (0, 1), (-2, -1))
            for part in self._lights(quadrature.nodes_nm, geometry, self.lights)
        )
        if contrast is None:
            return flux
        contrast = contrast * star_nodes[:, :, None, :]
        return contrast if flux is None else contrast + flux

    def _product_rule(self, quadrature, resolution, star):
        """The operator of this table under the star, from the resolution."""
        try:
            if resolution.product_slots:
                return resolution.product_rule(quadrature, product_key(self, star))
            # A manual merge of quadratures, keys and rules loses the
            # slot links. Require the full current grid and factor stamp.
            return resolution.rule(quadrature, ProductTable(self, star))
        except LookupError as error:
            raise LookupError(
                f"no rule for {type(self).__name__} under {type(star).__name__}: "
                f"{error}. Rebuild with scene.resolution(quadrature)"
            ) from error
