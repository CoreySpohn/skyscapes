"""Photometric planets: radii and spectral physics."""

from abc import abstractmethod
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_traced
from hwoutils.precision import like
from jaxtyping import Array

from .._flux_scale import check_flux_scale
from .._repr import fmt_scalar_or_array, indent
from ..cooling import CoolingTracks
from ..geometry import Spin
from ..physical_model import AbstractPhysicalModel


class AbstractPlanet(eqx.Module):
    """Size and light of the planets in some slots of a scene.

    The masses and the orbits are those of the scene. A subclass says how large a planet
    of some mass is, in :meth:`size`.

    Attributes:
        physical_model: The light of the planets.
        flux_scale: Dimensionless factor per planet on its contrast and flux,
            shape ``B + (K,)``, default ones. It sits beside the radius
            because it means the same thing when the physical model is
            swapped; ``Scene`` applies it once, where it forwards the radius,
            and a physical model never sees it. It is linear, and exactly
            degenerate with the radius squared and the albedo. It is checked
            finite, not positive.
        spin: How the planets turn about their axes, each number of shape
            ``B + (K,)``, or None. Only a planet with a map needs it.
        planet_fields: Names of the fields that go by planet, as in
            :class:`~skyscapes.physical_model.AbstractPhysicalModel`.
    """

    physical_model: eqx.AbstractVar[AbstractPhysicalModel]
    flux_scale: eqx.AbstractVar[Array]
    spin: eqx.AbstractVar[Spin | None]
    planet_fields: eqx.AbstractClassVar[tuple[str, ...]]

    @abstractmethod
    def size(self, mass_Msun: Array, present: Array = True) -> tuple[Array, Array]:
        """Radii and effective temperatures of the planets.

        Args:
            mass_Msun: Masses [solar masses], shape ``(K,)``; not positive if unknown.
            present: False for a slot without a planet, whose numbers nobody reads.

        Returns:
            Radii [Earth radii], and effective temperatures [K], NaN if the planet does
            not know them. Each of shape ``(K,)``.
        """

    def spectral_breaks_nm(self) -> np.ndarray:
        """Wavelength breaks of the planetary spectrum [nm].

        Returns:
            Breakpoint wavelengths [nm] from the physical model, on the host.
        """
        return self.physical_model.spectral_breaks_nm()

    @property
    def n_planets(self) -> int:
        """Number of planets ``K`` carried by this photometric module."""
        return int(self.flux_scale.shape[-1])

    def _summary(self, size):
        """Nested summary of a size and the physical model."""
        scale = ""
        if not is_traced(self.flux_scale) and bool(jnp.any(self.flux_scale != 1.0)):
            scale = f", flux_scale={fmt_scalar_or_array(self.flux_scale)}"
        return (
            f"{type(self).__name__}(K={self.n_planets}, {size}{scale})\n"
            f"{indent('physical_model: ' + repr(self.physical_model))}"
        )


# What every planet has, beside its size.
_COMMON = "physical_model", "flux_scale", "spin"


def _one_each(numbers, flux_scale, spin):
    """A factor and a spin for every planet, from scalars or arrays."""
    scale = jnp.asarray(flux_scale, dtype=numbers.dtype)
    return (
        jnp.broadcast_to(scale, numbers.shape),
        jax.tree.map(lambda x: jnp.broadcast_to(x, numbers.shape), spin),
    )


class Planet(AbstractPlanet):
    """Planets of known radius, with no dynamical state.

    Attributes:
        Rp_Rearth: Planet radius [Earth radii], shape ``B + (K,)``.
        physical_model: See :class:`AbstractPlanet`.
        flux_scale: See there.
        spin: See there.
        planet_fields: Names of the fields that go by planet.
    """

    Rp_Rearth: Array = eqx.field(converter=as_float_leaf)
    physical_model: AbstractPhysicalModel
    flux_scale: Array = eqx.field(converter=as_float_leaf)
    spin: Spin | None
    planet_fields: ClassVar[tuple[str, ...]] = ("Rp_Rearth", *_COMMON)

    def __init__(self, Rp_Rearth, physical_model, flux_scale=1.0, spin=None):
        """Store radii and model; a scalar ``flux_scale`` broadcasts to the radii.

        Args:
            Rp_Rearth: Planet radius [Earth radii], shape ``B + (K,)``.
            physical_model: Spectral physics (reflectivity / emission).
            flux_scale: Dimensionless factor per planet on its contrast and
                flux; a scalar broadcasts to the shape of ``Rp_Rearth``.
            spin: A :class:`~skyscapes.geometry.Spin`, or None. A scalar in it
                broadcasts to the shape of ``Rp_Rearth``.
        """
        self.Rp_Rearth = as_float_leaf(Rp_Rearth)
        self.physical_model = physical_model
        self.flux_scale, self.spin = _one_each(self.Rp_Rearth, flux_scale, spin)

    def __check_init__(self):
        """Require one radius per planet and a finite ``flux_scale``."""
        if self.Rp_Rearth.ndim == 0:
            raise ValueError(
                "Rp_Rearth holds one radius per planet: write [1.0] for one planet"
            )
        check_flux_scale(self.flux_scale)

    def size(self, mass_Msun: Array, present: Array = True) -> tuple[Array, Array]:
        """The radii that are stated, and no temperatures.

        Args:
            mass_Msun: Not read.
            present: Not read.

        Returns:
            See :meth:`AbstractPlanet.size`.
        """
        return self.Rp_Rearth, jnp.full_like(self.Rp_Rearth, jnp.nan)

    def __repr__(self) -> str:
        """Nested summary of radii and the physical model.

        Returns:
            A multi-line text summary.
        """
        return self._summary(f"Rp={fmt_scalar_or_array(self.Rp_Rearth)} R_earth")


class CoolingPlanet(AbstractPlanet):
    """Planets whose radius and temperature follow from their mass and age.

    The mass is that of the orbit, so one number moves the star, the size of the planet
    and its light. A ``GridAtmosphere`` without ``teff_K`` and ``log_gravity_cgs`` takes
    both from here. One that states ``teff_K`` keeps it, and the age then moves only the
    radius and the gravity.

    Attributes:
        age_Gyr: Age [Gyr], shape ``B + (K,)``.
        tracks: Cooling tracks that hold every mass and age.
        physical_model: See :class:`AbstractPlanet`.
        flux_scale: See there.
        spin: See there.
        planet_fields: Names of the fields that go by planet.
    """

    age_Gyr: Array = eqx.field(converter=as_float_leaf)
    tracks: CoolingTracks
    physical_model: AbstractPhysicalModel
    flux_scale: Array = eqx.field(converter=as_float_leaf)
    spin: Spin | None
    planet_fields: ClassVar[tuple[str, ...]] = ("age_Gyr", *_COMMON)

    def __init__(self, age_Gyr, tracks, physical_model, flux_scale=1.0, spin=None):
        """Store ages, tracks and model.

        Args:
            age_Gyr: Age [Gyr], shape ``B + (K,)``.
            tracks: Cooling tracks, from a reader in ``skyscapes.io``.
            physical_model: The light of the planets.
            flux_scale: As in :class:`Planet`.
            spin: As in :class:`Planet`.
        """
        self.age_Gyr = as_float_leaf(age_Gyr)
        self.tracks = tracks
        self.physical_model = physical_model
        self.flux_scale, self.spin = _one_each(self.age_Gyr, flux_scale, spin)

    def __check_init__(self):
        """Require one age per planet, tracks for them and a finite ``flux_scale``."""
        if self.age_Gyr.ndim == 0:
            raise ValueError(
                "age_Gyr holds one age per planet: write [4.5] for one planet"
            )
        if self.tracks.values.ndim != self.age_Gyr.ndim + 2:
            raise ValueError("stacked scenes need the tracks stacked as the ages are")
        check_flux_scale(self.flux_scale)

    def size(self, mass_Msun: Array, present: Array = True) -> tuple[Array, Array]:
        """Read the tracks at the masses and ages.

        Args:
            mass_Msun: Masses [solar masses], shape ``(K,)``.
            present: False for a slot without a planet, which reads a place inside the
                tracks.

        Returns:
            See :meth:`AbstractPlanet.size`.

        Raises:
            EquinoxRuntimeError: For a mass or an age outside the tracks.
        """
        # The start of the heaviest track, where no planet stands.
        heaviest = self.tracks.mass_grid_Msun.values[-1]
        start = jnp.exp(self.tracks.log_age[-1, 0])
        found = self.tracks.at(
            jnp.where(present, mass_Msun, like(heaviest, mass_Msun)),
            jnp.where(present, self.age_Gyr, like(start, self.age_Gyr)),
        )
        return found.radius_Rearth, found.teff_K

    def __repr__(self) -> str:
        """Nested summary of ages, tracks and the physical model.

        Returns:
            A multi-line text summary.
        """
        return self._summary(
            f"age={fmt_scalar_or_array(self.age_Gyr)} Gyr, {self.tracks}"
        )
