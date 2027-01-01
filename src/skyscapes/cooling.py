"""Cooling of planets and brown dwarfs: from mass and age to temperature and size.

An object without hydrogen burning cools for ever. Its evolution is published as one
track for each mass: ages, and at each the effective temperature, radius, luminosity and
often magnitudes. :class:`CoolingTracks` holds the tracks of one family and reads them
at any mass and age between. ``skyscapes.io`` has the readers.

A track ends where the coldest atmosphere of its family ends, and not where the object
stops cooling. An older object is refused unless the caller asks for the continuation.

Between two ages of a track the logarithms of temperature, radius and luminosity and the
magnitudes are straight lines in the logarithm of age, and between two tracks in the
logarithm of mass. So ``L = 4 pi R^2 sigma T^4`` holds between the points as it does at
them.
"""

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import (
    Jy,
    Mearth2kg,
    Msun2kg,
    Rearth2m,
    Rsun2m,
    c,
    nm2m,
    pc2m,
    sigma_SB,
)
from hwoutils.leaves import HostGrid, as_bulk_leaf
from hwoutils.numerics import within
from hwoutils.precision import like
from jaxtyping import Array

from ._dtype import _working_dtype
from ._gravity import log_gravity_cgs_from_mass_radius

_LSUN_W = 3.828e26  # IAU 2015 Resolution B3 nominal solar luminosity
_TEN_PC_M = 10 * pc2m


class MagnitudeBand(NamedTuple):
    """What turns a tabulated magnitude into light.

    Attributes:
        column: Name of the magnitude in the table.
        zero_point_jy: Flux density of magnitude zero [Jy].
        pivot_nm: Pivot wavelength of the filter [nm].
        width_nm: Width of a box as high as the filter's peak with the same area [nm].
    """

    column: str
    zero_point_jy: float
    pivot_nm: float
    width_nm: float


class CoolingTrack(NamedTuple):
    """One object as it ages, as host arrays of one length.

    Attributes:
        mass_Msun: Mass [solar masses].
        age_Gyr: Increasing ages [Gyr].
        teff_K: Effective temperatures [K].
        radius_Rsun: Radii [solar radii].
        luminosity_Lsun: Luminosities [solar luminosities].
        magnitudes: Absolute magnitudes by column name, NaN where there is none.
    """

    mass_Msun: float
    age_Gyr: np.ndarray
    teff_K: np.ndarray
    radius_Rsun: np.ndarray
    luminosity_Lsun: np.ndarray
    magnitudes: Mapping[str, np.ndarray] = {}


class CooledObject(eqx.Module):
    """Objects of given masses and ages, every field with the shape of the masses.

    Attributes:
        teff_K: Effective temperature [K].
        radius_Rearth: Radius [Earth radii].
        luminosity_Lsun: Luminosity [solar luminosities].
        log_gravity_cgs: Log10 of the surface gravity [cm/s^2].
        absolute_magnitude: Magnitude at 10 pc by band. NaN for an object that is
            colder than the table, and where the table has none.
        flux_density_jy_10pc: The same as flux density [Jy] at 10 pc.
    """

    teff_K: Array
    radius_Rearth: Array
    luminosity_Lsun: Array
    log_gravity_cgs: Array
    absolute_magnitude: dict[str, Array]
    flux_density_jy_10pc: dict[str, Array]


class CoolingTracks(eqx.Module):
    """Cooling tracks of one family of models, read at any mass and age between.

    Attributes:
        mass_grid_Msun: Masses of the tracks [solar masses], static.
        bands: Bands of the magnitudes by name, static.
        source: Where the tracks come from, as it should be cited, static.
        count: Number of ages of each track, static. Rows beyond are filling.
        log_age: Natural logarithm of the ages in Gyr, shape ``(M, A)``.
        values: Logarithms of temperature, radius and luminosity and then the
            magnitudes, shape ``(M, A, 3 + bands)``.
    """

    mass_grid_Msun: HostGrid = eqx.field(static=True)
    bands: tuple[tuple[str, MagnitudeBand], ...] = eqx.field(static=True)
    source: str = eqx.field(static=True)
    count: tuple[int, ...] = eqx.field(static=True)
    log_age: Array = eqx.field(converter=as_bulk_leaf)
    values: Array = eqx.field(converter=as_bulk_leaf)

    def __init__(
        self,
        tracks: Sequence[CoolingTrack],
        *,
        bands: Mapping[str, MagnitudeBand] | None = None,
        source: str = "",
    ):
        """Check the tracks and store them side by side.

        Args:
            tracks: At least two tracks of different mass, in any order.
            bands: Magnitudes to read, by the name they get here. None reads none.
            source: Where the tracks come from.

        Raises:
            ValueError: For ages that do not increase, for a value that is not
                positive, for a luminosity that disagrees with radius and temperature
                by more than 5 percent, and for a band with more light than the whole
                object gives off.
        """
        tracks = sorted(tracks, key=lambda t: t.mass_Msun)
        bands = dict(bands or {})
        if len(tracks) < 2:
            raise ValueError("expected at least two tracks")
        ages, values = [], []
        for track in tracks:
            age = np.asarray(track.age_Gyr, dtype=np.float64)
            body = np.stack(
                [track.teff_K, track.radius_Rsun, track.luminosity_Lsun], axis=1
            ).astype(np.float64)
            where = f"the track of {track.mass_Msun:g} solar masses"
            if age.size < 2 or age[0] <= 0 or np.any(np.diff(age) <= 0):
                raise ValueError(f"{where} needs two or more increasing ages")
            if not np.all(np.isfinite(body) & (body > 0)):
                raise ValueError(f"{where} has a value that is not a positive number")
            glow = body[:, 1] ** 2 * body[:, 0] ** 4
            glow = glow * 4 * np.pi * Rsun2m**2 * sigma_SB / _LSUN_W
            if np.any(np.abs(glow / body[:, 2] - 1) > _BALANCE):
                raise ValueError(
                    f"{where} has a luminosity that its radius and temperature do not "
                    "give: is a column a logarithm, or in another unit?"
                )
            magnitudes = [
                np.asarray(track.magnitudes[band.column], dtype=np.float64)
                for band in bands.values()
            ]
            for (name, band), m in zip(bands.items(), magnitudes, strict=True):
                share = _band_share(band, m, body[:, 2])
                if np.any(share > 1):
                    worst = int(np.nanargmax(share))
                    raise ValueError(
                        f"{band.column} ({name}) of {where} holds {share[worst]:.3g} "
                        f"times all the light of the object at {body[worst, 0]:.0f} K: "
                        "the column, the zero point or the width is wrong"
                    )
            ages.append(np.log(age))
            values.append(np.column_stack([np.log(body), *magnitudes]))
        longest = max(map(len, ages))
        self.mass_grid_Msun = HostGrid([t.mass_Msun for t in tracks])
        if np.any(np.diff(self.mass_grid_Msun.values) <= 0):
            raise ValueError("two tracks have one mass")
        self.bands = tuple(bands.items())
        self.source = source
        self.count = tuple(map(len, ages))
        filling = [longest - len(a) for a in ages]
        self.log_age = np.stack(
            [
                np.append(a, a[-1] + np.arange(1.0, n + 1))
                for a, n in zip(ages, filling, strict=True)
            ]
        )
        self.values = np.stack(
            [
                np.pad(v, ((0, n), (0, 0)), mode="edge")
                for v, n in zip(values, filling, strict=True)
            ]
        )

    def at(self, mass_Msun, age_Gyr, *, continue_cooling: bool = False) -> CooledObject:
        """Read the tracks at masses and ages.

        Args:
            mass_Msun: Masses [solar masses], any shape.
            age_Gyr: Ages [Gyr], a scalar or the shape of the masses.
            continue_cooling: What to do with an object that is older than its track,
                which ends at the coldest atmosphere of the family. False refuses.
                True continues the last step of the track as a power of age, which
                is a guess, and gives NaN for the magnitudes: nobody has computed
                that atmosphere.

        Returns:
            The objects.

        Raises:
            EquinoxRuntimeError: For a mass or an age outside the tracks.
        """
        dtype = _working_dtype(mass_Msun, age_Gyr, self.values)
        mass, age = jnp.broadcast_arrays(
            jnp.asarray(mass_Msun, dtype), jnp.asarray(age_Gyr, dtype)
        )
        low, high = self.mass_grid_Msun.values[[0, -1]]
        mass = eqx.error_if(
            mass,
            jnp.any(~within(mass, low, high)),
            f"the tracks run from {low:g} to {high:g} solar masses",
        )

        def one(m, t):
            return self._one(jnp.log(m), jnp.log(t), continue_cooling)

        found, young, old = jax.vmap(one)(mass.reshape(-1), age.reshape(-1))
        found = eqx.error_if(
            found, jnp.any(young), "an age is before the start of the tracks"
        )
        if not continue_cooling:
            found = eqx.error_if(
                found,
                jnp.any(old),
                "an object is older than its cooling track, which ends at the coldest "
                "atmosphere of these models. continue_cooling=True continues it",
            )
        magnitude = jnp.where(old[:, None], jnp.nan, found[:, 3:])
        teff, radius, luminosity = (
            jnp.exp(found[:, i]).reshape(mass.shape) for i in range(3)
        )
        radius_Rearth = radius * (Rsun2m / Rearth2m)
        magnitudes = {
            name: magnitude[:, i].reshape(mass.shape)
            for i, (name, _) in enumerate(self.bands)
        }
        return CooledObject(
            teff_K=teff,
            radius_Rearth=radius_Rearth,
            luminosity_Lsun=luminosity,
            log_gravity_cgs=log_gravity_cgs_from_mass_radius(
                mass * (Msun2kg / Mearth2kg), radius_Rearth
            ),
            absolute_magnitude=magnitudes,
            flux_density_jy_10pc={
                name: band.zero_point_jy * 10 ** (-0.4 * magnitudes[name])
                for name, band in self.bands
            },
        )

    def _one(self, log_mass, log_age, onward):
        """Row of values of one object, and whether it is too young or too old."""
        masses = like(np.log(self.mass_grid_Msun.values), log_mass)
        i = jnp.clip(
            jnp.searchsorted(masses, log_mass, side="right") - 1, 0, masses.size - 2
        )
        pair = jnp.stack([i, i + 1])
        share = (log_mass - masses[i]) / (masses[i + 1] - masses[i])
        count = jnp.asarray(self.count)[pair]
        ages = self.log_age[pair].astype(log_mass.dtype)
        values = self.values[pair].astype(log_mass.dtype)

        def along(ages, values, count):
            last = ages[count - 1]
            old = (log_age > last) & ~within(log_age, ages[0], last)
            young = (log_age < ages[0]) & ~within(log_age, ages[0], last)
            at = log_age if onward else jnp.minimum(log_age, last)
            j = jnp.clip(jnp.searchsorted(ages, at, side="right") - 1, 0, count - 2)
            past = (at - ages[j]) / (ages[j + 1] - ages[j])
            return _between(values[j], values[j + 1], past), young, old

        (light, heavy), young, old = jax.vmap(along)(ages, values, count)
        # A neighbor without weight may end earlier.
        used = jnp.stack([share != 1, share != 0])
        row = _between(light, heavy, share)
        return row, jnp.any(young & used), jnp.any(old & used)

    def __repr__(self) -> str:
        """One line with the ranges of mass and temperature.

        Returns:
            The summary.
        """
        low, high = self.mass_grid_Msun.values[[0, -1]]
        teff = np.exp(np.asarray(self.values[..., 0]))
        return (
            f"CoolingTracks({self.source or 'no source'}, {len(self.count)} masses "
            f"{low:g}-{high:g} Msun, {teff.min():.0f}-{teff.max():.0f} K, "
            f"bands={[name for name, _ in self.bands]})"
        )


_BALANCE = 0.05  # tol: physical, rounding of four printed digits in T^4 and R^2


def _between(low, high, share):
    """Straight line between two rows, and each row itself at its own end.

    A magnitude that the table does not have is NaN, and spoils only the cells at it.
    """
    line = low + share * (high - low)
    return jnp.where(share == 0, low, jnp.where(share == 1, high, line))


def _band_share(band: MagnitudeBand, magnitude, luminosity_Lsun):
    """Light in a band over all light of the object."""
    flux_jy = band.zero_point_jy * 10 ** (-0.4 * magnitude)
    width_hz = c * band.width_nm / (band.pivot_nm**2 * nm2m)
    whole = luminosity_Lsun * _LSUN_W / (4 * np.pi * _TEN_PC_M**2)
    return flux_jy * Jy * width_hz / whole
