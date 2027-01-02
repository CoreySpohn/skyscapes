"""Planets whose atmosphere was solved beforehand."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostGrid
from optixstuff.spectral import Knots

from .._tables import covered_wavelength, wavenumber_knots
from ._layers import AbstractResponse, EvenResponse, Response, read_response
from .base import AbstractPhysicalModel

if TYPE_CHECKING:
    from .atmosphere import AbstractCover, LayeredPhysicalModel

# Raise it when the arrays of a file change their meaning, or a class its fields.
CACHE_FORMAT_VERSION = 5
_PARTS = ("response", "cover")


def _written_part(name, part):
    """The fields of the solve or of the cover, as a file holds them."""
    if part is None:
        return {}
    kind = type(part).__name__
    if kind not in _kinds():
        raise ValueError(f"a file holds {sorted(_kinds())}, not {kind}")
    fields = {
        f"{name}.{field.name}": np.asarray(getattr(value, "values", value))
        for field in dataclasses.fields(part)
        if (value := getattr(part, field.name)) is not None
    }
    return {name: kind} | fields


def _read_part(data, name):
    """The solve or the cover of a file, or None without one."""
    if name not in data:
        return None
    kind = _kinds()[str(data[name])]

    def read(field):
        value = data[f"{name}.{field.name}"]
        if not field.metadata.get("static"):
            return jnp.asarray(value)
        return value if value.ndim else value.item()

    # A file leaves out what was None, such as a light that was not solved.
    fields = dataclasses.fields(kind)
    return kind(
        **{f.name: read(f) if f"{name}.{f.name}" in data else None for f in fields}
    )


def _kinds():
    """The classes that a file can name."""
    from .atmosphere.covers import EpochCover, EvenCover, MapCover

    kinds = Response, EvenResponse, EvenCover, EpochCover, MapCover
    return {kind.__name__: kind for kind in kinds}


class PrecomputedPhysicalModel(AbstractPhysicalModel):
    """Planets of one kind, with the solve of their atmosphere kept.

    Use it when the air stays as it is and everything else changes: the orbit, the
    times, the radius, the coronagraph, or many planets of one kind. A
    ``LayeredPhysicalModel`` solves its layers at every read, and this one never.

    The solve holds for every phase angle, distance and radius, and for one gravity. It
    holds for any mix of its columns too, so a fit may move the cover or the spin.

    Attributes:
        response: The solve: one of all directions, or of two streams.
        nu_grid: Its wavenumber grid [cm^-1], ascending. Static.
        cover: Where the columns of the solve lie, or None for one column.
        planet_fields: Names of the fields that go by planet: none.
    """

    response: AbstractResponse
    nu_grid: HostGrid = eqx.field(static=True, converter=HostGrid)
    cover: AbstractCover | None = None

    # The spectrum is points on the grid, a straight line in wavenumber between two.
    _knot_method: ClassVar[str] = "linear-in-wavenumber"
    # It describes one planet, or planets that are alike.
    planet_fields: ClassVar[tuple[str, ...]] = ()

    def __check_init__(self):
        """Refuse a grid that falls, and a cover of other columns than were solved."""
        if np.any(np.diff(self.nu_grid.values) < 0):
            raise ValueError(
                "nu_grid is in ascending wavenumber; turn the grid and the "
                "wavelengths of the response round together"
            )
        solved = jax.tree.leaves(self.response)[0].shape[0]
        covered = 1 if self.cover is None else self.cover.columns + 1
        if solved != covered:
            raise ValueError(
                f"the response has {solved} columns, and the cover is for {covered}"
            )

    @property
    def lights(self) -> tuple[str, ...]:
        """The lights that were solved."""
        return self.response.lights

    @property
    def knots(self) -> Knots:
        """Wavelengths of the grid [nm], ascending."""
        return wavenumber_knots(self.nu_grid)

    @classmethod
    def from_physical_model(
        cls, model: LayeredPhysicalModel
    ) -> PrecomputedPhysicalModel:
        """Solve a model once and keep what it sends out.

        Args:
            model: The planet. Its atmosphere states its gravity, because there is no
                planet here to take it from.

        Returns:
            The planet, ready to be read.
        """
        return cls(model.respond(), model.opacities.nu_grid, model.atmosphere.cover)

    @classmethod
    def load(cls, path: str | Path) -> PrecomputedPhysicalModel:
        """Read a file that :meth:`save` wrote.

        Args:
            path: Path of the ``.npz`` file.

        Returns:
            The planet.

        Raises:
            ValueError: If another version of the format wrote the file.
        """
        with np.load(Path(path)) as data:
            version = int(data["cache_format_version"])
            if version != CACHE_FORMAT_VERSION:
                raise ValueError(
                    f"{path} has the format version {version}, and this is "
                    f"{CACHE_FORMAT_VERSION}. Delete the file to build it again."
                )
            response, cover = (_read_part(data, name) for name in _PARTS)
            return cls(response, data["nu_grid"], cover)

    def save(self, path: str | Path) -> None:
        """Write the planet to a file.

        Args:
            path: Path of the ``.npz`` file; missing folders are made.

        Raises:
            ValueError: If the cover is of a class that a file cannot name.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for name in _PARTS:
            arrays |= _written_part(name, getattr(self, name))
        np.savez(
            path,
            cache_format_version=CACHE_FORMAT_VERSION,
            nu_grid=self.nu_grid.values,
            **arrays,
        )

    def _read(self, wavelength_nm, geometry, lights):
        """Read the kept solve at the phases and wavelengths."""
        wave = covered_wavelength(wavelength_nm, self.nu_grid, type(self).__name__)
        solved, grid = self.response, self.nu_grid
        return read_response(solved, grid, wave, geometry, lights, self.cover)

    def __repr__(self) -> str:
        """Range and lights of the kept solve.

        Returns:
            One-line summary string.
        """
        nm = self.knots.nm
        columns = 1 if self.cover is None else self.cover.columns + 1
        return (
            f"PrecomputedPhysicalModel({nm[0]:.0f} to {nm[-1]:.0f} nm, "
            f"{len(self.nu_grid)} points, {columns} columns, "
            f"lights={' and '.join(sorted(self.lights))})"
        )
