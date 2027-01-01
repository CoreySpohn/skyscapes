"""Planets whose atmosphere was solved beforehand."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostGrid, as_float_leaf
from jaxtyping import Array
from optixstuff.spectral import Knots

from .._tables import covered_wavelength, wavenumber_knots
from ._layers import AbstractResponse, EvenResponse, Response, read_response
from .base import AbstractPhysicalModel

if TYPE_CHECKING:
    from .atmosphere import LayeredPhysicalModel

# Raise it when the arrays of a file change their meaning.
CACHE_FORMAT_VERSION = 4
_KINDS = {kind.__name__: kind for kind in (Response, EvenResponse)}


class PrecomputedPhysicalModel(AbstractPhysicalModel):
    """Planets of one kind, with the solve of their atmosphere kept.

    Use it when the air stays as it is and everything else changes: the orbit, the
    times, the radius, the coronagraph, or many planets of one kind. A
    ``LayeredPhysicalModel`` solves its layers at every read, and this one never.

    The solve holds for every phase angle, distance and radius, but for one gravity and
    for one mix of its columns.

    Attributes:
        response: The solve: one of all directions, or of two streams.
        nu_grid: Its wavenumber grid [cm^-1], ascending. Static.
        cover: Part of the face under each column of the solve, ``(columns,)``.
    """

    response: AbstractResponse
    nu_grid: HostGrid = eqx.field(static=True, converter=HostGrid)
    cover: Array = eqx.field(converter=as_float_leaf)

    # The spectrum is points on the grid, a straight line in wavenumber between two.
    _knot_method: ClassVar[str] = "linear-in-wavenumber"
    _without_planet_axis: ClassVar[bool] = True

    def __check_init__(self):
        """Refuse a grid that falls, on which a search finds the wrong cell."""
        if np.any(np.diff(self.nu_grid.values) < 0):
            raise ValueError(
                "nu_grid is in ascending wavenumber; turn the grid and the "
                "wavelengths of the response round together"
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
                planet here to take it from, and its cover does not change with time.

        Returns:
            The planet, ready to be read.

        Raises:
            ValueError: If the cover changes with time.
        """
        cover = model.atmosphere.cover
        if cover is not None and not cover.steady:
            raise ValueError(
                f"a kept solve has one mix of its columns, and {type(cover).__name__} "
                "changes with time"
            )
        shares = model.atmosphere.shares(jnp.zeros(1))[:, 0]
        return cls(model.respond(), model.opacities.nu_grid, shares)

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
            kind = _KINDS[str(data["kind"])]
            names = kind.__dataclass_fields__
            arrays = {n: jnp.asarray(data[n]) if n in data else None for n in names}
            return cls(kind(**arrays), data["nu_grid"], data["cover"])

    def save(self, path: str | Path) -> None:
        """Write the planet to a file.

        Args:
            path: Path of the ``.npz`` file; missing folders are made.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        kind = type(self.response)
        arrays = {n: getattr(self.response, n) for n in kind.__dataclass_fields__}
        np.savez(
            path,
            cache_format_version=CACHE_FORMAT_VERSION,
            kind=kind.__name__,
            nu_grid=self.nu_grid.values,
            cover=np.asarray(self.cover),
            **{n: np.asarray(x) for n, x in arrays.items() if x is not None},
        )

    def _read(self, wavelength_nm, geometry, lights):
        """Read the kept solve at the phases and wavelengths."""
        wave = covered_wavelength(wavelength_nm, self.nu_grid, type(self).__name__)
        cover = self.cover[:, None] * jnp.ones(geometry.time_d.shape)
        return read_response(self.response, self.nu_grid, wave, geometry, lights, cover)

    def __repr__(self) -> str:
        """Range and lights of the kept solve.

        Returns:
            One-line summary string.
        """
        nm = self.knots.nm
        return (
            f"PrecomputedPhysicalModel({nm[0]:.0f} to {nm[-1]:.0f} nm, "
            f"{len(self.nu_grid)} points, {self.cover.size} columns, "
            f"lights={' and '.join(sorted(self.lights))})"
        )
