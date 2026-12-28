"""Pre-computed reflectivity physical model.

Holds a fixed ``(K, n_nu)`` plane-parallel-reflectivity array that was
produced by running some other :class:`AbstractPhysicalModel`'s heavy
radiative transfer once. ``contrast`` becomes a linear interpolation +
Lambert phase + ``(Rp/d)^2`` lookup, which takes less than a millisecond.

A source model with ``directions`` has no reflectivity that serves all phases.
Its solve (a :class:`~skyscapes.physical_model.Reflection`) is stored instead,
and each call reads it at the phase angles asked for.

Use cases:
  - Coronagraphoto simulations where the physics is fixed across
    many evaluations (orbits, wavelengths, time samples).
  - ETC studies where you want fast forward-modeling against a
    canonical Earth-like atmosphere.

Not for HMC retrievals where parameters vary -- the underlying
expensive model is the right tool there.

The cache file format is a NumPy ``.npz`` containing ``reflectivity``
(or the arrays of a ``Reflection``), ``nu_grid``, and an integer
``cache_format_version`` array checked on load.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostGrid, as_float_leaf
from jaxtyping import Array
from optixstuff.spectral import Knots

from .._repr import indent
from .._tables import covered_wavelength, wavenumber_knots
from ._layers import Reflection
from .base import AbstractPhysicalModel
from .lambertian import project_reflected

# Bump when the cache file layout changes in a way that invalidates
# previously-saved caches.
CACHE_FORMAT_VERSION = 2
_REFLECTION_ARRAYS = ("matrices", "depth", "keep", "share", "moments")


def _as_reflected(value):
    """Keep a solve with directions; make anything else a float leaf."""
    return value if isinstance(value, Reflection) else as_float_leaf(value)


class PrecomputedPhysicalModel(AbstractPhysicalModel):
    """Physical model whose reflectivity spectrum has been pre-computed.

    Attributes:
        reflectivity: Per-planet plane-parallel reflectivity ``R(nu)``
            on the wavenumber grid, shape ``(K, n_nu)``. Already
            includes all the physics of the original physical model
            (absorption, Rayleigh, clouds, surface). For a source model
            with ``directions``, its ``Reflection`` with a leading ``K`` axis.
        nu_grid: Wavenumber grid [cm^-1], ascending, shape ``(n_nu,)``: static
            float64 host data, the exact values the source model was built on. A
            table in ascending wavelength is turned round first, grid and spectrum.
        n_nu: Length of ``nu_grid`` (static for JIT).
    """

    reflectivity: Array | Reflection = eqx.field(converter=_as_reflected)
    nu_grid: HostGrid = eqx.field(static=True, converter=HostGrid)
    n_nu: int = eqx.field(static=True)

    # The spectrum is points on the grid, a straight line in wavenumber between
    # two of them.
    held: ClassVar[str] = "linear"
    _knot_method: ClassVar[str] = "linear-in-wavenumber"

    def __check_init__(self):
        """Refuse a grid that falls, on which a search finds the wrong cell."""
        if np.any(np.diff(self.nu_grid.values) < 0):
            raise ValueError(
                "nu_grid is in ascending wavenumber; turn the grid and the "
                "wavelength axis of the reflectivity round together"
            )

    @property
    def directions(self) -> int | str:
        """How the source atmosphere was lit: a number, or ``"column"``."""
        if isinstance(self.reflectivity, Reflection):
            return self.reflectivity.matrices.shape[-1]
        return "column"

    @property
    def knots(self) -> Knots:
        """Knots [nm]: the native wavenumber grid converted in float64, sorted."""
        return wavenumber_knots(self.nu_grid)

    @classmethod
    def from_physical_model(
        cls, model: AbstractPhysicalModel
    ) -> PrecomputedPhysicalModel:
        """Pre-compute the reflectivity from an existing physical model.

        Calls the model's public ``reflectivity()``, or ``reflection()`` for a
        model with ``directions``, once and packages the result. Requires the
        model to expose ``reflectivity()``, ``nu_grid``, and ``n_nu`` --
        presently :class:`ExoJaxPhysicalModel` is the supported source.

        Args:
            model: Source model exposing ``reflectivity()``, ``nu_grid`` and ``n_nu``.

        Returns:
            Pre-computed model holding the source model's reflectivity.
        """
        try:
            if getattr(model, "directions", "column") == "column":
                reflectivity = model.reflectivity()
            else:
                reflectivity = model.reflection()
        except AttributeError as e:  # pragma: no cover
            raise TypeError(
                f"{type(model).__name__} does not expose "
                "reflectivity(); PrecomputedPhysicalModel only "
                "supports physical models that compute a per-planet R(nu) "
                "spectrum (currently ExoJaxPhysicalModel)."
            ) from e
        return cls(
            reflectivity=reflectivity,
            nu_grid=model.nu_grid,
            n_nu=model.n_nu,
        )

    @classmethod
    def load(cls, path: str | Path) -> PrecomputedPhysicalModel:
        """Load a previously-saved cache file.

        Args:
            path: Path to a ``.npz`` file produced by :meth:`save`.

        Returns:
            A ``PrecomputedPhysicalModel`` ready to evaluate.

        Raises:
            ValueError: if the file's ``cache_format_version`` differs
                from the current code's version (would silently
                produce wrong spectra otherwise).
        """
        path = Path(path)
        with np.load(path) as data:
            version = int(data["cache_format_version"])
            if version != CACHE_FORMAT_VERSION:
                raise ValueError(
                    f"Cache file {path} has format version {version}; "
                    f"current code version is {CACHE_FORMAT_VERSION}. "
                    f"Delete the file to rebuild."
                )
            if "reflectivity" in data:
                reflectivity = jnp.asarray(data["reflectivity"])
            else:
                reflectivity = Reflection(
                    *(jnp.asarray(data[name]) for name in _REFLECTION_ARRAYS),
                    cover=jnp.asarray(data["cover"]) if "cover" in data else None,
                )
            nu_grid = np.asarray(data["nu_grid"], dtype=np.float64)
        return cls(
            reflectivity=reflectivity,
            nu_grid=nu_grid,
            n_nu=int(nu_grid.shape[0]),
        )

    def save(self, path: str | Path) -> None:
        """Save the cached reflectivity to a ``.npz`` file.

        Idempotent and safe to call from JAX-traced contexts (the
        save itself is plain NumPy -- callers should not call this
        inside a JIT region, but the data is just regular arrays).

        Args:
            path: Destination ``.npz`` file; missing parent directories are created.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.directions == "column":
            arrays = {"reflectivity": np.asarray(self.reflectivity)}
        else:
            arrays = {
                name: np.asarray(getattr(self.reflectivity, name))
                for name in _REFLECTION_ARRAYS
            }
            if self.reflectivity.cover is not None:
                arrays["cover"] = np.asarray(self.reflectivity.cover)
        np.savez(
            path,
            cache_format_version=np.asarray(CACHE_FORMAT_VERSION),
            nu_grid=self.nu_grid.values,
            **arrays,
        )

    def contrast(
        self,
        phase_angle_rad: Array,
        star_planet_distance_AU: Array,
        wavelength_nm: Array,
        Rp_Rearth: Array,
    ) -> Array:
        """Per-planet, per-time geometric-albedo contrast at one wavelength.

        The single-wavelength case of :meth:`contrast_cube`; shape ``(K, T)``.

        Args:
            phase_angle_rad: Star-planet-observer phase angle [rad], shape ``(K, T)``.
            star_planet_distance_AU: Star-planet distance [AU], shape ``(K, T)``.
            wavelength_nm: Scalar wavelength [nm].
            Rp_Rearth: Planet radius [Earth radii], shape ``(K,)``.

        Returns:
            Contrast (planet-to-star flux ratio), shape ``(K, T)``.
        """
        if np.size(wavelength_nm) != 1:
            raise TypeError("contrast expects a single wavelength")
        return self.contrast_cube(
            phase_angle_rad,
            star_planet_distance_AU,
            wavelength_nm,
            Rp_Rearth,
        )[0]

    def contrast_cube(
        self,
        phase_angle_rad: Array,
        star_planet_distance_AU: Array,
        wavelengths_nm: Array,
        Rp_Rearth: Array,
    ) -> Array:
        """Per-planet, per-time geometric-albedo contrast across wavelengths.

        Returns shape ``(W, K, T)`` via :func:`project_reflected`: linear
        interpolation, then the Lambertian-sphere conversion to geometric
        albedo (Seager 2010, eq 3.36), Lambert phase and ``(Rp/d)^2``. A wavelength
        beside the grid is refused.

        Args:
            phase_angle_rad: Star-planet-observer phase angle [rad], shape ``(K, T)``.
            star_planet_distance_AU: Star-planet distance [AU], shape ``(K, T)``.
            wavelengths_nm: Wavelengths [nm], shape ``(W,)``.
            Rp_Rearth: Planet radius [Earth radii], shape ``(K,)``.

        Returns:
            Contrast (planet-to-star flux ratio), shape ``(W, K, T)``.
        """
        wavelengths_nm = covered_wavelength(
            wavelengths_nm, self.nu_grid, type(self).__name__
        )
        return project_reflected(
            self.reflectivity,
            self.nu_grid.values,
            phase_angle_rad=phase_angle_rad,
            star_planet_distance_AU=star_planet_distance_AU,
            wavelength_nm=wavelengths_nm,
            radius_Rearth=Rp_Rearth,
        )

    def __repr__(self) -> str:
        """Compact summary of the cached spectrum.

        Returns:
            Multi-line summary string.
        """
        wl_min = float(self.knots.nm[0])
        wl_max = float(self.knots.nm[-1])
        if self.directions == "column":
            K = int(self.reflectivity.shape[0])
            peak_mean = float(jnp.mean(self.reflectivity.max(axis=-1)))
            detail = f", mean peak R = {peak_mean:.3f}"
            cost = "(no RT cost; reflectivity sampled at call time)"
        else:
            K = int(self.reflectivity.matrices.shape[0])
            detail = f", directions = {self.directions}"
            cost = "(solved once; the disk is integrated at call time)"
        lines = [
            f"PrecomputedPhysicalModel(K={K}, n_nu={self.n_nu})",
            f"  Wavelength: {wl_min:.0f}-{wl_max:.0f} nm{detail}",
            indent(cost, prefix="  "),
        ]
        return "\n".join(lines)
