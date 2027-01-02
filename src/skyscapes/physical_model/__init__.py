"""Physical-model hierarchy: planet photon flux and planet-to-star contrast."""

from __future__ import annotations

from typing import TYPE_CHECKING

from hwoutils.lazy import lazy_names

from ._layers import AbstractResponse, EvenResponse, Response, respond
from .base import AbstractPhysicalModel
from .blackbody import BlackbodyPhysicalModel
from .cached import PrecomputedPhysicalModel
from .grid import GridPhysicalModel
from .grid_emission import GridEmissionModel
from .lambertian import LambertianPhysicalModel, lambert_phase, reflected_contrast
from .sum import SumPhysicalModel
from .time_series import TimeSeriesPhysicalModel
from .typed import TypedPhysicalModel

if TYPE_CHECKING:
    from .atmosphere import LayeredPhysicalModel

__getattr__, __dir__ = lazy_names(__name__, {"LayeredPhysicalModel": "atmosphere"})

__all__ = [
    "AbstractPhysicalModel",
    "AbstractResponse",
    "BlackbodyPhysicalModel",
    "EvenResponse",
    "GridEmissionModel",
    "GridPhysicalModel",
    "LambertianPhysicalModel",
    "LayeredPhysicalModel",
    "PrecomputedPhysicalModel",
    "Response",
    "SumPhysicalModel",
    "TimeSeriesPhysicalModel",
    "TypedPhysicalModel",
    "lambert_phase",
    "reflected_contrast",
    "respond",
]
