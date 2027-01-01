"""Physical-model hierarchy: planet photon flux and planet-to-star contrast."""

from __future__ import annotations

from typing import TYPE_CHECKING

from hwoutils.lazy import lazy_names

from ._layers import Reflection, reflect
from .base import AbstractPhysicalModel, AbstractTimedModel
from .blackbody import BlackbodyPhysicalModel
from .cached import PrecomputedPhysicalModel
from .grid import GridPhysicalModel
from .grid_emission import GridEmissionModel
from .lambertian import LambertianPhysicalModel, lambert_phase, reflected_contrast
from .sum import SumPhysicalModel
from .time_series import TimeSeriesPhysicalModel

if TYPE_CHECKING:
    from .exojax import ExoJaxEmissionModel, ExoJaxPhysicalModel

__getattr__, __dir__ = lazy_names(
    __name__, {"ExoJaxEmissionModel": "exojax", "ExoJaxPhysicalModel": "exojax"}
)

__all__ = [
    "AbstractPhysicalModel",
    "AbstractTimedModel",
    "BlackbodyPhysicalModel",
    "ExoJaxEmissionModel",
    "ExoJaxPhysicalModel",
    "GridEmissionModel",
    "GridPhysicalModel",
    "LambertianPhysicalModel",
    "PrecomputedPhysicalModel",
    "Reflection",
    "SumPhysicalModel",
    "TimeSeriesPhysicalModel",
    "lambert_phase",
    "reflect",
    "reflected_contrast",
]
