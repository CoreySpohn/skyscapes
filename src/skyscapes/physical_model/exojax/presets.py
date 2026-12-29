"""Atmospheric-composition archetypes (VMR / MMR conversion helpers).

Each preset is a dict mapping molecule name to volume mixing ratio
(``VMR`` = mole fraction, the convention used in atmospheric science
literature). :func:`vmr_dict_to_log_mmr_dict` converts to log10
mass-mixing ratios at construction time using a bulk gas (default
N2) to fill the residual, returning the dict shape
``Atmosphere`` takes as ``species``.

The four Earth-epoch presets are the modern atmosphere and three earlier
states. The modern H2O, O2 and O3 are the column means of Feng et al. (2018,
AJ 155, 200). The Late Proterozoic CO2, CH4, O2 and N2O are those of
Kaltenegger et al. (2007, ApJ 658, 598, Table 1) 2.0 Gyr ago, and the Early
Proterozoic O2 is theirs 2.4 Gyr ago. The source of the other values is not
recorded: check them before you rest a result on them.

Example with cached HITRAN line lists. Start Python with
``JAX_ENABLE_X64=True`` before constructing the atmosphere::

    import jax.numpy as jnp
    from skyscapes.physical_model import ExoJaxPhysicalModel
    from skyscapes.physical_model.exojax import (
        Atmosphere, FlatSurface, PowerLawTPProfile,
    )
    from skyscapes.physical_model.exojax.presets import (
        EARTH_MODERN_VMRS, vmr_dict_to_log_mmr_dict,
    )

    air = Atmosphere(
        species=vmr_dict_to_log_mmr_dict(EARTH_MODERN_VMRS, K=1),
        tp_profile=PowerLawTPProfile(
            T_eq_K=jnp.full((1,), 288.0), T_alpha=jnp.full((1,), 0.07)
        ),
        surface=FlatSurface(log_albedo=jnp.full((1,), jnp.log10(0.3))),
        log_gravity_cgs=jnp.full((1,), jnp.log10(981.0)),
    )
    model = ExoJaxPhysicalModel.from_default_setup(air, directions=6)
"""

from __future__ import annotations

from math import erfc, exp, log, log10, pi, sqrt

import jax.numpy as jnp
from hwoutils.leaves import require_range
from jaxtyping import Array

from .components import (
    AbstractMmrProfile,
    ConstantMmr,
    StratosphericPeakMmr,
    TroposphericMmr,
)
from .components.species import BULK_GAS_RECIPES, recipe_default_molmass

# ---------------------------------------------------------------------------
# Earth-epoch VMRs from an Earth-through-time table
# ---------------------------------------------------------------------------

EARTH_ARCHEAN_VMRS: dict[str, float] = {
    "H2O": 3.0e-3,
    "O2": 1.0e-8,
    "O3": 2.46e-10,
    "CH4": 7.0e-3,
    "CO2": 1.0e-1,
    "CO": 1.0e-4,
    "N2O": 1.0e-10,
    "SO2": 1.0e-7,
}

EARTH_EARLY_PROTEROZOIC_VMRS: dict[str, float] = {
    "H2O": 3.0e-3,
    "O2": 2.1e-4,
    "O3": 1.0e-8,
    "CH4": 1.65e-3,
    "CO2": 1.0e-2,
    "CO": 1.0e-5,
    "N2O": 8.37e-9,
    "SO2": 1.8e-8,
}

EARTH_LATE_PROTEROZOIC_VMRS: dict[str, float] = {
    "H2O": 3.0e-3,
    "O2": 2.1e-3,
    "O3": 7.0e-8,
    "CH4": 1.65e-3,
    "CO2": 1.0e-2,
    "CO": 1.0e-5,
    "N2O": 8.37e-9,
    "SO2": 1.8e-8,
}

EARTH_MODERN_VMRS: dict[str, float] = {
    "H2O": 3.0e-3,
    "O2": 2.1e-1,
    "O3": 7.0e-7,
    "CH4": 1.65e-6,
    "CO2": 3.8e-4,
    "CO": 1.0e-7,
    "N2O": 2.94e-7,
    "SO2": 1.0e-10,
}


# ---------------------------------------------------------------------------
# VMR <-> MMR conversion
# ---------------------------------------------------------------------------


def vmr_dict_to_mmr_dict(
    vmrs: dict[str, float],
    bulk_gas: str = "N2",
) -> dict[str, float]:
    """Convert volume-mixing-ratio dict to mass-mixing-ratio dict.

    The bulk gas has the VMR that is left, ``1 - sum(vmrs)``, and
    ``MMR = VMR * molmass / mean molmass``. The molar masses are those that the
    cross-sections carry, so a column of gas holds the VMR that was asked for. Each is
    the mean over the isotopologues of the gas. For O3 and SO2, which come from tables,
    line lists give the same to 4 parts in 100,000. Used internally by
    :func:`vmr_dict_to_log_mmr_dict`; exposed here for inspection.

    Args:
        vmrs: ``{name: VMR}`` for tracked molecules. Their sum is at most 1
            (the residual is the bulk gas).
        bulk_gas: Name of the implicit residual gas (``"N2"`` for
            terrestrial atmospheres, ``"H2"`` for gas giants, ...).
            Must appear in :data:`BULK_GAS_RECIPES`.

    Returns:
        ``{name: MMR}`` for the tracked molecules. The bulk gas's
        MMR is *not* returned -- ``ExoJaxPhysicalModel`` computes it
        dynamically as the residual.
    """
    if bulk_gas not in BULK_GAS_RECIPES:
        raise KeyError(
            f"Unknown bulk gas {bulk_gas!r}. Known: {sorted(BULK_GAS_RECIPES.keys())}"
        )
    for name, vmr in vmrs.items():
        require_range(f"the VMR of {name}", vmr, 0.0, 1.0)
    bulk_molmass = BULK_GAS_RECIPES[bulk_gas].molmass
    vmr_bulk = 1.0 - sum(vmrs.values())
    if vmr_bulk < 0:
        raise ValueError(
            f"sum(VMRs) = {sum(vmrs.values()):.3f} > 1; the bulk-gas "
            f"residual would be negative. Reduce tracked VMRs."
        )

    masses = {name: vmr * recipe_default_molmass(name) for name, vmr in vmrs.items()}
    m_mean = sum(masses.values()) + vmr_bulk * bulk_molmass
    return {name: mass / m_mean for name, mass in masses.items()}


def vmr_dict_to_log_mmr_dict(
    vmrs: dict[str, float],
    K: int = 1,
    bulk_gas: str = "N2",
) -> dict[str, Array]:
    """Convert VMR dict to log10 MMR dict with K-shaped arrays.

    Each value in the returned dict is shape ``(K,)`` so it can be
    passed directly as ``species=`` to :class:`Atmosphere`. The same VMR is used
    for every planet -- to give per-planet variation, modify the
    returned arrays before constructing the atmosphere.

    Every species gets a :class:`ConstantMmr` profile by default
    (uniform mmr at every altitude). For Earth-realistic profiles
    (O3 stratospheric peak, H2O cold-trap drop) use
    :func:`vmr_dict_to_earth_profile_dict` instead.

    Args:
        vmrs: ``{name: VMR}`` for tracked molecules. Their sum is at most 1.
        K: Number of planets; each returned array has length ``K``.
        bulk_gas: Name of the implicit residual gas, a key of
            :data:`BULK_GAS_RECIPES`.

    Returns:
        ``{name: log10 MMR}`` with each value of shape ``(K,)``.
    """
    mmrs = vmr_dict_to_mmr_dict(vmrs, bulk_gas=bulk_gas)
    return {name: jnp.full((K,), float(jnp.log10(mmr))) for name, mmr in mmrs.items()}


# ---------------------------------------------------------------------------
# Earth-realistic mmr profile factory
# ---------------------------------------------------------------------------

# Tropopause pressure [bar] where Earth's cold trap drops H2O mmr by
# roughly three orders of magnitude. ~16 km altitude on Earth.
_H2O_COLD_TRAP_PRESSURE_BAR = 0.1
_H2O_COLD_TRAP_DECADES_DROP = 3.0  # mmr above is 1e-3 * mmr below
_H2O_COLD_TRAP_WIDTH_DECADES = 0.2  # sharpness of the sigmoid

# Earth's O3 mixing ratio peaks in the stratosphere, at ~10 mbar (~30 km).
_O3_PEAK_PRESSURE_BAR = 0.01
_O3_PEAK_SIGMA_DECADES = 0.5
# Mean over a column down to 1 bar of a Gaussian in log pressure with a peak of one.
_ln_width = log(10.0) * _O3_PEAK_SIGMA_DECADES
_O3_MEAN_OVER_PEAK = (
    _O3_PEAK_PRESSURE_BAR
    * _ln_width
    * sqrt(pi / 2)
    * exp(_ln_width**2 / 2)
    * erfc((log(_O3_PEAK_PRESSURE_BAR) + _ln_width**2) / (_ln_width * sqrt(2)))
)


def vmr_dict_to_earth_profile_dict(
    vmrs: dict[str, float],
    K: int = 1,
    bulk_gas: str = "N2",
) -> dict[str, AbstractMmrProfile]:
    """VMRs -> dict of Earth-realistic profiles per species.

    Most species get a :class:`ConstantMmr` (well-mixed assumption).
    For H2O and O3, where Earth's altitude profile differs sharply
    from uniform, the function builds:

      - **H2O**: :class:`TroposphericMmr` with the supplied VMR below
        the cold trap at ``P = 0.1 bar`` and a thousandth of it above.
      - **O3**: :class:`StratosphericPeakMmr` around ``P = 10 mbar``
        (standard deviation 0.5 dex). Its peak is 18 times the supplied VMR,
        so that a column down to 1 bar holds as much O3 as with a uniform one.

    Args:
        vmrs: ``{name: VMR}``; H2O VMR is interpreted as the
            tropospheric value, O3 VMR as the mean over the column.
        K: Number of planets (per-planet broadcasting).
        bulk_gas: Implicit residual gas name.

    Returns:
        ``{name: AbstractMmrProfile}`` ready to pass as ``species=`` to
        :class:`Atmosphere`.
    """
    mmrs = vmr_dict_to_mmr_dict(vmrs, bulk_gas=bulk_gas)
    profiles: dict[str, AbstractMmrProfile] = {}
    for name, mmr in mmrs.items():
        log_mmr_val = float(jnp.log10(mmr))
        if name == "H2O":
            profiles[name] = TroposphericMmr(
                log_mmr_below=jnp.full((K,), log_mmr_val),
                log_mmr_above=jnp.full((K,), log_mmr_val - _H2O_COLD_TRAP_DECADES_DROP),
                log_pressure_step_bar=jnp.full(
                    (K,), float(jnp.log10(_H2O_COLD_TRAP_PRESSURE_BAR))
                ),
                log_transition_width_decades=jnp.full(
                    (K,), _H2O_COLD_TRAP_WIDTH_DECADES
                ),
            )
        elif name == "O3":
            profiles[name] = StratosphericPeakMmr(
                log_peak_mmr=jnp.full((K,), log_mmr_val - log10(_O3_MEAN_OVER_PEAK)),
                log_peak_pressure_bar=jnp.full(
                    (K,), float(jnp.log10(_O3_PEAK_PRESSURE_BAR))
                ),
                log_sigma_decades=jnp.full((K,), _O3_PEAK_SIGMA_DECADES),
            )
        else:
            profiles[name] = ConstantMmr(log_mmr=jnp.full((K,), log_mmr_val))
    return profiles


__all__ = [
    "EARTH_ARCHEAN_VMRS",
    "EARTH_EARLY_PROTEROZOIC_VMRS",
    "EARTH_LATE_PROTEROZOIC_VMRS",
    "EARTH_MODERN_VMRS",
    "vmr_dict_to_earth_profile_dict",
    "vmr_dict_to_log_mmr_dict",
    "vmr_dict_to_mmr_dict",
]
