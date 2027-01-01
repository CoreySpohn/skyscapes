"""The air of the Earth, now and at three earlier times.

Each ``EARTH_*_VMRS`` maps a molecule to its part of the molecules, the volume mixing
ratio. :func:`vmr_dict_to_earth_profile_dict` turns one into the ``gases`` of an
:class:`~skyscapes.physical_model.atmosphere.Atmosphere`.

The modern H2O, O2 and O3 are the column means of Feng et al. (2018,
AJ 155, 200). The Late Proterozoic CO2, CH4, O2 and N2O are those of
Kaltenegger et al. (2007, ApJ 658, 598, Table 1) 2.0 Gyr ago, and the Early
Proterozoic O2 is theirs 2.4 Gyr ago. The source of the other values is not
recorded: check them before you rest a result on them.
"""

from __future__ import annotations

from math import erfc, exp, log, log10, pi, sqrt

from hwoutils.leaves import require_range

from .gases import (
    AbstractGasProfile,
    ConstantProfile,
    PartialPressureProfile,
    StratosphericPeakProfile,
    TroposphericProfile,
)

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


# Water freezes out at the tropopause [bar], where its share falls by a thousand.
_H2O_COLD_TRAP_PRESSURE_BAR = 0.1
_H2O_COLD_TRAP_DECADES_DROP = 3.0
_H2O_COLD_TRAP_WIDTH_DECADES = 0.2  # sharpness of the sigmoid

# The share of ozone is largest at 10 mbar, about 30 km.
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
    ground_pressure_bar: float = 1.0,
    bulk_gas: str = "N2",
) -> dict[str, AbstractGasProfile]:
    """Gases with the heights that they have on the Earth.

    - **H2O** has its share below the cold trap at 0.1 bar, and a thousandth above it.
    - **O3** is a bell around 10 mbar, 0.5 decades wide. Its peak is 18 times the share
      given, so that a column down to 1 bar holds as much as with an even one.
    - All others are mixed evenly.
    - The bulk gas takes the pressure at the ground that the others leave.

    Args:
        vmrs: Part of the molecules of each gas: of water below the cold trap, of ozone
            as a mean over the column.
        ground_pressure_bar: Pressure at the ground [bar].
        bulk_gas: The gas that fills the rest.

    Returns:
        ``gases`` of an ``Atmosphere``, the bulk gas among them.
    """
    for name, vmr in vmrs.items():
        require_range(f"the VMR of {name}", vmr, 0.0, 1.0)
    if bulk_gas in vmrs:
        raise ValueError(f"{bulk_gas} fills the rest: leave it out of vmrs")
    profiles: dict[str, AbstractGasProfile] = {}
    rest = 1.0
    for name, vmr in vmrs.items():
        log_vmr = log10(vmr) if vmr > 0 else -float("inf")
        if name == "H2O":
            profile = TroposphericProfile(
                log_vmr,
                log_vmr - _H2O_COLD_TRAP_DECADES_DROP,
                log10(_H2O_COLD_TRAP_PRESSURE_BAR),
                _H2O_COLD_TRAP_WIDTH_DECADES,
            )
        elif name == "O3":
            profile = StratosphericPeakProfile(
                log_vmr - log10(_O3_MEAN_OVER_PEAK),
                log10(_O3_PEAK_PRESSURE_BAR),
                _O3_PEAK_SIGMA_DECADES,
            )
        else:
            profile = ConstantProfile(log_vmr)
        profiles[name] = profile
        rest -= float(profile.number_share(ground_pressure_bar))
    if rest <= 0:
        raise ValueError(f"the shares leave nothing for {bulk_gas} at the ground")
    return profiles | {
        bulk_gas: PartialPressureProfile(log10(ground_pressure_bar * rest))
    }


__all__ = [
    "EARTH_ARCHEAN_VMRS",
    "EARTH_EARLY_PROTEROZOIC_VMRS",
    "EARTH_LATE_PROTEROZOIC_VMRS",
    "EARTH_MODERN_VMRS",
    "vmr_dict_to_earth_profile_dict",
]
