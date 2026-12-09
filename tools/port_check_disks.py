"""One-off port check of from_augereau and from_exovista against legacy references.

The references are the images and leaf derivatives of the legacy GraterDisk and
ExovistaParametricDisk captured before the line-of-sight rewrite
(``tests/data/legacy_disk_references.npz``). Each case is rebuilt as a
ParametricDisk through its constructor and rendered on the same grid; leaf
derivatives are central differences of the constructor in the legacy leaf,
since the constructors read their inputs on the host. The stated changes are
the C2 support ramps in place of ExoVista's hard edges (the Grater case was
captured with the same ramps) and the window of the new integrator.

Run from the skyscapes root::

    python -m tools.port_check_disks float64
    python -m tools.port_check_disks float32

It prints the largest absolute difference over the peak of each stored key.
"""

import sys

from hwoutils.precision import enable_x64

PRECISION = sys.argv[1] if len(sys.argv) > 1 else "float64"
enable_x64(PRECISION == "float64")

import numpy as np  # noqa: E402
from zodi import DensityDust  # noqa: E402

from skyscapes.disk import from_augereau, from_exovista  # noqa: E402
from tests.test_parametric_disk import (  # noqa: E402
    _LEGACY_PATH,
    LEGACY_CASES,
    LEGACY_EXOVISTA,
    LEGACY_GRATER,
    legacy_image,
)

# The legacy ExoVista edges are hard; the port ramps them over 0.1 AU.
EXOVISTA_TAPER_AU = 0.1
REFERENCE_WAVELENGTH_NM = 550.0
# Relative central-difference step of a leaf in each precision.
STEP = {"float64": 1e-5, "float32": 3e-3}[PRECISION]


def ported(kind, n_nodes, **moved):
    """The ParametricDisk of one legacy case, with some legacy leaves moved."""
    if kind == "grater":
        params = {**LEGACY_GRATER, **moved}
        taper = params.pop("cutoff_width_AU")
        return from_augereau(
            **params,
            taper_width_AU=taper,
            amplitude=DensityDust(
                level=1.0, profile_id="grater-1999", calibration_id="unit-profile"
            ),
            reference_wavelength_nm=REFERENCE_WAVELENGTH_NM,
            n_los_nodes=n_nodes,
        )
    params = {**LEGACY_EXOVISTA, **moved}
    return from_exovista(
        **params,
        taper_width_AU=EXOVISTA_TAPER_AU,
        amplitude=DensityDust(
            level=1.0, profile_id="exovista-parametric", calibration_id="unit-profile"
        ),
        reference_wavelength_nm=REFERENCE_WAVELENGTH_NM,
        n_los_nodes=n_nodes,
    )


def main():
    """Print each key's largest difference over its peak."""
    stored = np.load(_LEGACY_PATH)
    print(f"lane {PRECISION}")
    for name, (kind, inclination, n_nodes, step, leaves) in LEGACY_CASES.items():
        base = LEGACY_GRATER if kind == "grater" else LEGACY_EXOVISTA
        values = {"image": legacy_image(ported(kind, n_nodes), inclination, step)}
        for leaf in leaves:
            delta = STEP * abs(base[leaf])
            images = [
                legacy_image(
                    ported(kind, n_nodes, **{leaf: base[leaf] + sign * delta}),
                    inclination,
                    step,
                )
                for sign in (1.0, -1.0)
            ]
            values[f"d_{leaf}"] = (images[0] - images[1]) / (2 * delta)
        for key, value in values.items():
            reference = stored[f"{PRECISION}/{name}/{key}"]
            peak = np.abs(reference).max()
            error = np.abs(np.asarray(value) - reference).max() / peak
            print(f"{name:14s} {key:12s} max |port - legacy| / peak = {error:.2e}")


if __name__ == "__main__":
    main()
