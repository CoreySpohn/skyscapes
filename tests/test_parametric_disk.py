"""Parametric disk system: components, line-of-sight integrator and readers."""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
from hwoutils.testing import PeakRtol, stored_reference
from zodi import DensityDust

from skyscapes.disk import ExovistaParametricDisk, GraterDisk
from tests.conftest import radiance, sky_grid

_LEGACY_PATH = Path(__file__).parent / "data" / "legacy_disk_references.npz"
_REGEN = "SKYSCAPES_REGEN_GOLDEN"

# Legacy disks captured on the kernel they were written for. The Grater ring is
# chromatic between its knots and tapered; the ExoVista component keeps its hard
# support edges. Both are read at 550 nm, between their wavelength knots. The
# ExoVista derivatives are taken for leaves that move no slope break: a leaf that
# moves one (r0_AU, hor) has a quadrature derivative that converges only at a few
# percent of its peak at 1025 nodes.
LEGACY_GRATER = dict(
    sma_AU=0.7,
    alpha_in=5.0,
    alpha_out=-5.0,
    ksi0_AU=0.035,
    gamma=2.0,
    beta=1.0,
    rmin_AU=0.15,
    rmax_AU=2.5,
    wavelengths_nm=(400.0, 700.0, 1000.0),
    g_HG_grid=(0.2, 0.35, 0.5),
    Ag_grid=(0.6, 0.5, 0.45),
    cutoff_width_AU=0.1,
)
LEGACY_EXOVISTA = dict(
    r0_AU=20.0,
    dror=0.1,
    rinner_AU=2.0,
    hor=0.05,
    eta=1.0,
    g0=0.9,
    g1=0.6,
    g2=0.0,
    w0=0.7,
    w1=0.25,
    w2=0.05,
    rmin_AU=0.5,
    rmax_AU=80.0,
    wavelengths_nm=(400.0, 1000.0),
    Ag_grid=(0.6, 0.4),
)
# name: (kind, inclination [deg], Gauss-Legendre nodes, pixel step [arcsec],
# the two leaves whose image derivatives are stored).
LEGACY_CASES = {
    "grater_i60": ("grater", 60.0, 96, 0.015, ("sma_AU", "alpha_out")),
    "grater_i90": ("grater", 90.0, 257, 0.015, ("sma_AU", "alpha_out")),
    "exovista_i60": ("exovista", 60.0, 257, 0.3, ("g0", "eta")),
}
LEGACY_POSITION_ANGLE_DEG = 60.0
LEGACY_WAVELENGTH_NM = 550.0
LEGACY_DIST_PC = 10.0


def legacy_disk(kind, n_nodes):
    """Build a legacy disk of one kind with a unit density amplitude."""
    if kind == "grater":
        params = {k: jnp.asarray(v) for k, v in LEGACY_GRATER.items()}
        return GraterDisk(
            amplitude=DensityDust(
                level=1.0, profile_id="grater-1999", calibration_id="unit-profile"
            ),
            n_slices_los=n_nodes,
            **params,
        )
    params = {k: jnp.asarray(v) for k, v in LEGACY_EXOVISTA.items()}
    return ExovistaParametricDisk(
        amplitude=DensityDust(
            level=1.0, profile_id="exovista-parametric", calibration_id="unit-profile"
        ),
        n_slices_los=n_nodes,
        **params,
    )


def legacy_image(disk, inclination_deg, step):
    """Unit-illumination radiance of a legacy or parametric disk on 16 x 16 pixels."""
    return radiance(
        disk,
        jnp.asarray(LEGACY_WAVELENGTH_NM),
        0.0,
        inclination_deg,
        LEGACY_POSITION_ANGLE_DEG,
        grid=sky_grid(16, 16, step),
        dist_pc=LEGACY_DIST_PC,
    )


def _legacy_values():
    """Images and leaf derivatives of the legacy wrappers, by stored key."""
    values = {}
    for name, (kind, inclination, n_nodes, step, leaves) in LEGACY_CASES.items():
        disk = legacy_disk(kind, n_nodes)
        render = eqx.filter_jit(lambda d, i=inclination, s=step: legacy_image(d, i, s))
        values[f"{name}/image"] = render(disk)
        for leaf in leaves:

            def along(value, leaf=leaf, disk=disk, render=render):
                return render(eqx.tree_at(lambda d: getattr(d, leaf), disk, value))

            point = getattr(disk, leaf)
            _, tangent = jax.jvp(along, (point,), (jnp.ones_like(point),))
            values[f"{name}/d_{leaf}"] = tangent
    return values


def _legacy_bound(key):
    """Peak-relative bound of a stored legacy key; basis in the test docstring."""
    return PeakRtol(5e-5 if key.startswith("exovista") else 1e-6)


@vv.regression
def test_legacy_wrappers_match_their_captured_references(precision):
    """Fails if the legacy disks drift from their pre-rewrite images or derivatives.

    References: images and forward derivatives for two leaves per case, captured
    from the legacy kernel before any change and stored per precision lane.
    Tolerance basis: spike. The rewritten integrator places its nodes on a
    different (conservative) window, so the difference is the quadrature error
    of each rule. Grater, 1e-6 of each key's peak: measured 6e-8 in float64
    (the omitted exp(-16) tails of the two windows differ by 8.5e-9) and 3e-7
    in float32 (summation roundoff). ExoVista, 5e-5: measured 1.35e-5 in both
    lanes, the 257-node error of its hard support edges and slope breaks
    (3.2e-5 against 1025 nodes on the legacy kernel itself).
    """
    stored_reference(_LEGACY_PATH, precision, _legacy_values(), _legacy_bound, _REGEN)
