---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Physical models

Orbits say where a planet is, but not how much light reaches the telescope
from there. That depends on how the planet scatters its star's light, and on
whether it emits light of its own. A physical model is the rule that turns a
planet's geometry into that light. `skyscapes.physical_model` provides the
models attached to every {class}`~skyscapes.scene.Planet`, from a Lambert
sphere to radiative transfer. Let's see what one returns before listing them.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from skyscapes.physical_model import (
    BlackbodyPhysicalModel,
    GridPhysicalModel,
    LambertianPhysicalModel,
    SumPhysicalModel,
)
from skyscapes.scene import BlackbodyStar

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
```

## One planet, two kinds of light

Take an Earth-sized planet at 1 AU from a Sun-like star 10 pc away, seen at a
phase angle of 90 degrees. The reflected component is a Lambert sphere with
geometric albedo 0.3. The thermal component is a 288 K blackbody. Each model
returns the photon flux density at the observer, in photons s$^{-1}$ m$^{-2}$
nm$^{-1}$, through the same method.

```{code-cell} ipython3
star = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)
reflected = LambertianPhysicalModel(Ag=jnp.array([0.3]))
thermal = BlackbodyPhysicalModel(teff_K=jnp.array([288.0]))
total = SumPhysicalModel((reflected, thermal))
print(total)

geometry = dict(
    phase_angle_rad=jnp.full((1, 1), jnp.pi / 2),
    star_planet_distance_AU=jnp.ones((1, 1)),
    Rp_Rearth=jnp.ones(1),
    time_d=jnp.zeros(1),
    star=star,
    dist_pc=10.0,
)
wavelength_nm = jnp.logspace(2.8, 4.3, 200)

fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
for label, model in (("reflected", reflected), ("thermal", thermal), ("sum", total)):
    flux = jax.vmap(lambda w: model.photon_flux_density(w, **geometry))(wavelength_nm)
    ax.loglog(wavelength_nm / 1e3, flux[:, 0, 0], label=label)
ax.set_ylim(1e-9, 1e-3)
ax.set_xlabel("Wavelength [micron]")
ax.set_ylabel("Photon flux density [ph/s/m$^2$/nm]")
ax.legend()
plt.show()
```

Reflected starlight dominates in the optical and near infrared, and the planet's own
emission takes over beyond a few microns. The sum is the planet an observer sees
across both.

## Estimating the reflected light by hand

The reflected curve can be written down without the library. At full
phase the planet presents its whole lit disk; a Lambert sphere of geometric
albedo $A_g$ is then $A_g (R_p/a)^2$ times as bright as the star, and the
Lambert phase function dims it away from full phase. The next cell computes
that estimate and compares it with the model's contrast across phase angle.
The phase angle $\beta$ is the one defined on orbix's
[conventions page](https://orbix.readthedocs.io/en/latest/explanation/conventions.html).

```{code-cell} ipython3
import numpy as np
from hwoutils.constants import AU2m, Rearth2m

beta = jnp.linspace(0.0, jnp.pi * 0.98, 40)
by_hand = (
    0.3 * (Rearth2m / AU2m) ** 2
    * (jnp.sin(beta) + (jnp.pi - beta) * jnp.cos(beta)) / jnp.pi
)
contrast = reflected.contrast_at_time(
    phase_angle_rad=beta[None, :],
    star_planet_distance_AU=jnp.ones((1, 40)),
    wavelength_nm=550.0,
    Rp_Rearth=jnp.ones(1),
    time_d=jnp.zeros(40),
    star=star,
    dist_pc=10.0,
)[0]
print("full-phase contrast, model:", float(contrast[0]))
print("full-phase contrast, by hand:", float(by_hand[0]))
print("largest relative difference:", float(jnp.max(jnp.abs(contrast / by_hand - 1.0))))

fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
ax.semilogy(np.rad2deg(beta), contrast, label="model")
ax.semilogy(np.rad2deg(beta[::4]), by_hand[::4], "o", label="by hand")
ax.set_xlabel("Phase angle [deg]")
ax.set_ylabel("Planet-to-star contrast")
ax.legend()
plt.show()
```

The estimate is the formula the model implements, so agreement to rounding shows
that the library computes what it says, not that the formula is right. The
[first scene tutorial](../tutorials/first_scene.md) derives the Lambert phase function
a second way, by summing over a sphere of patches, and matches it to the same curve.
The contrast at full phase is about five ten-billionths for an Earth twin. Any other
model on this page can be checked against a limit with a closed form in the same way.

## Two questions a model answers

Every model answers two questions, and the scene asks them for you.

- The flux: `photon_flux_density(wavelength_nm, phase_angle_rad=...,
  star_planet_distance_AU=..., Rp_Rearth=..., time_d=..., star=..., dist_pc=...)`
  returns photons s$^{-1}$ m$^{-2}$ nm$^{-1}$, shape `(K, T) + wavelength_nm.shape`.
  `Scene.planet_flux_densities` calls it with a scalar wavelength and returns
  `(K, T)`.
- The contrast: `contrast_at_time(phase_angle_rad, star_planet_distance_AU,
  wavelength_nm, Rp_Rearth, time_d=..., star=..., dist_pc=...)` returns the
  planet-to-star flux ratio $f_p / f_*$, shape `(K, T)`. `Scene.contrasts` calls it.

The two are linked by the star's flux. The next cell asks the Lambert model
for both at one geometry and divides.

```{code-cell} ipython3
one = dict(
    phase_angle_rad=jnp.full((1, 1), jnp.pi / 2),
    star_planet_distance_AU=jnp.ones((1, 1)),
    Rp_Rearth=jnp.ones(1),
    time_d=jnp.zeros(1),
    star=star,
    dist_pc=10.0,
)
flux = reflected.photon_flux_density(jnp.array(550.0), **one)
ratio = reflected.contrast_at_time(wavelength_nm=550.0, **one)
star_flux = star.photon_flux_density(jnp.array(550.0), jnp.zeros(1), dist_pc=10.0)
print("planet flux:", flux.shape, float(flux[0, 0]))
print("contrast:", ratio.shape, float(ratio[0, 0]))
print("flux / star flux:", float(flux[0, 0] / star_flux))
```

The base implementation multiplies the contrast by the star's photon flux to get
the flux. A thermal model does the reverse: it computes the observer flux
directly, which needs the observer distance but not a defined stellar spectrum,
and derives the contrast by dividing by the star's flux. The default
`contrast_at_time` ignores time and forwards to the phase-dependent `contrast`, so
phase-only models keep their behavior. A model whose contrast needs the date or the
star derives from `AbstractTimedModel`, which refuses `contrast` and divides the
model's own flux by the star's.

Each model carries per-planet parameters as JAX arrays of length $K$. The planet
radius is passed in at call time from the host `Planet`, and the model does not
store it. Planets with different model classes go in `Scene.planets` as one
`Planet` per class; [source models](source_models.md) covers the grouping.
Integrals over a band are not the model's job: consumers integrate photon
densities with `optixstuff.spectral.Quadrature` (see
[band integrals](band_integrals.md)).

## Contrast at one wavelength

`scene.contrasts(550.0, time_d)` returns the linear contrast with shape
`(K, T)`. A valid planet can be dark. Padded slots also have zero contrast,
so apply `scene.valid` before computing a magnitude.

If the measured quantity is $A_g R_p^2$, pass it in square AU, one value per
planet, to `skyscapes.scene.lambertian_from_area(ephemeris, albedo_area_AU2)`
with an orbix ephemeris. It uses body order and treats every planet as valid.
Evaluating the area directly gives a finite slope even at zero.

## The hierarchy

```mermaid
flowchart LR
    APM[AbstractPhysicalModel]

    subgraph closed ["Closed form"]
        direction TB
        LPM[LambertianPhysicalModel]
        BB[BlackbodyPhysicalModel]
    end

    subgraph table ["Tabulated"]
        direction TB
        GPM[GridPhysicalModel]
        TPM[TimeSeriesPhysicalModel]
        PPM[PrecomputedPhysicalModel]
    end

    subgraph rt ["Radiative transfer"]
        direction TB
        EXO[ExoJaxPhysicalModel]
        EM[ExoJaxEmissionModel]
    end

    subgraph comb ["Combination"]
        SUM[SumPhysicalModel]
    end

    APM --> closed
    APM --> table
    APM --> rt
    APM --> comb
```

## Variants and when to use them

### `SumPhysicalModel`

Add two or more radiative contributions for the same planet, sharing its
radius, orbit geometry and host star. Components are a nonempty tuple;
their parameters remain differentiable JAX leaves.

```python
import jax.numpy as jnp
from skyscapes.physical_model import (
    BlackbodyPhysicalModel,
    GridPhysicalModel,
    LambertianPhysicalModel,
    SumPhysicalModel,
)

model = SumPhysicalModel(
    (
        LambertianPhysicalModel(Ag=jnp.array([0.3])),
        BlackbodyPhysicalModel(teff_K=jnp.array([288.0])),
    )
)
```

One planet has one atmosphere. ExoJAX components built from the same
`Atmosphere` record hand it to the sum, which holds it once at
`model.atmosphere`; `model.parts` gives each component with it again.
Components built from two records are refused.

Its photon flux is the component sum, and `contrast_at_time` divides that
sum by stellar flux. An empty tuple raises `ValueError`. The phase-only
`contrast` call requires callers to use the time-aware method with a star.

### `BlackbodyPhysicalModel` and `ExoJaxEmissionModel`

`BlackbodyPhysicalModel` emits a uniform Planck disk at `teff_K`.
`ExoJaxEmissionModel` computes atmospheric thermal emission; see the
[thermal-emission how-to](../how-to/thermal_emission.md). Both implement
the common flux interface without normalizing by the star first.

The blackbody uses the common `photon_flux_density` interface with geometry
and stellar context. ExoJAX's `flux_density_jy`
continues to return `(W, K)` in Jy.

### `LambertianPhysicalModel`

Lambert phase function with constant geometric albedo. No wavelength
dependence; analytic and fast.

```python
import jax.numpy as jnp
from skyscapes.physical_model import LambertianPhysicalModel

model = LambertianPhysicalModel(Ag=jnp.array([0.3]))
```

**Use for**: first-pass forward modeling, sandbox / debugging,
closed-form sanity checks. Most-used variant in early-stage work.

### `GridPhysicalModel`

Wraps an externally computed contrast cube over `(wavelength, phase_angle)`
per planet. `held` says what the cube holds along wavelength: `"linear"` for
points of a curve, `"bins"` for means over bins, with `knots` their edges and one
row fewer (see [Bring a spectrum](source_models.md#bring-a-spectrum)). Phase is read with
straight lines. The read is differentiable. A phase outside the range of
`phase_angle_deg` raises an error even under `jit`.
`from_exovista` uses this model for legacy files
under `planet_spectra="auto"`, or for any supported layout when
`planet_spectra="phase"` is explicitly selected.

```python notest
import jax.numpy as jnp
import numpy as np
from skyscapes.physical_model import GridPhysicalModel

model = GridPhysicalModel(
    knots=np.linspace(400, 1000, 60),  # (n_wl,), static host knots
    phase_angle_deg=jnp.linspace(0, 180, 19),  # (n_phase,)
    contrast_grid=jnp.full((1, 60, 19), 1e-10),  # (K, n_wl, n_phase)
    held="linear",  # or "bins", with n_wl + 1 edges as knots
)
```

A grid built from the Lambert contrast on a coarse phase grid shows what
the interpolation costs. The cell queries it between the nodes and compares
with the closed form.

```{code-cell} ipython3
phase_nodes = jnp.linspace(0.0, jnp.pi, 19)
nodes = reflected.contrast_at_time(
    phase_angle_rad=phase_nodes[None, :],
    star_planet_distance_AU=jnp.ones((1, 19)),
    wavelength_nm=550.0,
    Rp_Rearth=jnp.ones(1),
    time_d=jnp.zeros(19),
    star=star,
    dist_pc=10.0,
)
table = GridPhysicalModel(
    knots=np.linspace(400.0, 1000.0, 13),
    phase_angle_deg=jnp.rad2deg(phase_nodes),
    contrast_grid=jnp.tile(nodes[0][None, None, :], (1, 13, 1)),
    held="linear",
)
print(table)
query = jnp.deg2rad(jnp.array([[37.0, 100.0]]))
shared = dict(
    star_planet_distance_AU=jnp.ones((1, 2)),
    Rp_Rearth=jnp.ones(1),
    time_d=jnp.zeros(2),
    star=star,
    dist_pc=10.0,
)
interpolated = table.contrast_at_time(phase_angle_rad=query, wavelength_nm=550.0, **shared)
exact = reflected.contrast_at_time(phase_angle_rad=query, wavelength_nm=550.0, **shared)
print("interpolated:", interpolated[0])
print("closed form: ", exact[0])
```

The nodes, the table's interpolation between them and the closed form are drawn below,
with the two queries marked. Underneath is the interpolation error, as a percentage of the
peak contrast, for this table and for a coarser one of seven nodes.

```{code-cell} ipython3
fine = jnp.linspace(0.0, jnp.pi * 0.98, 200)
fine_args = dict(
    star_planet_distance_AU=jnp.ones((1, 200)),
    Rp_Rearth=jnp.ones(1),
    time_d=jnp.zeros(200),
    star=star,
    dist_pc=10.0,
)
closed = reflected.contrast_at_time(phase_angle_rad=fine[None, :], wavelength_nm=550.0, **fine_args)[0]
tabulated = table.contrast_at_time(phase_angle_rad=fine[None, :], wavelength_nm=550.0, **fine_args)[0]
coarse_nodes = jnp.linspace(0.0, jnp.pi, 7)
coarse_values = reflected.contrast_at_time(
    phase_angle_rad=coarse_nodes[None, :],
    star_planet_distance_AU=jnp.ones((1, 7)),
    wavelength_nm=550.0,
    Rp_Rearth=jnp.ones(1),
    time_d=jnp.zeros(7),
    star=star,
    dist_pc=10.0,
)
coarse_table = GridPhysicalModel(
    knots=np.linspace(400.0, 1000.0, 13),
    phase_angle_deg=jnp.rad2deg(coarse_nodes),
    contrast_grid=jnp.tile(coarse_values[0][None, None, :], (1, 13, 1)),
    held="linear",
)
coarse_tabulated = coarse_table.contrast_at_time(
    phase_angle_rad=fine[None, :], wavelength_nm=550.0, **fine_args
)[0]

fig, axes = plt.subplots(
    2, 1, figsize=(6.4, 4.6), sharex=True, layout="constrained", gridspec_kw={"height_ratios": [2.2, 1]}
)
axes[0].plot(np.rad2deg(fine), closed / 1e-10, color="gray", label="closed form")
axes[0].plot(np.rad2deg(fine), tabulated / 1e-10, "--", label="table")
axes[0].plot(np.rad2deg(phase_nodes), nodes[0] / 1e-10, "o", ms=4, color="k", label="nodes")
axes[0].plot(np.rad2deg(query[0]), interpolated[0] / 1e-10, "s", mfc="none", color="k", label="queries")
axes[0].set_ylabel(r"Contrast [$10^{-10}$]")
axes[0].legend(frameon=False)
axes[1].plot(np.rad2deg(fine), (tabulated - closed) / closed.max() * 100.0, label="19 nodes")
axes[1].plot(
    np.rad2deg(fine), (coarse_tabulated - closed) / closed.max() * 100.0, color="gray", label="7 nodes"
)
axes[1].legend(frameon=False, ncols=2, loc="lower right")
axes[1].set_xlabel("Phase angle [deg]")
axes[1].set_ylabel("Table error\n[% of peak]")
plt.show()
```

The 100 degree query sits on a node, so it matches the closed form exactly. The 37
degree query sits between nodes and is off by under a fifth of a percent, so a table
needs nodes dense enough for the curve it holds.

**Use for**: tabulated atmospheres from grid-based RT codes;
phase-only ExoVista approximations; comparison studies; when you have a
`(wl, phase) -> contrast` LUT and want it integrated with the rest of
the pipeline.

### `TimeSeriesPhysicalModel`

Preserves an externally computed contrast history on a
`(wavelength, days from the scene epoch)` grid for each planet. `held` says what
the table holds along wavelength, as for `GridPhysicalModel`. Linear interpolation
in time uses the recorded physical times, including unevenly spaced epochs.
Two epochs with the same orbital phase can retain different contrasts.
Phase angle, distance, and radius are accepted for interface
compatibility but are ignored: their effects are already encoded in
the tabulated planet-to-star flux ratios.
Its `photon_flux_density` therefore multiplies the interpolated contrast
by the host star's flux at each epoch, retaining the table's semantics.

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from skyscapes.physical_model import TimeSeriesPhysicalModel

model = TimeSeriesPhysicalModel(
    wavelengths_nm=jnp.array([500.0, 600.0]),
    times_d=jnp.array([0.0, 1.0]),
    contrast_grid=jnp.array([[[1e-10, 2e-10], [3e-10, 4e-10]]]),
    # contrast_grid shape: (K=1, W=2, T=2)
    held="linear",
)
contrast = model.contrast_at_time(
    phase_angle_rad=jnp.array([[0.4, 0.4]]),
    star_planet_distance_AU=jnp.ones((1, 2)),
    wavelength_nm=550.0,
    Rp_Rearth=jnp.ones(1),
    time_d=jnp.array([0.0, 1.0]),
)
# contrast: [[2e-10, 3e-10]], despite the identical phase angles
```

Both grids must be finite, nonempty, and strictly increasing. The
contrast cube must have shape `(K, W, T)` and contain finite,
nonnegative values. Linear interpolation preserves nonnegativity
within the table. Float32 contrast storage is retained; query
arithmetic promotes the inputs to a common dtype. Both `times_d` and
query `time_d` are days from the owning scene epoch. Convert absolute
dates on the host with `scene.epoch.days(jd=...)` before transfer to JAX.

With multiple epochs, queries outside the recorded time range return
NaN. A single epoch represents a static snapshot and is valid at any
finite time. Wavelength support is always bounded; a single
wavelength is valid only at that wavelength. Calling `contrast`
without time raises `ValueError` and directs the caller to
`contrast_at_time`.

**Use for**: recorded variability or other contrast histories that are
not single-valued functions of orbital phase. `from_exovista` selects
this model automatically for the newer FITS layout with a starspot
extension, including v2.6, and supports `planet_spectra="time"` for
older files. This retains the supplied history without inventing
evolution beyond its time range. The `"phase"` option remains an
explicit phase-only approximation.

### `ExoJaxPhysicalModel`

Reflected light of one plane-parallel column, computed from first principles.
What the planet is (gravity, gas mass mixing ratios, bulk gas, temperatures,
clouds, ground) is one `Atmosphere` record, which `ExoJaxEmissionModel` reads
too. The usual entry point is `ExoJaxPhysicalModel.from_default_setup`, which
takes the record and the grid. One of its arguments, `directions`,
has no default: it says how the atmosphere is lit (see the next section).

Line opacities need float64. The line list of a gas is downloaded from HITRAN, a database of molecular lines,
the first time that it is used, to `~/.cache/skyscapes/exojax`. A model using only tabulated cross sections supports either
precision.

A gas is the mixture of isotopologues found on Earth, molecules with other isotopes of the same elements. All of them are read, and
HITRAN's line strengths hold their terrestrial shares already. The rare ones count for more than their share: in the band of oxygen at
760 nm they have 0.5 percent of the strength, but an Earth would be 8 percent brighter at the bottom of the band without them,
in a bin at a resolution of 140. The lines of $^{16}$O$_2$ are black there, and those of $^{16}$O$^{18}$O lie between them.

The lines are added up anew in every layer, each with the strength, the width and the place that it has at the temperature and
the pressure there. A line is wide because molecules collide, and its width depends on what they collide with. HITRAN gives two
widths, one in air and one in the pure gas, and the model takes each by its share: where 1 percent of the molecules are water,
a line of water has 0.99 times the first and 0.01 times the second. For water the second is five times the first. So a wet
atmosphere has wider lines, and a wide line takes away more light than a narrow one of the same strength. Without this, an
Earth with 0.3 percent of water would be 1 percent too bright in the band at 940 nm, and one with 3 percent of water 14 percent.

Left out are

- **collisions with other gases than air.** Everything that is not the gas itself broadens its lines as air does. In an atmosphere
  of carbon dioxide the lines of water are wider than that, and HITRAN lists no widths for this pair. If they are 1.5 to 2 times as
  wide as in air, a planet with one bar of CO2 and 0.3 percent of water is 1.3 to 1.7 times too bright here in the band at
  940 nm, and 5 to 9 percent in that at 820 nm. Do not read an amount of water off such a planet with this model.
- the **continuum** of water and the mixing of close lines.

**Pairs of colliding molecules** absorb only if `cia_pairs` names them, because the
[HITRAN files](https://hitran.org/cia/) have to be fetched by hand (see
[thermal emission](../how-to/thermal_emission.md#collision-induced-absorption)). Two
molecules of oxygen absorb together near 477, 578, 630, 1066 and 1266 nm, and the depth
goes as the square of the density of the air. So these bands tell much oxygen under a high
pressure from little. In clear air, for light that crosses 3 times the vertical depth, the
pair takes away

| Air of 1 bar | 477 nm | 578 nm | 630 nm | 1066 nm | 1266 nm |
|---|---:|---:|---:|---:|---:|
| Earth, 21 percent of oxygen | 0.03 | 0.05 | 0.03 | 0.05 | 0.08 |
| pure oxygen | 0.43 | 0.61 | 0.46 | 0.67 | 0.83 |

of the light. A model without the pair takes the second planet for one with another gas.
Pairs of oxygen and nitrogen take 0.12 at 1267 nm on an Earth. `model.left_out()` lists
what a model lacks, with sizes, and names the pairs first.

The model was compared with a complete sum, a Voigt function for each line in each layer. These are the largest differences of the
light sent back in the bands of water, averaged at a resolution of 140, in parts per thousand:

| Atmosphere of 1 bar | 720 nm | 820 nm | 940 nm | 1130 nm | 1380 nm | 1870 nm |
|---|---:|---:|---:|---:|---:|---:|
| Earth, 0.3 percent of water | 0.6 | 0.5 | 0.9 | 1.0 | 1.0 | 0.9 |
| The same with 3 percent | 0.8 | 1.1 | 0.9 | 0.8 | 0.6 | 0.6 |
| CO2 with 0.3 percent of water, both broadened as said above | 0.4 | 0.4 | 0.8 | 1.2 | 1.9 | 0.6 |

(Where less than 5 percent of the light is left, they are parts of those 5 percent.) In the band of oxygen at 760 nm the difference is 0.5, in
those of CO2 at most 3, and at a resolution of 1000 all are at most 5. These are for one model from 700 to 2000 nm. A model of a narrow range
leaves out lines more than 600 cm$^{-1}$ beyond its ends. Between the bands, where only the far wings of their lines absorb, it is
brighter for that, by up to 5 parts per thousand for the Earth and 50 for the wet one at 1.6 microns. Neither is the truth
there: so far from its center a line is no Lorentz curve any more, and what is there in its place is the continuum.

```python notest
import jax.numpy as jnp
from hwoutils.precision import enable_x64
from skyscapes.physical_model import ExoJaxPhysicalModel
from skyscapes.physical_model.exojax import (
    Atmosphere,
    FlatSurface,
    PowerLawTPProfile,
)

enable_x64()

air = Atmosphere(
    species={"H2O": jnp.array([-4.0]), "CO2": jnp.array([-3.5])},
    tp_profile=PowerLawTPProfile(
        T_eq_K=jnp.array([288.0]), T_alpha=jnp.array([0.0])
    ),
    surface=FlatSurface(log_albedo=jnp.array([-1.0])),
    log_gravity_cgs=jnp.array([2.99]),
)
atmosphere_model = ExoJaxPhysicalModel.from_default_setup(
    air, directions=6, low_nm=400.0, high_nm=1000.0
)
```

**Use for**: research-grade physics; retrievals on real atmospheric
composition; joint atmosphere + orbit fitting workflows.

The first call downloads the line lists from HITRAN, 90 MB for water. The lines are summed each time that the
spectrum is computed (`PrecomputedPhysicalModel` below keeps the result). A fit of the amounts of the gases at fixed
temperatures is faster with `ExoJaxPhysicalModel.for_retrieval`, which sums them once, for three shares of each gas, and
reads between them. `for_retrieval` requires an `Atmosphere` with exactly one planet (`K = 1`).

The grid must resolve molecular lines, so it has many points. The
[spectral grid notes](#exojax-spectral-grid-notes) at the end of this
page say how many, and which options set it.

### How the atmosphere is lit: `directions`

With `directions="column"` one column is computed in light that comes evenly
from all sides, with ExoJAX's two-stream solver, and the share that comes back
is multiplied by 2/3, Lambert's phase function and $(R_p/a)^2$. A planet then
has the same colors and the same depth of every band at every phase. The factor
2/3 and Lambert's curve are those of a matte ball, not of an atmosphere.

With a number, each place of the disk is lit from the direction of the star and
read from the direction of the observer. {func}`~skyscapes.physical_model.reflect`
solves the layers once for that many Gauss directions per hemisphere, and the
{class}`~skyscapes.physical_model.Reflection` it returns gives the light at any
phase angle. Gas and cloud keep their own phase functions, light scattered once
takes them in full, and no factor is applied afterwards.

For an Earth under a water cloud over half the planet (ground albedo 0.15,
synthetic absorption), `"column"` over the solve with angles is:

| Phase angle [deg] | 30 | 60 | 75 | 90 | 105 | 120 | 135 |
|---|---|---|---|---|---|---|---|
| Brightness at 550 nm | 1.18 | 1.18 | 1.13 | 1.03 | 0.87 | 0.67 | 0.44 |
| Brightness at 850 nm | 1.24 | 1.18 | 1.11 | 1.00 | 0.84 | 0.64 | 0.40 |

The solve with angles gives these, where `"column"` has the value in brackets at
every phase:

| Phase angle [deg] | 30 | 60 | 75 | 90 | 105 | 120 | 135 |
|---|---|---|---|---|---|---|---|
| Color, 450 over 850 nm (1.18) | 1.29 | 1.20 | 1.16 | 1.13 | 1.10 | 1.06 | 0.94 |
| Depth of oxygen in 5.4 nm (0.700) | 0.657 | 0.675 | 0.689 | 0.706 | 0.728 | 0.756 | 0.794 |
| Depth of water at 940 nm (0.534) | 0.622 | 0.601 | 0.578 | 0.545 | 0.501 | 0.447 | 0.389 |

Use `"column"` for searches and first fits, where it is thousands of times
faster, and a number where colors, band depths or two phases of one planet
matter. `directions=6` differs from 16 directions by at most 1.3 percent for
that Earth at phases 30 to 135 degrees; 8 by 0.2 percent. The solve needs
float64.

A grid that resolves molecular lines has over a hundred thousand points, and
their columns of air differ in little but the depth of the gas. So 192 columns
are solved in each section of at most 8,192 points, and the matrices of all
others are mixed from them. Light scattered once is exact at every point. On
lines of water and oxygen, clear or with a cloud, the rest is wrong by at most
0.001 of the brightest light nearby at a point, and by 0.0001 of the mean over
a section: ten times less than what `directions=6` leaves out. In the core of a
line that is black but for that light it can be a good part of what is left.
Ground and clouds may change along the spectrum, but a cloud whose depth jumps
from one point to the next is not followed. Up to 384 points are solved one by
one. The cost grows with the number of layers and the cube of `directions`, and
24 directions take 8.5 GB of memory for 64 points that are solved together.

Neither choice treats polarization (for deep clear gas the geometric albedo is
6 percent higher with it), the round shape of the air near the limb (do not
trust phases beyond 150 degrees), the glint of an ocean, or weather and spots
that turn with the planet.

### `PrecomputedPhysicalModel`

Wraps an ExoJAX model's full per-planet reflectivity grid, or its solve with
`directions`, as a fast lookup. Once the underlying `ExoJaxPhysicalModel` is built,
freeze it for inner-loop reuse:

```python notest
from skyscapes.physical_model import PrecomputedPhysicalModel

# Use the ExoJaxPhysicalModel built above.
cached = PrecomputedPhysicalModel.from_physical_model(atmosphere_model)

# Use as a drop-in physical model
contrast = cached.contrast(
    phase_angle_rad=jnp.array([[jnp.pi / 3]]),  # (K, T)
    star_planet_distance_AU=jnp.array([[1.0]]),  # (K, T)
    wavelength_nm=550.0,
    Rp_Rearth=jnp.array([1.0]),  # (K,)
)
```

`from_physical_model` accepts an `ExoJaxPhysicalModel` (the
classmethod calls the model's public `reflectivity()`, or `reflection()` for a
model with `directions`).
The cache can also be persisted to disk via `.save(path)` and reloaded
via `PrecomputedPhysicalModel.load(path)`.

**Use for**: any time you need the same atmosphere repeatedly
(forward simulation, fits of the orbit, many targets).

## Cost per call

The models differ by orders of magnitude in cost per planet and wavelength, and the
ExoJAX figure depends on the spectral grid and hardware. In order from cheapest:

- `LambertianPhysicalModel` is closed form.
- `GridPhysicalModel` is one 2-D interpolation lookup.
- `PrecomputedPhysicalModel` is a 1-D interpolation of a stored reflectivity; a
  stored solve with `directions` also integrates the disk at each call.
- `ExoJaxPhysicalModel` with `"column"` runs a two-stream radiative transfer.
- `ExoJaxPhysicalModel` with a number of `directions` is by far the slowest.

Time your own setup before relying on a number.

`PrecomputedPhysicalModel` is the right tool for inner loops that
need ExoJAX-quality physics without repeated radiative transfer.
Pre-compute once at simulation setup, then use the cached version for
all subsequent calls.

## Wavelength dependence

Use a scalar wavelength per call for the common `(K, T)` interface.
For an IFS-style spectral cube, map over wavelengths to obtain shape
`(W, K, T)`. The time-aware hook works with both phase-dependent and
time-series models:

```python notest
import jax
import jax.numpy as jnp

wavelengths = jnp.linspace(500, 600, 100)
times_d = jnp.array([0.0])
phase = jnp.array([[jnp.pi / 3]])  # (K=1, T=1)
dist = jnp.array([[1.0]])  # (K=1, T=1)
Rp = jnp.array([1.0])  # (K=1,)

contrast_spectrum = jax.vmap(
    lambda wl: model.contrast_at_time(phase, dist, wl, Rp, time_d=times_d),
)(wavelengths)
```

For `ExoJaxPhysicalModel` specifically, `contrast_cube` shares one RT
calculation across all requested wavelengths per planet. Its cost depends
primarily on the opacity grid width, resolving power, layers, and species;
the requested output wavelengths then add interpolation cost.

(exojax-spectral-grid-notes)=
## ExoJAX spectral grid notes

This section is for readers who build `ExoJaxPhysicalModel` objects themselves.

The grid must resolve molecular lines before the spectrum is binned to the resolution of an
instrument. On a coarse grid bands of lines such as those of O2 and H2O come out too dark, even
when the spectrum is binned to R=140. The sampling resolving power of the grid, $R_{\rm grid}$, is
the wavelength over the step between two points, and has nothing to do with the
instrument's.

The default is `resolving_power=6e5`. The narrowest lines set it. High up in the atmosphere, where the pressure is low, a
line is as wide as the thermal motion of its molecules makes it: $\sigma = 3.0\times10^{-7} \sqrt{T/M}$ of its wavenumber, for a
temperature $T$ in kelvin and a molar mass $M$ in g/mol. A line that lies between two points of the grid is shared by both, which
makes it wider. The model takes that off its thermal width again, as long as a step is at most 2.4 $\sigma$. For CO2 at 220 K that
is $R_{\rm grid} = 6\times10^5$, for O2 $5\times10^5$ and for H2O $4\times10^5$.

This is what a coarser grid does to the light of an Earth, as the largest difference from a complete sum over the lines in parts per
thousand. The last column is for an instrument that resolves more:

| $R_{\rm grid}$ | Water at 940 nm, R=140 | R=1000 | O2 at 760 nm, R=140 | R=1000 |
|---|---:|---:|---:|---:|
| 150000 | -16 | -22 | -14 | -61 |
| 250000 | -3 | -6 | -5 | -23 |
| 300000 | 0 | -3 | -3 | -14 |
| 450000 | +1 | +2 | 0 | +3 |
| **600000** | +1 | +2 | +1 | +2 |

So the library warns below $R_{\rm grid}=3\times10^5$, where the light at R=140 is off by more than 3 parts per thousand. A thin
atmosphere is harder, because no pressure widens its lines. For 6 mbar of CO2, as on Mars, the
default is off by 2 parts per thousand at R=140 and by 5 at R=1000, and $3\times10^5$ by 30 and 60.

ExoJAX models and their precomputed reflectivity caches declare their native
wavelength grid through `spectral_breaks_nm()`, so a band integral places
quadrature nodes between every pair of grid points and resolves line cores.
Using a few Gauss nodes across the O2 A-band instead of the native grid would change the
band mean noticeably. Integration cost therefore scales with the grid size.

For the logarithmic wavenumber grid,
$R_{\rm grid} = N / \ln(\nu_{\max}/\nu_{\min})$, using the point-count convention.
Thus `N = ceil(resolving_power * ln(nu_max / nu_min))`, rounded up to even. The logarithmic sampling
follows [Kawahara et al. (2022), ApJS 258, 31, Section 2.1.2](https://arxiv.org/abs/2105.14782);
see also the [ExoJAX grid documentation](https://secondearths.sakura.ne.jp/exojax/exojax/exojax.utils.html#exojax.utils.grids.wavenumber_grid).
Over 400-1000 nm the default uses about $5.5\times10^5$ points; a 2000-point grid
would give only $R_{\rm grid} \simeq 2200$ (the same formula, $N / \ln(\nu_{\max}/\nu_{\min})$).

The size of the effect depends on the line widths and spacing, so it is
easiest to see on a synthetic band. The next cell builds a comb of narrow
Lorentzian lines near 762 nm, samples it on logarithmic grids of increasing
resolving power, bins it to $R=140$ with a boxcar, and reports the
minimum-to-continuum ratio of the binned band. A grid that does not resolve
the lines gives a different ratio from the converged one.

```{code-cell} ipython3
centers = np.arange(759.0, 770.0, 0.1)
half_width_nm, tau_peak = 0.001, 300.0


def binned_ratios(grid_resolving_power, mids=np.linspace(761.0, 768.0, 8)):
    n = int(np.ceil(grid_resolving_power * np.log(770.0 / 759.0)))
    wl = np.exp(np.linspace(np.log(759.0), np.log(770.0), n))
    tau = np.zeros(n)
    for c in centers:
        tau += tau_peak * half_width_nm**2 / ((wl - c) ** 2 + half_width_nm**2)
    cumulative = np.cumsum(np.insert(np.exp(-tau), 0, 0.0))
    bin_width = 762.0 / 140.0
    ratios = []
    for mid in mids:
        lo = np.searchsorted(wl, mid - bin_width / 2)
        hi = np.searchsorted(wl, mid + bin_width / 2)
        ratios.append((cumulative[hi] - cumulative[lo]) / (hi - lo))
    return np.array(ratios)


def binned_minimum(grid_resolving_power):
    return binned_ratios(grid_resolving_power).min()


grid_powers = (1700, 26000, 150000, 300000, 1000000)
minima = []
for resolving_power in grid_powers:
    minima.append(binned_minimum(resolving_power))
    print(f"R_grid = {resolving_power:8d}: minimum/continuum = {minima[-1]:.4f}")
```

The binned band itself, across the comb, for three of the grids shows what the
number measures: the coarsest grid gives a band that differs from the converged one.

```{code-cell} ipython3
mids = np.linspace(761.0, 768.0, 70)
fig, ax = plt.subplots(figsize=(6.4, 3.2), layout="constrained")
for resolving_power in (1700, 26000, 1000000):
    ax.plot(mids, binned_ratios(resolving_power, mids), label=rf"$R_\mathrm{{grid}}$ = {resolving_power}")
ax.set_xlabel("Wavelength [nm]")
ax.set_ylabel("Binned flux / continuum")
ax.legend(frameon=False)
plt.show()
```

The same five values, drawn against the grid resolving power, show where the ratio
stops changing.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
ax.semilogx(grid_powers, minima, "o-")
ax.set_xlabel(r"Grid resolving power $R_\mathrm{grid}$")
ax.set_ylabel("Binned minimum / continuum")
plt.show()
```

Three of those grids show why. Zoomed on three lines, the finest grid traces each one,
the grid at 26000 samples each with a few points, and the coarsest has no point in the
window at all.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6.4, 3.2), layout="constrained")
for resolving_power, style in ((1000000, "-"), (26000, ".-"), (1700, "o")):
    n = int(np.ceil(resolving_power * np.log(770.0 / 759.0)))
    wl = np.exp(np.linspace(np.log(759.0), np.log(770.0), n))
    window = (wl > 760.95) & (wl < 761.25)
    tau = sum(tau_peak * half_width_nm**2 / ((wl[window] - c) ** 2 + half_width_nm**2) for c in centers)
    ax.plot(wl[window], np.exp(-tau), style, ms=5, label=rf"$R_\mathrm{{grid}}$ = {resolving_power}")
ax.set_xlabel("Wavelength [nm]")
ax.set_ylabel("Transmission")
ax.legend(frameon=False, loc="lower right")
plt.show()
```

The ratio settles once the grid resolves the line cores, which for this synthetic
comb happens near 26000. Real molecular bands have narrower and denser lines than the
comb, which is why the default is higher.

Memory and time grow with `n_layers * n_wavenumbers`, and the time also with the number of gases
and their lines. On one core of a laptop, with `"column"`, water, CO2, CH4 and O2 from 930 to 960 nm take 5 seconds and
0.8 GB with 100 layers, and the five default gases from 400 to 1000 nm take 25 seconds and 2.9 GB with 40. To choose speed explicitly, pass
`n_wavenumbers=2000`; an explicit count overrides `resolving_power` and is
rounded up to even. Line-list models emit a `UserWarning` below
$R_{\rm grid}=3\times10^5$, including when an explicit point count is supplied.
The thermal model has the same default and warns below $5\times10^5$, because the light of its hardest band
[comes from thinner air](../how-to/thermal_emission.md#thermal-spectral-grid).
PSG-only cross-section models do not emit this band-depth warning. Both
`from_default_setup` and `from_default_setup_cached` accept these grid options;
the cached factory includes resolving power in its cache key.

Reflected outputs, including precomputed models, use linear interpolation to
preserve nonnegative values inside the grid. A wavelength outside of the modeled
range is refused, as by every tabulated model: configure a range that covers the band.

## Choosing a physical model

- Attach a physical model to a planet, and read its flux and contrast
  through the two methods every model shares.
- Estimate a reflected-light model with `Ag (Rp/a)^2` times the Lambert
  phase function, and know what that estimate does and does not check.
- Pick the variant that fits the data: a closed form, a table over phase or
  time, a radiative-transfer model, or its cached copy for inner loops.

## See also

- [Source models](source_models.md): `Planet` and the rest of the scene hierarchy
