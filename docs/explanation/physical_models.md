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

from skyscapes.geometry import Geometry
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
geometric albedo 0.3. The thermal component is a 288 K blackbody. A model takes
wavelengths and a {class}`~skyscapes.geometry.Geometry`, which says where the planet
stands, and returns the photon flux density at the observer, in photons s$^{-1}$
m$^{-2}$ nm$^{-1}$. A scene makes the geometry from the orbit. `Geometry.at_phase` makes
one from a phase angle, a distance from the star in AU and a radius in Earth radii.

```{code-cell} ipython3
star = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)
reflected = LambertianPhysicalModel(Ag=jnp.array([0.3]))
thermal = BlackbodyPhysicalModel(teff_K=jnp.array([288.0]))
total = SumPhysicalModel((reflected, thermal))
print(total)

quarter = Geometry.at_phase([[jnp.pi / 2]], 1.0, 1.0, dist_pc=10.0)
wavelength_nm = jnp.logspace(2.8, 4.3, 200)

fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
for label, model in (("reflected", reflected), ("thermal", thermal), ("sum", total)):
    flux = model.photon_flux_density(wavelength_nm, quarter, star)
    ax.loglog(wavelength_nm / 1e3, flux[0, 0], label=label)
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
contrast = reflected.contrast(550.0, Geometry.at_phase(beta[None, :], 1.0, 1.0))[0]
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

## What a model is asked

The light of a planet has two parts, and they answer to different things. The
**reflected** light follows the star: it is given as a contrast, the planet's flux over
the star's. The planet's **own** light does not know the star: it is given as a flux at
the observer. Every model says in `lights` which of them it has. There are four reads,
and each takes wavelengths of any shape and a `Geometry` of `K` planets at `T` times, and
returns `(K, T) + wavelength_nm.shape`:

| Read | What it returns | Needs the star |
|---|---|---|
| `reflected_contrast(wavelength_nm, geometry)` | reflected light over that of the star | no |
| `own_flux_density(wavelength_nm, geometry)` | own light [photons s$^{-1}$ m$^{-2}$ nm$^{-1}$] | no |
| `photon_flux_density(wavelength_nm, geometry, star)` | all light, in the same unit | if it reflects |
| `contrast(wavelength_nm, geometry, star)` | all light over that of the star | if it has own light |

A model that is asked for a light that it lacks raises an error that names both. The next
cell asks the sum for all four and puts the parts together by hand.

```{code-cell} ipython3
back = total.reflected_contrast(10000.0, quarter)[0, 0]
own = total.own_flux_density(10000.0, quarter)[0, 0]
star_flux = star.photon_flux_density(10000.0, 0.0, dist_pc=10.0)
print("reflected, over the star:", float(back))
print("own, photons/s/m^2/nm:   ", float(own))
print("flux by hand:    ", float(back * star_flux + own))
print("flux of the sum: ", float(total.photon_flux_density(10000.0, quarter, star)[0, 0]))
print("contrast of the sum:", float(total.contrast(10000.0, quarter, star)[0, 0]))
```

The scene has a method for each: `scene.reflected_contrasts`, `scene.own_flux_densities`,
`scene.planet_flux_densities` and `scene.contrasts`.

The parameters of a simple model are JAX arrays with one number for each of `K` planets. The radius
belongs to the `Planet` and comes with the geometry. Planets whose models are of different
classes go in `Scene.planets` as one `Planet` per class; [source models](source_models.md)
covers the grouping. Integrals over a band are not the job of a model: consumers integrate
photon densities with `optixstuff.spectral.Quadrature` (see [band integrals](band_integrals.md)).

To write a model of your own, derive from `AbstractPhysicalModel`, state `lights` and
`planet_fields`, the names of the fields with one entry for each planet, and give
it one method, `_read(wavelength_nm, geometry, lights)`. It returns the contrast and the
flux, each of shape `(W, K, T)`, with None for the one that it lacks. The `Geometry` also
holds directions, positions, the mass and the time.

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
        TYP[TypedPhysicalModel]
        GEM[GridEmissionModel]
    end

    subgraph rt ["Radiative transfer"]
        direction TB
        LAY[LayeredPhysicalModel]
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

Reflected light from one model and own light from another, for the same planets. Two
components with the same light are refused, because a planet reflects its star once.

```python
import jax.numpy as jnp
from skyscapes.physical_model import (
    BlackbodyPhysicalModel,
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

`LayeredPhysicalModel` has both lights already and needs no sum.

### `BlackbodyPhysicalModel` and `GridEmissionModel`

`BlackbodyPhysicalModel` is a disk that glows evenly at `teff_K`. `GridEmissionModel` reads
the own light of a giant from a published grid of model atmospheres; see
[grids of atmospheres](../how-to/grid_atmospheres.md). Both have own light alone.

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
nodes = reflected.contrast(550.0, Geometry.at_phase(phase_nodes[None, :], 1.0, 1.0))
table = GridPhysicalModel(
    knots=np.linspace(400.0, 1000.0, 13),
    phase_angle_deg=jnp.rad2deg(phase_nodes),
    contrast_grid=jnp.tile(nodes[0][None, None, :], (1, 13, 1)),
    held="linear",
)
print(table)
query = jnp.deg2rad(jnp.array([[37.0, 100.0]]))
seen = Geometry.at_phase(query, 1.0, 1.0)
interpolated = table.contrast(550.0, seen)
exact = reflected.contrast(550.0, seen)
print("interpolated:", interpolated[0])
print("closed form: ", exact[0])
```

The nodes, the table's interpolation between them and the closed form are drawn below,
with the two queries marked. Underneath is the interpolation error, as a percentage of the
peak contrast, for this table and for a coarser one of seven nodes.

```{code-cell} ipython3
fine = jnp.linspace(0.0, jnp.pi * 0.98, 200)
seen = Geometry.at_phase(fine[None, :], 1.0, 1.0)
closed = reflected.contrast(550.0, seen)[0]
tabulated = table.contrast(550.0, seen)[0]
coarse_nodes = jnp.linspace(0.0, jnp.pi, 7)
coarse_values = reflected.contrast(
    550.0, Geometry.at_phase(coarse_nodes[None, :], 1.0, 1.0)
)
coarse_table = GridPhysicalModel(
    knots=np.linspace(400.0, 1000.0, 13),
    phase_angle_deg=jnp.rad2deg(coarse_nodes),
    contrast_grid=jnp.tile(coarse_values[0][None, None, :], (1, 13, 1)),
    held="linear",
)
coarse_tabulated = coarse_table.contrast(550.0, seen)[0]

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
Of the geometry it reads the times alone: what phase angle, distance and radius do is in
the tabulated ratios already.
Its `photon_flux_density` therefore multiplies the interpolated contrast
by the host star's flux at each epoch.
The ratios hold both lights of the planet unless you say
`lights=("reflected",)`. The two cannot be told apart afterwards, so a table of both
refuses `reflected_contrast` and `own_flux_density`.

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from skyscapes.geometry import Geometry
from skyscapes.physical_model import TimeSeriesPhysicalModel

model = TimeSeriesPhysicalModel(
    wavelengths_nm=jnp.array([500.0, 600.0]),
    times_d=jnp.array([0.0, 1.0]),
    contrast_grid=jnp.array([[[1e-10, 2e-10], [3e-10, 4e-10]]]),
    # contrast_grid shape: (K=1, W=2, T=2)
    held="linear",
)
seen = Geometry.at_phase([[0.4, 0.4]], 1.0, 1.0, time_d=[0.0, 1.0])
contrast = model.contrast(550.0, seen)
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
wavelength is valid only at that wavelength.

**Use for**: recorded variability or other contrast histories that are
not single-valued functions of orbital phase. `from_exovista` selects
this model automatically for the newer FITS layout with a starspot
extension, including v2.6, and supports `planet_spectra="time"` for
older files. This retains the supplied history without inventing
evolution beyond its time range. The `"phase"` option remains an
explicit phase-only approximation.

### `LayeredPhysicalModel`

One planet whose reflected light and own heat are computed together from what it is made of. Three
things go in:

- an {class}`~skyscapes.physical_model.atmosphere.Atmosphere`, which says what the planet is:
  how much of each gas there is, the temperatures, the clouds, the ground. A fit moves its numbers.
- {class}`~skyscapes.physical_model.atmosphere.Opacities`, which say what light meets in a spectral range:
  the lines of each gas, the pairs of gases that absorb together, and the pressures between the layers. No fit
  moves them, and one of them serves every planet with these gases.
- `directions`, which says how the layers are solved (see [the next section](#how-the-layers-are-solved-directions)). It has no default.

Gas is counted by molecules, as in a mixing ratio by volume. Each gas has a profile against pressure: `ConstantProfile`
for a gas that is mixed evenly, `TroposphericProfile` for water, `StratosphericPeakProfile` for ozone. What these leave is filled by
the gases that make the bulk of the air. On a planet with a ground a bulk gas is given by its **pressure at the ground**
(`PartialPressureProfile`), and the ground then lies where the weight of all gases puts it. On a giant it is given by its part in the rest (`RemainderProfile`).

```python notest
import numpy as np
from hwoutils.precision import enable_x64
from skyscapes.physical_model import LayeredPhysicalModel
from skyscapes.physical_model.atmosphere import (
    Atmosphere,
    Column,
    ConstantProfile,
    EvenCover,
    FlatSurface,
    GrayCloud,
    Opacities,
    PartialPressureProfile,
    PowerLawTPProfile,
    TroposphericProfile,
)

enable_x64()

earth = Atmosphere(
    gases={
        "N2": PartialPressureProfile(np.log10(0.78)),  # bar at the ground
        "O2": PartialPressureProfile(np.log10(0.21)),
        "H2O": TroposphericProfile(-2.3, -5.3, -1.0, 0.2),  # shares of the molecules
        "CO2": ConstantProfile(-3.4),
    },
    tp_profile=PowerLawTPProfile(288.0, 0.07),
    surface=FlatSurface(np.log10(0.15)),
    # A second kind of place, which differs from the first by its cloud.
    columns=(Column(clouds=GrayCloud(np.log10(0.7), 1.0)),),
    cover=EvenCover([0.5]),
)
opacities = Opacities.from_hitran(
    tuple(earth.gases),
    low_nm=700.0,
    high_nm=1000.0,
    edges_bar=np.geomspace(1e-4, 2.0, 61),
)
planet = LayeredPhysicalModel(earth, opacities, directions=6)
```

The gravity was not stated, so it follows from the mass and radius of the planet in its `Scene`. To read the model
without a scene, state `log_gravity_cgs`.

**Two kinds of place.** `columns` lists what is different at each further kind of place: another cloud, another ground, other
temperatures, less water. Everything else is as on the planet, and a fit holds each number once. `EvenCover` mixes them evenly over the
globe, and `EpochCover` gives other parts from one date to the next. `MapCover` puts each in its own places, such as land and sea, and the
light then changes as the planet turns: see [a planet that turns](../how-to/planet_that_turns.md).

**The ground moves.** The pressures `edges_bar` are fixed, and the ground may lie anywhere among them. The light and its slope stay
smooth when a fit moves it from one layer into the next. Give edges down to the deepest ground that the fit may reach. Air that reaches
deeper raises an error.

**Heat.** A cloud that scatters sunlight hides the warm air under it too, and the ground sends back heat that the air sends down. The
same layers, clouds and ground serve both lights, so what a planet of one temperature does not reflect it sends out. `lights=("reflected",)`
or `lights=("own",)` saves the time of the other one.

`planet.left_out()` lists what the light lacks, with sizes where they are known.

#### What the gases absorb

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

**Pairs of colliding molecules** absorb together. Their [files of HITRAN](https://hitran.org/cia/) have to be fetched by
hand (see [thermal emission](../how-to/thermal_emission.md#collision-induced-absorption)), and `Opacities.from_hitran` asks for
those that matter. `without_pairs` leaves one out. Two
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

**Use for**: retrievals of real compositions, joint fits of atmosphere and orbit, and truth for a simpler model.

The first call downloads the lists of lines, 90 MB for water. The lines are summed each time that the spectrum is computed. If the
temperatures stay as they are, `opacities.at_state(earth)` sums them once, for three shares of each gas, and reads between them. A fit
of the amounts of the gases, the ground and the clouds is much faster with them. Pairs still follow the temperature, and lines do not.

The grid must resolve molecular lines, so it has many points. The
[spectral grid notes](#spectral-grid-notes) at the end of this
page say how many, and which options set it.

### How the layers are solved: `directions`

With `directions="column"` one column is computed in light that comes evenly
from all sides, with two streams, one up and one down, and the share that comes back
is multiplied by 2/3, Lambert's phase function and $(R_p/a)^2$. A planet then
has the same colors and the same depth of every band at every phase. The factor
2/3 and Lambert's curve are those of a matte ball, not of an atmosphere.

With a number, each place of the disk is lit from the direction of the star and
read from the direction of the observer. {func}`~skyscapes.physical_model.respond`
solves the layers once for that many Gauss directions per hemisphere, and the
{class}`~skyscapes.physical_model.Response` it returns gives the light at any
phase angle. Gas and cloud keep their own phase functions, light scattered once
takes them in full, and no factor is applied afterwards. The heat is solved with the same layers.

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

The integral over the disk takes 16 places each way for light scattered once and 32 for the rest. At phases from 0 to 175 degrees, for clear air,
clouds and a bare ground, that is within 0.1 percent of 40 and 80 places with 6 directions or more. The worst is thin air over a black
ground, 0.09 percent at 5 degrees; a cloud of depth 3 is off by 0.01. With 3 directions the worst is 0.14 percent at 15 degrees, a cloud over
a black ground.

A grid that resolves molecular lines has over a hundred thousand points, and
their columns of air differ in little but the depth of the gas. So 192 columns
are solved in each section of at most 8,192 points, and the matrices of all
others are mixed from them. Light scattered once is exact at every point. On
lines of water and oxygen, clear or with a cloud, the rest is wrong by at most
0.001 of the brightest light nearby at a point, and by 0.0001 of the mean over
a section: ten times less than what `directions=6` leaves out. In the core of a
line that is black but for that light it can be a good part of what is left. For the heat 384 are solved, what is not scattered
is exact, and the rest is wrong by at most 0.0003 of the brightest light nearby.
Ground and clouds may change along the spectrum, but a cloud whose depth jumps
from one point to the next is not followed. Up to 384 points are solved one by
one. The cost grows with the number of layers and the cube of `directions`, and
24 directions take 8.5 GB of memory for 64 points that are solved together.

Neither choice treats polarization (for deep clear gas the geometric albedo is
6 percent higher with it), the round shape of the air near the limb (do not
trust phases beyond 150 degrees), the glint of an ocean, or weather and spots
that turn with the planet.

### `PrecomputedPhysicalModel`

Keeps what a `LayeredPhysicalModel` has solved. Use it when the air stays as it is and the orbit, the radius, the star or the
telescope changes. The solve serves every phase angle, any cover of its columns and as many planets of one kind as you like, but one
gravity. So a fit of a map or of a spin solves the air once.

```python notest
from skyscapes.physical_model import PrecomputedPhysicalModel

kept = PrecomputedPhysicalModel.from_physical_model(planet)  # states log_gravity_cgs
kept.save("earth.npz")
kept = PrecomputedPhysicalModel.load("earth.npz")
contrast = kept.reflected_contrast(760.0, Geometry.at_phase([[1.0]], 1.0, 1.0))
```

**Use for**: forward simulation, fits of the orbit or of a map, many targets.

### `TypedPhysicalModel`

Many planets that each are of one of a few kinds, as in a survey of hundreds of stars. Every kind is solved once, at a few phase
angles, and a planet reads the table of its kind at the phase, the distance and the radius that it has at each date.

```python notest
from skyscapes.physical_model import TypedPhysicalModel

many = TypedPhysicalModel.from_physical_models(
    type_index=[0, 1, 1, 0],  # one for each planet
    models=[clear, cloudy],  # each states log_gravity_cgs
    phase_angle_deg=np.arange(0.0, 172.0, 3.0),
)
planets = Planet([1.0, 1.2, 0.8, 1.5], many)
```

The table holds the contrast over that of a matte ball with a geometric albedo of one. That ratio changes slowly with the phase angle,
so steps of 3 degrees keep an Earth under a cloud within 0.1 percent of the solve up to 150 degrees. A table of one phase angle gives
each kind the phase curve of a matte ball, as {mod}`skyscapes.population` does.

## Cost per call

The models differ by orders of magnitude in cost per planet and wavelength. In order from cheapest:

- `LambertianPhysicalModel` is closed form.
- `GridPhysicalModel` is one 2-D interpolation.
- `TypedPhysicalModel` is two 1-D interpolations.
- `PrecomputedPhysicalModel` interpolates in a kept solve. One with `directions` also integrates the disk at each call.
- `LayeredPhysicalModel` with `"column"` sums the lines and solves two streams.
- `LayeredPhysicalModel` with a number of `directions` is by far the slowest.

Time your own setup before relying on a number.

## Many wavelengths

Hand all wavelengths to one call. They may have any shape, which comes last in the answer. A `LayeredPhysicalModel` solves
its layers once in each call, whatever the number of wavelengths, so a loop over wavelengths repeats the whole solve. Compiled with
`jax.jit` a repeated call saves the time to trace and compile, and not the solve.

(spectral-grid-notes)=
## Spectral grid notes

This section is for readers who build `Opacities` themselves.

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

`LayeredPhysicalModel` and `PrecomputedPhysicalModel` declare their native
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

Memory and time grow with the number of points times that of layers, and the time also with the number of gases
and their lines. To choose speed explicitly, pass
`n_wavenumbers=2000`; an explicit count overrides `resolving_power` and is
rounded up to even. Opacities with lines warn below
$R_{\rm grid}=3\times10^5$, and below $5\times10^5$ if the range goes beyond 2500 nm, because the light of the hardest band
of thermal light [comes from thinner air](../how-to/thermal_emission.md#thermal-spectral-grid).

Reflected outputs, including precomputed models, use linear interpolation to
preserve nonnegative values inside the grid. A wavelength outside of the modeled
range is refused, as by every tabulated model: configure a range that covers the band.

## Choosing a physical model

- Attach a physical model to a planet, and read its reflected light, its own light
  and both together through the methods that every model shares.
- Estimate a reflected-light model with `Ag (Rp/a)^2` times the Lambert
  phase function, and know what that estimate does and does not check.
- Pick the variant that fits the data: a closed form, a table over phase or
  time, a radiative-transfer model, or its cached copy for inner loops.

## See also

- [Source models](source_models.md): `Planet` and the rest of the scene hierarchy
