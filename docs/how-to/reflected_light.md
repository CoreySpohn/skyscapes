---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# The spectrum of an Earth at two phases

A gas that absorbs leaves a dark band in the light that a planet reflects. How dark it is depends on how much gas
there is, and also on where the star stands: at a crescent phase light goes through the air at a slant, and passes more of it. This page
starts with one layer of gas that can be worked out by hand. Then it computes an Earth with water and
clouds at two phases.

## One layer of gas over the ground

{func}`~skyscapes.physical_model.respond` solves an atmosphere from the star to the ground and back. It knows no
gases. It takes the optical depth of each layer (top first), the share of it that each kind of scatterer
scatters, the shape of that scattering, the albedo of the ground, and a number of directions. One solve
serves every phase angle. Every array starts with an axis of columns, because a planet can be part clear and part
clouded. Here there is one column.

Here one layer absorbs and does not scatter, over a ground that reflects 15 percent. Its optical depth is different at each of
the four "wavelengths" of the example.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from skyscapes.physical_model import respond

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

depth = np.array([0.0, 0.1, 0.3, 1.0])
scatters = np.zeros((1, 1, 1, 4))  # (columns, kinds, layers, wavelengths): nothing
even = np.ones((1, 1, 1))  # how it would scatter, as Legendre moments
ground = np.full((1, 4), 0.15)
solved = respond(depth[None, None], scatters, even, ground, directions=6)

phases_deg = np.array([60.0, 120.0])  # 0 is a full planet, 180 a new one
curve = np.asarray(solved.contrast_curve(jnp.radians(phases_deg))[0])
print(curve.round(4))
```

Multiply these numbers by $(R_p/a)^2$, 1.8e-9 for the Earth, for the contrast of the planet.

**By hand.** Light that comes in at an angle $\theta_0$ from the vertical and leaves at $\theta$ passes the layer
twice, and $e^{-\tau (1/\mu_0 + 1/\mu)}$ of it is left, with $\mu = \cos\theta$. A matte ground of albedo $A$ sends
$A\,\mu_0/\pi$ of the starlight into each direction. Add that up over the part of the disk that is lit and seen:

$$ \frac{A}{\pi} \int \mu\,\mu_0\, e^{-\tau (1/\mu_0 + 1/\mu)}\, d\Omega . $$

```{code-cell} ipython3
def by_hand(phase_deg, tau, n=300):
    """The sum over longitude and latitude, with the observer above longitude 0."""
    phase = np.radians(phase_deg)
    nodes, weights = np.polynomial.legendre.leggauss(n)
    width = (np.pi - phase) / 2  # the lit part that is seen, from phase - 90 to 90 degrees
    longitude = width * nodes + phase / 2
    across = np.sqrt(1 - nodes**2)  # cosine of the latitude, for steps in its sine
    mu = np.outer(np.cos(longitude), across)
    mu0 = np.outer(np.cos(longitude - phase), across)
    left = np.exp(-tau * (1 / mu + 1 / mu0))
    return 0.15 / np.pi * np.sum(np.outer(width * weights, weights) * mu * mu0 * left)


hand = np.array([[by_hand(phase, tau) for tau in depth] for phase in phases_deg])
print("largest difference:", f"{abs(curve / hand - 1).max():.1%}")

taus = np.linspace(0.0, 1.0, 41)
fig, ax = plt.subplots(figsize=(4.8, 3.2), layout="constrained")
for k, phase in enumerate(phases_deg):
    line = np.array([by_hand(phase, tau) for tau in taus])
    (drawn,) = ax.plot(taus, line / line[0], label=f"{phase:.0f} degrees, by hand")
    ax.plot(depth, curve[k] / curve[k, 0], "o", color=drawn.get_color())
ax.set_xlabel("Optical depth of the layer, straight down")
ax.set_ylabel("Light over that without gas")
ax.legend(frameon=False)
plt.show()
```

The dots are `respond` and the lines the sum. The same gas takes more light from the crescent than from the
gibbous planet. A model that has one spectrum for all phases cannot know that.

## An Earth with water

{class}`~skyscapes.physical_model.LayeredPhysicalModel` gives `respond` a real atmosphere. An
{class}`~skyscapes.physical_model.atmosphere.Atmosphere` says what the planet is. One bar of nitrogen weighs on the ground. Water
makes up half a percent of the molecules, given as a logarithm. The ground reflects 15 percent. `columns` names a second kind of place,
which differs from the first by its cloud, and `cover` puts half of the planet under it.

Water absorbs in many thousand narrow lines, and they come from the [HITRAN](https://hitran.org) database.
{class}`~skyscapes.physical_model.atmosphere.Opacities` reads them for one range of wavelengths, and for layers between the
pressures that you give. **The first time that you
use a gas its list is downloaded** to `~/.cache/skyscapes/exojax`. That takes a few minutes and 90 MB for
water, and no account. Because of it the block below is shown and not run.

```python notest
import jax
import jax.numpy as jnp
import numpy as np
from skyscapes.geometry import Geometry
from skyscapes.physical_model import LayeredPhysicalModel, PrecomputedPhysicalModel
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
)

jax.config.update("jax_enable_x64", True)

cloud = GrayCloud(log_pressure_bar=np.log10(0.7), log_opt_depth=1.0)
earth = Atmosphere(
    gases={
        "N2": PartialPressureProfile(log_pressure_bar=0.0),  # 1 bar at the ground
        "H2O": ConstantProfile(log_vmr=-2.3),  # 0.5 percent of the molecules
    },
    tp_profile=PowerLawTPProfile(T_eq_K=288.0, T_alpha=0.07),
    surface=FlatSurface(log_albedo=np.log10(0.15)),
    columns=(Column(clouds=cloud),),
    cover=EvenCover([0.5]),
    log_gravity_cgs=2.99,
)
opacities = Opacities.from_hitran(
    ("N2", "H2O"),
    low_nm=870.0,
    high_nm=990.0,
    edges_bar=np.geomspace(1e-5, 1.1, 51),
)
model = LayeredPhysicalModel(earth, opacities, directions=6, lights=("reflected",))
kept = PrecomputedPhysicalModel.from_physical_model(model)  # the slow part, once
kept.save("earth_870_990.npz")

phases = Geometry.at_phase(jnp.radians(jnp.array([[60.0, 120.0]])), 1.0, 1.0)
wavelengths_nm = np.linspace(935.0, 940.0, 501)
contrast = kept.reflected_contrast(wavelengths_nm, phases)  # (planets, phases, wavelengths)
print(contrast.mean(axis=-1))
```

The solve of 78000 points took 50 seconds and 2.3 GB of memory on one core of a laptop, and reading it takes little. Twice as many
layers change the light from 936 to 940 nm by less than 0.2 percent.

Averaged to a resolving power of 140, the spectrum is:

| Wavelength [nm] | 873 | 892 | 911 | 924 | 937 | 951 | 965 | 985 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Contrast at 60 degrees [1e-10] | 2.40 | 2.28 | 1.59 | 1.83 | 0.67 | 0.88 | 1.34 | 2.12 |
| Contrast at 120 degrees [1e-10] | 0.81 | 0.78 | 0.59 | 0.66 | 0.32 | 0.39 | 0.53 | 0.74 |

This example uses HITRAN water lines and a grey cloud. The 940 nm values in
[physical models](../explanation/physical_models.md) use synthetic absorption and a water cloud.

From 936 to 940 nm 0.31 of the light is left at 60 degrees, and 0.41 at 120 degrees. That is the other way
round than in the clear layer above, and the clouds do it:

| Light left from 936 to 940 nm | 60 degrees | 120 degrees |
|---|---:|---:|
| No clouds | 0.17 | 0.11 |
| Clouds over half of the planet | 0.31 | 0.41 |
| Clouds everywhere | 0.35 | 0.46 |

Each number is the light over that of the same planet without water, and the amount of water is the same in all
three. So a depth says how much water there is only together with the clouds and the phase.

`"column"` in place of a number for `directions` is a thousand times faster and has one spectrum for all phases. When that is
good enough is in [physical models](../explanation/physical_models.md).

## The planet in a scene

A computed planet goes where any other does, `Planet([1.0], earth)`. A `Scene` then finds the phase from the orbit, and
a camera the light. The coronagraph adds a slope of its own. A planet stands at a fixed angle, and $\lambda/D$ grows with the wavelength, so
its red light comes closer to the mask and loses more. Divide by what the coronagraph passes *at each
wavelength* before you read a depth.
