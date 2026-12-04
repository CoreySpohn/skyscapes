---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Source brightness: `flux_scale`

A fit needs a way to say "this star is 10 percent brighter than the model" or "this
planet is half as bright as I assumed" without rebuilding the source. For a Lambert
planet there is a physical handle, the albedo. A tabulated star, read from a file, has
no brightness parameter at all, and neither does a precomputed disk. Every emitter in a
scene therefore carries one dimensionless leaf, `flux_scale`, with default one: the
star (`star.flux_scale`), each planet (`planet.flux_scale`, shape `(K,)`, beside
`Rp_Rearth`), the disk (`disk.flux_scale`) and the local zodi
(`local_zodi.flux_scale`). It is the one handle that exists for every model. A fit
frees it as a leaf like any other, and `eqx.tree_at` sets it.

## Scale the star by two

Let's use the shared system and see what the star's scale does to the planet.

```{code-cell} ipython3
import equinox as eqx
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from hwoutils.constants import Mearth2kg, Msun2kg

from skyscapes import AYOZodi, Scene
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

scene = Scene.from_classical(
    BlackbodyStar(teff_K=5772.0, radius_m=6.957e8),
    Planet(jnp.ones(1), LambertianPhysicalModel(jnp.array([0.3]))),
    star_mass_Msun=1.0,
    planet_mass_Msun=jnp.array([Mearth2kg / Msun2kg]),
    dist_pc=10.0,
    a_AU=jnp.array([1.0]),
    e=jnp.array([0.0167]),
    i_rad=jnp.deg2rad(jnp.array([60.0])),
    W_rad=jnp.array([0.0]),
    w_rad=jnp.array([0.0]),
    M0_rad=jnp.array([0.0]),
    local_zodi=AYOZodi(),
)
times = jnp.array([0.0, 91.0])
bright_star = eqx.tree_at(lambda s: s.star.flux_scale, scene, 2.0)


print("star scale:", scene.star.flux_scale, "->", bright_star.star.flux_scale)
contrast_ratio = bright_star.contrasts(550.0, times) / scene.contrasts(550.0, times)
flux_ratio = bright_star.planet_flux_densities(550.0, times) / scene.planet_flux_densities(550.0, times)
print("contrast, scaled over original:", contrast_ratio[0])
print("planet flux, scaled over original:", flux_ratio[0])
```

```{code-cell} ipython3
:tags: [remove-cell]

plt.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

The planet's contrast does not move, and its flux doubles. The curves below show the
two quantities over a year for the original star (thin) and the scaled one (wide). The contrast curves are identical,
so the thin line sits on top of the wide one.

```{code-cell} ipython3
dense = jnp.linspace(0.0, 365.25, 150)
color = ep.style.SourceStyles(["Earth-like"])["Earth-like"]["color"]
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), layout="constrained")
for ax, quantity, label in (
    (axes[0], "contrasts", "Contrast at 550 nm [$10^{-10}$]"),
    (axes[1], "planet_flux_densities", "Planet flux density\n" r"[$10^{-3}$ ph s$^{-1}$ m$^{-2}$ nm$^{-1}$]"),
):
    unit = 1e-10 if quantity == "contrasts" else 1e-3
    ax.plot(dense, getattr(bright_star, quantity)(550.0, dense)[0] / unit, color=color, lw=4, alpha=0.4, label="star scale 2")
    ax.plot(dense, getattr(scene, quantity)(550.0, dense)[0] / unit, color=color, lw=1.4, label="star scale 1")
    ax.set_xlabel("Time [d]")
    ax.set_ylabel(label)
    ax.legend(frameon=False)
plt.show()
```

The star appears in both the
numerator and the denominator of the contrast, so a brighter star leaves the ratio
alone, while the planet reflects twice as much light. The star's scale is the right
handle when the whole system is brighter, and the wrong one to change the planet's
contrast.

## Scale the planet

The planet's own scale multiplies that planet's contrast and flux. It is exactly
degenerate with its radius squared and its albedo, which a printed ratio shows.

```{code-cell} ipython3
bright_planet = eqx.tree_at(lambda s: s.planets[0].flux_scale, scene, jnp.array([2.0]))
bigger_planet = eqx.tree_at(
    lambda s: s.planets[0].Rp_Rearth, scene, jnp.array([jnp.sqrt(2.0)])
)
print("flux_scale = 2:       ", bright_planet.contrasts(550.0, times)[0] / scene.contrasts(550.0, times)[0])
print("radius times sqrt(2): ", bigger_planet.contrasts(550.0, times)[0] / scene.contrasts(550.0, times)[0])
```

The planet's contrast over a year for the three cases:

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(5.5, 3.2), layout="constrained")
ax.plot(dense, scene.contrasts(550.0, dense)[0] / 1e-10, color="gray", label="original")
ax.plot(dense, bright_planet.contrasts(550.0, dense)[0] / 1e-10, color=color, lw=3, label=r"flux_scale = 2")
ax.plot(dense, bigger_planet.contrasts(550.0, dense)[0] / 1e-10, "k--", label=r"radius $\times \sqrt{2}$")
ax.set_xlabel("Time [d]")
ax.set_ylabel("Contrast at 550 nm [$10^{-10}$]")
ax.legend(frameon=False)
plt.show()
```

Doubling the scale and multiplying the radius by $\sqrt{2}$ are the same change, so a
fit that frees both cannot tell them apart. That is the sense in which the planet scale
is degenerate. A star scale and a planet scale are different: they are correlated, not
degenerate, because the coronagraph's leakage fixes the star's scale independently of
the planet's.

## Where the scale is applied

The scale is applied exactly once, in the public method of the base class:
`photon_flux_density` on a star, `photon_radiance_at` on a disk and `photon_radiance`
on a local zodi are concrete, and each calls a private hook (`_photon_flux_density`,
`_photon_radiance_at`, `_photon_radiance`) that a concrete model implements. A model
never sees the scale. The planet's scale is applied in `Scene`, where the radius is
forwarded, to the contrast and the flux of its own planet. A model you write implements
the private hook and declares `flux_scale` as a field with default one.

## What each scale multiplies

- `star.flux_scale` scales all light that comes from the star: the leakage, every
  reflected-light planet, and a disk defined relative to the star. It does not scale
  the local zodi, a thermal planet model or the instrument's thermal term.
- `planet.flux_scale` scales that planet's contrast and flux.
- `disk.flux_scale` scales the disk's radiance. A parametric disk calibrated against
  the star reads the star's own flux, without its scale, so the star scale reaches the
  disk instead of cancelling in the calibration.
- `local_zodi.flux_scale` scales the local zodi alone. The instrument's own
  `flux_scale` also multiplies the zodi.

Each scale is linear. The image is bilinear in the star scale and any planet or disk
scale, so the set is not jointly linear; the planet scales and the disk scale together
are linear at a fixed star scale. A parametric disk's scale is degenerate with
`amplitude.level`. The leaves are checked only for finiteness, not sign, since a
detection test profiles a signed amplitude; a fit that must keep a scale positive gives
it a positive law.

## Where the flux scale enters

- One scalar per emitter is the handle that every model has, including tabulated ones.
- The star's scale moves fluxes and leaves contrast alone, and the planet's scale is the
  same change as its radius squared.

The next page, [disk calibration](disk_calibration.md), shows where a disk's own
brightness level comes from.
