---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# What a scene holds

A coronagraph simulator and an exposure-time calculator both ask the same question:
how much light reaches the telescope from this star, this planet and this sky? If the
two tools each assembled their own answer, a change to the planet's albedo or the
zodiacal light would have to be made twice and could drift apart. A
{class}`skyscapes.Scene` is the one object that holds all of it, so both tools read the
same sky. Let's build one, open it, and follow a single question through it.
The other explanation pages each take one part in depth.

## Build a scene and read its printout

Let's use the shared system: a Sun-like star at 10 pc with an Earth-like planet at
1 AU, and the default zodiacal light.

```{code-cell} ipython3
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

star = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)
planet = Planet(jnp.ones(1), LambertianPhysicalModel(jnp.array([0.3])))
scene = Scene.from_classical(
    star,
    planet,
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
print(scene)
```

```{code-cell} ipython3
:tags: [remove-cell]

plt.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

The printout has two kinds of entry. The lines `star`, `planet[0]`, `disk` and
`local_zodi` are things that emit light. The line `dynamics` is a different kind of
object, an `orbix.system.System` with the masses, the orbit and the distance to the
observer. A disk slot that reads `None` is simply empty. The remaining lines are bookkeeping: `midplane` is the orientation a disk will take, `body_index` says which entry of the dynamics each planet is, `K_total` counts the planets, and the `Epoch` in the sky frame is the time origin that every time argument counts from.

## Sources and the dynamics that place them

The scene's fields fall into the two groups the printout showed.

- Emitters: `star`, `planets`, an optional `disk`, an optional `local_zodi`, and
  optional `field_sources` and `field_galaxies` for background stars and galaxies.
  Each is a module with its own physical parameters, described in
  [source models](source_models.md), and each carries one dimensionless
  [`flux_scale`](flux_scale.md).
- Dynamics: `scene.dynamics` holds the masses, the orbits and the observer distance.
  It is the only place geometry lives, so an emitter never stores its own position.

The split can be checked on the objects. The star printed above has a temperature and
a radius, and no distance. The distance is a property of the scene.

```{code-cell} ipython3
print("the star holds:", [f for f in ("teff_K", "radius_m", "dist_pc") if hasattr(star, f)])
print("the scene holds the distance:", scene.dist_pc)
```

Because the star does not know its distance and the planet's model does not know its
orbit, each part is replaceable. A planet's physical model receives a phase angle and
a distance when the scene asks for light, and a star receives the distance from the
scene. Every part is a PyTree, so `eqx.Module` tools such as `eqx.tree_at` swap one
piece and leave the rest.

## How a question becomes an answer

A request for a contrast or an image takes the same three steps. The diagram shows
them, and the cell after it performs each one by hand for the planet above.

```{mermaid}
flowchart LR
    q["contrasts(wavelength, times)"] --> e["scene.dynamics solves the orbit"]
    e --> g["ephemeris: phase angle and star-planet distance"]
    g --> m["each planet's physical model"]
    m --> r["contrast, with flux_scale applied once"]
```

First the scene solves the orbit at the requested times, which gives an ephemeris.
Second it reads off the quantities each source needs: here the phase angle and the
star-planet distance. Third it calls each source's own method with those quantities.
Doing the three steps explicitly, and then asking the scene, gives the same numbers.

```{code-cell} ipython3
times = jnp.linspace(0.0, 365.25, 5)

ephemeris = scene.ephemeris(times)  # step 1
index = ephemeris.scene_planet_indices
beta = ephemeris.phase_angle_rad(index, 0)  # step 2
distance_AU = ephemeris.distance_AU(index, 0)
by_hand = scene.planets[0].physical_model.contrast(  # step 3
    phase_angle_rad=beta,
    star_planet_distance_AU=distance_AU,
    wavelength_nm=550.0,
    Rp_Rearth=scene.planets[0].Rp_Rearth,
)

from_scene = scene.contrasts(550.0, times)
print("phase angle [deg]:", jnp.rad2deg(beta[0]))
print("star-planet distance [AU]:", distance_AU[0])
print("by hand:   ", by_hand[0])
print("from scene:", from_scene[0])
print("largest difference:", float(jnp.max(jnp.abs(by_hand - from_scene))))
```

The hand-off between the steps, over a dense year with the five printed epochs as black
dots: step 2 produces a phase angle and a distance at each time, and step 3 turns that pair
into a contrast, so the right panel plots contrast against phase angle with each point
colored by its distance.

```{code-cell} ipython3
dense = jnp.linspace(0.0, 365.25, 150)
dense_eph = scene.ephemeris(dense)
dense_beta = dense_eph.phase_angle_rad(index, 0)
dense_distance = dense_eph.distance_AU(index, 0)
dense_contrast = scene.contrasts(550.0, dense)
color = ep.style.SourceStyles(["Earth-like"])["Earth-like"]["color"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
axes[0].plot(dense, jnp.rad2deg(dense_beta[0]), color=color)
axes[0].plot(times, jnp.rad2deg(beta[0]), "o", ms=4, color="k")
axes[0].set_xlabel("Time [d]")
axes[0].set_ylabel("Phase angle [deg]")
points = axes[1].scatter(jnp.rad2deg(dense_beta[0]), dense_contrast[0] / 1e-10, c=dense_distance[0], s=12)
fig.colorbar(points, ax=axes[1], label="Star-planet distance [AU]")
axes[1].plot(jnp.rad2deg(beta[0]), from_scene[0] / 1e-10, "o", ms=5, color="k")
axes[1].set_xlabel("Phase angle [deg]")
axes[1].set_ylabel("Contrast at 550 nm [$10^{-10}$]")
plt.show()
```

The scene adds no physics of its own. It supplies the geometry from `dynamics` to
each source and combines the results, applying every `flux_scale` once. Point reads
(`Scene.contrasts`, `Scene.planet_flux_densities`) evaluate at one wavelength. Band
quantities go through `Scene.sources` and `Scene.band_contrasts`, which integrate
tabulated spectra exactly over a band; see [band integrals](band_integrals.md).

## Geometry and units

- Times are days from the scene epoch; absolute dates are converted once on the
  host with `scene.epoch.days(jd=...)`.
- **Every body stands where it is at the time that you give, and the time that its light
  takes is not subtracted.** With the star as the clock, a planet 0.4 AU nearer to us is
  seen 200 s later in its orbit, and one 2.5 AU farther away 1250 s earlier. At 10 pc
  this moves an Earth by 4 microarcsec and one at 5.2 AU by 11. Where that matters,
  ask for each planet at its own time: the time of the exposure minus
  `ephemeris.position_AU[k, :, 2]` over the speed of light, with `k` from
  `ephemeris.scene_planet_indices`. This distance is positive away from us, so a nearer
  planet gets a later time. Two or three rounds settle it.
- Photon flux densities are photons s$^{-1}$ m$^{-2}$ nm$^{-1}$, radiances are per
  steradian, and wavelengths are nanometres.
- The frame the positions are given in, and the angle conventions, are defined on the
  [orbix conventions page](https://orbix.readthedocs.io/en/latest/explanation/conventions.html).
  Disk orientation, scattering angle and the views drawn from them are in
  [scene geometry and views](scene_geometry.md).

## Batching scenes

A population of systems is many scenes. A scene whose arrays carry leading batch axes
holds them all, so a single compiled function reads them; the draws of a
[population](../how-to/draw_a_population.md) have this form. Scenes with the same
planet count and models stack leaf by leaf if each has exactly one `Planet`
group. A batch cannot carry a disk, local zodi, field sources or field galaxies.
The example removes the zodi first.

```{code-cell} ipython3
import equinox as eqx
import jax

bare = eqx.tree_at(lambda s: s.local_zodi, scene, None, is_leaf=lambda x: x is None)
batch = jax.tree.map(lambda *leaves: jnp.stack(leaves), bare, bare)
print("batch shape:", batch.batch_shape)
print("contrasts, one row of planets per scene:", batch.contrasts(550.0, times).shape)
```

## Where ExoVista fits

ExoVista generates systems; skyscapes holds them. {func}`skyscapes.from_exovista`
fills the slots above from a file, with a tabulated `Star`, tabulated planet contrast
models and a stored disk, so a loaded scene answers the same questions as one
assembled by hand. [The ExoVista page](exovista.md) lists the conversions.

## Used downstream

The same scene object is read by two consumers: the
[coronagraphoto](https://coronagraphoto.readthedocs.io) image simulator and the
[jaxedith](https://github.com/CoreySpohn/jaxedith) exposure-time calculator. Neither
copies the scene's content, they call its methods, so an image and an
exposure-time estimate come from the same physics.

```{mermaid}
flowchart LR
    src["External sources: ExoVista, spectra, catalogues"] --> sky(["skyscapes: Scene"])
    sky --> cor["coronagraphoto: images"]
    sky --> jet["jaxedith: count rates"]
    opt["optixstuff: Instrument"] --> cor
    opt --> jet
```

## Reading a scene back

- A scene is emitters plus the dynamics that place them, and geometry lives only in
  the dynamics.
- A question about the sky is three steps, orbit, geometry, source, and the scene's
  answer equals the by-hand answer.

The next page, [source models](source_models.md), opens the emitters one at a time.
