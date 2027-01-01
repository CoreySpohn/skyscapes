---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Draw a planet population around a list of stars

{mod}`skyscapes.population` draws the planets of a synthetic universe from
occurrence rates. Give it the masses and luminosities of the stars in a target
list, and it returns a {class}`~skyscapes.Scene` for every star, with planets that
have masses, radii, orbits and albedo types. The draw is a pure function of a JAX
PRNG key: the same key and the same stars always give the same planets.

## One world

The rates of Dulz et al. (2020) and the planet types come with the package.
{class}`~skyscapes.population.OccurrencePopulation` puts them together, and
{class}`~skyscapes.population.HostStars` holds the stars. Three stars are enough to
see the shape of the result.

```{code-cell} ipython3
import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.epoch import Epoch

from skyscapes.population import (
    HostStars,
    OccurrencePopulation,
    PopulationConfig,
    load_occurrence_table,
    load_planet_types,
)
from skyscapes.scene import FlatStar

jax.config.update("jax_enable_x64", True)

population = OccurrencePopulation(
    load_occurrence_table(), load_planet_types(), PopulationConfig(), Epoch()
)
stars = HostStars(
    star_id=jnp.arange(3),
    mass_Msun=jnp.array([1.0, 0.8, 0.5]),
    luminosity_Lsun=jnp.array([1.0, 0.5, 0.2]),
    dist_pc=jnp.array([5.0, 8.0, 12.0]),
    star=FlatStar(1e9 * jnp.ones(3), jnp.zeros(3)),
)
draw = eqx.filter_jit(population.sample)
systems = draw(jax.random.key(0), stars, 2, stable=False, dust_free=True)
print("worlds, stars, slots:", systems.valid.shape)
print("planets per star:", systems.valid.sum(axis=-1).tolist())
print("expected per star:", population.rate(stars))
```

The scenes have the batch shape `(n_worlds, n_stars)`. Each star owns `max_planets`
slots, and `valid` marks those that hold a planet, inner planets first. A star with
more planets than slots stops the draw with an error that names the star by its
place in the list. At these rates that happens once in 400 billion stars.

A batch has no disk and no local zodiacal light, so its rates exclude both, and
`dust_free=True` says that you know. {func}`skyscapes.light.place` puts one drawn
system on the sky, with dust. Keep the star IDs beside the batch.

Each star has random numbers of its own, set by its `star_id`. If you select or
reorder the stars, the planets of the others stay as they were.

## Two ways to draw

The published rates are rates of planets that exist. Both ways of drawing give these
rates, for every separation and size. You have to say which one you want, because
they differ in how the planets of one star go together.

| | `stable=False` | `stable=True` |
|---|---|---|
| Planets of one star | each on its own | all keep their distance |
| Number of planets | Poisson | varies less, half the variance |
| Density | {meth}`~skyscapes.population.OccurrencePopulation.log_prob` | none |
| Stars | all | 0.5 to 2 solar masses |
| Use | yields, fits of the rates | several planets of one star at once |

Two planets are too close when they are less than 6 mutual Hill radii apart.
Planets on their own do not care, so most systems have such a pair.
{meth}`~skyscapes.population.OccurrencePopulation.hill_stable` tells which planets
stand. It goes from the heaviest planet to the lightest, and a planet stands if no
heavier planet that stands is too close.

```{code-cell} ipython3
together = draw(jax.random.key(0), stars, 2, stable=True, dust_free=True)
for name, batch in (("on their own", systems), ("stable", together)):
    stands = population.hill_stable(batch)
    print(name, "- planets:", int(batch.valid.sum()), "that stand:", int(stands.sum()))
```

```{important}
A yield counts every planet, whether it stands or not. The rates already leave out
the planets that nature removed. If you drop the flagged ones, you remove them a
second time and lose a quarter of the Earth-like planets.
```

`stable=True` needs a table that was made for the published rates, 6 mutual Hill radii
and stars of 0.5 to 2 solar masses, and refuses everything else. Around lighter stars
the room runs out for the many small planets that the rates demand.

## Find the exoEarth candidates

{meth}`~skyscapes.population.OccurrencePopulation.earth_like` applies the
exoEarth-candidate box, a semi-major axis inside the habitable zone and a radius in
the Earth-like range. {func}`~skyscapes.population.earth_like` is the same box for
plain numbers.

```{code-cell} ipython3
many = HostStars(
    jnp.arange(1000),
    jnp.ones(1000),
    jnp.ones(1000),
    10 * jnp.ones(1000),
    FlatStar(1e9 * jnp.ones(1000), jnp.zeros(1000)),
)


@eqx.filter_jit
def candidates(key):
    drawn = population.sample(key, many, 1, stable=False, dust_free=True)
    return population.earth_like(drawn, many).sum(axis=-1)


print("exoEarth candidates per Sun-like star:", candidates(jax.random.key(1)).mean())
```

The published rates predict 0.245 candidates per star. For 1000 independent
stars the Poisson standard error is about 0.016 (the square root of 245 divided
by 1000). This draw gives 0.222, about 1.5 standard errors below the prediction.

An average over planets needs no draw of whole systems.
{meth}`~skyscapes.population.OccurrencePopulation.mark_sample` draws single planets.
The mean of any function over them, times
{meth}`~skyscapes.population.OccurrencePopulation.rate`, is its expected sum over the
planets of the star. This has no noise from the number of planets.

```{code-cell} ipython3
sun = jax.tree.map(lambda x: x[:1], many)


@eqx.filter_jit
def candidate_share(key):
    planets = population.mark_sample(key, 200_000, sun, dust_free=True)
    return population.earth_like(planets, sun).mean()


share = candidate_share(jax.random.key(2))
print("exoEarth candidates per Sun-like star:", share * population.rate(sun)[0])
```

This draw of 200,000 planets gives 0.245 to three decimal places. The standard
error is about 0.004, from the binomial error on `share` times the rate.

Reduce large draws inside the compiled function, as here. Every system carries the
albedo spectra of all planet types, 0.2 MB, and what the function does not return is
never stored.

## See the population

Let's plot the radius of each planet of a hundred Sun-like stars against its
semi-major axis.

```{code-cell} ipython3
import hwostyle
import matplotlib.pyplot as plt

hwostyle.use("light")
hundred = jax.tree.map(lambda x: x[:100], many)
drawn = draw(jax.random.key(3), hundred, 1, stable=False, dust_free=True)
fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
ax.scatter(
    drawn.dynamics.orbits.a_AU[drawn.valid],
    drawn.planets[0].Rp_Rearth[drawn.valid],
    s=8,
)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Semi-major axis [AU]")
ax.set_ylabel("Radius [R$_\\oplus$]")
plt.show()
```

Masses and radii scatter about the mean relation of Chen and Kipping (2017). The
rates are published in radius below 10 Earth radii and in mass above. What was
published stays as drawn, and the other of the two gets the scatter. At its radius, the
mass of a rocky planet is then uncertain by a factor of 1.4, and that of a Neptune by a
factor of 1.8.

Each planet has to be counted once, so the scatter stops where the other table begins.
The mean mass at 10 Earth radii is 71.6 Earth masses. No planet of 10 radii or more is
lighter than that, and no smaller planet is heavier. Puffy planets of low mass are
missing from a draw.

## Choose the eccentricity and the inclination

The defaults are those of the ExoVista generator: circular orbits, and planet
inclinations to the system midplane uniform from 0 to 5 degrees. The midplanes
point in all directions. {class}`~skyscapes.population.PopulationConfig` changes
either one with a `priorities` distribution.
{func}`~skyscapes.population.kipping_eccentricity` and
{func}`~skyscapes.population.rayleigh_eccentricity` build the two common
eccentricity distributions, and `inclination_rad` takes any distribution on
$[0, \pi]$, or `None` for coplanar orbits. Eccentricities are not used to decide
which planets are too close.

```{code-cell} ipython3
from skyscapes.population import kipping_eccentricity

eccentric = eqx.tree_at(
    lambda p: p.config,
    population,
    PopulationConfig(eccentricity=kipping_eccentricity(0.8)),
)
systems = eqx.filter_jit(eccentric.sample)(
    jax.random.key(0), stars, 2, stable=False, dust_free=True
)
orbits = systems.dynamics.orbits
print("eccentricities of star 0:", jnp.hypot(orbits.ex, orbits.ey)[0, 0, :4])
```

## Score the rates

{meth}`~skyscapes.population.OccurrencePopulation.log_prob` is the density of the
planets of each star that were drawn with `stable=False`: of their separations,
eccentricities, masses, radii and types. It leaves out the orientation of the orbits.
The planets of one star share a plane, and the rates say nothing about it. If you put a
factor on all rates and look for the best one, you find the number of planets drawn
over the number expected.

```{code-cell} ipython3
@eqx.filter_jit
def log_prob(factor):
    rates = factor * eccentric.occurrence.rate
    scaled = eqx.tree_at(lambda p: p.occurrence.rate, eccentric, rates)
    return scaled.log_prob(systems, stars).sum()


best = systems.valid.sum() / (2 * population.rate(stars).sum())
print("best factor:", best)
print("slope there:", jax.grad(log_prob)(best))
```

The planets have no order, and the density is per ln(semi-major axis), eccentricity,
Earth mass and Earth radius of each.
{meth}`~skyscapes.population.OccurrencePopulation.log_intensity` is the density of one
planet with the orientation of its orbit, against the reference measure of orbix's
classical orbit chart. Use it to weigh the orbits of a single planet.

A fit of one star's planets takes its law from the population:
{meth}`~skyscapes.population.OccurrencePopulation.orbit_law` returns the
{class}`~skyscapes.population.OrbitLaw` that the separations, eccentricities and
orientations of the draws follow, for the orbit blocks of a fit.

Both need an eccentricity distribution, and x64 before you build the population, the
stars and the scenes. Otherwise they raise an error.

## Around the stars of the HWO target list

{func}`skyscapes.io.read_hpic` reads the public
[input catalog](https://doi.org/10.5281/zenodo.17178761) (Tuchow et al. 2024,
arXiv:2402.08038) into `HostStars`.

```python notest
# full_HPIC.txt is in the archive behind the link above
from skyscapes.io import read_hpic

catalog = read_hpic("full_HPIC.txt")
near = catalog.select(catalog.dwarf & (catalog.stars.dist_pc < 15.0))
luminosity = near.stars.luminosity_Lsun
tau_ceti = catalog.index("TIC 419015728")
catalog.companions.delta_mag[tau_ceti]  # neighbors, by source
```

A star without a distance, V magnitude, luminosity, mass, temperature or radius is left
out, and `catalog.left_out` says what it lacks. Each star is a blackbody of its
temperature and radius, scaled to its V magnitude.
`catalog.companions` holds separation and magnitude difference of the neighbors on the
sky from the Washington Double Star catalog and from Gaia. Their light falls beside the
target. One binary can stand in several columns.
