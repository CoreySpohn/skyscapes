---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Band integrals of tabulated spectra

A coronagraph does not look at one wavelength. It collects light over a band, so the
quantity that matters is the star's flux integrated over, say, 500 to 600 nm. For a
blackbody that integral is easy. For a real star it is not, because the spectrum is
full of lines. A few well-chosen wavelengths cannot do the job, so `Scene.sources` reads the
whole table at each node instead.

## A real spectrum across one band

Let's take a PHOENIX model atmosphere for a Sun-like star at 10 pc. Its table holds
far more points than any rule we can afford to evaluate.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.constants import Mearth2kg, Msun2kg, Rsun2m
from optixstuff.spectral import Band, Quadrature

from skyscapes import Scene
from skyscapes.io import from_phoenix
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import Planet

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

star = from_phoenix(
    5800.0, 4.5, dist_pc=10.0, radius_m=Rsun2m, wavelength_range_nm=(400.0, 900.0)
)
print(star)

wavelength_nm = np.linspace(500.0, 600.0, 200001)
flux = np.asarray(star.photon_flux_density(jnp.asarray(wavelength_nm), jnp.zeros(()), dist_pc=10.0))
exact = np.trapezoid(flux, wavelength_nm)

fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
ax.plot(wavelength_nm, flux / 1e6)
ax.set_xlabel("Wavelength [nm]")
ax.set_ylabel("Photon flux density\n" r"[$10^6$ ph s$^{-1}$ m$^{-2}$ nm$^{-1}$]")
plt.show()
print(f"integral over 500 to 600 nm, on a fine grid: {exact:.4e} ph/s/m^2")
```

The spectrum has deep absorption lines, and the exact integral on a fine grid is the
number printed. Every rule below is judged against it.

## Reading the table at a few wavelengths

The usual way to integrate a smooth function is a Gauss rule: evaluate at a handful of
nodes and add them with weights. Here are four Gauss-Legendre nodes on the band, drawn
on the spectrum, and the error of the rule as the number of nodes grows.

```{code-cell} ipython3
def gauss_estimate(n_nodes):
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    nodes = 550.0 + 50.0 * x
    values = np.asarray(star.photon_flux_density(jnp.asarray(nodes), jnp.zeros(()), dist_pc=10.0))
    return nodes, np.sum(50.0 * w * values)


four_nodes, _ = gauss_estimate(4)
counts = np.array([2, 4, 8, 16, 32, 64, 128])
errors = np.array([gauss_estimate(n)[1] / exact - 1.0 for n in counts])

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
axes[0].plot(wavelength_nm, flux / 1e6)
axes[0].vlines(four_nodes, 0.0, 1.4, color="gray", ls="--", label="four nodes")
axes[0].set_xlabel("Wavelength [nm]")
axes[0].set_ylabel("Photon flux density\n" r"[$10^6$ ph s$^{-1}$ m$^{-2}$ nm$^{-1}$]")
axes[0].legend(frameon=False, loc="lower right")
axes[1].semilogy(counts, np.abs(errors), "o-")
axes[1].set_xscale("log")
axes[1].set_xlabel("Number of nodes")
axes[1].set_ylabel("Relative error")
plt.show()
print("relative error with four nodes:", errors[1])
```

The error with four nodes is large, and the right panel shows the more important
fact: more nodes make it fall to one to three percent and then stall. The spectrum has more lines than any affordable
number of nodes, so the rule keeps landing on or off a line by chance. Splitting the band at every line is exact but costs a set of
nodes per line. What is needed is a rule that keeps four nodes and reads the table
more cleverly.

## Reading the whole table at each node

`Scene.sources` keeps the nodes of the band rule and changes the number read at each
one instead. On one piece of a band, with nodes $\lambda_k$, weights $w_k$ and the
Lagrange polynomials $\ell_k$ of the nodes, a spectrum $\phi$ has the node-effective
value

$$\bar\phi_k = \frac{1}{w_k} \int \phi(\lambda)\, \ell_k(\lambda)\, d\lambda .$$

A figure makes the equation concrete. The Lagrange polynomial $\ell_k$ of a node is the
curve that equals one at that node and zero at the other three. The weight function at
each node is a smooth hump spread across the whole band, not a spike at one wavelength.

```{code-cell} ipython3
x_nodes, _ = np.polynomial.legendre.leggauss(4)
x = np.linspace(-1.0, 1.0, 400)
fig, ax = plt.subplots(figsize=(6.4, 3.2), layout="constrained")
for k in range(4):
    others = np.delete(x_nodes, k)
    ell = np.prod([(x - o) / (x_nodes[k] - o) for o in others], axis=0)
    ax.plot(550.0 + 50.0 * x, ell, label=f"node {k + 1}")
    ax.plot(550.0 + 50.0 * x_nodes[k], 1.0, "ko", ms=3)
ax.set_xlabel("Wavelength [nm]")
ax.set_ylabel(r"Lagrange polynomial $\ell_k$")
ax.legend(frameon=False, ncols=2)
plt.show()
```

Read the equation in words: at each node, instead of the spectrum's value there, take
its weighted average over the whole band, with the node's own Lagrange polynomial as
the weight. Summed with the weights and a response $R$ at the nodes, these values give
the integral of $\phi R$ over the piece: exactly in $\phi$, however rough, and exactly
for any $R$ that is a polynomial of degree below the number of nodes.

A table is linear in its values through its own interpolant, so $\bar\phi$ is a fixed
matrix applied to the table values. The matrix depends on the nodes and on the table's
knots, never on a value, so it is built once on the host
(`optixstuff.spectral.Resolution`) and applied inside the traced program, where the
table values stay live leaves: they can be fitted, and they change without a retrace.

## The same band through `Scene.sources`

Build the shared scene around this star, the rule for the band, and the operator that
applies the equation. Then compare with the fine-grid integral.

```{code-cell} ipython3
scene = Scene.from_classical(
    star,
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
)

rule = Quadrature.build([Band(500.0, 600.0)])  # four nodes, no star knots
print(rule)
resolution = scene.resolution(rule)
sources = scene.sources(rule, resolution, jnp.zeros(1))
star_band = rule.integrate(sources.star)  # (bands, times), exact in the table
planet_band = rule.integrate(sources.planets)  # (bands, planets, times)

print(f"fine grid:          {exact:.6e}")
print(f"Scene.sources rule: {float(star_band[0, 0]):.6e}")
print("relative difference:", float(star_band[0, 0]) / exact - 1.0)
```

The same four nodes now reproduce the fine-grid integral to the relative difference printed, which is
set by the fine grid's own accuracy. The planet's band flux comes out of the same call, and it is the
star's node-effective flux times the planet's contrast.

## The same band behind a filter

A camera does not see the band but what its filter and its detector pass, and such a
curve has structure too. Reading it at the four nodes brings back the first problem. So
an instrument hands the sky a `Passband`, its wavelengths together with its curve, and
the functions of `skyscapes.light` put the curve inside the integral above. The weight
$w_k$ becomes the integral of the curve $T$ times $\ell_k$:

$$\bar\phi_k = \frac{\int T(\lambda)\, \phi(\lambda)\, \ell_k(\lambda)\, d\lambda}
{\int T(\lambda)\, \ell_k(\lambda)\, d\lambda} .$$

```{code-cell} ipython3
from optixstuff.light import BandRule, Passband
from optixstuff.spectral import Transmission

from skyscapes.light import sources as light_of

filter_nm = np.linspace(500.0, 600.0, 41)
passes = Transmission(filter_nm, 0.8 * np.sin(np.pi * (filter_nm - 500.0) / 100.0) ** 2)
seen = Passband(BandRule.from_band(Band(500.0, 600.0)), passes, filter_nm)

flux = light_of(scene, seen, 0.0, 0.0).flux[0]  # one value per node
through = float(seen.weights_nm @ (seen.response * flux))

fine_nm = np.linspace(500.0, 600.0, 400_001)
spectrum = np.asarray(star.photon_flux_density(jnp.asarray(fine_nm), 0.0, dist_pc=10.0))
whole = np.trapezoid(spectrum * np.asarray(passes(fine_nm)), fine_nm)
at_nodes = np.asarray(star.photon_flux_density(jnp.asarray(seen.nodes_nm), 0.0, dist_pc=10.0))
print(f"through the passband: {through / whole - 1:+.1e} of the light is missing")
print(f"star and filter read at the nodes: {float(seen.weights_nm @ (at_nodes * passes(seen.nodes_nm))) / whole - 1:+.1e}")
```

A prepared exposure of `coronagraphoto` makes it: `sources(scene, ready.passband, ...)`.
The dust and the zodiacal light are read the same way.

## Reference: how a scene reduces its tables

The rest of the page is for readers who extend the sources or build operators by hand.
Three terms recur. A knot is one wavelength at which a table stores a value; the knots of
a table are fixed when it is built. The node-effective value is the quantity
$\bar\phi_k$ above. A digest is a short fingerprint of a table's knots, which lets a
traced program find the operator built for them.

### What each source reduces

`Scene.spectral_reads()` pairs each table with its path in the scene.
The list includes the tabulated star, each planet group with a tabulated
physical model, and any tabulated local zodi, field source or galaxy spectra.
A smooth star contributes no cached values, even when a planet has a table.
`Scene.resolution(rule)` builds one operator per grid on the science rule.
Only a tabulated star gets extra operators for disk calibration bands.
Each source then has its own node method:

- `Star`, through `node_flux_density`: the table reduced by its operator. A smooth
  star (`BlackbodyStar`, `FlatStar`) is sampled at the nodes, which is exact Gauss on a
  smooth spectrum.
- A planet model without knots, through `node_photon_flux_density`: its contrast at
  the nodes times the node-effective star for reflected light. For thermal light
  (`BlackbodyPhysicalModel`) it returns its own flux at the nodes, and the star does
  not enter.
- A planet model with knots, through `node_photon_flux_density`: its flux evaluated on
  a fine grid between the union of the knots of its table and the star's (knots closer
  than the wavelength tolerance stay distinct edges), and reduced, so it is exact in
  both tables. A `SumPhysicalModel` holding a tabulated component is reduced as one
  table on the union of its components' knots.
- The local zodi, through `node_radiance`: a `PrecomputedZodi` has its table reduced.
  `AYOZodi` and `LeinertZodi` are sampled at the nodes, which is exact when they are
  declared to `Quadrature.build`, because their knots are then piece edges.

### The assembled record

`Scene.sources` assembles them once into a `Sources` record: `star`
(bands, nodes, times), `planets` (bands, nodes, planets, times) in flux form,
`local_zodi`, and the star's scale. `Sources.contrast` is `planets / star`, the
star-weighted node contrast. It is an intermediate quantity: multiplied by the
node-effective star it returns the planet's node flux, which a route that
takes a contrast needs, but it is not a physical contrast to plot.

For a disk
defined relative to the star, `Sources.node_star(w, q)` returns the star at one
node, and `Sources.node_star()` the star at every node, to pass as `star=` to
`Scene.photon_radiance` or `Scene.photon_radiance_at`; the disk then carries the
star's node-effective value instead of its point sample.

`Scene.band_contrasts(..., resolution=resolution)` reads the star and the
planets the same way; the resolution is required, and a scene with no table
takes an empty `Resolution()`.

### What a fit can and cannot move

A fit cannot move a knot grid the operators were built on: every table holds
its knots as a static `optixstuff.spectral.Knots` (immutable float64 host data,
compared by its digest), never as a fitted parameter, so a fit request that names a knot
grid is refused and a gradient has no knot entry.

`Scene.contrasts`, `Scene.planet_flux_densities` and `photon_flux_density` remain
point reads: right for a monochromatic question and for a smooth contrast,
wrong by the stellar line error for a band quantity under a rough star.

### Three rules for the right operator

Three rules keep an operator from being applied to the wrong table:

- Every piece of every band must lie inside every source table, from its first
  knot to its last. `Resolution.build` refuses a band that leaves a table,
  naming the table's end; end the band there, or load the table over the band.
- Each table's operator is found inside a traced program by the digest of its
  static knots. A tabulated source on a rule built without it raises at trace
  time.
- Knots must be concrete: a table is built on the host, though its values may
  be traced. A table rebuilt on other knots has another digest, so a
  `Resolution` built for the old knots has no rule for it and refuses; build
  the resolution again.

An operator belongs to the full rule: `Quadrature.band(i)` has no operator of
its own, so a route that works band by band reads `Scene.sources` once on the
full rule and carries the rows of each band.

## Why four nodes are enough

- A real stellar spectrum has more lines than any affordable node count, so a point
  rule on it does not converge as nodes are added.
- `Scene.sources` keeps four nodes and reads the whole table at each, which reproduces
  the exact band integral.

The [band contrasts how-to](../how-to/band_contrasts.md) applies this to a planet's
contrast in a set of bands.
