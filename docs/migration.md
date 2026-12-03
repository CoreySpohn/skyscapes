# Moving from 6.0 to 7.0

skyscapes 7.0 has two breaking changes for 6.0 code: every star model declares whether its
spectrum is apparent, and `Sources` carries the times it was read at and the facts that
built it. The release also adds field sources and field galaxies, whose reads take an
observer.

## Every star model declares `apparent_spectrum`

A field source sits at its own distance, not the host's, so a scene must know whether a
star model returns the flux at the observer or dilutes its spectrum by the host distance.
`AbstractStar.apparent_spectrum` is an abstract class trait with no default, so a new model
states which it is. The models in skyscapes declare it already (`Star` and `FlatStar` are
apparent; `BlackbodyStar` is not). A subclass outside skyscapes that does not declare it
cannot be instantiated: construction raises a `TypeError` that names `apparent_spectrum`.

- Declare `apparent_spectrum: ClassVar[bool] = True` when `_photon_flux_density` returns
  the flux at the observer whatever `dist_pc` it is given.
- Declare `apparent_spectrum: ClassVar[bool] = False` when it dilutes the spectrum by
  `dist_pc`. Such a model cannot be the spectrum of a field source.

```text
# 6.0
class ConstantStar(AbstractStar):
    flux_scale: Array = eqx.field(converter=as_float_leaf, default=1.0)

    def _photon_flux_density(self, wavelength_nm, time_d, *, dist_pc): ...
    def angular_diameter_arcsec(self, dist_pc): ...
```

```python
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array

from skyscapes.scene import AbstractStar


class ConstantStar(AbstractStar):
    """A star of constant photon flux density at the observer."""

    flux_scale: Array = eqx.field(converter=as_float_leaf, default=1.0)
    apparent_spectrum: ClassVar[bool] = True

    def _photon_flux_density(self, wavelength_nm, time_d, *, dist_pc):
        return jnp.ones_like(wavelength_nm)

    def angular_diameter_arcsec(self, dist_pc):
        return jnp.zeros_like(dist_pc)


flux = ConstantStar().photon_flux_density(jnp.array([500.0]), 0.0, dist_pc=10.0)
```

## `Sources` carries `times_d` and names what built it

`skyscapes.scene.Sources` has two new required leading fields. `times_d` is the times the record was read
at, in days from the scene epoch, shape `(T,)` (`(B, T)` for a batched scene).
`scene_digests` holds one row of eight `uint32` words per frozen scene path
(`scene.dynamics.frame`, `scene.local_zodi`, `scene.star`), shape `(3, 8)` (`(B, 3, 8)`
for a batched scene). A static `built_at` stamps the band rule (`layout` and
`quadrature`). `Scene.sources` fills all three, so code that gets its record from the
scene needs no change. Code that builds a `Sources` directly now has to pass `times_d`
and `scene_digests`, and a positional call shifts every other field two places to the
right: `Sources(unscaled_star, ...)` binds `unscaled_star` to `times_d`.

Construction refuses a record whose value rows and `times_d` disagree on the number of
times, a value with no time axis, and a `scene_digests` that is not `(..., 3, 8)`, with a
`ValueError` naming the value. The time itself is trusted: the record is a pytree, and a
copy made with `eqx.tree_at` or `dataclasses.replace` is not checked again. `times_d` is
held in the scene's precision, so a float64 time given to a float32 scene is rounded
before the read.

`skyscapes.scene.check_sources(sources, scene, quadrature)` compares a record with the
scene and band rule it is about to be read with. It raises
`hwoutils.provenance.StampMismatchError` when the rule or the star, frame or local zodi
differ, and returns the labels it could not verify (a record built under `jit` has
unknown scene digests). The planets, field sources and disk are not compared. A batched
`Scene` is digested whole and compared with every batch row; a stack of per-target
records is checked against a sequence of scenes. Check a batched record against the
batched scene, not a slice of either against an unpacked one: the refusal says so. A band
rule made by hand has no pieces, so its `layout` is stamped `absent`, a known value that
differs from the layout of a built rule.

The stamps are bitwise digests of what the record was built from. A record narrowed to
another precision after it was built, or built from an owner that was then changed, no
longer matches that owner, and `check_sources` refuses the pair and says to rebuild.
Narrow the scene and the rule first, then call `Scene.sources` on them; the record is
stamped in the precision it is read in.

```text
# 6.x
Sources(unscaled_star, star_scale, planets, local_zodi, ...)

# 7.0
Sources(times_d, scene_digests, unscaled_star, star_scale, planets, local_zodi, ...)
```

Readers of the record take the time from it. The `time_d` argument of jaxedith's
`rates` and its siblings is gone for that reason. The `time_d` argument of
`Scene.sources` is unchanged.

## Field reads take an observer

`Scene.field_offsets(time_d, observer, *, ephemeris=None)` and
`Scene.field_galaxy_offsets(time_d, observer, *, ephemeris=None)` are new in 7.0, so 6.0
code has nothing to migrate for them. The observer is a required
`orbix.observatory.AbstractObserver`, because the parallax of a field source depends on
where the telescope is: pass `L2HaloObserver.from_default()` for a telescope at L2 or
`GeocentricObserver()` for data taken from the Earth, whose positions include the
barycentric offset of the Sun. Pre-release builds took an optional `observer_AU=` keyword
with an Earth default, which is removed. The [field sources](explanation/field_sources.md)
page has a runnable example.

## Dependency floors

skyscapes 7.0 requires `hwoutils>=4.0.0`, `optixstuff>=8.0.0` and `orbix>=7.0.0`.

## The occurrence grid differs from ExoVista above about 5 Earth masses

`load_occurrence_table` builds the nominal grid the way ExoVista does, with one
difference. The radius scatter regime compares log masses. ExoVista compares linear
masses against log thresholds, which gives every mass above about 5 Earth masses the
Jovian scatter width. The total occurrence rate moves from 11.0002 to 11.0060 and draws
from the table change for giant planets.

## Two unused public helpers are removed

`skyscapes.physical_model.exojax.build_mie_cloud` is removed, together with its
re-export from `skyscapes.physical_model.exojax.components`. It downloaded
refractive-index data and built a Mie grid at call time, and nothing in the library
called it. Build the single-scattering albedo and asymmetry arrays with ExoJAX
directly and pass them to `MieCloud`.

`skyscapes.datasets.list_castelli_kurucz` is removed. Read the registered
temperatures from `skyscapes.datasets.CASTELLI_KURUCZ_TEFF_K` (a tuple of ints).
Calling either removed name raises `AttributeError`.
