# Reflected light at every phase

{class}`~skyscapes.physical_model.ExoJaxPhysicalModel` takes `directions`, which
says how its atmosphere is lit. What the two choices mean, and what each costs,
is in [physical models](../explanation/physical_models.md).

## A planet with clouds over half of it

One cloud deck over the whole planet is no Earth. A half clouded planet has
one atmosphere with a `cloud_cover`: that share of the disk lies under
`clouds` and the rest under `other_clouds`, which is clear sky unless it is
given. Gases, temperatures, gravity and ground are the same under both. The
block needs the line lists of its molecules, so it is shown and not executed.

```python notest
import jax.numpy as jnp
from hwoutils.precision import enable_x64
from skyscapes.physical_model import ExoJaxPhysicalModel
from skyscapes.physical_model.exojax import (
    Atmosphere,
    FlatSurface,
    GrayCloud,
    PowerLawTPProfile,
)

enable_x64()

air = Atmosphere(
    species={"H2O": jnp.array([-2.5]), "O2": jnp.array([-0.64])},
    tp_profile=PowerLawTPProfile(
        T_eq_K=jnp.array([288.0]), T_alpha=jnp.array([0.07])
    ),
    surface=FlatSurface(log_albedo=jnp.log10(jnp.array([0.15]))),
    clouds=GrayCloud(
        log_pressure_bar=jnp.log10(jnp.array([0.7])),
        log_opt_depth=jnp.array([1.0]),
    ),
    cloud_cover=jnp.array([0.5]),
    log_gravity_cgs=jnp.array([2.99]),
)
half = ExoJaxPhysicalModel.from_default_setup(
    air, directions=6, low_nm=750.0, high_nm=780.0
)
```

`cloud_cover` is a leaf of the atmosphere, so the cloudy share can be fitted.

## The solver on layers of your own

{func}`~skyscapes.physical_model.reflect` knows no gases. It takes the optical
depth of each layer (top first), the share of it that each kind of scatterer
scatters, the Legendre moments of each kind's phase function, and the albedo of
the ground. One solve then serves every phase angle.

```python
import jax.numpy as jnp
import numpy as np
from hwoutils.precision import enable_x64
from skyscapes.physical_model import reflect

enable_x64()

dtau = jnp.array([[0.1], [10.0]])  # (layers, wavelengths)
share = jnp.array(  # (kinds, layers, wavelengths): gas, then cloud
    [[[0.99], [0.001]], [[0.0], [0.998]]]
)
gas = np.zeros(128)
gas[:3] = 1.0, 0.0, 0.1  # Rayleigh
cloud = 0.85 ** np.arange(128)  # Henyey-Greenstein, g = 0.85
solved = reflect(dtau, share, np.stack([gas, cloud], 1), jnp.array([0.15]), 6)

phase_angle = jnp.radians(jnp.array([30.0, 90.0, 135.0]))
curve = solved.contrast_curve(phase_angle)  # (angles, wavelengths), Rp = a
assert curve.shape == (3, 1) and jnp.all(curve > 0)
```

Multiply the curve by $(R_p/a)^2$ for the contrast of a planet.
