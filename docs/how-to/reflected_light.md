# Reflected light at every phase

{class}`~skyscapes.physical_model.ExoJaxPhysicalModel` takes `directions`, which
says how its atmosphere is lit. What the two choices mean, and what each costs,
is in [physical models](../explanation/physical_models.md).

## A planet with clouds over half of it

One cloud deck over the whole planet is no Earth. A planet that is half clouded
is two models with half the light each. Both need the line lists of their
molecules, so this block is shown and not executed.

```python notest
import jax.numpy as jnp
from hwoutils.precision import enable_x64
from skyscapes.physical_model import ExoJaxPhysicalModel, SumPhysicalModel

enable_x64()

common = dict(
    log_mmrs={"H2O": jnp.array([-2.5]), "O2": jnp.array([-0.64])},
    T_eq_K=jnp.array([288.0]),
    T_alpha=jnp.array([0.07]),
    log_surface_albedo=jnp.log10(jnp.array([0.15])),
    log_gravity_cgs=jnp.array([2.99]),
    directions=6,
    low_nm=750.0,
    high_nm=780.0,
)
clear = ExoJaxPhysicalModel.from_default_setup(
    **common, log_cloud_opt_depth=jnp.array([-10.0])
)
cloudy = ExoJaxPhysicalModel.from_default_setup(
    **common,
    log_cloud_pressure_bar=jnp.log10(jnp.array([0.7])),
    log_cloud_opt_depth=jnp.array([1.0]),
)
half = SumPhysicalModel((clear, cloudy), weights=jnp.array([0.5, 0.5]))
```

`weights` is a leaf of the model, so the cloudy fraction can be fitted as
`weights=jnp.stack([1 - f, f])`.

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
