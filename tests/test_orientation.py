"""The isotropic orientation records agree with the chart reference measure."""

import jax
import jax.numpy as jnp
import numpy as np
import priorities.testing
from hwoutils.numerics import roundoff
from orbix.system import ClassicalChart

from skyscapes.population import IsotropicInclination


def test_distribution_contract(precision):
    """Allow 16 roundings in the logit, sigmoid and interval rescaling.

    The CDF/inverse pair adds sqrt, arcsin and half-angle sine/square;
    the distribution checker separately removes four ULPs of input error.
    """
    priorities.testing.check_distribution(
        IsotropicInclination(),
        jax.random.key(0),
        n_draws=50_000,
        rtol=float(roundoff(1, n_ops=16, dtype=precision)),
        unit_rtol=float(roundoff(1, n_ops=8, dtype=precision)),
    )
    assert np.isnan(IsotropicInclination().icdf(jnp.array([-0.1, 1.1]))).all()


def test_matches_classical_chart_reference_measure():
    """Density in i times |di/dz| is the chart density, up to the 1/2 normalization."""
    dist, chart = IsotropicInclination(), ClassicalChart()
    inc = jnp.linspace(0.1, 3.0, 9)
    z = -jnp.log(jnp.tan(inc / 2))
    x = jnp.zeros((9, 6)).at[:, 1].set(0.3).at[:, 2].set(z)
    base = jnp.zeros((9, 6)).at[:, 1].set(0.3)
    chart_inc = chart.log_volume(x) - chart.log_volume(base)
    # The chart density at z=0 is log(sech(0)^2)=0, so subtract nothing else.
    ours = dist.log_prob(inc) + jnp.log(jnp.sin(inc)) + jnp.log(2.0)
    np.testing.assert_allclose(ours, chart_inc, atol=1e-12)
