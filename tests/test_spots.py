"""The law of the spots of a star, against drawn spots and a disk of pixels."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import canonical
from hwoutils.testing import assert_precision_closed

from skyscapes.scene import BlackbodyStar, FlatStar, Scene, SpotLaw, Star, StarSpots

RADIUS_M = 6.957e8
ROTATION_D, LIFE_D = 25.0, 40.0
# A tilted axis, spots off the equator, and bright regions that give back their light.
TILTED = SpotLaw(
    3e-3,
    ROTATION_D,
    LIFE_D,
    darkness=0.8,
    convection_m_per_s=3000.0,
    faculae=0.9,
    inclination_deg=60.0,
    latitude_deg=(-30.0, 40.0),
)
# The Sun from its equator, where the rotation alone moves the line.
LEVEL = SpotLaw(
    3e-3,
    ROTATION_D,
    LIFE_D,
    darkness=0.8,
    convection_m_per_s=0.0,
    latitude_deg=0.0,
)

pytestmark = pytest.mark.float64_only(reason="the strengths of the spots are 64-bit")


def disk(law, latitude_deg, longitude_deg, spot_deg, still_deg, rising_m_per_s, bright):
    """Return the light lost and the velocity of a star of pixels with one spot.

    The star turns as the longitude grows, so its left half comes towards us. Gas rises
    everywhere but in a cap of ``still_deg``, which is brighter than the rest by the
    share ``bright (1 - mu)``. The spot is a dark cap of ``spot_deg`` in its middle.
    """
    n = 1500
    axis = (np.arange(n) + 0.5) / n * 2 - 1
    x, y = np.meshgrid(axis, axis)
    on = x**2 + y**2 < 1
    z = np.sqrt(np.where(on, 1 - x**2 - y**2, 0))
    tilt = np.deg2rad(float(law.inclination_deg))
    latitude, longitude = np.deg2rad(latitude_deg), np.deg2rad(longitude_deg)
    # The pole, the place of the equator that faces us, and the one ahead of it.
    pole = np.array([0.0, np.sin(tilt), np.cos(tilt)])
    facing = np.array([0.0, -np.cos(tilt), np.sin(tilt)])
    ahead = np.array([1.0, 0.0, 0.0])
    around = np.cos(longitude) * facing + np.sin(longitude) * ahead
    middle = np.cos(latitude) * around + np.sin(latitude) * pole
    near = x * middle[0] + y * middle[1] + z * middle[2]
    spot = near > np.cos(np.deg2rad(spot_deg))
    still = near > np.cos(np.deg2rad(still_deg))
    rate = 2 * np.pi / (float(law.rotation_d) * 86400)
    turning = RADIUS_M * rate * np.sin(tilt) * x
    light = np.where(spot, 1 - float(law.darkness), 1.0)
    light = (light + np.where(still, bright * (1 - z), 0.0)) * on
    velocity = turning - np.where(still, 0.0, rising_m_per_s * z)
    quiet = np.sum(on * (turning - rising_m_per_s * z)) / on.sum()
    lost = 1 - light.sum() / on.sum()
    return lost, np.sum(light * velocity) / light.sum() - quiet


@pytest.mark.parametrize("longitude_deg", [-60.0, 0.0, 35.0])
def test_a_spot_does_what_it_does_to_a_disk_of_pixels(longitude_deg):
    """Fails on a wrong sign, radius or rate of what a spot does to light and line.

    A spot of 4 degrees in a bright region of 8 where no gas rises, on pixels of 0.13
    percent of the disk. The formulas are those of a point, and the square of the cosine
    is one percent less over the region. So the light holds to 1.5 percent of what the
    spot takes, of which the region gives back up to nine tenths. The law leaves out
    that the light that is lost had the mean velocity of the quiet star, two thirds of
    that of the gas. It is added here.
    """
    rising, bright, spot_deg, still_deg = 300.0, 0.4, 4.0, 8.0
    cover, region = (4 * np.sin(np.deg2rad(r) / 2) ** 2 for r in (spot_deg, still_deg))
    law = SpotLaw(
        1e-3,
        ROTATION_D,
        LIFE_D,
        darkness=0.8,
        convection_m_per_s=rising * region / cover,
        faculae=bright * region / cover,
        inclination_deg=70.0,
    )
    lost, speed = disk(law, 20.0, longitude_deg, spot_deg, still_deg, rising, bright)
    ones = jnp.ones((1, 1))
    area = cover * np.pi * RADIUS_M**2 * ones
    spots = StarSpots(jnp.zeros(1), 20.0 * ones, longitude_deg * ones, area, ones)
    light, velocity = law.light_and_velocity(spots, RADIUS_M)
    np.testing.assert_allclose(light, lost, atol=0.015 * 0.8 * cover)
    velocity = velocity - 2 / 3 * rising * lost
    # The line is that of the light that is left.
    np.testing.assert_allclose(velocity / (1 - lost), speed, atol=0.07)
    alone = law.light_and_velocity(replace(spots, area_m2=0 * area), RADIUS_M)
    np.testing.assert_array_equal(alone, 0.0)


@pytest.mark.parametrize("law", [TILTED, LEVEL], ids=["tilted", "level"])
def test_drawn_stars_have_the_covariance_of_the_law(law):
    """Fails if the law and the drawn spots are not the same star.

    2,000 stars, ten lags, light with light, velocity with velocity, and each of the two
    with the later other one. The largest of the 40 differences is below 4 of its own
    errors, which are 2 to 4 percent of the variance. They scatter by about one, and
    neighbors move together. One velocity of the wrong sign is off by 30.
    """
    lags = jnp.array([0.0, 1, 2, 4, 6, 9, 12, 18, 25, 50])
    count = 2000

    def star(key):
        spots = law.draw(key, lags, RADIUS_M)
        return jnp.concatenate(law.light_and_velocity(spots, RADIUS_M))

    keys = jax.random.split(jax.random.key(0), count)
    drawn = np.asarray(jax.lax.map(star, keys, batch_size=100))
    drawn = drawn - drawn.mean(0)
    seen = law.light(lags), law.velocity_m_per_s(lags, RADIUS_M)
    dates = jnp.concatenate((lags, lags))
    expected = np.asarray(law.covariance(dates, jnp.concatenate(seen)))
    for first in (0, lags.size):
        products = drawn[:, first, None] * drawn
        error = products.std(0) / np.sqrt(count)
        off = (products.mean(0) - expected[first]) / error
        assert np.max(np.abs(off)) < 4, (first, off)


def test_the_waves_are_the_turning_of_a_spot():
    """Fails if a wave has a wrong share, order or phase.

    A spot at a longitude has the strengths ``cos(k l)`` and ``sin(k l)``. The waves
    follow it over a turn but for the higher ones that they leave out: a tenth of the
    largest velocity and a twentieth of the light where it rises and sets.
    """
    dates, longitude = jnp.linspace(0.0, ROTATION_D, 41), 0.7
    order = np.arange(1, 6)
    pairs = np.stack((np.cos(order * longitude), np.sin(order * longitude)), axis=-1)
    strengths = np.concatenate(([1.0], pairs.ravel()))
    for belt, latitude in enumerate(np.deg2rad([-30.0, 40.0])):
        angle = longitude + 2 * np.pi * np.asarray(dates) / ROTATION_D
        tilt = np.deg2rad(60.0)
        cosine = np.cos(tilt) * np.sin(latitude)
        cosine = cosine + np.sin(tilt) * np.cos(latitude) * np.cos(angle)
        slope = -np.sin(tilt) * np.cos(latitude) * np.sin(angle)
        slope = slope * 2 * np.pi / (ROTATION_D * 86400)
        light = np.maximum(cosine, 0) * (0.8 - 0.9 * (1 - cosine))
        turning = light * RADIUS_M * slope
        mine = slice(11 * belt, 11 * (belt + 1))
        waves = TILTED.light(dates)[:, mine] @ strengths
        np.testing.assert_allclose(waves, light, atol=0.05 * np.abs(light).max())
        for rising in (3000.0, 0.0):
            law = replace(TILTED, convection_m_per_s=rising)
            velocity = turning + rising * np.maximum(cosine, 0) ** 2
            waves = law.velocity_m_per_s(dates, RADIUS_M)[:, mine] @ strengths
            atol = 0.1 * np.abs(velocity).max()
            np.testing.assert_allclose(waves, velocity, atol=atol)


def test_the_law_has_a_slope_where_a_spot_starts_to_be_always_seen():
    """Fails with a NaN, or a slope other than that of the numbers, at such a tilt."""

    def spread(tilt):
        law = SpotLaw(3e-3, 25.0, 40.0, darkness=0.8, convection_m_per_s=3000.0,
                      inclination_deg=tilt, latitude_deg=60.0)  # fmt: skip
        date = jnp.zeros(1)
        return law.covariance(date, law.velocity_m_per_s(date, RADIUS_M))[0, 0]

    slope = jax.grad(spread)(60.0)
    step = 1e-3
    np.testing.assert_allclose(
        slope, (spread(60.0 + step) - spread(60.0 - step)) / (2 * step), rtol=1e-4
    )


def test_the_waves_keep_the_precision_of_the_law():
    """Fails if a 32-bit star gets 64-bit light."""
    law, dates = canonical((TILTED, jnp.ones(3)), precision="float32")
    for seen in (law.light, lambda t: law.velocity_m_per_s(t, RADIUS_M)):
        assert_precision_closed(seen, dates)


def test_a_star_has_its_spots_and_its_radius():
    """Fails if a star loses its law, or one is taken that cannot be right."""
    scene = Scene.from_classical(
        FlatStar(1.0, 0.00093, spots=TILTED),
        (),
        star_mass_Msun=1.0,
        planet_mass_Msun=jnp.zeros(0),
        dist_pc=10.0,
        a_AU=jnp.zeros(0),
        e=0.0,
        i_rad=0.0,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.0,
        dust_free=True,
        order=(),
    )
    assert scene.star.spots is TILTED
    np.testing.assert_allclose(scene.star_radius_m, 6.956e8, rtol=1e-3)
    assert BlackbodyStar(5800.0, RADIUS_M).spots is None
    with pytest.raises(ValueError, match="needs a diameter"):
        TILTED.velocity_m_per_s(jnp.zeros(1), jnp.asarray(0.0))
    table = dict(wavelengths_nm=[500.0, 600.0], held="linear", spots=TILTED)
    Star(times_d=[0.0], flux_density_jy=jnp.ones((2, 1)), **table)
    with pytest.raises(ValueError, match="state it twice"):
        Star(times_d=[0.0, 1.0], flux_density_jy=jnp.ones((2, 2)), **table)
    with pytest.raises(ValueError, match="rotation_d of a law"):
        SpotLaw(1e-3, 0.0, 40.0, darkness=1.0, convection_m_per_s=0.0)
    with pytest.raises(ValueError, match="latitude_deg of a law"):
        replace(TILTED, latitude_deg=(15.0, 200.0))
