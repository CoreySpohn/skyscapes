"""Field sources: sky position in time, node fluxes, refusals and stacking.

The position truths are written from primitives (the Julian year, an observer
at a fixed position, the Earth's side of the Sun at the solstices), never from
``Scene.field_offsets`` itself. Scenes carry one massless planet, so
the star's reflex is exactly zero unless a test asks for it.
"""

import dataclasses

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.epoch import Epoch
from hwoutils.numerics import roundoff
from optixstuff.spectral import Band, Quadrature, Resolution
from orbix.observatory import (
    GeocentricObserver,
    L2HaloObserver,
    parallax_factor_AU,
)
from orbix.testing import FixedObserver

from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import (
    BlackbodyStar,
    FieldGalaxies,
    FieldSources,
    FlatStar,
    Planet,
    Scene,
    Star,
)

DIST_PC = 10.0
J2000 = Epoch(2451545.0)
PARALLAX_MAS = 1000.0 / DIST_PC
GEO = GeocentricObserver()
_DECEMBER_SOLSTICE_JD = 2451899.57  # 2000-12-21 01:37 UT


def _planet():
    model = GridPhysicalModel(
        jnp.array([400.0, 700.0]),
        jnp.array([0.0, 180.0]),
        jnp.full((1, 2, 2), 1e-10),
        held="linear",
    )
    return Planet(jnp.ones(1), model)


def _scene(
    *,
    field=None,
    pm=(0.0, 0.0),
    ra=0.0,
    dec=0.0,
    mass=0.0,
    a_AU=1.0,
    epoch=J2000,
    **kw,
):
    return Scene.from_classical(
        kw.pop("star", FlatStar(1e6)),
        _planet(),
        star_mass_Msun=1.0,
        planet_mass_Msun=mass,
        dist_pc=DIST_PC,
        a_AU=a_AU,
        e=0.0,
        i_rad=0.5,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.3,
        ra_deg=ra,
        dec_deg=dec,
        pm_east_mas_per_yr=None if pm is None else pm[0],
        pm_north_mas_per_yr=None if pm is None else pm[1],
        epoch=epoch,
        field_sources=field,
        **kw,
    )


def _field(east=0.0, north=0.0, pm=(0.0, 0.0), plx=PARALLAX_MAS, **kw):
    return FieldSources.from_sources(
        east_arcsec=[east],
        north_arcsec=[north],
        pm_east_mas_per_yr=[pm[0]],
        pm_north_mas_per_yr=[pm[1]],
        parallax_mas=[plx],
        spectra=[FlatStar(1.0)],
        **kw,
    )


@vv.case("field-source-astrometry", "code-verification", srq="proper-motion sign")
def test_field_source_moves_by_its_own_minus_the_host_proper_motion():
    """Fails if the host motion is added, the source motion is dropped or its axes swap.

    Truth: a host at (+100, -50) mas/yr against a source at (-30, +70) mas/yr
    with the host's parallax (so the parallax term is zero): after one Julian
    year (365.25 d) the source is at (-30 - 100, +70 + 50) mas = (-0.130,
    +0.120) arcsec relative to the host, by the definition of the unit. Dropping
    the source motion gives (-0.100, +0.050), swapping its axes (-0.030,
    +0.020), adding the host's (+0.070, +0.020). Tolerance 4 rounding
    operations of the lane.
    """
    field = _field(pm=(-30.0, 70.0))
    scene = _scene(field=field, pm=(100.0, -50.0))
    offsets = scene.field_offsets(jnp.array([0.0, 365.25]), GEO)
    assert offsets.shape == (2, 1, 2)
    moved = np.asarray(offsets[:, 0, 1] - offsets[:, 0, 0])
    np.testing.assert_allclose(
        moved,
        [-0.130, 0.120],
        rtol=0,
        atol=roundoff(0.13, n_ops=4, dtype=offsets.dtype),
    )
    np.testing.assert_array_equal(np.asarray(offsets[:, 0, 0]), 0.0)


@vv.case("field-source-astrometry", "code-verification", srq="parallax sign")
def test_field_source_at_infinity_shifts_toward_the_sun_side():
    """Fails if the parallax has the wrong sign or mixes the axes.

    Truth: host at ra = dec = 0, 10 pc (100 mas), no proper motion, source at
    infinity. For an observer at barycentric equatorial (0, Y, Z) the host
    is displaced by 100 mas * (-Y, -Z) while the source is not, so the source
    relative to the host is at +100 mas * (Y, Z) (east, north): an observer at
    exactly (0, 0.917, 0.398) AU gives (+91.7, +39.8) mas, to float round-off.
    The signs and size of the shift from the Earth's real position are
    anchored in :func:`test_field_offsets_follow_the_observer`.
    """
    scene = _scene(field=_field(plx=0.0))
    observer = FixedObserver(jnp.array([0.0, 0.917, 0.398]))
    explicit = scene.field_offsets(jnp.zeros(1), observer)
    np.testing.assert_allclose(
        1e3 * np.asarray(explicit[:, 0, 0]),
        [91.7, 39.8],
        rtol=0,
        atol=roundoff(100.0, n_ops=8, dtype=explicit.dtype),
    )


@vv.seam("orbix", "skyscapes")
@vv.case("field-source-astrometry", "code-verification", srq="observer seam")
def test_field_offsets_follow_the_observer():
    """Fails if the field read ignores the observer, misreads its scale or frame.

    Truth, absolute: a 10 pc host (100 mas) at ra = dec = 0 and a zero-parallax
    source, seen from the Earth at the solstices, where the sightline is
    perpendicular to the Sun-Earth line (quadrature). The Earth is at
    heliocentric ecliptic longitude 90 deg on 2000-12-21 and 270 deg half a
    year later, at the distance ``1 - e cos M`` (e = 0.0167, mean anomaly M
    -13.6 deg and +165.9 deg from the 2001-01-04 perihelion): 0.9838 and
    1.0162 AU. Rotated by the obliquity (23.4393 deg) its equatorial position is
    ``+-R (0, cos eps, sin eps)``, so the source sits at
    ``+-100 mas R (cos eps, sin eps)`` (east, north) relative to the host:
    (+90.26, +39.13) and (-93.23, -40.42) mas. Tolerance 1.1 mas, basis
    literature: the barycentric observer adds the Sun's barycentric offset, at
    most 0.0102 AU, about 2.2 solar radii (1.02 mas at 100 mas per AU; measured
    0.5 mas here, and anchored against astropy in orbix), plus 0.02 mas for the
    distance formula.
    An ecliptic position read as equatorial (north 0), swapped axes, a sign
    error or a unit slip each miss by more than 30 mas.

    Truth, relative: the scene reads the observer only through its parallax
    factor, so the offsets seen from the L2 halo minus those seen from the
    Earth are ``(plx_j - plx_host) * (P_L2 - P_geo)``, with ``P`` from
    ``parallax_factor_AU`` of each observer's own position, to round-off of
    the 100 mas terms. Physically the difference is the 0.008 to 0.013 AU
    Earth-L2 distance times 100 mas: between 0.5 and 2.5 mas. A call without
    the observer is a TypeError.
    """
    scene = _scene(field=_field(plx=0.0))
    solstice = float(scene.epoch.days(jd=_DECEMBER_SOLSTICE_JD))
    times = jnp.asarray([solstice, solstice + 182.625])
    eps = np.deg2rad(23.4393)
    earth_AU = np.array([0.9838, -1.0162])
    hand_mas = 100.0 * earth_AU[None, :] * np.array([[np.cos(eps)], [np.sin(eps)]])
    geocentric = scene.field_offsets(times, GEO)
    np.testing.assert_allclose(
        1e3 * np.asarray(geocentric)[:, 0], hand_mas, rtol=0, atol=1.1
    )
    halo = L2HaloObserver.from_default()
    difference = np.asarray(scene.field_offsets(times, halo) - geocentric)[:, 0]
    factors = [
        np.stack(parallax_factor_AU(0.0, 0.0, o.position_AU(scene.epoch, times)))
        for o in (halo, GEO)
    ]
    expected = 1e-3 * (0.0 - PARALLAX_MAS) * (factors[0] - factors[1])
    np.testing.assert_allclose(
        difference,
        expected,
        rtol=0,
        atol=roundoff(0.1, n_ops=8, dtype=difference.dtype),
    )
    shift_mas = 1e3 * np.hypot(difference[0], difference[1])
    assert np.all((shift_mas > 0.5) & (shift_mas < 2.5)), shift_mas
    with pytest.raises(TypeError):
        scene.field_offsets(times)


@vv.case("field-source-astrometry", "code-verification", srq="reflex sign")
def test_the_star_reflex_is_subtracted():
    """Fails if the reflex is added, or dropped.

    Truth: a source with the host's proper motion and parallax stays at its
    barycentric offset, so its offset from the star is that offset minus the
    star's barycentric reflex, read from ``Scene.star_reflex``. Tolerance 4
    rounding operations of the lane on the largest term.
    """
    scene = _scene(field=_field(east=0.3, north=-0.2), mass=1e-3, a_AU=5.0)
    times = jnp.array([0.0, 400.0, 900.0])
    offsets = scene.field_offsets(times, GEO)
    reflex = np.asarray(scene.star_reflex(times))
    assert np.max(np.abs(reflex)) > 1e-4
    base = np.array([0.3, -0.2])[:, None]
    np.testing.assert_allclose(
        np.asarray(offsets[:, 0]),
        base - reflex,
        rtol=0,
        atol=roundoff(0.3, n_ops=4, dtype=offsets.dtype),
    )


def test_field_offsets_refuse_what_they_cannot_place():
    """Fails if a missing proper motion or sky position is silently zero."""
    scene = _scene(field=_field(), epoch=Epoch(2451546.0))
    assert scene.requires_observer
    with pytest.raises(ValueError, match="proper motion"):
        _scene(field=_field(), pm=None).field_offsets(jnp.zeros(1), GEO)
    unplaced = Scene.from_classical(
        FlatStar(1.0),
        _planet(),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=DIST_PC,
        a_AU=1.0,
        e=0.0,
        i_rad=0.5,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.3,
        pm_east_mas_per_yr=0.0,
        pm_north_mas_per_yr=0.0,
        field_sources=_field(),
    )
    with pytest.raises(ValueError, match="sky position"):
        unplaced.field_offsets(jnp.zeros(1), GEO)
    with pytest.raises(ValueError, match="no field sources"):
        _scene().field_offsets(jnp.zeros(1), GEO)


@pytest.mark.parametrize("east", [[1.0], [jnp.nan, 1.0]])
def test_field_sources_refuse_a_place_that_is_none(east):
    """Fails if two stars share the one place that was given, or one is at NaN."""
    with pytest.raises(ValueError, match="east_arcsec"):
        FieldSources.from_sources(
            east_arcsec=east, north_arcsec=[0.0, 0.0], spectra=[FlatStar(1.0)] * 2
        )


def test_field_sources_refuse_a_distance_diluted_spectrum():
    """Fails if a spectrum diluted by the host distance reaches a field source."""
    with pytest.raises(ValueError, match="dilutes"):
        FieldSources.from_sources(
            east_arcsec=[0.0],
            north_arcsec=[0.0],
            spectra=[BlackbodyStar(5800.0, 7e8)],
        )
    with pytest.raises(ValueError, match="at least one"):
        FieldSources.from_sources(east_arcsec=[], north_arcsec=[], spectra=[])
    with pytest.raises(ValueError, match="capacity"):
        FieldSources.from_sources(
            east_arcsec=[0.0, 1.0],
            north_arcsec=[0.0, 1.0],
            spectra=[FlatStar(1.0)] * 2,
            capacity=1,
        )
    field = _field()
    for name in ("east_arcsec", "north_arcsec", "pm_east_mas_per_yr",
                 "pm_north_mas_per_yr", "parallax_mas"):  # fmt: skip
        with pytest.raises(ValueError, match=f"{name} must have shape"):
            dataclasses.replace(field, **{name: jnp.zeros(2)})


def test_the_scene_without_field_sources_has_no_field_values():
    """Fails if an absent field leaves a leaf, a source array or a table."""
    scene = _scene()
    rule = Quadrature.build([Band(500.0, 600.0)])
    sources = scene.sources(
        rule, Resolution.build(rule, *scene.spectral_tables()), jnp.zeros(1)
    )
    assert not scene.requires_observer
    assert scene.field_sources is None and sources.field_sources is None
    with_field = _scene(field=_field())
    assert len(jax.tree.leaves(with_field)) > len(jax.tree.leaves(scene))


def _tabulated(scale):
    return Star(
        wavelengths_nm=np.array([400.0, 500.0, 600.0, 700.0]),
        times_d=np.zeros(1),
        flux_density_jy=np.array([[1.0], [2.0], [1.5], [0.7]]) * scale,
        held="linear",
    )


@pytest.mark.parametrize("kind", ["flat", "table"])
def test_stacked_spectra_match_each_source_read_alone(kind):
    """Fails if vmap over a stacked spectrum differs from reading each alone.

    Truth: each source's node values from the same spectrum class built alone
    and read through ``node_flux_density`` on the same rule; both run the
    same operator, so the tolerance is 4 rounding operations. This also covers
    the float-annotated fields of ``FlatStar`` stacking on a leading axis. A
    padded slot (capacity 4, three sources) reads exactly zero.
    """
    if kind == "flat":
        spectra = [FlatStar(2e-3), FlatStar(5e-4, flux_scale=3.0), FlatStar(1e-2)]
    else:
        spectra = [_tabulated(1.0), _tabulated(2.5), _tabulated(0.4)]
    field = FieldSources.from_sources(
        east_arcsec=[0.1, -0.2, 0.3],
        north_arcsec=[0.0, 0.1, -0.1],
        spectra=spectra,
        capacity=4,
    )
    scene = _scene(field=field, star=spectra[0] if kind == "table" else FlatStar(1e6))
    rule = Quadrature.build([Band(450.0, 650.0)])
    if kind == "table":
        shared = _scene(
            field=field, star=spectra[0], field_galaxies=_galaxies(spectra[1])
        )
        assert [read.path for read in shared.spectral_reads()] == [
            "star",
            "planets[0].physical_model",
            "field_sources.spectrum",
            "field_galaxies.spectrum",
        ]
        # The star, field stars and galaxy all use the same grid.
        assert len(shared.resolution(rule).rules) == 2
    resolution = scene.resolution(rule)
    times = jnp.zeros(1)
    sources = scene.sources(rule, resolution, times)
    assert sources.field_sources.shape == (*rule.nodes_nm.shape, 4, 1)
    for j, spectrum in enumerate(spectra):
        alone = spectrum.node_flux_density(rule, resolution, times, dist_pc=DIST_PC)
        np.testing.assert_allclose(
            np.asarray(sources.field_sources[..., j, :]),
            np.asarray(alone),
            rtol=roundoff(1, n_ops=4, dtype=alone.dtype),
            atol=0,
        )
    np.testing.assert_array_equal(np.asarray(sources.field_sources[..., 3, :]), 0.0)
    assert field.capacity == 4 and not bool(field.valid[3])


def test_the_host_scale_does_not_scale_the_field_values():
    """Fails if the host flux_scale reaches a field source's node flux."""
    field = _field()
    rule = Quadrature.build([Band(450.0, 650.0)])
    values = []
    for scale in (1.0, 2.0):
        scene = _scene(field=field, star=FlatStar(1e6, flux_scale=scale))
        sources = scene.sources(
            rule, Resolution.build(rule, *scene.spectral_tables()), jnp.zeros(1)
        )
        values.append((sources.field_sources, sources.star))
    np.testing.assert_array_equal(values[0][0], values[1][0])
    np.testing.assert_array_equal(2 * values[0][1], values[1][1])


def test_field_leaves_are_live_under_jit_without_retrace():
    """Fails if a field value is static, so a new offset or flux recompiles."""
    scene = _scene(field=_field(east=0.1, north=0.2))
    calls = []

    @eqx.filter_jit
    def read(s):
        calls.append(1)
        return s.field_offsets(jnp.zeros(1), GEO)

    first = read(scene)
    moved = eqx.tree_at(lambda s: s.field_sources.east_arcsec, scene, jnp.array([0.4]))
    second = read(moved)
    assert len(calls) == 1
    np.testing.assert_allclose(np.asarray(second - first)[0], 0.3, atol=1e-6)


def test_epoch_is_the_scene_epoch_not_the_default():
    """Fails if the parallax factor ignores a non-default scene epoch."""
    base = _scene(field=_field(plx=0.0))
    shifted = _scene(field=_field(plx=0.0), epoch=Epoch(2451545.0 + 100.0))
    a = base.field_offsets(jnp.asarray([100.0]), GEO)
    b = shifted.field_offsets(jnp.asarray([0.0]), GEO)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-5)
    assert (
        abs(float(a[0, 0, 0] - base.field_offsets(jnp.zeros(1), GEO)[0, 0, 0])) > 1e-3
    )


def _galaxies(spectrum=None):
    return FieldGalaxies.from_galaxies(
        east_arcsec=[0.5],
        north_arcsec=[0.2],
        parallax_mas=[0.0],
        half_light_radius_arcsec=0.05,
        sersic_index=1.0,
        axis_ratio=1.0,
        position_angle_deg=0.0,
        spectra=[FlatStar(1.0) if spectrum is None else spectrum],
    )


def _with_valid(component, valid):
    return eqx.tree_at(lambda f: f.valid, component, jnp.asarray([valid]))


def test_field_light_components_name_the_components_with_a_valid_slot():
    """Fails if a padded component is reported lit or a lit one is missed.

    Truth: a scene with no field components, or with every slot padded, carries
    no field light; a component with a valid slot is named, sources before
    galaxies. No tolerance.
    """
    assert _scene().field_light_components() == ()
    padded = _scene(
        field=_with_valid(_field(), False),
        field_galaxies=_with_valid(_galaxies(), False),
    )
    assert padded.field_light_components() == ()
    sources = _scene(field=_field(), field_galaxies=_with_valid(_galaxies(), False))
    assert sources.field_light_components() == ("field_sources",)
    lines = Star(
        wavelengths_nm=[500.0, 501.0, 600.0],
        times_d=[0.0],
        flux_density_jy=jnp.ones((3, 1)),
        held="linear",
    )
    steps = _scene(field_galaxies=_galaxies(lines)).spectral_breaks_nm()
    assert set(lines.wavelengths_nm) <= set(steps)
    both = _scene(field=_field(), field_galaxies=_galaxies())
    assert both.field_light_components() == ("field_sources", "field_galaxies")
    galaxies = _scene(field=_with_valid(_field(), False), field_galaxies=_galaxies())
    assert galaxies.field_light_components() == ("field_galaxies",)


def test_field_light_components_count_a_traced_valid_as_lit():
    """Fails if a traced ``valid`` is read on the host or taken as padded.

    Truth: under jit with ``valid`` a traced input the answer cannot depend on
    its value, so the component is named whether the runtime mask is True or
    False. No tolerance.
    """
    scene = _scene(field=_with_valid(_field(), False))

    @jax.jit
    def names(valid):
        lit = eqx.tree_at(lambda s: s.field_sources.valid, scene, valid)
        found = lit.field_light_components()
        assert found == ("field_sources",)
        return jnp.asarray(len(found))

    for flag in (True, False):
        assert int(names(jnp.asarray([flag]))) == 1
