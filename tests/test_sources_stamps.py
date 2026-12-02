"""Sources names the band rule and the scene it was built from.

``check_sources`` reads those names. The stamps are facts about identity, so every
truth here is an equality or a named refusal: the same inputs pass, and each listed
change is refused with its label.
"""

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import canonical
from hwoutils.provenance import StampMismatchError
from optixstuff.spectral import Band, Quadrature, Resolution

from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import (
    AYOZodi,
    BlackbodyStar,
    Planet,
    Scene,
    Sources,
    check_sources,
)

BANDS = (Band(500.0, 555.0), Band(735.0, 785.0))
TIMES = jnp.zeros(2)


def _scene(flux_scale=1.0, temperature_K=5772.0, a_AU=1.0, dist_pc=10.0, zodi=None):
    star = BlackbodyStar(temperature_K, 6.957e8, flux_scale=flux_scale)
    planet = Planet(jnp.ones(1), LambertianPhysicalModel(jnp.array([0.3])))
    return Scene.from_classical(
        star,
        (planet,),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=dist_pc,
        a_AU=jnp.asarray([a_AU]),
        local_zodi=zodi,
        e=0.0,
        i_rad=0.5,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.3,
    )


@pytest.fixture(scope="module")
def rule():
    return Quadrature.build(BANDS, order=3)


def _read(scene, rule):
    return scene.sources(rule, Resolution(), TIMES)


@vv.case("scene-provenance", "code-verification")
def test_sources_hold_the_rule_stamps_and_three_digest_rows(rule):
    """Fails if the record omits the rule's identity or a frozen scene path.

    Truth: ``built_at`` holds exactly ``layout`` and ``quadrature``, the digest
    block is (3, 8) uint32 with no zero row, and the same scene gives the same
    words.
    """
    scene = _scene()
    sources = _read(scene, rule)
    assert [label for label, _ in sources.built_at] == ["layout", "quadrature"]
    assert sources.scene_digests.shape == (3, 8)
    assert sources.scene_digests.dtype == jnp.uint32
    assert np.asarray(sources.scene_digests).any(axis=-1).all()
    np.testing.assert_array_equal(
        _read(_scene(), rule).scene_digests, sources.scene_digests
    )
    assert check_sources(sources, scene, rule) == ()


@vv.case("scene-provenance", "code-verification")
@pytest.mark.parametrize(
    ("base", "other", "label"),
    [
        ({}, dict(flux_scale=2.0), r"scene\.star"),
        ({}, dict(temperature_K=5000.0), r"scene\.star"),
        ({}, dict(dist_pc=12.0), r"scene\.dynamics\.frame"),
        ({}, dict(zodi=AYOZodi()), r"scene\.local_zodi"),
        (
            dict(zodi=AYOZodi()),
            dict(zodi=AYOZodi(surface_brightness_mag_arcsec2=21.0)),
            r"scene\.local_zodi",
        ),
    ],
)
def test_check_sources_refuses_a_swapped_scene_and_names_the_path(
    rule, base, other, label
):
    """Fails if another star, frame or zodi passes, or the refusal does not name
    the path.

    Truth: each of the three digest rows differs for any changed leaf, added
    path or removed path, and the error is
    ``hwoutils.provenance.StampMismatchError`` naming that row's label.
    """
    sources = _read(_scene(**base), rule)
    with pytest.raises(StampMismatchError, match=label):
        check_sources(sources, _scene(**other), rule)


def test_planets_are_not_stamped(rule):
    """Fails if a planet change refuses the record.

    Truth: a fit varies the planets, so a scene with another orbit passes.
    """
    sources = _read(_scene(), rule)
    assert check_sources(sources, _scene(a_AU=2.0), rule) == ()


@vv.case("scene-provenance", "code-verification")
def test_check_sources_refuses_the_same_node_count_in_another_band(rule):
    """Fails if a rule with equal shape and other bands passes.

    Truth: the quadrature digest and layout differ, so ``quadrature`` or
    ``layout`` is named.
    """
    scene = _scene()
    sources = _read(scene, rule)
    other = Quadrature.build((Band(500.0, 555.0), Band(735.0, 790.0)), order=3)
    assert other.nodes_nm.shape == rule.nodes_nm.shape
    with pytest.raises(StampMismatchError, match=r"layout|quadrature"):
        check_sources(sources, scene, other)


def test_check_sources_reports_a_traced_scene_and_rule_as_unverified(rule):
    """Fails if a traced owner is refused, or a known fact is dropped.

    Truth: a record built under jit has zero rows for the frame and the star, so
    those two labels are unverified (an absent zodi is a known empty tree), and
    a traced rule leaves ``quadrature`` unverified while ``layout`` (static)
    still matches.
    """
    scene = _scene()
    built = jax.jit(lambda s: s.sources(rule, Resolution(), TIMES))(scene)
    known = np.asarray(built.scene_digests).any(axis=-1)
    assert known.tolist() == [False, True, False]  # no local zodi: known empty
    assert check_sources(built, scene, rule) == ("scene.dynamics.frame", "scene.star")
    sources = _read(scene, rule)
    seen = []

    @jax.jit
    def probe(q):
        seen.append(check_sources(sources, scene, q))
        return 0

    probe(rule)
    assert seen == [("quadrature",)]


def test_a_batched_scene_is_one_owner_repeated_along_the_batch(rule):
    """Fails if a batch row is digested alone or the pair is not checked whole.

    Truth: the rows are the batched subtree's digest, repeated to (2, 3, 8); the
    batched pair passes; a batch with another second member is refused.
    """
    pair = Scene.from_scenes([_scene(), _scene(flux_scale=2.0)])
    sources = pair.sources(rule, Resolution(), TIMES)
    assert sources.scene_digests.shape == (2, 3, 8)
    np.testing.assert_array_equal(sources.scene_digests[0], sources.scene_digests[1])
    assert check_sources(sources, pair, rule) == ()
    other = Scene.from_scenes([_scene(), _scene(flux_scale=3.0)])
    with pytest.raises(StampMismatchError, match=r"scene\.star"):
        check_sources(sources, other, rule)


def test_a_stack_of_records_is_checked_against_a_sequence_of_scenes(rule):
    """Fails if a stack is compared with one scene, or a swapped member passes.

    Truth: row i of the stack is compared with scene i; the mismatch names the
    batch index; a wrong count is a ValueError.
    """
    scenes = [_scene(), _scene(flux_scale=2.0)]
    stack = jax.tree.map(
        lambda *x: jnp.stack(x), *[_read(scene, rule) for scene in scenes]
    )
    assert check_sources(stack, scenes, rule) == ()
    with pytest.raises(StampMismatchError, match=r"scene\.star at batch index \(0,\)"):
        check_sources(stack, scenes[::-1], rule)
    with pytest.raises(ValueError, match="one scene per stacked record"):
        check_sources(stack, scenes[:1], rule)


def test_the_digest_block_must_be_three_rows_of_eight_words():
    """Fails if a record with another digest shape is constructed.

    Truth: construction raises ValueError naming the expected shape.
    """
    scene = _scene()
    rule = Quadrature.build(BANDS, order=3)
    good = _read(scene, rule)
    fields = {name: getattr(good, name) for name in good.__dataclass_fields__}
    fields["scene_digests"] = jnp.zeros((2, 8), jnp.uint32)
    with pytest.raises(ValueError, match=r"expected \(\.\.\., 3, 8\)"):
        Sources(**fields)


def test_a_hand_made_rule_has_no_layout_and_nothing_is_unverified():
    """Fails if a rule with no pieces reads as an unverifiable layout, or a
    hand-made rule passes for a built one.

    Truth: a hand-made rule has no layout, a known absence stamped ``absent``;
    its record verifies against itself with no unverified label, and the
    ``layout`` of a built rule is a known value that differs from it.
    """
    hand = Quadrature.monochromatic(550.0)
    scene = _scene()
    sources = _read(scene, hand)
    assert dict(sources.built_at)["layout"] == "absent"
    assert check_sources(sources, scene, hand) == ()
    built = Quadrature.build(BANDS, order=3)
    with pytest.raises(StampMismatchError, match="layout"):
        check_sources(sources, scene, built)
    with pytest.raises(StampMismatchError, match="layout"):
        check_sources(_read(scene, built), scene, hand)


def test_a_slice_of_a_batched_pair_is_refused_with_the_remedy(rule):
    """Fails if the refusal of a slice does not say why or what to do.

    Truth: a batched scene is digested whole, so one member's scene never
    matches a row of the batched record; the message says to check the batched
    pair, not a slice.
    """
    scenes = [_scene(), _scene(flux_scale=2.0)]
    sources = Scene.from_scenes(scenes).sources(rule, Resolution(), TIMES)
    row = jax.tree.map(lambda x: x[0], sources)
    with pytest.raises(StampMismatchError, match=r"not a slice") as error:
        check_sources(row, scenes[0], rule)
    assert "scene." in str(error.value) and "batched" in str(error.value)


def test_a_product_narrowed_after_the_build_is_refused_and_says_to_rebuild(
    rule, precision
):
    """Fails if a record narrowed to float32 after the build verifies against
    narrowed owners, or the refusal does not say to rebuild.

    Truth: stamps are bitwise digests of what the record was built from, so a
    float32 scene or rule differs from the float64 ones the record was built
    from; rebuilding the record from the narrowed owners verifies.
    """
    if np.dtype(precision) != np.float64:
        pytest.skip("narrowing needs a float64 product to start from")
    scene = _scene()
    sources = _read(scene, rule)
    scene32 = canonical(scene, precision="float32")
    rule32 = canonical(rule, precision="float32")
    with pytest.raises(StampMismatchError, match=r"rebuild the record"):
        check_sources(sources, scene32, rule)
    with pytest.raises(StampMismatchError, match=r"quadrature.*rebuild the record"):
        check_sources(sources, scene, rule32)
    rebuilt = scene32.sources(rule32, Resolution(), TIMES.astype(np.float32))
    assert check_sources(rebuilt, scene32, rule32) == ()
