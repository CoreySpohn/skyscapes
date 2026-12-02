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
from hwoutils.provenance import StampMismatchError
from optixstuff.spectral import Band, Quadrature, Resolution

from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet, Scene, Sources, check_sources

BANDS = (Band(500.0, 555.0), Band(735.0, 785.0))
TIMES = jnp.zeros(2)


def _scene(flux_scale=1.0, temperature_K=5772.0, a_AU=1.0):
    star = BlackbodyStar(temperature_K, 6.957e8, flux_scale=flux_scale)
    planet = Planet(jnp.ones(1), LambertianPhysicalModel(jnp.array([0.3])))
    return Scene.from_classical(
        star,
        (planet,),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=jnp.asarray([a_AU]),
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
    ("other", "label"),
    [
        (dict(flux_scale=2.0), r"scene\.star"),
        (dict(temperature_K=5000.0), r"scene\.star"),
    ],
)
def test_check_sources_refuses_a_swapped_scene_and_names_the_path(rule, other, label):
    """Fails if another star passes, or the refusal does not name the path.

    Truth: the star's digest row differs for any changed leaf, and the error is
    ``hwoutils.provenance.StampMismatchError`` naming ``scene.star``.
    """
    sources = _read(_scene(), rule)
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
