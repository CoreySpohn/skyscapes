"""Every source of a scene on the nodes of one band rule."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete
from hwoutils.model_paths import resolve
from hwoutils.provenance import (
    ABSENT,
    DIGEST_WORDS,
    Digest,
    StampMismatchError,
    Stamps,
    build_stamps,
    check_stamp_words,
    check_stamps,
    stamp_tree,
    stamp_words,
)
from jaxtyping import Array
from optixstuff.spectral import Quadrature

from .star import _NodeStar

if TYPE_CHECKING:
    from .scene import Scene

# Scene paths a record freezes, and the labels of ``Sources.scene_digests`` rows
# in the same (sorted) order. The planets and field sources are what a fit
# varies and the disk is not frozen, so none of them is stamped.
_SOURCES_PATHS = ("dynamics.frame", "local_zodi", "star")
_SOURCES_LABELS = tuple(f"scene.{path}" for path in _SOURCES_PATHS)


_REBUILD_HINT = (
    "a stamp digests what the record was built from, so an owner changed after "
    "the build, or narrowed to another precision, is refused: rebuild the record "
    "with Scene.sources from the owners it is read beside"
)
_BATCH_HINT = (
    "if either is batched, a batched Scene is digested whole, so check a "
    "batched record against the batched scene, and a stack of per-target "
    "records against a sequence of scenes, not a slice of either against an "
    "unpacked one"
)


def _quadrature_stamps(quadrature: Quadrature) -> Stamps:
    """The band rule's identity: its layout, always known, and its values.

    The values digest is host-only, so it is unknown when the rule is traced.
    A rule made by hand has no pieces and so no layout: that is a known
    absence, not an unknown, and its ``quadrature`` digest already covers it.
    """
    value = Digest(quadrature.digest) if is_concrete(quadrature) else None
    layout = quadrature.layout_digest
    return build_stamps(layout=ABSENT if layout is None else layout, quadrature=value)


def _scene_words(scene: Scene) -> np.ndarray:
    """Digest words of the three frozen scene paths, shape ``(3, 8)``, ``uint32``.

    A batched scene is digested whole, as one owner; a traced leaf gives
    zeros, which read as unverified.
    """
    return stamp_words(
        tuple(
            (f"scene.{path}", stamp_tree(resolve(scene, path), label=path))
            for path in _SOURCES_PATHS
        )
    )


class Sources(eqx.Module):
    """The scene's sources as node-effective values on one band rule.

    Built by ``Scene.sources``, never by hand. Each value is the number at a
    node whose weighted sum with a response at the nodes is the band integral
    of the source times that response: the star and a tabulated planet are
    reduced from their tables, so the sum is exact in the source however
    rough its spectrum, and exact in the response to the degree of the rule.
    Contract the node axes with the quadrature that built them. The record
    holds the times it was read at (``times_d``), so a reader takes the time
    from it and is not given another. A record whose value rows and ``times_d``
    disagree on the number of times is refused at construction; the times
    themselves are trusted, and a record rebuilt with ``eqx.tree_at`` or
    ``dataclasses.replace`` is not rechecked.

    ``times_d`` is held in the scene's precision, so a caller time at a wider
    dtype is rounded to it before a disk read.

    The record names what it was built from without holding it. ``built_at``
    stamps the band rule (``layout`` and ``quadrature``), shared by a batch.
    ``scene_digests`` holds one row per ``scene.dynamics.frame``,
    ``scene.local_zodi`` and ``scene.star``, the values the record froze; the
    planets and field sources, which a fit varies, and the disk, which the
    record does not freeze, are not stamped. A batched scene is one owner: its
    rows are the digest of the whole batched subtree, repeated along the batch
    axes. :func:`check_sources` compares a record with the scene and the rule
    it is read with.

    Attributes are listed unbatched; a batched scene (``Scene.from_scenes``)
    carries a leading batch axis on each.

    Attributes:
        times_d: Times the record was read at, days from the scene epoch, shape
            ``(T,)``; the last axis of every time-carrying value below.
        scene_digests: Digest words of the scene paths the record froze, shape
            ``(3, 8)``, ``uint32``, one row per ``_SOURCES_LABELS`` entry
            (``scene.dynamics.frame``, ``scene.local_zodi``, ``scene.star``);
            zero rows are unknown. Required.
        unscaled_star: Node-effective photon flux density of the host star
            without its ``flux_scale`` [ph s^-1 m^-2 nm^-1], shape ``(W, Q, T)``.
        star_scale: The host star's ``flux_scale``.
        planets: Node-effective photon flux density of each planet, times its
            own and (for reflected light) the star's scale
            [ph s^-1 m^-2 nm^-1], shape ``(W, Q, K, T)``; zero on padded slots.
        local_zodi: Node-effective local-zodi photon radiance, times its scale
            [ph s^-1 m^-2 nm^-1 sr^-1], shape ``(W, Q, T)``, or None for a scene
            without one.
        star_diameter_arcsec: Apparent diameter of the host star [arcsec].
        star_luminosity_Lsun: Luminosity of the host star [solar luminosities],
            or None when the star does not carry one.
        calibration: Unscaled band mean of the host star at the scene epoch in
            each calibration band [ph s^-1 m^-2 nm^-1], shape ``(C,)``; empty
            unless a disk uses the bolometric luminosity rule.
        calibration_bands: Static ``Scene.calibration_bands()``, the bands of
            ``calibration`` in order.
        field_sources: Node-effective photon flux density of each field source,
            times its own ``flux_scale`` [ph s^-1 m^-2 nm^-1], shape
            ``(W, Q, F, T)``; zero on padded slots; None for a scene without
            field sources. Positions stay out of it, as planet positions do.
        field_galaxies: Node-effective total photon flux density of each
            resolved field galaxy, times its own ``flux_scale``
            [ph s^-1 m^-2 nm^-1], shape ``(W, Q, G, T)``; zero on padded slots;
            None for a scene without field galaxies. The profile and centre
            stay out of it.
        built_at: Static build facts of the band rule: ``layout`` (known under
            a trace) and ``quadrature`` (unknown when the rule is traced).
    """

    times_d: Array
    scene_digests: Array
    unscaled_star: Array
    star_scale: Array
    planets: Array
    local_zodi: Array | None
    star_diameter_arcsec: Array
    star_luminosity_Lsun: Array | None
    calibration: Array
    calibration_bands: tuple = eqx.field(static=True)
    field_sources: Array | None = None
    field_galaxies: Array | None = None
    built_at: Stamps = eqx.field(static=True, default=(), kw_only=True)

    def __check_init__(self):
        """Refuse a digest block of the wrong shape and a mismatched time axis."""
        held = jnp.shape(self.times_d)
        if not held:
            raise ValueError("times_d must have a trailing time axis, shape (T,)")
        digests = jnp.shape(self.scene_digests)
        if len(digests) < 2 or digests[-2:] != (len(_SOURCES_LABELS), DIGEST_WORDS):
            raise ValueError(
                f"scene_digests has shape {digests}; expected "
                f"(..., {len(_SOURCES_LABELS)}, {DIGEST_WORDS})"
            )
        for name in (
            "unscaled_star",
            "planets",
            "local_zodi",
            "field_sources",
            "field_galaxies",
        ):
            value = getattr(self, name)
            if value is not None and not jnp.ndim(value):
                raise ValueError(
                    f"{name} must have a trailing time axis, shape (..., T)"
                )
            if value is not None and jnp.shape(value)[-1] != held[-1]:
                raise ValueError(
                    f"{name} holds {jnp.shape(value)[-1]} times but times_d holds "
                    f"{held[-1]}; a Sources record holds one time axis"
                )

    @property
    def star(self) -> Array:
        """Node-effective star flux density with its scale, shape ``(W, Q, T)``."""
        scale = jnp.asarray(self.star_scale)
        return scale[..., None, None, None] * self.unscaled_star

    @property
    def contrast(self) -> Array:
        """Star-weighted node contrast, ``planets / star``, shape ``(W, Q, K, T)``.

        A transport quantity: multiplied by the node-effective star it returns
        the planet's node-effective flux, which is what a route that takes a
        contrast needs. It is not a physical contrast to plot or report. Where
        the star's node value is near zero it is large while the product stays
        right, and on a tabulated planet it differs from the point contrast
        by the planet's own spectral structure.
        """
        return self.planets / self.star[..., None, :]

    def node_star(self, w=None, q=None, t=None) -> _NodeStar:
        """Return the host star as its node-effective values, for a disk read.

        With ``w`` and ``q`` it is the star at one node, which a route that
        renders node by node passes to ``Scene.photon_radiance(..., star=)``.
        Without them it holds every node in order, for a read vectorised over
        the nodes (``Scene.photon_radiance_at(quadrature.nodes_nm, ...)``).
        A disk defined relative to the star then carries the star's band
        integral rather than its point sample. Unbatched records only.

        Args:
            w: Band index, or None for every band.
            q: Node index within the band, or None for every node.
            t: Time index, or None when the record holds one time.

        Returns:
            A star whose photon flux density is the node-effective value.
        """
        values = self.unscaled_star
        if t is None:
            if values.shape[-1] != 1:
                raise ValueError(
                    "these sources hold several times; pass the time index t"
                )
            t = 0
        index = (
            slice(None) if w is None else w,
            slice(None) if q is None else q,
            t,
        )
        return _NodeStar(
            values=values[index],
            diameter_arcsec=self.star_diameter_arcsec,
            luminosity_Lsun=self.star_luminosity_Lsun,
            flux_scale=self.star_scale,
            calibration=self.calibration,
            calibration_bands=self.calibration_bands,
        )


def check_sources(
    sources: Sources, scene: Scene | Sequence[Scene], quadrature: Quadrature
) -> tuple[str, ...]:
    """Refuse a scene or band rule that is not the one a record was built from.

    Compares the rule's stamps (``layout``, ``quadrature``) with ``built_at``,
    then the digest rows of ``scene.dynamics.frame``, ``scene.local_zodi`` and
    ``scene.star`` with those the record froze. A scene rebuilt from the same
    inputs passes and a changed listed value is refused with the label named.
    The planets, field sources and disk are not compared.

    A batched ``Scene`` is one owner: it is digested whole and compared with
    every batch row, so check the batched pair, not a slice against an unpacked
    scene. A stack of per-target records (``scene_digests`` of shape
    ``(N, 3, 8)``) is checked against a sequence of N scenes, row by row, as
    ``coronagraphoto.check_record`` does.

    A check never warns. A digest needs concrete leaves, so a traced scene or
    rule is returned as unverified rather than refused: call this on the host
    before a traced program.

    Args:
        sources: The record, or a stack of records, to read.
        scene: The scene it will be read with, or one scene per stacked record.
        quadrature: The band rule the record will be contracted with.

    Returns:
        The labels that could not be verified, sorted: ``layout``,
        ``quadrature`` and scene labels such as ``"scene.star"``.

    Raises:
        ValueError: The digests have the wrong shape, or the number of scenes
            differs from the record's stack.
        hwoutils.provenance.StampMismatchError: The band rule or a frozen scene
            path differs; the message names the label and the batch index.
    """
    digests = sources.scene_digests
    if isinstance(scene, Sequence):
        scenes = tuple(scene)
        if jnp.ndim(digests) < 3 or len(scenes) != jnp.shape(digests)[0]:
            raise ValueError(
                f"the record has scene_digests of shape {jnp.shape(digests)} but "
                f"{len(scenes)} scenes were given; pass one scene per stacked record"
            )
        current = np.stack([_scene_words(one) for one in scenes])
    else:
        current = _scene_words(scene)
    try:
        labels = set(
            check_stamps(
                sources.built_at,
                _quadrature_stamps(quadrature),
                what="sources",
                labels=("layout", "quadrature"),
            )
        )
    except StampMismatchError as error:
        raise StampMismatchError(f"{error}; {_REBUILD_HINT}") from error
    try:
        labels.update(
            check_stamp_words(digests, current, labels=_SOURCES_LABELS, what="sources")
        )
    except StampMismatchError as error:
        raise StampMismatchError(
            f"{error}; {_REBUILD_HINT}. Also, {_BATCH_HINT}"
        ) from error
    return tuple(sorted(labels))
