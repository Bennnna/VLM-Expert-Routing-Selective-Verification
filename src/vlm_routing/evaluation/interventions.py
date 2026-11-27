"""Image-intervention controls (§4.5.4) and question-rewording templates (§4.5.6)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from PIL import Image

from vlm_routing.routing.stage1 import classify_question_form

ImageInterventionMode = Literal["original", "blank", "shuffled"]

_COORD_TAG_RE = re.compile(r"<[^>]+>")
_SIGN_BARRIER_RE = re.compile(r"^Is (<[^>]+>) a traffic sign or a road barrier\?$")
_CONSIDER_RE = re.compile(
    r"^Is (<[^>]+>) an object that the ego vehicle should consider in the current scene\?$"
)
_NECESSARY_RE = re.compile(
    r"^Is it necessary for the ego vehicle to take (<[^>]+>) into account\?$"
)


def shuffled_scene_index(scene_index: int, n_scenes: int, *, offset: int = 19) -> int:
    """Deterministic derangement `(s + offset) mod n_scenes` for §4.5.4 Shuffled control.

    For the 39-scene diagnostic subset in Section 4.5.4, `offset=19` maps every
    scene `s` to `(s + 19) mod 39 != s` so no scene receives its own image.
    """
    if n_scenes < 2:
        raise ValueError(f"Shuffled image intervention requires at least 2 scenes, got {n_scenes}.")
    if not (0 <= scene_index < n_scenes):
        raise ValueError(f"scene_index={scene_index} out of range [0, {n_scenes}).")
    if offset % n_scenes == 0:
        raise ValueError(
            f"offset={offset} is a multiple of n_scenes={n_scenes}, which fixes every scene."
        )
    return (scene_index + offset) % n_scenes


def apply_image_intervention(
    image: Image.Image,
    mode: ImageInterventionMode,
    *,
    shuffled_image: Image.Image | None = None,
) -> Image.Image:
    """Apply Section 4.5.4 image-intervention control (`original`, `blank`, `shuffled`).

    - ``original``: returns an RGB copy of the scene image.
    - ``blank``: returns an all-black RGB image of identical pixel dimensions.
    - ``shuffled``: returns an RGB copy of the cross-scene ``shuffled_image``.
    """
    if mode == "original":
        return image.convert("RGB")
    if mode == "blank":
        return Image.new("RGB", image.size, (0, 0, 0))
    if mode == "shuffled":
        if shuffled_image is None:
            raise ValueError("mode='shuffled' requires a non-None shuffled_image.")
        return shuffled_image.convert("RGB")
    raise ValueError(f"Unsupported image intervention mode {mode!r}.")


def reword_question_template(question: str) -> str:
    """Apply the 5 exact meaning-preserving syntactic templates from Section 4.5.6.

    Preserves object referents, `<c,CAM,x,y>` coordinate tags, polarity, and
    Stage-1 question form `F(q)` identically across all 117 diagnostic questions.
    Raises ``ValueError`` for any unreviewed question template.
    """
    if question == "What are objects to the front of the ego car?":
        revised = "Which objects are in front of the ego car?"
    elif question == "What is the traffic signal that the ego vehicle should pay attention to?":
        revised = "Which traffic signal should the ego vehicle pay attention to?"
    elif (match := _SIGN_BARRIER_RE.fullmatch(question)) is not None:
        revised = f"Is {match.group(1)} a road barrier or a traffic sign?"
    elif (match := _CONSIDER_RE.fullmatch(question)) is not None:
        revised = f"Should the ego vehicle consider {match.group(1)} in the current scene?"
    elif (match := _NECESSARY_RE.fullmatch(question)) is not None:
        revised = f"Does the ego vehicle need to take {match.group(1)} into account?"
    else:
        raise ValueError(f"Unreviewed question template: {question!r}")

    if revised == question:
        raise AssertionError("Rewording must produce a syntactically distinct string.")
    if _COORD_TAG_RE.findall(question) != _COORD_TAG_RE.findall(revised):
        raise AssertionError("Rewording must preserve all coordinate tags verbatim.")
    return revised


def verify_rewording_form_invariance(
    questions: Sequence[str],
) -> tuple[list[tuple[str, str]], int]:
    """Reword every question and count any Stage-1 form-classification (`F(q)`) changes."""
    pairs: list[tuple[str, str]] = []
    form_changes = 0
    for q in questions:
        revised = reword_question_template(q)
        if classify_question_form(q) != classify_question_form(revised):
            form_changes += 1
        pairs.append((q, revised))
    return pairs, form_changes
