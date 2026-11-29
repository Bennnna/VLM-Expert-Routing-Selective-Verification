"""Deterministic 256x256 question-coordinate patch extraction (Section 3.3 and Appendix B)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from PIL import Image

POINT_TAG_PATTERN: re.Pattern[str] = re.compile(r"<(c\d+),(CAM_[A-Z_]+),([\d.]+),([\d.]+)>")
PATCH_SIZE = 256
HALF_PATCH = PATCH_SIZE // 2


@dataclass(frozen=True)
class CoordinateTag:
    """Parsed native-pixel coordinate tag from an original driving question."""

    tag: str
    camera: str
    x: float
    y: float


def parse_coordinate_tag(question: str) -> CoordinateTag | None:
    """Extract the unique ``CAM_FRONT`` coordinate tag ``<c#,CAM_FRONT,x,y>`` if present."""
    matches = list(POINT_TAG_PATTERN.finditer(question))
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError(f"Expected at most one coordinate tag in question, found {len(matches)}.")
    tag, camera, x_str, y_str = matches[0].groups()
    if camera != "CAM_FRONT":
        raise ValueError(f"Unsupported camera tag {camera!r}; expected 'CAM_FRONT'.")
    return CoordinateTag(tag=tag, camera=camera, x=float(x_str), y=float(y_str))


def crop_question_patch(
    image: Image.Image,
    question: str,
) -> tuple[Image.Image | None, dict[str, Any]]:
    """Construct the zero-call 256x256 coordinate patch x_tilde_q (Section 3.3 and Appendix B).

    Uses integer center indices ``c_x = floor(x + 0.5)``, ``c_y = floor(y + 0.5)``
    and half-open pixel intervals ``[c_x - 128, c_x + 128) x [c_y - 128, c_y + 128)``.
    Out-of-bounds pixels are zero-padded in black ``(0, 0, 0)``.
    """
    coord = parse_coordinate_tag(question)
    width, height = image.size
    if coord is None:
        return None, {
            "original_size": [width, height],
            "patch_provided": False,
            "uses_annotation_or_detector": False,
        }

    if not (0.0 <= coord.x < width and 0.0 <= coord.y < height):
        raise ValueError(
            f"Coordinate ({coord.x}, {coord.y}) lies outside image bounds ({width}, {height})."
        )

    cx = math.floor(coord.x + 0.5)
    cy = math.floor(coord.y + 0.5)
    left = cx - HALF_PATCH
    top = cy - HALF_PATCH
    valid_rect = (
        max(0, left),
        max(0, top),
        min(width, left + PATCH_SIZE),
        min(height, top + PATCH_SIZE),
    )

    patch = Image.new("RGB", (PATCH_SIZE, PATCH_SIZE), (0, 0, 0))
    patch.paste(image.crop(valid_rect), (valid_rect[0] - left, valid_rect[1] - top))

    geometry: dict[str, Any] = {
        "tag": coord.tag,
        "camera": coord.camera,
        "original_xy": [coord.x, coord.y],
        "original_size": [width, height],
        "window_original": [left, top, left + PATCH_SIZE, top + PATCH_SIZE],
        "valid_original_rect": list(valid_rect),
        "patch_center": [HALF_PATCH, HALF_PATCH],
        "patch_size": [PATCH_SIZE, PATCH_SIZE],
        "padding_rgb": [0, 0, 0],
        "patch_provided": True,
        "uses_annotation_or_detector": False,
    }
    return patch, geometry
