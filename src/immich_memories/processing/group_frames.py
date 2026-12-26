"""A group's frames, drawn on the CPU from its pictures and its movement.

The pictures arrive in the film's own colour, 8-bit or 16-bit, and stay in it: nothing here
knows about transfers. Behind a full-screen picture is its own blur, as in the rest of the film,
and behind the group a blur of the whole group, so no frame has a black or white part of its own.
Each picture is held a little larger than its place, never whole, and a frame in which nothing
moves is drawn once.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from functools import lru_cache

import cv2
import numpy as np

from immich_memories.processing.group_layout import Crop
from immich_memories.processing.group_motion import GroupMotion, Moment, Pose

__all__ = ["GroupPainter", "blurred_canvas", "group_frames"]

# How round a picture's corners are, and its shadow's softness, as shares of the canvas's
# short side.
_CORNERS = 0.022
_SHADOW = 0.018
_SHADOW_DARK = 0.32
# The blur is made small and scaled up: nothing in it is finer than that.
_BLUR_SIDE = 160
_BLUR_SIGMA = 9.0


def blurred_canvas(picture: np.ndarray, canvas: tuple[int, int]) -> np.ndarray:
    """The picture over the whole canvas, out of focus."""
    width, height = canvas
    rows, columns = picture.shape[:2]
    scale = max(width / columns, height / rows)
    across, down = min(columns, round(width / scale)), min(rows, round(height / scale))
    left, top = (columns - across) // 2, (rows - down) // 2
    small = _BLUR_SIDE / max(canvas)
    part = cv2.resize(
        picture[top : top + down, left : left + across],
        (max(2, round(width * small)), max(2, round(height * small))),
        interpolation=cv2.INTER_AREA,
    )
    soft = cv2.GaussianBlur(part.astype(np.float32), (0, 0), sigmaX=_BLUR_SIGMA)
    return _whole(cv2.resize(soft, canvas, interpolation=cv2.INTER_CUBIC), picture.dtype)


def _whole(image: np.ndarray, dtype: np.dtype) -> np.ndarray:
    top = np.iinfo(dtype).max
    return np.clip(np.rint(image), 0, top).astype(dtype)


class GroupPainter:
    """Draws moments of one group. `full` has the background of each picture that is full screen
    for a while, and `together` is the moment when they all stand in their places."""

    def __init__(
        self,
        canvas: tuple[int, int],
        pictures: Sequence[np.ndarray],
        full: Mapping[int, np.ndarray],
        together: Moment,
    ) -> None:
        self._canvas = canvas
        self._pictures = [_smaller_ones(picture) for picture in pictures]
        self._full = full
        self._short = min(canvas)
        # The group over one of its own pictures, out of focus: its colours, where they are.
        first = blurred_canvas(pictures[0], canvas)
        for pose in together.poses:
            self._paint(first, pose)
        self._background = blurred_canvas(first, canvas)

    def frame(self, moment: Moment) -> np.ndarray:
        *others, front = moment.poses or (None,)
        if front is not None and moment.veil >= 1:
            frame = self._full[front.index].copy()
        else:
            frame = self._background.copy()
            for pose in others:
                self._paint(frame, pose)
            if front is not None and moment.veil > 0:
                own = self._full[front.index]
                frame = cv2.addWeighted(frame, 1 - moment.veil, own, moment.veil, 0)
        if front is not None:
            self._paint(frame, front)
        return frame

    def _paint(self, frame: np.ndarray, pose: Pose) -> None:
        placed = pose.corners * min(1.0, pose.presence)
        if placed > 0:
            self._shadow(frame, pose, _SHADOW_DARK * placed)
        box = _box(pose, self._canvas, 1.0)
        if box is None:
            return
        left, top, right, bottom = box
        size = (right - left, bottom - top)
        source = self._sampled(pose)
        drawn = cv2.warpAffine(
            source,
            _picture_to_box(pose, source.shape, (left, top)),
            size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        part = frame[top:bottom, left:right]
        if pose.corners <= 0 and pose.presence >= 1 and _covers(pose, box):
            part[:] = drawn
            return
        radius = round(_CORNERS * self._short * pose.corners)
        shape = _rounded_shape(max(2, round(pose.width)), max(2, round(pose.height)), radius)
        cover = cv2.warpAffine(shape, _shape_to_box(pose, shape.shape, (left, top)), size)
        _mix(part, drawn, cover, pose.presence)

    def _shadow(self, frame: np.ndarray, pose: Pose, dark: float) -> None:
        soft = _SHADOW * self._short
        box = _box(pose, self._canvas, 4 * soft)
        if box is None:
            return
        left, top, right, bottom = box
        # Drawn at a quarter of its size: it is soft anyway.
        shape, pad = _soft_shape(
            max(2, round(pose.width / 4)), max(2, round(pose.height / 4)), soft / 4
        )
        lower = (left, top - 0.5 * soft)
        cover = cv2.warpAffine(
            shape,
            _shape_to_box(pose, (shape.shape[0] - 2 * pad, shape.shape[1] - 2 * pad), lower, pad),
            (right - left, bottom - top),
        )
        part = frame[top:bottom, left:right]
        # In whole numbers of the frame's own depth: several times faster than in fractions.
        top_value = np.iinfo(part.dtype).max
        shades = np.rint(top_value * (1.0 - dark * np.arange(256) / 255.0)).astype(part.dtype)
        shade = shades[np.asarray(cover, np.uint8)]
        part[:] = cv2.multiply(part, cv2.merge([shade] * 3), scale=1.0 / top_value)

    def _sampled(self, pose: Pose) -> np.ndarray:
        """The picture at the smallest of its sizes that still has a pixel for each one drawn."""
        sizes = self._pictures[pose.index]
        wanted = pose.width / pose.crop.width
        return next((s for s in reversed(sizes) if s.shape[1] >= wanted * 0.98), sizes[0])


def _smaller_ones(picture: np.ndarray) -> list[np.ndarray]:
    """The picture and its halves, for sampling it small without a shimmer."""
    sizes = [picture]
    while min(sizes[-1].shape[:2]) > 96:
        rows, columns = sizes[-1].shape[:2]
        half = (max(1, round(columns / 2)), max(1, round(rows / 2)))
        sizes.append(cv2.resize(sizes[-1], half, interpolation=cv2.INTER_AREA))
    return sizes


def _box(pose: Pose, canvas: tuple[int, int], more: float) -> tuple[int, int, int, int] | None:
    """The part of the canvas a picture touches, `more` pixels around it included."""
    angle = math.radians(pose.angle)
    cos, sin = abs(math.cos(angle)), abs(math.sin(angle))
    half_w = (pose.width * cos + pose.height * sin) / 2 + more
    half_h = (pose.width * sin + pose.height * cos) / 2 + more
    left, right = max(0, math.floor(pose.x - half_w)), min(canvas[0], math.ceil(pose.x + half_w))
    top, bottom = max(0, math.floor(pose.y - half_h)), min(canvas[1], math.ceil(pose.y + half_h))
    return (left, top, right, bottom) if right > left and bottom > top else None


def _covers(pose: Pose, box: tuple[int, int, int, int]) -> bool:
    """Whether an upright picture fills its whole box, edges included."""
    left, top, right, bottom = box
    return (
        abs(pose.angle) < 1e-6
        and pose.x - pose.width / 2 <= left + 0.01
        and pose.x + pose.width / 2 >= right - 0.01
        and pose.y - pose.height / 2 <= top + 0.01
        and pose.y + pose.height / 2 >= bottom - 0.01
    )


def _turned(
    pose: Pose, origin: tuple[float, float], scale: tuple[float, float], middle: tuple[float, float]
) -> np.ndarray:
    """From a flat image, around its `middle`, to the pose's place seen from `origin`.

    Pixel centres are at whole numbers for OpenCV, half a pixel off our coordinates.
    """
    angle = math.radians(pose.angle)
    cos, sin = math.cos(angle), math.sin(angle)
    a, b = cos * scale[0], -sin * scale[1]
    c, d = sin * scale[0], cos * scale[1]
    mx, my = middle[0] - 0.5, middle[1] - 0.5
    x, y = pose.x - origin[0] - 0.5, pose.y - origin[1] - 0.5
    return np.array([[a, b, x - a * mx - b * my], [c, d, y - c * mx - d * my]], dtype=np.float64)


def _picture_to_box(pose: Pose, shape: tuple[int, ...], origin: tuple[float, float]) -> np.ndarray:
    rows, columns = shape[:2]
    crop: Crop = pose.crop
    scale = (pose.width / (crop.width * columns), pose.height / (crop.height * rows))
    return _turned(pose, origin, scale, (crop.x * columns, crop.y * rows))


def _shape_to_box(
    pose: Pose, shape: tuple[int, ...], origin: tuple[float, float], pad: int = 0
) -> np.ndarray:
    rows, columns = shape[:2]
    scale = (pose.width / columns, pose.height / rows)
    return _turned(pose, origin, scale, (columns / 2 + pad, rows / 2 + pad))


@lru_cache(maxsize=64)
def _rounded_shape(width: int, height: int, radius: int) -> np.ndarray:
    """A white rounded rectangle on nothing, to the very edge of its image."""
    radius = min(radius, width // 2, height // 2)
    shape = np.full((height, width), 255, np.uint8)
    if radius > 0:
        near = np.arange(radius, dtype=np.float32) + 0.5
        away = np.hypot(radius - near[None, :], radius - near[:, None])
        corner = (np.clip(radius - away + 0.5, 0, 1) * 255).astype(np.uint8)
        shape[:radius, :radius] = corner
        shape[:radius, width - radius :] = corner[:, ::-1]
        shape[height - radius :, :radius] = corner[::-1]
        shape[height - radius :, width - radius :] = corner[::-1, ::-1]
    return shape


@lru_cache(maxsize=64)
def _soft_shape(width: int, height: int, sigma: float) -> tuple[np.ndarray, int]:
    """A blurred rectangle and the room left around it for its blur."""
    pad = math.ceil(3 * sigma)
    shape = cv2.copyMakeBorder(
        np.full((height, width), 255, np.uint8), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0
    )
    return cv2.GaussianBlur(shape, (0, 0), sigmaX=max(0.3, sigma)), pad


def _mix(part: np.ndarray, drawn: np.ndarray, cover: np.ndarray, presence: float) -> None:
    """Lay `drawn` over `part` where it covers it; only the edges need a real mix."""
    if presence >= 1:
        cv2.copyTo(drawn, (cover == 255).astype(np.uint8), part)
        rows, columns = np.nonzero((cover > 0) & (cover < 255))
        share = cover[rows, columns, None].astype(np.float32) / 255.0
        under, over = part[rows, columns], drawn[rows, columns]
        part[rows, columns] = np.rint(under + (over.astype(np.float32) - under) * share)
        return
    share = cover[..., None].astype(np.float32) * (presence / 255.0)
    part[:] = np.rint(part + (drawn.astype(np.float32) - part) * share)


def group_frames(
    painter: GroupPainter, motion: GroupMotion, fps: int, frames: int
) -> Iterator[np.ndarray]:
    """The group's frames in turn; one that shows the same as the last is not drawn again."""
    last: tuple[Moment, np.ndarray] | None = None
    for number in range(frames):
        moment = motion.at(number / fps)
        if last is None or last[0] != moment:
            last = moment, painter.frame(moment)
        yield last[1]
