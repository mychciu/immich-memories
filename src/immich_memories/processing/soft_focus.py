"""A picture losing its focus until only its colours and light are left, frame by frame.

A film whose cards lie over its own pictures goes in and out of them through this blur
(`FrameBlender.emit_dip`), and the cards stand on it (`picture_cards`). It works on frames as
they are decoded, in any layout, so nothing is converted on the way.
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = ["SoftFocus", "blurred", "frame_planes", "small_size"]

# The blur is made on a copy whose short side is about this many pixels: it holds no detail
# to lose, and a 4K frame then costs what a 1080p one does.
_SMALL_SIDE = 270
# At its softest, as a share of the short side: a face that fills a third of it is a patch.
_SOFTEST = 0.045
# The first of the way goes from the picture itself to the small copy, still nearly sharp.
_HANDOVER = 0.15


def small_size(width: int, height: int) -> tuple[int, int]:
    """The size of the copy a frame is blurred on."""
    shrink = max(1, min(width, height) // _SMALL_SIDE)
    return max(2, width // shrink), max(2, height // shrink)


def frame_planes(
    frame: np.ndarray, width: int, height: int, semi_planar: bool = False
) -> list[np.ndarray]:
    """The frame's planes as views: one for RGB, luma and chroma for the flat 4:2:0 layouts."""
    if frame.ndim == 3:
        return [frame]
    luma, chroma = frame[: width * height], frame[width * height :]
    halves = (height // 2, width // 2)
    if semi_planar:
        return [luma.reshape(height, width), chroma.reshape(*halves, 2)]
    half = halves[0] * halves[1]
    return [
        luma.reshape(height, width),
        chroma[:half].reshape(halves),
        chroma[half:].reshape(halves),
    ]


def blurred(small: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """A small copy out of focus by this share of the softest."""
    sigma = max(0.5, _SOFTEST * amount * min(small.shape[:2]))
    return cv2.GaussianBlur(small, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


class SoftFocus:
    """Takes a film's frames out of focus, by any share of the way."""

    def __init__(self, width: int, height: int, semi_planar: bool = False) -> None:
        self._width, self._height = width, height
        self._semi_planar = semi_planar
        self._small = small_size(width, height)

    def soften(self, frame: np.ndarray, amount: float, out: np.ndarray) -> None:
        """Write `frame` out of focus into `out`: 0 is the frame itself, 1 only its colours."""
        if amount <= 0:
            np.copyto(out, frame)
            return
        shape = (self._width, self._height, self._semi_planar)
        kept = max(0.0, 1.0 - amount / _HANDOVER)
        for plane, target in zip(
            frame_planes(frame, *shape), frame_planes(out, *shape), strict=True
        ):
            small = cv2.resize(plane, self._small, interpolation=cv2.INTER_AREA)
            size = (plane.shape[1], plane.shape[0])
            soft = cv2.resize(blurred(small, amount), size, interpolation=cv2.INTER_LINEAR)
            cv2.addWeighted(plane, kept, soft, 1.0 - kept, 0.0, dst=target)
