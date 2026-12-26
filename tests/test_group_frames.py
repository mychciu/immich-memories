"""The frames of a group, drawn: no black, no white, no face lost, nothing drawn twice."""

from __future__ import annotations

import numpy as np
import pytest

from immich_memories.processing.group_frames import GroupPainter, blurred_canvas, group_frames
from immich_memories.processing.group_layout import MOSAIC, WALL, LayoutPicture, lay_out
from immich_memories.processing.group_motion import GroupMoments, MainPicture, group_motion

CANVASES = {"portrait": (360, 640), "landscape": (640, 360), "square": (480, 480)}
SHAPES = (3 / 4, 4 / 3, 3 / 4, 16 / 9, 4 / 3, 1.0, 3 / 4, 4 / 3)


def _colours(depth: type) -> list[tuple[int, int, int]]:
    scale = 257 if depth is np.uint16 else 1
    rng = np.random.default_rng(3)
    return [tuple(int(v) * scale for v in rng.integers(60, 200, 3)) for _ in SHAPES]


def _drawn(kind: str, canvas: tuple[int, int], depth: type = np.uint8):
    colours = _colours(depth)
    pictures = [
        np.full((300, round(300 * shape), 3), colour, depth)
        for shape, colour in zip(SHAPES, colours, strict=True)
    ]
    layout = lay_out(kind, canvas, [LayoutPicture(s) for s in SHAPES], 3, 7 * (kind == MOSAIC))
    assert layout is not None

    def full(index: int) -> MainPicture:
        scale = min(canvas[0] / SHAPES[index], canvas[1])
        return MainPicture(index, SHAPES[index] * scale, scale)

    moments = GroupMoments((0.0, 1.8, 1.8, 2.4, 2.4, 3.0, 3.0, 3.0), 6.0, 8.0)
    motion = group_motion(kind, layout, moments, 3, full(0), full(7))
    behind = {n: blurred_canvas(pictures[n], canvas) for n in (0, 7)}
    together = motion.at(motion.stands[0])
    return motion, GroupPainter(canvas, pictures, behind, together), colours


@pytest.mark.parametrize("depth", [np.uint8, np.uint16])
@pytest.mark.parametrize("canvas", CANVASES.values(), ids=CANVASES.keys())
@pytest.mark.parametrize("kind", [WALL, MOSAIC])
def test_each_picture_is_drawn_in_its_place_in_its_own_colour(kind, canvas, depth):
    motion, painter, colours = _drawn(kind, canvas, depth)
    frame = painter.frame(motion.at(5.0))

    assert (frame.shape, frame.dtype) == ((canvas[1], canvas[0], 3), depth)
    for cell, colour in zip(motion.layout.cells, colours, strict=True):
        x, y = motion.layout.on_screen(cell.x, cell.y)
        assert np.abs(frame[int(y), int(x)].astype(int) - colour).max() <= 1


@pytest.mark.parametrize("canvas", CANVASES.values(), ids=CANVASES.keys())
@pytest.mark.parametrize("kind", [WALL, MOSAIC])
def test_no_frame_has_black_or_white_of_its_own(kind, canvas):
    """The pictures are all mid-toned, so whatever is darker or lighter was added."""
    motion, painter, _ = _drawn(kind, canvas)
    for t in np.arange(0, 8, 0.4):
        frame = painter.frame(motion.at(float(t)))
        assert frame.max() <= 201
        assert frame.min() >= 60 * 0.6


def test_opens_and_ends_exactly_on_the_full_pictures():
    motion, painter, colours = _drawn(WALL, (360, 640))
    for t, index in ((0.0, 0), (8.0, 7)):
        frame = painter.frame(motion.at(t))
        assert np.abs(frame[320, 5].astype(int) - colours[index]).max() <= 1
        assert np.abs(frame[320, 355].astype(int) - colours[index]).max() <= 1


def test_a_frame_in_which_nothing_moves_is_drawn_once(monkeypatch):
    motion, painter, _ = _drawn(MOSAIC, (360, 640))
    drawn = []
    real = painter.frame
    monkeypatch.setattr(painter, "frame", lambda moment: drawn.append(moment) or real(moment))
    frames = list(group_frames(painter, motion, 30, 240))

    assert len(frames) == 240
    start, end = motion.stands
    assert len(drawn) <= 240 - (end - start) * 30 + 2


def test_a_picture_with_detail_does_not_shimmer_when_small():
    """Fine lines shown at a fifth of their size are averaged, not picked."""
    lines = np.zeros((1200, 900, 3), np.uint8)
    lines[::2] = 200
    others = [np.full((300, 300, 3), 90, np.uint8)] * 7
    layout = lay_out(WALL, (360, 640), [LayoutPicture(0.75)] + [LayoutPicture(1)] * 7, 1)
    assert layout is not None
    motion = group_motion(WALL, layout, GroupMoments((0.6,) * 8, None, 5), 1)
    frame = GroupPainter((360, 640), [lines, *others], {}, motion.at(4)).frame(motion.at(4))
    cell = layout.cells[0]
    middle = frame[int(cell.y) - 20 : int(cell.y) + 20, int(cell.x) - 20 : int(cell.x) + 20]
    assert middle.std() < 12
