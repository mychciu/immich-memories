"""Where a group's pictures stand: no empty place, no cut face, no two layouts by rote."""

from __future__ import annotations

import random

import cv2
import numpy as np
import pytest

from immich_memories.analysis.facts.subject_framing import FaceBox
from immich_memories.processing.group_layout import (
    MOSAIC,
    WALL,
    GroupLayout,
    LayoutPicture,
    lay_out,
)

CANVASES = {"portrait": (720, 1280), "landscape": (1280, 720), "square": (1080, 1080)}
SHAPES = (3 / 4, 4 / 3, 9 / 16, 16 / 9, 1.0, 2.6)


def _pictures(count: int, seed: int = 1, faces: bool = False) -> list[LayoutPicture]:
    rng = random.Random(seed)
    made = []
    for _ in range(count):
        x, y = rng.uniform(0.1, 0.7), rng.uniform(0.1, 0.6)
        face = (FaceBox(x, y, x + 0.16, y + 0.2, named=False),) if faces else ()
        made.append(LayoutPicture(rng.choice(SHAPES[:4]), face))
    return made


def _covered(layout: GroupLayout) -> np.ndarray:
    """How many pictures lie over each pixel of the canvas."""
    width, height = layout.canvas
    count = np.zeros((height, width), np.uint8)
    for cell in layout.cells:
        corners = [
            layout.on_screen(cell.x + sx * cell.width / 2, cell.y + sy * cell.height / 2)
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        one = np.zeros_like(count)
        cv2.fillPoly(one, [np.rint(corners).astype(np.int32)], 1)
        count += one
    return count


@pytest.mark.parametrize("canvas", CANVASES.values(), ids=CANVASES.keys())
@pytest.mark.parametrize("count", range(6, 11))
def test_every_number_of_pictures_fills_the_wall(canvas, count):
    layout = lay_out(WALL, canvas, _pictures(count, seed=count), seed=3)

    assert layout is not None
    assert len(layout.cells) == count
    over = _covered(layout)
    # What isn't covered is the thin space between the pictures, never the size of a place.
    empty = cv2.erode((over == 0).astype(np.uint8), np.ones((25, 25), np.uint8), borderValue=0)
    assert not empty.any()
    assert (over > 0).mean() > 0.88


@pytest.mark.parametrize("canvas", CANVASES.values(), ids=CANVASES.keys())
@pytest.mark.parametrize("lean", [-10, -5, 3, 7])
@pytest.mark.parametrize("count", [6, 9, 12])
def test_a_leaning_mosaic_fills_the_screen_to_its_corners(canvas, lean, count):
    layout = lay_out(MOSAIC, canvas, _pictures(count, seed=2), seed=5, lean=lean)

    assert layout is not None
    assert layout.tilt == lean
    empty = (_covered(layout) == 0).astype(np.uint8)
    # Nothing wider than the space between two pictures, the edges and corners included.
    side = round(0.06 * min(canvas))
    assert not cv2.erode(empty, np.ones((side, side), np.uint8), borderValue=1).any()


@pytest.mark.parametrize("kind", [WALL, MOSAIC])
def test_a_picture_keeps_close_to_its_shape(kind):
    pictures = _pictures(10, seed=4)
    layout = lay_out(kind, (720, 1280), pictures, seed=8, lean=7 if kind == MOSAIC else 0)

    assert layout is not None
    for cell, picture in zip(layout.cells, pictures, strict=True):
        shown = picture.aspect * cell.crop.width / cell.crop.height
        assert shown == pytest.approx(cell.width / cell.height, rel=1e-6)
        assert min(cell.crop.width, cell.crop.height) >= 0.69
        assert min(cell.width, cell.height) >= 0.18 * 720 - 1


@pytest.mark.parametrize("kind", [WALL, MOSAIC])
@pytest.mark.parametrize("seed", range(6))
def test_every_face_is_whole_and_on_screen(kind, seed):
    pictures = _pictures(8, seed=seed, faces=True)
    canvas = (720, 1280)
    layout = lay_out(kind, canvas, pictures, seed=seed, lean=8 if kind == MOSAIC else 0)

    assert layout is not None
    for cell, picture in zip(layout.cells, pictures, strict=True):
        (face,) = picture.faces
        for fx in (face.x1, face.x2):
            for fy in (face.y1, face.y2):
                across = (fx - cell.crop.x) / cell.crop.width
                down = (fy - cell.crop.y) / cell.crop.height
                assert max(abs(across), abs(down)) <= 0.502
                x, y = layout.on_screen(cell.x + across * cell.width, cell.y + down * cell.height)
                assert 0 <= x <= canvas[0]
                assert 0 <= y <= canvas[1]


def test_faces_that_fit_no_place_give_no_layout():
    wide = LayoutPicture(
        4.0, (FaceBox(0.0, 0.3, 0.1, 0.6, False), FaceBox(0.9, 0.3, 1.0, 0.6, False))
    )

    assert lay_out(WALL, (720, 1280), [wide, *_pictures(7)], seed=1) is None


def test_the_seed_decides_and_seeds_differ():
    pictures = _pictures(9)
    made = [lay_out(WALL, (720, 1280), pictures, seed=seed) for seed in range(8)]

    assert made[0] == lay_out(WALL, (720, 1280), pictures, seed=0)
    assert len({layout.cells for layout in made if layout}) >= 6


def test_one_picture_is_no_group():
    assert lay_out(WALL, (720, 1280), _pictures(1), seed=1) is None
