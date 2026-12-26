"""Where the pictures of a group stand: on a wall, or in a leaning mosaic.

The pictures fill bands (rows, or columns) side by side, each at close to its own shape, so a
layout has no place without a picture whatever their number: one picture fewer is another
layout. Many arrangements are tried on paper; the ones that would cut a face, at the edge of its
own place or of the screen, are out. Pure geometry in canvas pixels, drawn by `group_frames`.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from immich_memories.analysis.facts.framing_target import faces_extent, framing_centre
from immich_memories.analysis.facts.subject_framing import FaceBox

__all__ = [
    "MOSAIC",
    "WALL",
    "Cell",
    "Crop",
    "GroupLayout",
    "LayoutPicture",
    "lay_out",
    "wave_count",
]

WALL = "wall"
MOSAIC = "mosaic"

# The space between two pictures, as a share of the canvas's short side.
_GAP = {WALL: 0.012, MOSAIC: 0.022}
# A picture is cut by up to this much of a side to fill its band exactly.
_MOST_CUT = 0.30
# The shapes a place may have; a panorama is cut to it.
_SHAPES = (0.5, 2.1)
# The shortest side a picture may have on screen, as a share of the canvas's short side.
_SMALLEST_SIDE = 0.18
# The bands of a leaning mosaic start unevenly, by up to this share of the screen along them.
_UNEVEN = 0.015
# A leaning mosaic fills the screen to its corners, so what is past the edges can't be seen. Its
# bands run the way that loses no more than this share of them across.
_MOST_PAST = 0.17
# How far inside the screen a face stays, as a share of the canvas's short side.
_FACE_MARGIN = 0.008
_TRIES = 900
_LOOKED_AT = 60
# A band may be this much thicker than its pictures' shapes ask for.
_THICK = 1.25
_EPS = 1e-6


@dataclass(frozen=True, slots=True)
class LayoutPicture:
    """What placing a picture needs of it: width over height, and its faces with their air."""

    aspect: float
    faces: tuple[FaceBox, ...] = ()


@dataclass(frozen=True, slots=True)
class Crop:
    """The part of a picture that shows, in shares of it, by its centre."""

    x: float = 0.5
    y: float = 0.5
    width: float = 1.0
    height: float = 1.0


@dataclass(frozen=True, slots=True)
class Cell:
    """A picture's place before the layout leans: its centre and size, and the part it shows."""

    x: float
    y: float
    width: float
    height: float
    band: int
    crop: Crop


@dataclass(frozen=True, slots=True)
class GroupLayout:
    """One place per picture, in the pictures' order. The whole leans by `tilt` degrees around
    the middle of the canvas."""

    canvas: tuple[int, int]
    cells: tuple[Cell, ...]
    columns: bool
    tilt: float

    @property
    def bands(self) -> int:
        return 1 + max(cell.band for cell in self.cells)

    def on_screen(self, x: float, y: float) -> tuple[float, float]:
        """A point of the layout where it is on the canvas, once the whole leans."""
        return _leaning(x, y, self.canvas, self.tilt)


def wave_count(pictures: int) -> int:
    """In how many beats this many pictures come in: a few at a time, more for more of them."""
    return 2 if pictures < 8 else 3 if pictures < 13 else 4


def lay_out(
    kind: str,
    canvas: tuple[int, int],
    pictures: Sequence[LayoutPicture],
    seed: int,
    lean: float = 0.0,
    main: Sequence[int] = (),
) -> GroupLayout | None:
    """A layout of these pictures with every face whole, or None when there isn't one.

    `main` are the pictures that are full screen before or after, which stand near the middle.
    The same seed gives the same layout.
    """
    if len(pictures) < 2:
        return None
    # A lean that would hide a face is made smaller, then dropped.
    for number, tilt in enumerate((lean, lean / 2, 0.0) if lean else (0.0,)):
        layout = _best(kind, canvas, pictures, random.Random(seed + number), tilt, main)
        if layout is not None:
            return layout
    return None


@dataclass(frozen=True, slots=True)
class _Arrangement:
    space: _Space
    bands: tuple[tuple[int, ...], ...]
    # The size of each band across it, and by how much its places are shorter than its pictures.
    sizes: tuple[float, ...]
    squeeze: float
    cost: float


def _best(
    kind: str,
    canvas: tuple[int, int],
    pictures: Sequence[LayoutPicture],
    rng: random.Random,
    tilt: float,
    main: Sequence[int],
) -> GroupLayout | None:
    gap = _GAP[kind] * min(canvas)
    spaces = [_space(kind, canvas, gap, tilt, columns) for columns in (False, True)]
    if tilt:
        least = min(space.past for space in spaces)
        spaces = [space for space in spaces if space.past <= max(least, _MOST_PAST)]
    needs = [faces_extent(row.faces) for row in pictures]
    tried = [
        _arranged(rng.choice(spaces), gap, canvas, pictures, needs, rng) for _ in range(_TRIES)
    ]
    good = sorted((row for row in tried if row is not None), key=lambda row: row.cost)
    found: tuple[float, GroupLayout] | None = None
    for row in good[:_LOOKED_AT]:
        uneven = [rng.uniform(-_UNEVEN, _UNEVEN) if tilt else 0.0 for _ in row.bands]
        layout = GroupLayout(
            canvas, _cells(row, gap, canvas, pictures, uneven), row.space.columns, tilt
        )
        if not _faces_whole(layout, pictures):
            continue
        # The best few are about as good: the draw between them keeps films apart.
        cost = row.cost + 0.4 * _off_centre(layout, main) + rng.uniform(0.0, 0.15)
        if found is None or cost < found[0]:
            found = (cost, layout)
    return None if found is None else found[1]


@dataclass(frozen=True, slots=True)
class _Space:
    """What the bands share: the canvas inside a thin border, or all of it and a little more when
    they lean. `slope` is how far a band moves along itself for each pixel it is off the middle:
    the ends of leaning bands follow the edge of the screen."""

    columns: bool
    along: float
    across: float
    slope: float = 0.0
    past: float = 0.0


def _space(kind: str, canvas: tuple[int, int], gap: float, tilt: float, columns: bool) -> _Space:
    width, height = map(float, canvas)
    along, across = (height, width) if columns else (width, height)
    if kind != MOSAIC or not tilt:
        return _Space(columns, along - 2 * gap, across - 2 * gap)
    angle = math.radians(tilt)
    reach = across * math.cos(angle) + along * math.sin(abs(angle))
    run = along * (1 / math.cos(angle) + 2 * _UNEVEN)
    slope = -math.tan(angle) if columns else math.tan(angle)
    return _Space(columns, run, reach, slope, reach / across - 1)


def _arranged(
    space: _Space,
    gap: float,
    canvas: tuple[int, int],
    pictures: Sequence[LayoutPicture],
    needs: Sequence[tuple[float, float]],
    rng: random.Random,
) -> _Arrangement | None:
    """One draw: the pictures shared over rows or columns, and how well it fits them."""
    count = len(pictures)
    columns = space.columns
    fewest = max(2, wave_count(count))
    number = rng.randint(fewest, max(fewest, min(7, count // 2)))
    order = list(range(count))
    rng.shuffle(order)
    bands, start = [], 0
    for many in _shared_out(count, number, rng):
        bands.append(tuple(order[start : start + many]))
        start += many
    # Along its band a picture takes its shape times the band's size.
    shape = [min(_SHAPES[1], max(_SHAPES[0], row.aspect)) for row in pictures]
    length = [1 / value if columns else value for value in shape]
    # A thick band that leans needs a little more length to reach the edge with both its corners.
    sizes = [
        (space.along - gap * (len(band) - 1))
        / (sum(length[index] for index in band) - _THICK * abs(space.slope))
        for band in bands
    ]
    if min(sizes) <= 0:
        return None
    squeeze = (space.across - gap * (number - 1)) / sum(sizes)
    sizes = [size * squeeze for size in sizes]
    if abs(math.log(squeeze)) > -math.log(1 - _MOST_CUT):
        return None
    shortest = math.inf
    areas = []
    for band, size in zip(bands, sizes, strict=True):
        for index in band:
            side = length[index] * size / squeeze
            width, height = (size, side) if columns else (side, size)
            crop = _shares(pictures[index].aspect, width / height)
            if needs[index][0] > crop[0] + _EPS or needs[index][1] > crop[1] + _EPS:
                return None
            shortest = min(shortest, width, height)
            areas.append(math.log(width * height))
    if shortest < _SMALLEST_SIDE * min(canvas):
        return None
    mean = sum(areas) / count
    spread = math.sqrt(sum((value - mean) ** 2 for value in areas) / count)
    return _Arrangement(
        space, tuple(bands), tuple(sizes), squeeze, 2 * abs(math.log(squeeze)) + 1.5 * spread
    )


def _shared_out(count: int, bands: int, rng: random.Random) -> list[int]:
    """The pictures in each band: about as many in all, some with one more or one less."""
    sizes = [count // bands + (index < count % bands) for index in range(bands)]
    # Never one alone: it would be far larger than the others.
    if min(sizes) > 2 and rng.random() < 0.6:
        more, fewer = rng.sample(range(bands), 2) if bands > 1 else (0, 0)
        sizes[more] += 1
        sizes[fewer] -= 1
    rng.shuffle(sizes)
    return sizes


def _shares(aspect: float, place: float) -> tuple[float, float]:
    """The share of a picture's width and height that fills a place of another shape."""
    return min(1.0, place / aspect), min(1.0, aspect / place)


def _cells(
    row: _Arrangement,
    gap: float,
    canvas: tuple[int, int],
    pictures: Sequence[LayoutPicture],
    uneven: Sequence[float],
) -> tuple[Cell, ...]:
    columns, slope = row.space.columns, row.space.slope
    middle, other = (canvas[1] / 2, canvas[0] / 2) if columns else (canvas[0] / 2, canvas[1] / 2)
    shapes = [min(_SHAPES[1], max(_SHAPES[0], picture.aspect)) for picture in pictures]
    lengths = [1 / shape if columns else shape for shape in shapes]
    places: dict[int, Cell] = {}
    edge = other - row.space.across / 2
    for number, (band, size) in enumerate(zip(row.bands, row.sizes, strict=True)):
        sides = [size / row.squeeze * lengths[index] for index in band]
        run = sum(sides) + gap * (len(band) - 1)
        off = edge + size / 2 - other
        at = middle - run / 2 + off * slope + uneven[number] * 2 * middle
        for index, side in zip(band, sides, strict=True):
            width, height = (size, side) if columns else (side, size)
            x, y = (edge + size / 2, at + side / 2)
            if not columns:
                x, y = y, x
            places[index] = Cell(
                x, y, width, height, number, _crop(pictures[index], width / height)
            )
            at += side + gap
        edge += size + gap
    return tuple(places[index] for index in range(len(pictures)))


def _crop(picture: LayoutPicture, place: float) -> Crop:
    """The part of a picture that fills a place of this shape, with every face in it."""
    share = _shares(picture.aspect, place)
    if not picture.faces:
        return Crop(0.5, 0.5, *share)
    middle = (
        (min(f.x1 for f in picture.faces) + max(f.x2 for f in picture.faces)) / 2,
        (min(f.y1 for f in picture.faces) + max(f.y2 for f in picture.faces)) / 2,
    )
    centre = framing_centre(picture.faces, frozenset(), share, toward=middle)
    return Crop(*centre, *share)


def _faces_whole(layout: GroupLayout, pictures: Sequence[LayoutPicture]) -> bool:
    """Whether every face is inside its place, and inside the screen."""
    return all(
        _corner_shows(layout, cell, x, y)
        for cell, picture in zip(layout.cells, pictures, strict=True)
        for face in picture.faces
        for x in (face.x1, face.x2)
        for y in (face.y1, face.y2)
    )


def _corner_shows(layout: GroupLayout, cell: Cell, x: float, y: float) -> bool:
    """Whether this point of a picture, in shares of it, is seen."""
    crop, (width, height) = cell.crop, layout.canvas
    margin = _FACE_MARGIN * min(width, height)
    across, down = (x - crop.x) / crop.width, (y - crop.y) / crop.height
    if max(abs(across), abs(down)) > 0.5 + 1e-3:
        return False
    x, y = layout.on_screen(cell.x + across * cell.width, cell.y + down * cell.height)
    return margin <= x <= width - margin and margin <= y <= height - margin


def _off_centre(layout: GroupLayout, main: Sequence[int]) -> float:
    """How far the main pictures are from the middle, 0 to about 1."""
    width, height = layout.canvas
    return max(
        (
            math.hypot(layout.cells[n].x / width - 0.5, layout.cells[n].y / height - 0.5)
            for n in main
        ),
        default=0.0,
    )


def _leaning(x: float, y: float, canvas: tuple[int, int], tilt: float) -> tuple[float, float]:
    angle = math.radians(tilt)
    dx, dy = x - canvas[0] / 2, y - canvas[1] / 2
    return (
        canvas[0] / 2 + dx * math.cos(angle) - dy * math.sin(angle),
        canvas[1] / 2 + dx * math.sin(angle) + dy * math.cos(angle),
    )
