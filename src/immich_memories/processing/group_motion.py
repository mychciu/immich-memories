"""How a group moves: where each of its pictures is at every moment, from the first frame on.

A group opens on a photo of the film, full screen, which then draws back into its place while
the others come in; or it ends on one, which comes forward and fills the screen; or both. Between
the two everything stands still to be looked at. The moments are given (`UnitToDraw`): a picture
lands on its beat, the first of each beat exactly, the others a few frames around it. Every
movement starts from rest and comes to rest, at its own pace, drawn from the film's seed.

Geometry only: `group_frames` draws what `at` says, and so can anything else.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

from immich_memories.processing.group_layout import WALL, Cell, Crop, GroupLayout

__all__ = ["GroupMotion", "GroupMoments", "MainPicture", "Moment", "Pose", "group_motion"]

# A movement is this far from its end on its beat: the eye reads its slow last part as arrived.
_AFTER_THE_BEAT = 0.2
# How long a picture takes to come in, and by how much one may be later than its beat.
_ARRIVES = (0.95, 1.4)
_LATER = 0.16
# How long a full-screen picture takes to draw back or come forward: whole beats near this.
_TRAVELS = 1.2
# The planned beat (`analysis.dynamic.timing`), for a group whose moments don't tell.
_BEAT = 0.6


@dataclass(frozen=True, slots=True)
class MainPicture:
    """A picture that is full screen for a while: which one, and how it fills the screen there."""

    index: int
    width: float
    height: float
    crop: Crop = Crop()


@dataclass(frozen=True, slots=True)
class GroupMoments:
    """Seconds from the first frame: each picture's entry, in the pictures' order, and when the
    last full-screen picture starts to come forward."""

    enters: tuple[float, ...]
    leaves: float | None
    seconds: float


@dataclass(frozen=True, slots=True)
class Pose:
    """One picture in one frame: its centre and size in pixels, its lean, how much of it is
    there (0 to 1), the part it shows, and how round its corners are (1 in its place)."""

    index: int
    x: float
    y: float
    width: float
    height: float
    angle: float
    presence: float
    crop: Crop
    corners: float = 1.0


@dataclass(frozen=True, slots=True)
class Moment:
    """One frame: the pictures from the back to the front. `veil` is how much of the front one's
    own background, the one it has full screen, lies over everything behind it (0 to 1)."""

    poses: tuple[Pose, ...]
    veil: float


@dataclass(frozen=True, slots=True)
class _Travel:
    """A movement from rest to rest between two times."""

    start: float
    end: float
    sharp: float = 0.5

    def at(self, t: float) -> float:
        if self.end <= self.start:
            return float(t >= self.end)
        x = min(1.0, max(0.0, (t - self.start) / (self.end - self.start)))
        soft = x * x * (3 - 2 * x)
        firm = x * x * x * (x * (6 * x - 15) + 10)
        return (1 - self.sharp) * soft + self.sharp * firm


@dataclass(frozen=True, slots=True)
class _Entry:
    """How one picture comes in: from an offset, a size and a lean of its own to its place."""

    travel: _Travel
    dx: float = 0.0
    dy: float = 0.0
    scale: float = 1.0
    turn: float = 0.0


@dataclass(frozen=True, slots=True)
class GroupMotion:
    kind: str
    layout: GroupLayout
    entries: tuple[_Entry | None, ...]
    opens: tuple[MainPicture, _Travel] | None
    closes: tuple[MainPicture, _Travel] | None

    @property
    def stands(self) -> tuple[float, float]:
        """From when to when the whole group is there and nothing moves."""
        arrived = [entry.travel.end for entry in self.entries if entry is not None]
        if self.opens is not None:
            arrived.append(self.opens[1].end)
        until = math.inf if self.closes is None else self.closes[1].start
        return max(arrived, default=0.0), until

    @property
    def alone(self) -> tuple[float, float]:
        """From when to when the group's first full-screen photo has the screen to itself."""
        if self.opens is not None:
            return 0.0, self.opens[1].start
        return (0.0, 0.0) if self.closes is None else (self.closes[1].end, math.inf)

    def at(self, t: float) -> Moment:
        """Everything on screen at `t` seconds."""
        main, full = self._main(t)
        cells = list(enumerate(self.layout.cells))
        if main is not None:
            cells.sort(key=lambda row: row[0] == main.index)
        poses = []
        for index, cell in cells:
            pose = self._in_place(index, cell, t)
            if main is not None and full > 0:
                if index == main.index:
                    pose = self._towards_full(pose, cell, main, full)
                elif self.kind == WALL:
                    pose = self._as_the_camera_goes(pose, main, full)
            if pose.presence > 0:
                poses.append(pose)
        veil = _Travel(0.3, 0.95).at(full) if main is not None else 0.0
        return Moment(tuple(poses), veil)

    def _main(self, t: float) -> tuple[MainPicture | None, float]:
        """The picture that is or was full screen, and by how much it fills the screen now."""
        if self.closes is not None and (self.opens is None or t >= self.opens[1].end):
            return self.closes[0], self.closes[1].at(t)
        if self.opens is not None:
            return self.opens[0], 1.0 - self.opens[1].at(t)
        return None, 0.0

    def _in_place(self, index: int, cell: Cell, t: float) -> Pose:
        entry, tilt = self.entries[index], self.layout.tilt
        if entry is None:
            x, y = self.layout.on_screen(cell.x, cell.y)
            return Pose(index, x, y, cell.width, cell.height, tilt, 1.0, cell.crop)
        here = entry.travel.at(t)
        left = 1.0 - here
        x, y = self.layout.on_screen(cell.x + entry.dx * left, cell.y + entry.dy * left)
        size = 1.0 + (entry.scale - 1.0) * left
        return Pose(
            index,
            x,
            y,
            cell.width * size,
            cell.height * size,
            tilt + entry.turn * left,
            min(1.0, here * 3.0),
            cell.crop,
        )

    def _towards_full(self, pose: Pose, cell: Cell, main: MainPicture, full: float) -> Pose:
        """Between its place and the full screen: one picture whose window grows, never two."""
        width, height = (
            _between(small, large, full)
            for small, large in ((cell.width, main.width), (cell.height, main.height))
        )
        x, y = self._zoomed(pose.x, pose.y, main, full)
        # The scale of the picture itself goes the same way, and its window follows from it.
        a, b = cell.crop, main.crop
        crop = Crop(
            a.x + (b.x - a.x) * full,
            a.y + (b.y - a.y) * full,
            _between(a.width, b.width, full),
            _between(a.height, b.height, full),
        )
        return replace(
            pose,
            x=x,
            y=y,
            width=width,
            height=height,
            angle=pose.angle * (1.0 - full),
            crop=crop,
            corners=1.0 - full,
        )

    def _as_the_camera_goes(self, pose: Pose, main: MainPicture, full: float) -> Pose:
        """A wall is looked at through a camera: the others grow and go outwards with it."""
        x, y = self._zoomed(pose.x, pose.y, main, full)
        by = self._zoom(main, full)
        return replace(pose, x=x, y=y, width=pose.width * by, height=pose.height * by)

    def _zoom(self, main: MainPicture, full: float) -> float:
        return _between(1.0, main.width / self.layout.cells[main.index].width, full)

    def _zoomed(self, x: float, y: float, main: MainPicture, full: float) -> tuple[float, float]:
        """A point of the canvas once the camera has gone this far towards the main picture,
        whose own middle ends in the middle of the screen."""
        cell, whole = self.layout.cells[main.index], self._zoom(main, 1.0)
        by = self._zoom(main, full)
        # The share of the way: the same for the size as for the place, so nothing slides.
        way = full if abs(whole - 1.0) < 1e-6 else (1 - 1 / by) / (1 - 1 / whole)
        cx, cy = self.layout.on_screen(cell.x, cell.y)
        middle = (self.layout.canvas[0] / 2, self.layout.canvas[1] / 2)
        look = (middle[0] + (cx - middle[0]) * way, middle[1] + (cy - middle[1]) * way)
        return middle[0] + (x - look[0]) * by, middle[1] + (y - look[1]) * by


def _between(a: float, b: float, way: float) -> float:
    return math.exp(math.log(a) + (math.log(b) - math.log(a)) * way)


def group_motion(
    kind: str,
    layout: GroupLayout,
    moments: GroupMoments,
    seed: int,
    opens: MainPicture | None = None,
    closes: MainPicture | None = None,
) -> GroupMotion:
    """The movement of a group with these moments. The same seed gives the same movement."""
    rng = random.Random(seed)
    # The opening photo is there from the first frame, whatever beat it was counted on.
    waves = sorted({at for n, at in enumerate(moments.enters) if opens is None or n != opens.index})
    beat = min((b - a for a, b in pairwise(waves)), default=_BEAT)
    travels = max(1, round(_TRAVELS / beat)) * beat if beat > 0 else _TRAVELS
    entries = _entries(kind, layout, moments, waves, opens, rng)
    opening = closing = None
    if opens is not None:
        first, last = (waves[0], waves[-1]) if waves else (_TRAVELS, _TRAVELS)
        # A wall's camera comes to rest with its last pictures; a mosaic's main picture is one
        # of the first in its place.
        end = (last if kind == WALL else first) + _AFTER_THE_BEAT
        opening = (opens, _Travel(max(0.0, first - travels), max(end, first), 0.6))
    if closes is not None and moments.leaves is not None:
        closing = (closes, _Travel(moments.leaves, moments.leaves + travels, 0.7))
    return GroupMotion(kind, layout, entries, opening, closing)


def _entries(
    kind: str,
    layout: GroupLayout,
    moments: GroupMoments,
    waves: Sequence[float],
    opens: MainPicture | None,
    rng: random.Random,
) -> tuple[_Entry | None, ...]:
    coming = [n for n in range(len(layout.cells)) if opens is None or n != opens.index]
    if not waves:
        return tuple(None for _ in layout.cells)
    if kind == WALL:
        turns = _around(layout, coming, waves, opens, rng)
    else:
        turns = _by_band(layout, coming, waves, rng)
    entries: list[_Entry | None] = [None] * len(layout.cells)
    glides = _glides(layout, rng)
    seen: set[float] = set()
    for index in coming:
        beat = turns[index]
        # The first of a beat lands on it; the others around it, no two alike.
        end = beat + (0.0 if beat not in seen else rng.uniform(0.0, _LATER))
        seen.add(beat)
        lasts = rng.uniform(*_ARRIVES)
        travel = _Travel(
            end - lasts * (1 - _AFTER_THE_BEAT), end + lasts * _AFTER_THE_BEAT, rng.random()
        )
        cell = layout.cells[index]
        if kind == WALL:
            entries[index] = _Entry(
                travel, scale=rng.uniform(0.74, 0.9), turn=rng.choice((-1, 1)) * rng.uniform(2, 8)
            )
        else:
            far = glides[cell.band] * rng.uniform(0.92, 1.08)
            dx, dy = (0.0, far) if layout.columns else (far, 0.0)
            entries[index] = _Entry(travel, dx, dy, turn=rng.uniform(-2.5, 2.5))
    return tuple(entries)


def _glides(layout: GroupLayout, rng: random.Random) -> list[float]:
    """How far, and from which end, the pictures of each band come in: neighbours cross."""
    way = rng.choice((-1, 1))
    same = rng.random() < 0.25
    reach = 0.42 * layout.canvas[1 if layout.columns else 0]
    return [
        way * (1 if same or band % 2 else -1) * reach * rng.uniform(0.85, 1.25)
        for band in range(layout.bands)
    ]


def _by_band(
    layout: GroupLayout, coming: Sequence[int], waves: Sequence[float], rng: random.Random
) -> dict[int, float]:
    """A band comes in on one beat: from one side to the other, or the middle ones first."""
    order = list(range(layout.bands))
    way = rng.randrange(3)
    if way == 1:
        order.reverse()
    elif way == 2:
        order.sort(key=lambda band: abs(band - (layout.bands - 1) / 2))
    at = {band: waves[n * len(waves) // layout.bands] for n, band in enumerate(order)}
    return {index: at[layout.cells[index].band] for index in coming}


def _around(
    layout: GroupLayout,
    coming: Sequence[int],
    waves: Sequence[float],
    opens: MainPicture | None,
    rng: random.Random,
) -> dict[int, float]:
    """Pictures come in a few a beat: the nearest to the main one first, or across the screen."""
    if opens is not None or rng.random() < 0.4:
        centre = layout.cells[opens.index] if opens else None
        x, y = (centre.x, centre.y) if centre else (layout.canvas[0] / 2, layout.canvas[1] / 2)

        def far(index: int) -> float:
            cell = layout.cells[index]
            return math.hypot(cell.x - x, cell.y - y)
    else:
        angle = rng.uniform(0, 2 * math.pi)

        def far(index: int) -> float:
            cell = layout.cells[index]
            return cell.x * math.cos(angle) + cell.y * math.sin(angle)

    order = sorted(coming, key=lambda index: far(index) * rng.uniform(0.9, 1.1))
    return {index: waves[n * len(waves) // len(order)] for n, index in enumerate(order)}
