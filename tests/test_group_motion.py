"""How a group moves: full screen to its place without a jump, on the beat, then at rest."""

from __future__ import annotations

import math

import pytest

from immich_memories.processing.group_layout import MOSAIC, WALL, LayoutPicture, lay_out
from immich_memories.processing.group_motion import (
    GroupMoments,
    GroupMotion,
    MainPicture,
    Pose,
    group_motion,
)

CANVAS = (720, 1280)
SHAPES = (3 / 4, 4 / 3, 3 / 4, 16 / 9, 4 / 3, 1.0, 3 / 4, 4 / 3)
FULL = MainPicture(0, 720, 960)
LAST = MainPicture(7, 720, 540)
ENTERS = (0.0, 3.0, 3.0, 3.6, 3.6, 4.2, 4.2, 4.2)


def _motion(kind: str, seed: int = 2, opens=FULL, closes=LAST, enters=ENTERS) -> GroupMotion:
    layout = lay_out(kind, CANVAS, [LayoutPicture(s) for s in SHAPES], seed, 7 * (kind == MOSAIC))
    assert layout is not None
    moments = GroupMoments(enters, 8.4 if closes else None, 12.0)
    return group_motion(kind, layout, moments, seed, opens, closes)


def _pose(motion: GroupMotion, index: int, t: float) -> Pose | None:
    return next((pose for pose in motion.at(t).poses if pose.index == index), None)


@pytest.mark.parametrize("kind", [WALL, MOSAIC])
def test_opens_and_ends_on_a_whole_picture_alone(kind):
    motion = _motion(kind)
    for t, main in ((0.0, FULL), (1.5, FULL), (9.8, LAST), (12.0, LAST)):
        moment = motion.at(t)
        front = moment.poses[-1]
        assert (front.index, front.angle, front.corners) == (main.index, 0, 0)
        assert (front.width, front.height) == pytest.approx((main.width, main.height))
        assert (front.x, front.y) == pytest.approx((360, 640))
        assert moment.veil == 1


@pytest.mark.parametrize("kind", [WALL, MOSAIC])
def test_stands_still_with_everyone_in_place(kind):
    motion = _motion(kind)
    start, end = motion.stands

    assert end - start >= 2.5
    assert motion.at(start) == motion.at((start + end) / 2) == motion.at(end)
    still = motion.at(start)
    assert len(still.poses) == len(SHAPES)
    assert still.veil == 0
    for pose in still.poses:
        cell = motion.layout.cells[pose.index]
        assert (pose.width, pose.height, pose.presence) == (cell.width, cell.height, 1)
        assert (pose.x, pose.y) == pytest.approx(motion.layout.on_screen(cell.x, cell.y))


@pytest.mark.parametrize("kind", [WALL, MOSAIC])
@pytest.mark.parametrize("seed", range(5))
def test_nothing_ever_jumps(kind, seed):
    motion = _motion(kind, seed)
    before: dict[int, Pose] = {}
    for frame in range(12 * 60):
        now = {pose.index: pose for pose in motion.at(frame / 60).poses}
        for index, pose in now.items():
            if index in before:
                last = before[index]
                # On screen, from one 60th of a second to the next.
                if 0 <= pose.x <= 720 and 0 <= pose.y <= 1280:
                    assert math.hypot(pose.x - last.x, pose.y - last.y) < 0.055 * 1280
                assert abs(pose.presence - last.presence) < 0.12
                assert abs(pose.width / last.width - 1) < 0.09
        before = now


@pytest.mark.parametrize("kind", [WALL, MOSAIC])
def test_the_first_of_each_beat_lands_on_it_and_the_rest_just_after(kind):
    motion = _motion(kind)
    landed = {}
    for index in range(1, len(SHAPES)):
        entry = motion.entries[index]
        assert entry is not None
        # Nearly there on its beat, by eye.
        landed[index] = entry.travel.end - 0.2 * (entry.travel.end - entry.travel.start)
    for beat in (3.0, 3.6, 4.2):
        near = [t - beat for t in landed.values() if -0.01 <= t - beat < 0.2]
        assert min(near) == pytest.approx(0, abs=1e-6)


def test_the_same_seed_is_the_same_movement_and_another_is_not():
    assert _motion(WALL, 4) == _motion(WALL, 4)
    assert _motion(WALL, 4) != _motion(WALL, 5)


def test_a_group_that_ends_on_no_picture_just_stands():
    motion = _motion(WALL, closes=None)
    assert motion.stands[1] == math.inf
    assert len(motion.at(12.0).poses) == len(SHAPES)


def test_a_group_that_opens_on_its_pictures_has_them_from_the_start():
    """Before the first beat they are already on their way: no frame of background alone."""
    motion = _motion(MOSAIC, opens=None, enters=(0.6, 0.6, 0.6, 1.2, 1.2, 1.8, 1.8, 1.8))
    assert any(pose.presence > 0.3 for pose in motion.at(0.2).poses)


def test_a_main_picture_never_shows_twice():
    motion = _motion(WALL)
    for t in (0, 2.0, 2.6, 3.4, 6, 8.8, 9.3, 12):
        shown = [pose.index for pose in motion.at(t).poses]
        assert len(shown) == len(set(shown))


def test_the_main_picture_keeps_its_shape_all_the_way():
    """Its window may change shape, the picture in it is never squeezed."""
    motion = _motion(WALL)
    for frame in range(12 * 30):
        for index, aspect in ((0, SHAPES[0]), (7, SHAPES[7])):
            pose = _pose(motion, index, frame / 30)
            if pose is not None:
                across = pose.width / (pose.crop.width * aspect)
                assert across == pytest.approx(pose.height / pose.crop.height, rel=1e-3)


@pytest.mark.parametrize("kind", [WALL, MOSAIC])
def test_says_when_its_first_photo_has_the_screen_to_itself(kind):
    opening, closing = _motion(kind), _motion(kind, opens=None)
    for motion, main, after in ((opening, FULL, 1), (closing, LAST, -1)):
        start, end = motion.alone
        for t in (start, min(end, 12.0)):
            assert (motion.at(t).poses[-1].index, motion.at(t).veil) == (main.index, 1)
        edge = end if after == 1 else start
        assert motion.at(edge + after * 0.9).veil < 1
    assert _motion(kind, opens=None, closes=None).alone == (0.0, 0.0)


@pytest.mark.parametrize("kind", [WALL, MOSAIC])
def test_the_opening_photo_stays_full_screen_when_its_beat_comes_after_the_join(kind):
    """The song's nearest beat to a join is seldom the unit's very first frame."""
    late = _motion(kind, enters=(0.28, *ENTERS[1:]))
    assert late.alone == _motion(kind).alone
    assert late.at(1.5) == _motion(kind).at(1.5)
