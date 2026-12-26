"""Where walls and mosaics go in a film, what they show, and that a film may go without."""

from __future__ import annotations

import random
from dataclasses import replace
from datetime import datetime, timedelta
from itertools import pairwise

import pytest

from immich_memories.analysis.dynamic.cut import CutShot, SettledCut
from immich_memories.analysis.dynamic.fit import fit_units
from immich_memories.analysis.dynamic.many_pictures import (
    CLOSES,
    OPENS,
    SHOWN,
    ManyPictures,
    _picked,
)
from immich_memories.analysis.dynamic.step import DynamicStep
from immich_memories.analysis.dynamic.units import GROUP, Unit
from immich_memories.analysis.structure.group_material import (
    ExtraPicture,
    FilmPhoto,
    GroupMaterial,
)
from immich_memories.processing.group_layout import MOSAIC, WALL

_FIRST_DAY = datetime(2024, 3, 1, 12)


def _film(
    shots: int = 60,
    extras_a_day: int = 12,
    *,
    starred: tuple[int, ...] = (),
    videos: tuple[int, ...] = (),
    cards: dict[int, str] | None = None,
    seed: int = 1,
) -> SettledCut:
    """A shot a day of four seconds, with extra pictures taken in the hours after each."""
    days = [_FIRST_DAY + timedelta(days=n) for n in range(shots)]
    cut = tuple(
        CutShot(
            f"shot-{n}",
            4.0,
            moving=n in videos,
            favourite=n in starred,
            taken_at=day,
            card=(cards or {}).get(n),
        )
        for n, day in enumerate(days)
    )
    photos = tuple(
        FilmPhoto(f"shot-{n}", day, "", n, 4.0, n in starred, "portrait")
        for n, day in enumerate(days)
        if n not in videos and 0 < n < shots - 1
    )
    extras = tuple(
        ExtraPicture(
            f"extra-{n}-{m}",
            day + timedelta(minutes=30 * (m + 1)),
            "",
            n + 1,
            f"shot-{n}",
            "period",
            "",
            False,
            0.5,
            "portrait",
        )
        for n, day in enumerate(days)
        for m in range(extras_a_day)
    )
    return SettledCut(cut, 6.5, seed=seed, beat_seconds=0.6, material=GroupMaterial(photos, extras))


def _planned(cut: SettledCut, orientation: str = "portrait") -> tuple[Unit, ...]:
    step = DynamicStep(cut.seed, (ManyPictures(orientation),), cut.material)
    return step.plan(cut).units


def _start(cut: SettledCut, unit: Unit) -> float:
    names = [shot.asset_id for shot in cut.shots]
    return sum(shot.seconds for shot in cut.shots[: names.index(unit.chosen[0])])


@pytest.mark.parametrize("seed", range(5))
def test_a_film_gets_about_one_group_every_forty_seconds(seed):
    cut = _film(seed=seed)
    units = _planned(cut)
    starts = [_start(cut, unit) for unit in units]

    assert 4 <= len(units) <= 7
    assert starts[0] >= 8
    assert all(33 <= b - a <= 62 for a, b in pairwise(starts))
    assert {unit.kind for unit in units} == {GROUP}
    assert all(unit.effect in (WALL, MOSAIC) for unit in units)


def test_every_proposal_fits_a_film_with_time_for_it():
    """What the maker says a group needs passes the plan's own checks, smaller ones included."""
    cut = _film(200)
    for unit in ManyPictures("portrait").units(cut):
        assert fit_units(cut, (), 0.6, proposed=[unit]).left_out == 0


@pytest.mark.parametrize("extras", [0, 1])
def test_too_few_pictures_make_no_group(extras):
    assert _planned(_film(extras_a_day=extras)) == ()


def test_a_short_film_goes_without():
    assert _planned(_film(3)) == ()


def test_the_films_photos_are_full_screen_and_stay():
    for unit in _planned(_film()):
        chosen = [row for row in unit.pictures if row.role == "chosen"]
        assert [row.options[SHOWN] for row in chosen] in (
            [OPENS],
            [CLOSES],
            [OPENS, CLOSES],
        )
        if chosen[0].options[SHOWN] == OPENS:
            # Five beats still and two drawing back before any other picture lands.
            assert chosen[0].enters == 0
            assert min(row.enters for row in unit.pictures[1:]) == 7
        if chosen[-1].options[SHOWN] == CLOSES:
            assert unit.leaves is not None
            (whole, *_) = unit.needs
            assert whole.comfortable - unit.leaves == pytest.approx(6.25)


def test_the_whole_group_stands_at_least_three_seconds():
    for unit in _planned(_film()):
        arrived = max(row.enters for row in unit.pictures)
        until = unit.leaves if unit.leaves is not None else unit.needs[0].comfortable
        # Even at the shortest it may be made.
        assert (until - arrived) * 0.6 * 0.9 >= 2.4


def test_starred_photos_keep_their_own_shot_when_another_can_take_the_group():
    cut = _film(starred=tuple(range(0, 60, 2)))
    units = _planned(cut)
    assert units
    assert not any(row.starred for unit in units for row in unit.pictures)


def test_a_film_of_stars_marks_the_one_it_takes():
    units = _planned(_film(starred=tuple(range(60))))
    assert units
    assert all(row.starred for unit in units for row in unit.pictures if row.role == "chosen")


def test_videos_are_never_taken():
    cut = _film(videos=tuple(range(0, 60, 3)))
    videos = {f"shot-{n}" for n in range(0, 60, 3)}
    assert not videos & {key for unit in _planned(cut) for key in unit.chosen}


def test_no_group_spans_a_card():
    cards = {n: f"month_divider_{n}" for n in range(1, 60)}
    assert all(len(unit.chosen) == 1 for unit in _planned(_film(cards=cards)))


def test_pictures_of_nearly_the_same_second_never_stand_together():
    cut = _film()
    twins = tuple(
        replace(e, asset_id=f"{e.asset_id}-b", taken=e.taken + timedelta(seconds=5))
        for e in cut.material.extras
    )
    cut = replace(cut, material=replace(cut.material, extras=(*cut.material.extras, *twins)))
    units = _planned(cut)
    assert units
    for unit in units:
        times = sorted(datetime.fromisoformat(r.taken_at) for r in unit.pictures if r.taken_at)
        assert all((b - a).total_seconds() >= 20 for a, b in pairwise(times))


def test_no_picture_is_shown_twice_in_a_film():
    shown = [row.asset_id for unit in _planned(_film(200)) for row in unit.pictures]
    assert len(shown) == len(set(shown))


def test_the_same_film_has_the_same_groups_and_another_seed_others():
    assert _planned(_film(seed=3)) == _planned(_film(seed=3))
    looks = {
        tuple((unit.effect, unit.chosen, len(unit.pictures)) for unit in _planned(_film(seed=s)))
        for s in range(6)
    }
    assert len(looks) == 6


def test_a_film_may_have_the_same_kind_twice_but_seldom():
    """No strict turn-taking, which would be a recipe of its own."""
    pairs = [
        a.effect == b.effect for seed in range(30) for a, b in pairwise(_planned(_film(seed=seed)))
    ]
    assert 0.1 < sum(pairs) / len(pairs) < 0.5


@pytest.mark.parametrize(
    ("orientation", "most", "lean"),
    [("portrait", 15, 10), ("landscape", 15, 6), ("square", 10, 8), (None, 10, 8)],
)
def test_the_films_shape_limits_pictures_and_lean(orientation, most, lean):
    units = [
        unit for s in range(12) for unit in _planned(_film(seed=s, extras_a_day=30), orientation)
    ]
    assert max(len(unit.pictures) for unit in units) == most
    leans = [unit.options["lean"] for unit in units if unit.effect == MOSAIC]
    assert min(leans) < 0 < max(leans)
    assert all(3 <= abs(value) <= lean for value in leans)


def test_pictures_are_spread_over_the_day_and_not_taken_from_one_walk():
    """Twenty pictures of one half hour and one an hour apart: most come from different hours."""
    cut = _film(40, 0)
    day = _FIRST_DAY + timedelta(days=5)
    walk = [day + timedelta(minutes=10 + 1.5 * n) for n in range(20)]
    apart = [day + timedelta(hours=1 + n) for n in range(6)]
    extras = tuple(
        ExtraPicture(f"extra-{n}", at, "", 6, "shot-5", "period", "", False, 0.5, "portrait")
        for n, at in enumerate([*walk, *apart])
    )
    cut = replace(cut, material=replace(cut.material, extras=extras))
    units = [
        next(iter(ManyPictures("portrait").units(replace(cut, seed=n))), None) for n in range(9)
    ]
    for unit in filter(None, units):
        hours = [
            row.asset_id
            for row in [row for row in unit.pictures if row.role == "extra"]
            if int(row.asset_id[6:]) >= 20
        ]
        assert len(hours) >= min(4, len([row for row in unit.pictures if row.role == "extra"]) - 2)
    assert any(units)


def test_the_nearest_days_come_first():
    cut = _film(40, 0)
    near = [_FIRST_DAY + timedelta(days=5, hours=1 + n) for n in range(8)]
    far = [_FIRST_DAY + timedelta(days=6, hours=-1 - n) for n in range(8)]
    extras = tuple(
        ExtraPicture(f"extra-{n}", at, "", 6, "shot-5", "period", "", False, 0.5, "portrait")
        for n, at in enumerate(at for pair in zip(far, near, strict=True) for at in pair)
    )
    taken = [at.isoformat() for at in near]
    shots = [cut.shots[5].taken_at]
    picked = _picked(extras, shots, 6, random.Random(3))
    assert all(extra.taken.isoformat() in taken for extra in picked[:2])
