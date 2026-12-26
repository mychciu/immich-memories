"""Where a film shows many pictures at once: a wall or a mosaic around photos it already has.

A group is built around one photo of the film, or two that follow each other. They stay full
screen: the group opens on one and draws back from it, or ends on one that comes forward, or
both. The pictures around them are extra ones the film left out, of the same moment or the days
around it, never more than there are. So a group needs little time of its own: what its photos
had, and a few seconds more.

Nothing here must happen. A film gets about one group every 35 to 45 seconds where it has the
pictures, none where it hasn't, and the seed draws which kind, how many pictures, how it leans
and how it starts. Music comes later, so everything is counted in beats.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import chain

from immich_memories.analysis.dynamic.context import FilmContext
from immich_memories.analysis.dynamic.cut import SettledCut
from immich_memories.analysis.dynamic.rules import check_dates, check_one_side_of_cards
from immich_memories.analysis.dynamic.units import GROUP, Need, Picture, Unit
from immich_memories.analysis.structure.group_material import SCENERY, ExtraPicture
from immich_memories.processing.group_layout import MOSAIC, WALL, wave_count

__all__ = ["CLOSES", "KINDS", "OPENS", "SHOWN", "ManyPictures", "group_unit", "many_pictures"]

KINDS = (WALL, MOSAIC)

# How a photo of the film is shown in its group (`Picture.options`): full screen before the
# others come, or full screen after them.
SHOWN = "shown"
OPENS = "opens"
CLOSES = "closes"

# Seconds of film from the start of one group to the next, and before the first.
_APART = (35.0, 45.0)
_FIRST = (10.0, 24.0)
# A group stands at most this long after its time came, for a better place.
_LOOKS_AHEAD = 12.0
# The film's last seconds belong to its last shots.
_BEFORE_THE_END = 6.0
# Pictures in a group, all counted: the fewest, and the most by kind and shape of the film.
_FEWEST = 6
_MOST = {WALL: 15, MOSAIC: 11}
_MOST_ON_A_SQUARE = 10
# Two pictures of a group are taken at least this far apart: closer ones look the same.
_SECONDS_APART = 20.0
# How much a mosaic leans, in degrees, by the film's shape: a wide screen shows a lean more.
_LEANS = {"portrait": (5.0, 10.0), "landscape": (3.0, 6.0), "square": (4.0, 8.0)}
# A kind that just played is less likely to play again, but may.
_SAME_AGAIN = 0.3

# Beats. A full-screen photo stands still for these before anything moves. One that comes forward
# was in the group already and needs a little less. The joins on both sides eat into them.
_ALONE = 5.0
_ALONE_AFTER = 4.25
# It draws back, or comes forward, in these; the first pictures arrive with it.
_TRAVELS = 2.0
# The whole group of the usual size stands still this long: longer with more to look at.
_STANDS = 5.0
_STANDS_MORE = 0.25
_USUAL = 8
# The last pictures of a wave settle this long after their beat.
_SETTLES = 0.75
# The shortest a group may be made, as a share of its comfortable length.
_LEAST = 0.9
# What a picture loses beside one already picked that was taken this many seconds from it: the
# same walk or table looks the same ten minutes later.
_ALIKE = ((600.0, 1.2), (3600.0, 0.6), (4 * 3600.0, 0.2))
# And for every day between it and the film's own photos of the group.
_A_DAY_AWAY = 0.6


@dataclass(frozen=True, slots=True)
class _Place:
    """Where a group can stand: the film's photos it takes and the extra pictures it may show."""

    start: float
    shots: tuple[int, ...]
    starred: bool
    extras: tuple[ExtraPicture, ...]


class ManyPictures:
    """Makes the film's walls and mosaics."""

    switch: str | None = None
    # It has no picture of its own in mind: what the film finds is what it shows.
    extra_pictures: tuple[str, ...] | None = ()

    def __init__(self, orientation: str | None = None) -> None:
        # A film whose shape isn't known gets what every shape can hold.
        self._shape = orientation if orientation in _LEANS else "square"

    def units(self, cut: SettledCut) -> Iterator[Unit]:
        rng = random.Random(cut.seed)
        places = _places(cut)
        length = cut.seconds
        at, last = rng.uniform(*_FIRST), ""
        used: set[str] = set()
        groups: list[list[Unit]] = []
        while places and at < length - _BEFORE_THE_END:
            place = _next_place(places, at, used, rng)
            if place is None:
                break
            kind = self._kind(place, last, rng)
            # With no time for two photos full screen, the group may still have one.
            ones = [one for one in places if len(one.shots) == 1 and one.shots[0] in place.shots]
            made = [
                unit
                for where in dict.fromkeys((place, *ones))
                for unit in self._proposals(kind, where, cut, used, rng)
            ]
            if made:
                groups.append(made)
                used.update(key for unit in made for key in (*unit.chosen, *unit.extra))
                last = kind
                at = place.start + rng.uniform(*_APART)
            else:
                at = place.start + 1.0
        # A film without time for all of them keeps some from all along it, not the first ones.
        rng.shuffle(groups)
        return chain.from_iterable(groups)

    def _kind(self, place: _Place, last: str, rng: random.Random) -> str:
        weights = [_SAME_AGAIN if kind == last else 1.0 for kind in KINDS]
        # Many pictures of one occasion fill a wall; a few suit a mosaic.
        weights[0] *= 0.5 + min(1.0, len(place.extras) / 14)
        return rng.choices(KINDS, weights)[0]

    def _proposals(
        self, kind: str, place: _Place, cut: SettledCut, used: set[str], rng: random.Random
    ) -> Iterator[Unit]:
        """The group at this place as large as drawn, then smaller."""
        around = [cut.shots[n] for n in place.shots]
        most = _MOST[kind] if self._shape != "square" else min(_MOST[kind], _MOST_ON_A_SQUARE)
        free = [extra for extra in place.extras if extra.asset_id not in used]
        extras = _picked(free, [s.taken_at for s in around], most - len(around), rng)
        fewest = _FEWEST - len(around)
        if len(extras) < fewest:
            return
        # Not always as many as there are: from most of them to all.
        count = rng.randint(max(fewest, round(0.6 * len(extras))), len(extras))
        seed = rng.getrandbits(32)
        options: dict[str, object] = {"seed": seed}
        if kind == MOSAIC:
            options["lean"] = round(rng.choice((-1, 1)) * rng.uniform(*_LEANS[self._shape]), 1)
        ways: list[tuple[str, ...]] = (
            [(OPENS, CLOSES)] if len(around) == 2 else [(rng.choice((OPENS, CLOSES)),)]
        )
        if len(around) == 1:
            # Ending on the photo takes a little longer than opening on it.
            ways.append((OPENS,))
        for number in dict.fromkeys((count, max(fewest, count // 2 + 1), fewest)):
            for way in dict.fromkeys(ways):
                chosen = [
                    Picture(shot.asset_id, starred=shot.favourite, options={SHOWN: shown})
                    for shot, shown in zip(around, way, strict=True)
                ]
                yield group_unit(kind, chosen, extras[:number], options)


def many_pictures(film: FilmContext) -> ManyPictures:
    return ManyPictures(film.orientation)


def _places(cut: SettledCut) -> list[_Place]:
    """Every place a group could stand, around one photo and around two in a row."""
    photo = {row.position: row for row in cut.material.photos}
    starts, at = [], 0.0
    for shot in cut.shots:
        starts.append(at)
        at += shot.seconds - shot.overlap_after
    found = []
    for position in sorted(photo):
        for shots in ((position, position + 1), (position,)):
            if not all(n in photo for n in shots):
                continue
            starred = any(photo[n].starred for n in shots)
            extras = _fitting(cut, shots)
            if len(extras) + len(shots) >= _FEWEST:
                found.append(_Place(starts[position], shots, starred, extras))
    return found


def _fitting(cut: SettledCut, shots: Sequence[int]) -> tuple[ExtraPicture, ...]:
    """The extra pictures taken where the film is during these shots, by the plan's own rule."""
    first, end = shots[0], shots[-1] + 1
    chosen = tuple(Picture(cut.shots[n].asset_id) for n in shots)
    try:
        check_one_side_of_cards(cut, first, end)
    except ValueError:
        return ()

    def fits(extra: ExtraPicture) -> bool:
        # The rule reads dates; the count of shots before it is a quick way past most others.
        if not first - 1 <= extra.after <= end + 1:
            return False
        try:
            check_dates(Unit(GROUP, (*chosen, _shown(extra))), cut, first, end)
        except ValueError:
            return False
        return True

    return tuple(extra for extra in cut.material.extras if fits(extra))


def _shown(extra: ExtraPicture, enters: float | None = None) -> Picture:
    return Picture(extra.asset_id, "extra", enters, extra.taken.isoformat())


def _next_place(
    places: Sequence[_Place], at: float, used: set[str], rng: random.Random
) -> _Place | None:
    """The best place around this time, or the first one after it."""
    later = [place for place in places if place.start >= at]
    if not later:
        return None
    until = max(at + _LOOKS_AHEAD, later[0].start)

    def worth(place: _Place) -> float:
        there = sum(extra.asset_id not in used for extra in place.extras)
        # Two photos bring the time of two; a starred one is better left on its own.
        return (
            min(1.0, there / 10)
            + 0.4 * (len(place.shots) == 2)
            - 1.0 * place.starred
            + rng.uniform(0.0, 0.4)
        )

    return max((place for place in later if place.start <= until), key=worth)


def _picked(
    extras: Sequence[ExtraPicture], around: Sequence[datetime | None], most: int, rng: random.Random
) -> list[ExtraPicture]:
    """The pictures to show, the best first: starred ones, then those of the photos' own moment,
    spread over the time there is, no two of nearly the same second and one of empty scenery at
    most."""
    photos = [taken.replace(tzinfo=None) for taken in around if taken is not None]
    # They come with the best first; the draw only decides between about equal ones.
    left = {
        extra: 1.5 * extra.starred
        + 1.0 * (extra.purpose == "moment")
        - 1.0 * place / max(1, len(extras))
        - _A_DAY_AWAY * min((abs((extra.taken.date() - t.date()).days) for t in photos), default=0)
        + rng.uniform(0.0, 0.3)
        for place, extra in enumerate(extras)
    }
    picked: list[ExtraPicture] = []
    _take_from(left, photos)
    while left and len(picked) < most:
        best = max(left, key=lambda extra: left[extra])
        picked.append(best)
        del left[best]
        _take_from(left, [_clock(best)])
        if best.who == SCENERY:
            left = {extra: worth for extra, worth in left.items() if extra.who != SCENERY}
    return picked


def _clock(extra: ExtraPicture) -> datetime:
    return extra.taken.replace(tzinfo=None)


def _take_from(left: dict[ExtraPicture, float], shown: Sequence[datetime]) -> None:
    """Pictures taken close to a shown one are worth less, and those of about its second go."""
    for extra in list(left):
        for other in shown:
            seconds = abs((_clock(extra) - other).total_seconds())
            if seconds < _SECONDS_APART:
                del left[extra]
                break
            left[extra] -= next((less for within, less in _ALIKE if seconds < within), 0.0)


def group_unit(
    kind: str,
    chosen: Sequence[Picture],
    extras: Sequence[ExtraPicture],
    options: dict[str, object],
) -> Unit:
    """The unit, with when each of its pictures comes in: a few a beat, by the date they have."""
    opens = chosen[0].options[SHOWN] == OPENS
    closes = chosen[-1].options[SHOWN] == CLOSES
    count = len(chosen) + len(extras)
    first = _ALONE + _TRAVELS if opens else 1.0
    waves = [first + n for n in range(wave_count(count))]
    leaves = waves[-1] + _SETTLES + _STANDS + _STANDS_MORE * (count - _USUAL)
    whole = leaves + (_TRAVELS + _ALONE_AFTER if closes else 0.0)
    coming = [_shown(extra) for extra in sorted(extras, key=lambda extra: extra.taken)]
    if closes:
        coming.append(chosen[-1])
    pictures = [replace(chosen[0], enters=0.0)] if opens else []
    pictures += [
        replace(picture, enters=waves[n * len(waves) // len(coming)])
        for n, picture in enumerate(coming)
    ]
    return Unit(
        GROUP,
        tuple(pictures),
        effect=kind,
        # As long with fewer: what it takes is the photos' own time and a look at the whole.
        needs=tuple(
            Need(number, round(whole * _LEAST, 2), round(whole, 2))
            for number in range(count, _FEWEST - 2, -1)
        ),
        leaves=round(leaves, 2) if closes else None,
        options=options | {"mains": len(chosen)},
    )
