"""Walls and mosaics in finished films: planned, drawn, on screen, and still there next time.

Each film is a whole `generate` on the fixture library with this version's own maker and drawer.
A group that any step on the way drops, or that shows other pictures than planned, fails here:
two such faults only showed in whole films, one in the pick of photos and one in their dates.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from immich_memories.analysis.dynamic.many_pictures import CLOSES, OPENS, SHOWN
from immich_memories.analysis.dynamic.units import Unit
from immich_memories.operations.cut_revisions import CutEdits, save_revision
from tests.e2e.fake_immich import FakeImmichServer
from tests.e2e.fake_library import LIBRARY
from tests.features.cli_harness import OutboundTrap
from tests.integration.features.film_slice import (
    COLOURS,
    FilmSlice,
    click_track,
    colour_share,
    make_film,
    slice_library,
)

pytestmark = pytest.mark.fake_immich_only("films a fake Immich of its own")

# WHY: the seed draws which kind a film gets; a film of each is wanted, whatever the library is.
_ONLY = """
from immich_memories.analysis.dynamic import many_pictures
many_pictures.KINDS = ({kind!r},)
"""
_FILM = (
    "--memory-type", "year_in_review", "--year", LIBRARY[0].taken_at[:4],
    "--duration", "60", "--include-photos",
)  # fmt: skip

Film = Callable[..., FilmSlice]


@pytest.fixture(scope="module")
def film(
    tmp_path_factory: pytest.TempPathFactory,
    fake_immich: FakeImmichServer,
    outbound_trap: OutboundTrap,
) -> Iterator[Film]:
    made: dict[tuple[str, str], FilmSlice] = {}
    # The libraries stay up: a saved film asks for its pictures again.
    libraries = ExitStack()

    def of(kind: str, orientation: str) -> FilmSlice:
        if (kind, orientation) not in made:
            root = tmp_path_factory.mktemp(f"{kind}-{orientation}")
            server = libraries.enter_context(slice_library(root, fake_immich))
            made[kind, orientation] = make_film(
                root, server, *_FILM, "--orientation", orientation,
                effects=_ONLY.format(kind=kind), env=outbound_trap.env(),
            )  # fmt: skip
        return made[kind, orientation]

    with libraries:
        yield of


def _groups(made: FilmSlice) -> list[Unit]:
    groups = [unit for unit in made.plan.units if unit.kind == "group"]
    assert groups, made.result.explain()
    return groups


def _full_screen(unit: Unit) -> dict[str, str]:
    """The photos of the film the group opens on and ends on."""
    return {row.options[SHOWN]: row.asset_id for row in unit.pictures if SHOWN in row.options}


def _frame(made: FilmSlice, second: float) -> np.ndarray:
    """One frame of the finished film, fine enough for the smallest picture of a full wall."""
    side = 96
    command = ["ffmpeg", "-v", "error", "-ss", f"{second:.3f}", "-i", str(made.film)]
    command += ["-frames:v", "1", "-vf", f"scale={side}:{side}:flags=area"]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    pixels = subprocess.run(command, capture_output=True, check=True).stdout
    return np.frombuffer(pixels, np.uint8).reshape(side, side, 3).astype(np.int16)


def _length(made: FilmSlice) -> float:
    command = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]
    return float(subprocess.run([*command, str(made.film)], capture_output=True).stdout)


def _shown(made: FilmSlice, unit: Unit, second: float) -> set[str]:
    """The pictures of a group that cover some of the film's frame at this second."""
    frame = _frame(made, second)
    return {row.asset_id for row in unit.pictures if colour_share(frame, row.asset_id) >= 0.02}


def _span(made: FilmSlice, unit: Unit) -> tuple[float, float]:
    """The seconds of the film a group plays from and to; fails when it isn't in the film."""
    starts = made.starts_at(unit)
    drawing = json.loads((made.drawings / f"{unit.key}.json").read_text())
    return starts, starts + drawing["seconds"]


def _assert_plays(made: FilmSlice, unit: Unit) -> None:
    """The finished film shows the group: its photo alone, all of them together, its photo alone."""
    starts, ends = _span(made, unit)
    beat = (ends - starts) / unit.beats
    # What a picture's `enters` counts in, once the film gave the group its own length.
    squeezed = beat * unit.beats / unit.needs[0].comfortable
    settled = starts + (max(row.enters for row in unit.pictures) + 1.5) * squeezed
    leaves = ends if unit.leaves is None else starts + unit.leaves * squeezed
    everyone = {row.asset_id for row in unit.pictures}
    assert _shown(made, unit, (settled + leaves) / 2) == everyone
    alone = _full_screen(unit)
    if OPENS in alone:
        assert _shown(made, unit, starts + 2 * beat) == {alone[OPENS]}
    if CLOSES in alone:
        assert _shown(made, unit, ends - 1.5 * beat) == {alone[CLOSES]}


@pytest.mark.feature("photos.groups")
@pytest.mark.parametrize(("kind", "orientation"), [("wall", "portrait"), ("mosaic", "landscape")])
def test_a_film_shows_groups_around_its_own_photos(film: Film, kind: str, orientation: str):
    made = film(kind, orientation)

    for unit in _groups(made):
        assert unit.effect == kind
        assert len(unit.extra) >= 4
        _assert_plays(made, unit)


def _seen(made: FilmSlice, asset_id: str, start: float, end: float) -> bool:
    """Whether the film shows this still between two of its seconds."""
    return any(
        colour_share(_frame(made, second), asset_id) >= 0.05
        for second in np.arange(max(0.0, start), end, 0.5)
    )


@pytest.mark.feature("photos.groups")
@pytest.mark.parametrize(("kind", "orientation"), [("wall", "portrait"), ("mosaic", "landscape")])
def test_a_group_plays_between_the_shots_its_photos_stood_between(
    film: Film, kind: str, orientation: str
):
    made = film(kind, orientation)
    shots = [row["asset_id"] for row in made.cut["carriers"]]
    for unit in _groups(made):
        at = [shots.index(key) for key in unit.chosen]
        starts, ends = _span(made, unit)
        # The nearest stills around it: a video keeps its own pictures and can't be recognised.
        before = [key for key in shots[: min(at)] if key in COLOURS][-1:]
        after = [key for key in shots[max(at) + 1 :] if key in COLOURS][:1]
        assert before or after
        for key in before:
            assert _seen(made, key, starts - 15, starts + 1), key
        for key in after:
            assert _seen(made, key, ends - 1, ends + 15), key


@pytest.mark.feature("photos.groups")
def test_pairs_and_videos_play_on_in_a_film_with_groups(film: Film):
    pairs, videos = film("wall", "portrait"), film("mosaic", "landscape")

    shared = {tuple(row["slot"]) for row in pairs.cut["carriers"] if len(row["slot"] or ()) > 1}
    assert shared
    looks = [_frame(pairs, second) for second in np.arange(0, _length(pairs), 0.5)]
    for slot in shared:
        assert any(all(colour_share(look, key) > 0.3 for key in slot) for look in looks), slot

    rows = videos.cut["carriers"]
    [after] = [
        rows[at + 1]
        for unit in _groups(videos)
        for at, row in enumerate(rows[:-1])
        if row["asset_id"] == unit.chosen[-1] and rows[at + 1]["kind"] == "video"
    ][:1]
    _, ends = _span(videos, _groups(videos)[0])
    playing = _frame(videos, ends + after["seconds"] / 2)
    assert not any(colour_share(playing, key) > 0.1 for key in COLOURS)


@pytest.mark.feature("photos.groups")
def test_a_group_opens_on_the_photo_after_a_trips_card(
    tmp_path, fake_immich: FakeImmichServer, outbound_trap: OutboundTrap
):
    trip = ("--memory-type", "trip", "--year", LIBRARY[0].taken_at[:4], "--trip-index", "1")
    with slice_library(tmp_path, fake_immich) as server:
        made = make_film(
            tmp_path, server, *trip, "--duration", "90", "--include-photos",
            "--orientation", "portrait",
            effects=_ONLY.format(kind="wall"), env=outbound_trap.env(),
        )  # fmt: skip

    for unit in _groups(made):
        assert len({row.asset_id for row in unit.pictures}) == len(unit.pictures)
        _assert_plays(made, unit)
    # The card is grey, unlike any photo here: it plays right before the group opens.
    first = min(map(made.starts_at, _groups(made)))
    card = _frame(made, first - 1.0)
    assert np.ptp(card, axis=2).mean() < 12
    assert not any(colour_share(card, key) > 0.3 for key in COLOURS)


@pytest.mark.feature("photos.groups")
def test_the_pictures_of_a_group_come_in_on_the_beat_of_the_song(
    tmp_path, fake_immich: FakeImmichServer, outbound_trap: OutboundTrap
):
    song = tmp_path / "song.wav"
    clicks = click_track(song, bpm=96, seconds=150)
    with slice_library(tmp_path, fake_immich) as server:
        made = make_film(
            tmp_path, server, *_FILM, "--orientation", "portrait",
            effects=_ONLY.format(kind="mosaic"), music=song, env=outbound_trap.env(),
        )  # fmt: skip

    for unit in _groups(made):
        _assert_plays(made, unit)
        # The first picture may open the group during its join; the others come in later.
        come = [at for at in made.enters_at(unit) if at > made.starts_at(unit) + 0.5]
        assert len(set(come)) > 1
        off = [min(abs(at - click) for click in clicks) for at in come]
        assert max(off) < 0.09, (come, off)


@pytest.mark.feature("photos.groups")
def test_a_saved_film_shows_its_groups_again(film: Film):
    made = film("mosaic", "landscape")

    again = made.again()

    for unit in _groups(made):
        _assert_plays(again, unit)


def _beside(made: FilmSlice, unit: Unit) -> dict[str, dict]:
    """The shots of the cut right before and right after a group."""
    rows = made.cut["carriers"]
    at = [n for n, row in enumerate(rows) if row["asset_id"] in unit.chosen]
    near = {"before": min(at) - 1, "after": max(at) + 1}
    return {side: rows[n] for side, n in near.items() if 0 <= n < len(rows)}


def _edited(made: FilmSlice, swaps: dict[str, str]) -> FilmSlice:
    """The saved film rendered again with these shots replaced, as its owner does."""
    revision = save_revision(Path(made.cut["__attempt_dir__"]), CutEdits(swaps=swaps))
    return replace(made, sound=(*made.sound, "--revision", str(revision.number))).again()


def _replaceable(made: FilmSlice, rows: Iterable[dict]) -> Iterator[tuple[str, str]]:
    """Photos of the film alone on their screen, each with another still of its moment."""
    for row in rows:
        if row["kind"] == "still" and len(row.get("slot") or [0]) == 1:
            others = [key for key in row["moment_alternatives"] or () if key in COLOURS]
            yield from [(row["asset_id"], other) for other in others[:1]]


@pytest.mark.feature("photos.groups")
def test_a_replaced_shot_beside_a_group_leaves_the_group_in_the_film(film: Film):
    made = film("wall", "portrait")
    unit, (old, new) = next(
        (unit, pair)
        for unit in _groups(made)
        for pair in _replaceable(made, _beside(made, unit).values())
        if pair[1] not in unit.extra
    )

    edited = _edited(made, {old: new})

    _assert_plays(edited, unit)
    alone = _full_screen(unit)
    if _beside(made, unit).get("before", {}).get("asset_id") == old:
        assert len(edited.around_cut(new, alone.get(OPENS) or unit.chosen[0]))
    else:
        assert len(edited.around_cut(alone.get(CLOSES) or unit.chosen[-1], new))


@pytest.mark.feature("photos.groups")
def test_a_group_whose_own_photo_was_replaced_gives_way_to_plain_shots(film: Film):
    made = film("wall", "portrait")
    rows = {row["asset_id"]: row for row in made.cut["carriers"]}
    unit, (old, new) = next(
        (unit, pair)
        for unit in _groups(made)
        for pair in _replaceable(made, [rows[key] for key in unit.chosen])
    )

    edited = _edited(made, {old: new})

    assert not replace(edited, drawings=made.drawings).shows(unit)
    for other in _groups(made):
        if other != unit:
            _assert_plays(edited, other)


# WHY: this version has no heavy effect; calling one so shows what each tier does with it. The GPU
# tier's caption service isn't there in a test, so its pictures are prepared as on Basic.
_HEAVY = """
from immich_memories.analysis.dynamic import cost
from immich_memories.config.tiers import TIERS
cost.COSTS = {"wall": cost.Cost.CHEAP, "mosaic": cost.Cost.HEAVY}
TIERS["gpu"] = TIERS["basic"]
"""


@pytest.mark.feature("photos.groups")
@pytest.mark.parametrize(("tier", "shown"), [("basic", set()), ("gpu", {"mosaic"})])
def test_the_chosen_tier_decides_whether_a_heavy_effect_is_in_the_film(
    tmp_path, fake_immich: FakeImmichServer, outbound_trap: OutboundTrap, tier, shown
):
    env = outbound_trap.env() | {"IMMICH_MEMORIES_TIER": tier, "IMMICH_FORCE_CPU": "1"}
    with slice_library(tmp_path, fake_immich) as server:
        made = make_film(
            tmp_path, server, *_FILM, "--orientation", "landscape",
            effects=_HEAVY + _ONLY.format(kind="mosaic"), env=env,
        )  # fmt: skip

    groups = [unit for unit in made.plan.units if unit.kind == "group"]
    assert {unit.effect for unit in groups} == shown
    for unit in groups:
        _assert_plays(made, unit)


@pytest.mark.feature("photos.groups")
def test_with_effects_off_every_shot_plays_on_its_own(film: Film):
    made = film("wall", "portrait")
    config = yaml.safe_load(made.home.config_path.read_text())
    made.home.write_config({**config, "effects": {"enabled": False}})
    try:
        plain = made.again()
    finally:
        made.home.write_config(config)

    # Looked for as the first film drew them: this one drew none.
    plain = replace(plain, drawings=made.drawings)
    assert not any(plain.shows(unit) for unit in _groups(made))
