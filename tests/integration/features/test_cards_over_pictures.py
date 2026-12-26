"""Cards over the film's own pictures, read in the frames of films `generate` made whole.

The production editor cuts a year and a trip of the fixture library, the render draws them, and
the film files are decoded. No check looks inside the run, so a step that loses the look on the
way fails here: white or black before, in or after a card, a card that isn't over the shots
beside it, two faces in one frame, a re-render that differs.

The same cut with effects off is the measure. It dips to white around each card at the very
instants the film with effects goes through a blur, which says where the cards are.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.e2e.fake_immich import FakeImmichServer
from tests.e2e.fake_library import ALL_PICTURES, LIBRARY, Picture, _utc
from tests.features.cli_harness import OutboundTrap, UserHome, film_facts, films_under
from tests.integration.features.cuts import story_of
from tests.integration.features.real_editor import EditedFilm, generate, home_on

pytestmark = pytest.mark.fake_immich_only("films a fake Immich of its own")

_YEAR = LIBRARY[0].taken_at[:4]
_RENDER = ("--include-photos", "--no-music", "--quiet")

# What the months before the library's own hold: a clip right after a month card, two tall photos
# of one hour (a shared screen) right before the next one, a face after a face, and places.
_MONTHS = {
    2: ("forest-0706-sonian-2", "home-0702-kit-stuffie"),
    3: ("north-clip-0723-4", "birthday-cupcakes-1", "home-0703-duden-07", "home-0703-duden-00"),
    4: ("trip-0712-bike-harbour", "home-0710-sofa"),
    5: ("north-0728-0825", "north-0725-0556"),
}  # fmt: skip
_ONE_HOUR = {"home-0703-duden-07": "18:05", "home-0703-duden-00": "18:25"}


def _in_month(stem: str, month: int, number: int) -> Picture:
    base = next(p for p in ALL_PICTURES if p.asset_id == stem)
    name = f"month-{month}-{number}"
    day, clock = (20, _ONE_HOUR[stem]) if stem in _ONE_HOUR else (10 + number, "11:20")
    return replace(
        base,
        asset_id=name,
        filename=f"{name}{Path(base.filename).suffix}",
        taken_at=_utc(f"{_YEAR}-{month:02d}-{day}T{clock}:00"),
        scene=f"{month}-{day}",
        source_id=stem,
        is_favorite=True,
        story_key=None,
        drop_reason=None,
    )


_EARLIER = tuple(
    _in_month(stem, month, number)
    for month, stems in _MONTHS.items()
    for number, stem in enumerate(stems)
)


@dataclass(frozen=True)
class Seen:
    """A film's frames, small and in grey."""

    frames: np.ndarray
    fps: float

    @classmethod
    def of(cls, film: Path) -> Seen:
        facts = film_facts(film)
        width, height = (160, 90) if facts.width > facts.height else (90, 160)
        raw = subprocess.run(  # noqa: S603 -- fixed ffmpeg argv
            [
                "ffmpeg", "-v", "error", "-i", str(film), "-map", "0:v",
                "-vf", f"scale={width}:{height}:flags=area,format=gray",
                "-f", "rawvideo", "-",
            ],
            capture_output=True, check=True,
        ).stdout  # fmt: skip
        return cls(np.frombuffer(raw, np.uint8).reshape(-1, height, width), facts.fps)

    def empty(self) -> list[tuple[int, int]]:
        """The stretches of frames that are all white or all black, as [first, last].

        A shared screen opens on a wash of its photos' colours, which is neither.
        """
        light = self.frames.mean((1, 2))
        flat = np.flatnonzero((self.frames.std((1, 2)) < 6) & ((light > 225) | (light < 25)))
        runs = np.split(flat, np.flatnonzero(np.diff(flat) > 1) + 1)
        return [(int(run[0]), int(run[-1])) for run in runs if len(run)]

    def detail(self, frame: int) -> float:
        """How sharp a frame is: the mean step between neighbouring pixels."""
        return float(np.abs(np.diff(self.frames[frame].astype(int), axis=1)).mean())

    def is_a_picture(self, frame: int) -> bool:
        """Colours of a scene, not a white, black or washed-out frame."""
        return bool(self.frames[frame].std() > 8 and 25 < self.frames[frame].mean() < 230)


def _soft(frame: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(frame.astype(np.float32), (0, 0), 8)


def _alike(first: np.ndarray, second: np.ndarray) -> float:
    """How far two frames show the same scene once both are out of focus (1 is the same)."""
    return float(np.corrcoef(_soft(first).ravel(), _soft(second).ravel())[0, 1])


def _rendered_again(home: UserHome, run_id: str, *args: str, **env: str) -> Path:
    before = set(films_under(home.videos))
    result = home.run("runs", "render", run_id, "--no-music", *args, env=env)
    assert result.returncode == 0, result.explain()
    [film] = [film for film in films_under(home.videos) if film not in before]
    return film


@pytest.fixture(scope="module")
def home(tmp_path_factory, fake_immich: FakeImmichServer, outbound_trap: OutboundTrap):
    root = tmp_path_factory.mktemp("cards")
    server = FakeImmichServer.start(root / "immich", media_of=fake_immich, held=_EARLIER)
    yield home_on(root / "home", server, outbound_trap.env())
    server.close()


@pytest.fixture(scope="module")
def year(home: UserHome) -> EditedFilm:
    return generate(
        home, "--memory-type", "year_in_review", "--year", _YEAR, "--duration", "60", *_RENDER
    )


@pytest.fixture(scope="module")
def film(year: EditedFilm) -> Seen:
    return Seen.of(year.film)


@pytest.fixture(scope="module")
def plain(home: UserHome, year: EditedFilm) -> Seen:
    """The same cut with effects off: today's film, white around its cards."""
    return Seen.of(_rendered_again(home, year.run_id, IMMICH_MEMORIES_EFFECTS__ENABLED="false"))


def _cards(plain: Seen) -> list[tuple[int, int]]:
    """Each card, from the white before it to the white after it."""
    inside = [run for run in plain.empty() if run[0] > 0 and run[1] < len(plain.frames) - 25]
    assert len(inside) % 2 == 0, inside
    return [(a[1], b[0]) for a, b in zip(inside[::2], inside[1::2], strict=True)]


def _assert_over_their_pictures(film: Seen, cards: list[tuple[int, int]]) -> None:
    second = round(film.fps)
    for first, last in cards:
        assert all(film.is_a_picture(i) for i in range(first - second, last + second)), first
        # It opens on the shot before it and leaves on the shot after it, both out of focus. The
        # frame before is the one the join starts on: a shared screen's photos have left by then.
        before, after = film.frames[first - round(0.55 * second)], film.frames[last + second]
        opens, closes = film.frames[first + 2], film.frames[last - 2]
        assert _alike(opens, before) > 0.85 and _alike(closes, after) > 0.85, first
        assert _alike(opens, closes) < max(_alike(opens, before), _alike(closes, after)), first
        assert film.detail(first + 2) < 0.7 * film.detail(first - 2 * second), first
        # Its words are there: the middle holds something brighter than its own blur.
        read = film.frames[first + int((last - first) * 0.45)].astype(np.float32)
        height, width = read.shape
        words = (read - _soft(read))[height // 3 : 2 * height // 3, width // 5 : 4 * width // 5]
        assert words.max() > 40, first


@pytest.mark.feature("titles.over-pictures")
def test_month_cards_lie_over_the_pictures_beside_them(year: EditedFilm, film: Seen, plain: Seen):
    assert len(film.frames) == len(plain.frames), "the look must not move the film's timing"
    cards = _cards(plain)

    assert len(cards) == len(_MONTHS)  # one for each month after the first
    screens = {len(row.get("slot") or ()) for row in year.carriers}
    assert 2 in screens, "the cut has no shared screen beside a card"
    _assert_over_their_pictures(film, cards)


def test_no_frame_of_the_film_is_white_or_black(film: Seen, plain: Seen):
    assert plain.empty(), "the film without effects has white frames, or this finds none"
    assert film.empty() == []


def test_the_title_comes_into_focus_and_the_ending_goes_out_of_it(film: Seen):
    second = round(film.fps)
    assert all(film.is_a_picture(i) for i in range(3 * second))
    assert film.detail(second) < 0.8 * film.detail(4 * second)

    last = len(film.frames) - 1
    assert all(film.is_a_picture(i) for i in range(last - 3 * second, last + 1))
    assert film.detail(last) < 0.6 * film.detail(last - 3 * second)
    assert abs(film.frames[last].mean() - film.frames[last - 3 * second].mean()) < 12


@pytest.mark.feature("titles.over-pictures")
def test_a_face_never_mixes_with_the_next_one(
    home: UserHome, year: EditedFilm, film: Seen, plain: Seen
):
    served = {picture.asset_id: picture for picture in (*ALL_PICTURES, *_EARLIER)}
    kept = [served[row["asset_id"]] for row in year.carriers]
    faces = [
        after
        for after in range(1, len(kept))
        if kept[after].people and kept[after - 1].people
        if kept[after].taken_at[:7] == kept[after - 1].taken_at[:7]
    ]
    assert faces, [picture.asset_id for picture in kept]
    join = round(story_of(home, year.run_id)[faces[0]].at * film.fps)

    def largest_step(seen: Seen) -> float:
        window = seen.frames[join - round(seen.fps) : join + 2 * round(seen.fps)].astype(int)
        whole = np.abs(window[-1] - window[0]).mean()
        return float(np.abs(np.diff(window, axis=0)).mean((1, 2)).max() / whole)

    assert largest_step(plain) < 0.3, "without effects the two faces fade into each other"
    assert largest_step(film) > 0.6


def _same_film(first: np.ndarray, second: np.ndarray) -> bool:
    """Whether two films show the same frames, but for a few pixels nobody could tell apart.

    Why they aren't the same to the last bit was not found: on CI's Linux runners the same code
    gave identical films in one run and a pixel one grey level off in the next. Other machines
    never showed it.
    """
    if first.shape != second.shape:
        return False
    apart = np.abs(first.astype(int) - second)
    print(f"re-render: at most {apart.max()} levels, {(apart > 0).mean():.2%} of the pixels")
    return bool(apart.max() <= 3 and (apart > 0).mean() <= 0.01)


def test_a_re_render_of_the_cut_draws_the_same_cards(home: UserHome, year: EditedFilm, film: Seen):
    again = Seen.of(_rendered_again(home, year.run_id))

    assert _same_film(again.frames, film.frames)
    # The same check sees a card a little softer, and a film one frame late.
    softer = np.stack([cv2.GaussianBlur(frame, (0, 0), 0.6) for frame in film.frames])
    assert not _same_film(softer, film.frames)
    assert not _same_film(film.frames[1:], film.frames[:-1])


def test_a_tall_re_render_on_the_cpu_goes_through_no_colour(home: UserHome, year: EditedFilm):
    """Where the CPU draws the title it is a still: the first picture still comes into focus."""
    tall = Seen.of(
        _rendered_again(home, year.run_id, "--orientation", "portrait", IMMICH_FORCE_CPU="1")
    )

    assert tall.frames.shape[1] > tall.frames.shape[2]
    assert tall.empty() == []
    opening = [tall.detail(i) for i in range(4 * round(tall.fps))]
    assert np.diff(opening).max() < 0.35 * (max(opening) - min(opening)), "the picture jumps"


@pytest.mark.feature("titles.over-pictures")
def test_place_cards_of_a_trip_lie_over_its_pictures(home: UserHome):
    trip = generate(
        home, "--memory-type", "trip", "--year", _YEAR, "--near-date", f"{_YEAR}-07-20",
        "--duration", "45", *_RENDER,
    )  # fmt: skip
    seen = Seen.of(trip.film)
    plain = Seen.of(_rendered_again(home, trip.run_id, IMMICH_MEMORIES_EFFECTS__ENABLED="false"))

    cards = _cards(plain)
    assert cards
    assert seen.empty() == []
    _assert_over_their_pictures(seen, cards)
