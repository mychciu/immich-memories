"""Cards are planned first and drawn once the shots beside them are known."""

from __future__ import annotations

from pathlib import Path

import pytest

from immich_memories.processing.assembly_config import AssemblyClip, TitleScreenSettings
from immich_memories.processing.picture_cards import PictureCards
from immich_memories.processing.title_divider_planner import TitleDividerPlanner
from immich_memories.titles.generator import (
    GeneratedScreen,
    TitleScreenConfig,
    TitleScreenGenerator,
)


class _Generator(TitleScreenGenerator):
    """Says what it would draw instead of drawing it."""

    breaks = False

    def generate_picture_card(self, words, pictures):
        if self.breaks:
            raise RuntimeError("no encoder")
        return GeneratedScreen(Path(f"{words.title} over {'+'.join(pictures)}"), 2.0, "card")

    def generate_month_divider(self, month, year=None, is_birthday_month=False):
        return GeneratedScreen(Path(f"plain {month}"), 2.0, "month_divider")


class _Backdrops:
    """Every shot's picture is its name and end; an unreadable one has none."""

    def __init__(self, *unreadable: str) -> None:
        self.unreadable = unreadable

    def beside(self, clip, *, last):
        return (
            None if clip.asset_id in self.unreadable else f"{clip.asset_id}{'>' if last else '<'}"
        )


def _film(tmp_path, backdrops, months=(1, 3, 6), progress=None, breaks=False):
    generator = _Generator(TitleScreenConfig(locale="en"), output_dir=tmp_path)
    generator.breaks = breaks
    cards = PictureCards(generator, backdrops)
    clips = [
        AssemblyClip(Path(f"{m}.mp4"), 3.0, date=f"2024-{m:02d}-05", asset_id=f"shot{m}")
        for m in months
    ]
    planner = TitleDividerPlanner(cards, TitleScreenSettings(divider_mode="month"))
    planned = planner.select_divider_strategy(clips, None, False)
    return [str(clip.path) for clip in cards.drawn(planned, progress)]


def test_a_card_is_drawn_over_the_shot_before_it_and_the_shot_after_it(tmp_path):
    assert _film(tmp_path, _Backdrops()) == [
        "1.mp4",
        "March 2024 over shot1>+shot3<",
        "3.mp4",
        "June 2024 over shot3>+shot6<",
        "6.mp4",
    ]


def test_a_shot_that_cannot_be_read_leaves_the_card_to_the_other_one(tmp_path):
    assert _film(tmp_path, _Backdrops("shot1"))[1] == "March 2024 over shot3<"


@pytest.mark.parametrize("breaks", [False, True])
def test_a_card_that_cannot_be_drawn_over_pictures_is_drawn_plainly(tmp_path, caplog, breaks):
    unreadable = () if breaks else ("shot1", "shot3")
    assert _film(tmp_path, _Backdrops(*unreadable), breaks=breaks)[1] == "plain 3"
    assert "drawn plainly" in caplog.text


def test_every_card_says_when_it_is_drawn(tmp_path):
    said = []
    _film(tmp_path, _Backdrops(), progress=lambda share, message: said.append((share, message)))
    assert [share for share, _ in said] == [0.0, 0.5]
    assert len({message for _, message in said}) == 2
