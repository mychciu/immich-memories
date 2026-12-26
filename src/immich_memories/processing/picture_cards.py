"""Month, year and place cards over the blur of the pictures on either side of them.

The divider planner asks for its cards before the film's order is settled, and a card's
background is the two shots it stands between. So the cards are put down as blanks holding
their words (`PictureCards`), the planner places them, and each one is drawn where it stands.

A card over a satellite map isn't one of these: the map is what it shows.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from immich_memories.processing.soft_focus import blurred, frame_planes, small_size
from immich_memories.processing.title_background_renderer import decoding_in_software_on_failure
from immich_memories.processing.title_divider_planner import CardProgress
from immich_memories.progress_text import Stage
from immich_memories.titles.generator import CardWords, GeneratedScreen

if TYPE_CHECKING:
    from immich_memories.processing.assembly_config import AssemblyClip
    from immich_memories.processing.title_background_renderer import TitleBackgroundRenderer
    from immich_memories.titles.generator import TitleScreenGenerator

__all__ = ["Backdrops", "PictureCards"]

logger = logging.getLogger(__name__)

_STAGES = {
    "month_divider": Stage.RENDER_MONTH_CARD,
    "year_divider": Stage.RENDER_YEAR_CARD,
    "location_card": Stage.RENDER_LOCATION_CARD,
}
# How much darker a picture gets behind words, so white reads on a light sky.
_DARKER = 0.26
# Read back this far for a shot's last picture.
_LAST_PICTURE_SECONDS = 0.5


class Backdrops:
    """The blur a shot leaves or comes in on, as the background of a card beside it."""

    def __init__(
        self,
        renderer: TitleBackgroundRenderer,
        canvas: tuple[int, int, int, str | None],
    ) -> None:
        self._renderer = renderer
        self._canvas = canvas

    def beside(self, clip: AssemblyClip, *, last: bool) -> np.ndarray | None:
        """The clip's last or first picture as float RGB in the film's transfer, or None."""
        from immich_memories.processing.assembly_engine import create_assembly_context

        settings, prober = self._renderer.settings, self._renderer.prober
        width, height, _, _ = self._canvas
        try:
            context = create_assembly_context(
                settings, prober, [clip], width, height, announce_mixed_hdr=False
            )
            small = decoding_in_software_on_failure(
                context, lambda attempt: self._picture(clip, last, attempt)
            )
        except Exception:  # WHY: a card is drawn over the other shot, or plainly
            logger.debug("A picture beside a card could not be read", exc_info=True)
            return None
        if small is None:
            return None
        large = cv2.resize(blurred(small), (width, height), interpolation=cv2.INTER_CUBIC)
        return np.clip(large * (1.0 - _DARKER), 0.0, 1.0)

    def _picture(self, clip: AssemblyClip, last: bool, context) -> np.ndarray | None:
        from immich_memories.processing.streaming_frame_decoder import make_decoder

        settings = self._renderer.settings
        width, height, fps, hdr_type = self._canvas
        start = 0.0
        if last:
            start = max(0.0, self._renderer.decoded_seconds(clip) - _LAST_PICTURE_SECONDS)
        wanted = max(1, int((clip.duration - start) * fps)) if last else 1
        decoder = make_decoder(
            clip,
            0,
            width,
            height,
            fps,
            context,
            privacy_mode=settings.privacy_mode,
            scale_mode=settings.scale_mode or "blur",
            hdr_type=hdr_type,
            from_seconds=start,
        )
        small = None
        # WHY only these: a segment can hold footage past the window the film plays.
        for index, frame in enumerate(decoder):
            if index >= wanted:
                break
            small = _small_rgb(frame, width, height)
        return small


def _small_rgb(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """A decoded frame as a small float RGB picture, 0 to 1, its transfer untouched."""
    planes = [
        cv2.resize(plane, small_size(width, height), interpolation=cv2.INTER_AREA)
        for plane in frame_planes(frame, width, height)
    ]
    if len(planes) == 1:
        return planes[0].astype(np.float32) / 255.0
    # An HDR film's frames: ten bits, limited range, BT.2020.
    luma = (planes[0].astype(np.float32) - 64) / 876
    blue, red = ((plane.astype(np.float32) - 512) / 896 for plane in planes[1:])
    rgb = (luma + 1.4746 * red, luma - 0.16455 * blue - 0.57135 * red, luma + 1.8814 * blue)
    return np.clip(np.stack(rgb, axis=-1), 0.0, 1.0)


class PictureCards:
    """The planner's card generator for a film whose cards lie over its own pictures."""

    def __init__(self, generator: TitleScreenGenerator, backdrops: Backdrops) -> None:
        self._generator = generator
        self._backdrops = backdrops
        self._blanks: dict[Path, CardWords] = {}
        # What draws a blank plainly, when neither picture beside it can be read.
        self._plainly: dict[Path, Callable[[], GeneratedScreen]] = {}
        # Map moves draw at once, over their map.
        self.generate_location_move_screen = generator.generate_location_move_screen

    def _blank(self, words: CardWords, plainly: Callable[[], GeneratedScreen]) -> GeneratedScreen:
        blank = Path(f"{len(self._blanks)}-{words.stem}.blank")
        self._blanks[blank], self._plainly[blank] = words, plainly
        return GeneratedScreen(
            blank, self._generator.config.month_divider_duration, words.screen_type
        )

    def generate_month_divider(
        self, month: int, year: int | None = None, is_birthday_month: bool = False
    ) -> GeneratedScreen:
        return self._blank(
            self._generator.month_words(month, year, is_birthday_month),
            lambda: self._generator.generate_month_divider(month, year, is_birthday_month),
        )

    def generate_year_divider(self, year: int) -> GeneratedScreen:
        return self._blank(
            self._generator.year_words(year), lambda: self._generator.generate_year_divider(year)
        )

    def generate_location_card_screen(
        self, location_name: str, lat: float | None = None, lon: float | None = None
    ) -> GeneratedScreen:
        def plainly() -> GeneratedScreen:
            return self._generator.generate_location_card_screen(location_name, lat=lat, lon=lon)

        if lat is not None and lon is not None:
            return plainly()
        return self._blank(self._generator.location_words(location_name), plainly)

    def drawn(
        self,
        sequence: list[AssemblyClip],
        progress: Callable[[float, str], None] | None = None,
    ) -> list[AssemblyClip]:
        """The planned sequence with every blank drawn between the shots it stands between."""
        drawn = sequence.copy()
        places = [index for index, clip in enumerate(sequence) if clip.path in self._blanks]
        if not places:
            return drawn
        kind = self._blanks[sequence[places[0]].path].screen_type
        steps = CardProgress(progress, _STAGES[kind], len(places))
        for number, index in enumerate(places):
            steps.card(number)
            clip = sequence[index]
            before = _shot_beside(sequence, index, -1)
            after = _shot_beside(sequence, index, 1)
            drawn[index] = replace(clip, path=self._draw(clip.path, index, before, after))
        return drawn

    def _draw(
        self,
        blank: Path,
        index: int,
        before: AssemblyClip | None,
        after: AssemblyClip | None,
    ) -> Path:
        pictures = [
            picture
            for picture in (
                None if before is None else self._backdrops.beside(before, last=True),
                None if after is None else self._backdrops.beside(after, last=False),
            )
            if picture is not None
        ]
        if pictures:
            words = self._blanks[blank]
            try:
                return self._generator.generate_picture_card(
                    replace(words, stem=f"{words.stem}_{index}"), pictures
                ).path
            except (OSError, RuntimeError, ValueError):
                logger.debug("A card could not be drawn over its pictures", exc_info=True)
        logger.warning("A card could not be drawn over the pictures beside it; it is drawn plainly")
        return self._plainly[blank]().path


def _shot_beside(sequence: list[AssemblyClip], index: int, step: int) -> AssemblyClip | None:
    beside = index + step
    if not 0 <= beside < len(sequence) or sequence[beside].is_title_screen:
        return None
    return sequence[beside]
