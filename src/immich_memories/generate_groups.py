"""Draws the plan's groups: a wall or a mosaic of pictures around one or two of the film's photos.

The photos of the film are shown full screen, as they would be alone: the group opens on one,
or ends on one, or both. The other pictures are the extra ones the film's checks let through.
Every picture is converted to the film's colour once and shrunk to the size it is shown at, so
a group holds little more than its two full-screen photos in memory.

What can't be drawn raises: an extra picture that can't be read, is too small or whose faces fit
nowhere is named (`SourceMissing`), and the group comes back without it; anything else leaves
the film its plain shots.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import cv2
import numpy as np

from immich_memories.analysis.dynamic.many_pictures import CLOSES, OPENS, SHOWN
from immich_memories.analysis.facts.framing_target import PictureFaces, picture_faces
from immich_memories.generate_beat_redraws import slot_canvas, stills_at_film_rate
from immich_memories.photos.ken_burns_moves import film_subject, with_air
from immich_memories.photos.photo_looks import crop_window, prepared_box
from immich_memories.photos.photo_pipeline import (
    FilmStill,
    download_photo,
    encode_rgb_frames,
    film_still,
    source_photo_path,
)
from immich_memories.processing.encoding_plan import HdrTransfer
from immich_memories.processing.group_frames import GroupPainter, blurred_canvas, group_frames
from immich_memories.processing.group_layout import Crop, GroupLayout, LayoutPicture, lay_out
from immich_memories.processing.group_motion import GroupMoments, MainPicture, group_motion

if TYPE_CHECKING:
    from pathlib import Path

    from immich_memories.api.models import Asset
    from immich_memories.generate import GenerationParams
    from immich_memories.generate_dynamic import SourceMissing, Studio, UnitToDraw
    from immich_memories.processing.assembly_config import AssemblyClip

__all__ = ["draw_group"]

logger = logging.getLogger(__name__)

# Room kept around a face in a small picture, in shares of the face; less when that fits nowhere.
_AIRS = (0.25, 0.1)
# A picture is never shown at more than twice its own size.
_MOST_ENLARGED = 2.0
# A picture in its place is kept this much sharper than it is drawn.
_SPARE = 1.15


@dataclass(frozen=True, slots=True)
class _Loaded:
    """One picture of the group, in the film's colour."""

    asset_id: str
    still: FilmStill
    faces: PictureFaces

    @property
    def aspect(self) -> float:
        rows, columns = self.still.pixels.shape[:2]
        return columns / rows

    def to_place(self, air: float) -> LayoutPicture:
        return LayoutPicture(self.aspect, tuple(with_air(self.faces.faces, air)))


def draw_group(asked: UnitToDraw, clips: Sequence[AssemblyClip], studio: Studio) -> AssemblyClip:
    """The group as one clip, at the film's size, rate and colour."""
    from immich_memories.processing.ffmpeg_prober import FILM_WITHOUT_VIDEO_FPS

    unit, options = asked.unit, asked.unit.options
    canvas = slot_canvas(studio.params, studio.settings)
    params = stills_at_film_rate(studio.params, list(clips), studio.settings, None)
    fps = params.photo_fps or FILM_WITHOUT_VIDEO_FPS
    main = {picture.options.get(SHOWN): n for n, picture in enumerate(unit.pictures)}
    opens, closes = main.get(OPENS), main.get(CLOSES)
    # A photo of the film that was to be full screen and is lost takes the group with it.
    if {opens, closes} == {None} or options["mains"] != (opens is not None) + (closes is not None):
        raise ValueError("The group misses the photo it is built around")
    full = {n for n in (opens, closes) if n is not None}
    pictures = _Pictures(studio, params, canvas).load(asked, full)
    layout = _layout(asked, canvas, pictures, sorted(full))
    _check_sizes(asked, layout, pictures)

    mains = {n: _full_screen(n, pictures[n], canvas, params) for n in full}
    motion = group_motion(
        unit.effect or "",
        layout,
        GroupMoments(tuple(at or 0.0 for at in asked.enters), asked.leaves, asked.seconds),
        options["seed"],
        None if opens is None else mains[opens],
        None if closes is None else mains[closes],
    )
    painter = GroupPainter(
        canvas,
        [
            loaded.still.pixels if n in full else _shrunk(loaded, layout, n)
            for n, loaded in enumerate(pictures)
        ],
        {n: blurred_canvas(pictures[n].still.pixels, canvas) for n in full},
        motion.at(motion.stands[0]),
    )
    like = pictures[0].still
    del pictures
    frames = math.floor(asked.seconds * fps + 1e-6)
    output = studio.directory / f"{unit.key}_{unit.effect}.mp4"
    encode_rgb_frames(
        group_frames(painter, motion, fps, frames),
        output,
        like.plan,
        pix_fmt=like.pix_fmt,
        vf=like.vf,
        size=canvas,
        fps=fps,
        seconds=frames / fps,
        exact=True,
    )
    return replace(
        clips[0],
        path=output,
        duration=frames / fps,
        rotation_override=None,
        caption_shows=motion.alone,
        gain_map_hdr=any(clip.gain_map_hdr for clip in clips),
    )


class _Pictures:
    """Gets a group's pictures: the film's photos as it rendered them, the extra ones as vetted."""

    def __init__(self, studio: Studio, params: GenerationParams, canvas: tuple[int, int]) -> None:
        self._studio, self._params, self._canvas = studio, params, canvas
        self._photos = {clip.asset.id: clip.asset for clip in params.clips}

    def load(self, asked: UnitToDraw, full: set[int]) -> list[_Loaded]:
        """Every picture, or `SourceMissing` for the extra ones that can't be shown."""
        rows = asked.unit.pictures
        # A place gets about its share of the screen; a large one twice that, cut on a side.
        small = round(1.5 * math.sqrt(2 * self._canvas[0] * self._canvas[1] / len(rows)))
        found = [
            self._one(row.asset_id, row.role != "chosen", None if n in full else (small, small))
            for n, row in enumerate(rows)
        ]
        missing = [row.asset_id for row, one in zip(rows, found, strict=True) if one is None]
        if missing:
            raise _without(missing, "can't be read")
        loaded = [one for one in found if one is not None]
        if len({(one.still.pixels.dtype, one.still.vf) for one in loaded}) != 1:
            raise ValueError("The group's pictures are not in one colour")
        return loaded

    def _one(self, asset_id: str, extra: bool, box: tuple[int, int] | None) -> _Loaded | None:
        """The picture at the size of the box, or of the screen without one. None for an extra
        one that can't be read; one of the film's own raises."""
        from immich_memories.generate_photos import memory_subjects
        from immich_memories.processing.shot_faces import with_face_boxes

        try:
            asset, path = self._extra(asset_id) if extra else self._photo(asset_id)
            subjects = memory_subjects(self._params)
            faces = picture_faces(with_face_boxes(asset, self._params.client), subjects)
            box = box or prepared_box(
                _look(self._params), self._canvas, has_faces=bool(faces.faces)
            )
            still = self._still(path, box)
        except (KeyError, OSError, RuntimeError, ValueError):
            if not extra:
                raise
            return None
        if still is None and not extra:
            raise ValueError("A photo of the group can't be read")
        return None if still is None else _Loaded(asset_id, still, faces)

    def _photo(self, asset_id: str) -> tuple[Asset, Path]:
        asset = self._photos[asset_id]
        path = source_photo_path(asset, self._studio.directory.parent / "photos")
        if not path.is_file():
            if self._params.client is None:
                raise ValueError("A photo of the group is not at hand")
            path.parent.mkdir(parents=True, exist_ok=True)
            download_photo(self._params.client.download_asset, asset, path)
        return asset, path

    def _extra(self, asset_id: str) -> tuple[Asset, Path]:
        file = self._studio.pictures[asset_id]
        return file.asset, file.path

    def _still(self, path: Path, box: tuple[int, int]) -> FilmStill | None:
        from immich_memories.processing.hardware import (
            HWAccelCapabilities,
            detect_hardware_acceleration,
        )

        hardware = self._params.config.hardware
        return film_still(
            path,
            box,
            self._studio.directory,
            film_transfer=self._params.photo_transfer or HdrTransfer.NONE,
            encoding_config=self._params.config,
            capabilities=detect_hardware_acceleration(hardware.backend)
            if hardware.enabled
            else HWAccelCapabilities(),
            output_format=self._params.output_format,
        )


def _without(asset_ids: Sequence[str], why: str) -> SourceMissing:
    """The extra pictures the group has to do without, and why, said in the log without a name."""
    from immich_memories.generate_dynamic import SourceMissing

    logger.info("A group is drawn without %d of its pictures: each %s", len(asset_ids), why)
    return SourceMissing(*asset_ids)


def _look(params: GenerationParams) -> str:
    from immich_memories.config.models.render import normalize_scale_mode

    return normalize_scale_mode(params.scale_mode or params.config.defaults.scale_mode)


def _layout(
    asked: UnitToDraw, canvas: tuple[int, int], pictures: Sequence[_Loaded], main: Sequence[int]
) -> GroupLayout:
    """The group's layout; `SourceMissing` for an extra picture whose faces fit nowhere."""
    unit = asked.unit
    seed, lean = unit.options["seed"], unit.options.get("lean", 0.0)
    for air in _AIRS:
        rows = [picture.to_place(air) for picture in pictures]
        found = lay_out(unit.effect or "", canvas, rows, seed, lean, main)
        if found is not None:
            return found
    # Without which one is there a layout? The widest group of faces first.
    extras = [n for n, row in enumerate(unit.pictures) if row.role != "chosen"]
    extras.sort(key=lambda n: -_width_of_faces(rows[n]))
    for out in extras:
        kept = [row for n, row in enumerate(rows) if n != out]
        if lay_out(unit.effect or "", canvas, kept, seed, lean) is not None:
            raise _without([pictures[out].asset_id], "has faces that fit in no place")
    if extras:
        raise _without([pictures[extras[0]].asset_id], "has faces that fit in no place")
    raise ValueError("The group has no layout that keeps every face whole")


def _width_of_faces(row: LayoutPicture) -> float:
    if not row.faces:
        return 0.0
    return max(f.x2 for f in row.faces) - min(f.x1 for f in row.faces)


def _check_sizes(asked: UnitToDraw, layout: GroupLayout, pictures: Sequence[_Loaded]) -> None:
    small = [
        loaded.asset_id
        for loaded, cell, row in zip(pictures, layout.cells, asked.unit.pictures, strict=True)
        if row.role != "chosen"
        and cell.width / cell.crop.width > _MOST_ENLARGED * loaded.still.pixels.shape[1]
    ]
    if small:
        raise _without(small, "is too small for its place")


def _full_screen(
    index: int, loaded: _Loaded, canvas: tuple[int, int], params: GenerationParams
) -> MainPicture:
    """How the photo fills the screen: whole over its blur, or cut around its faces when the film
    crops its photos."""
    from immich_memories.generate_photos import memory_subjects

    rows, columns = loaded.still.pixels.shape[:2]
    film = film_subject(memory_subjects(params))
    window = crop_window(loaded.faces, film, (columns, rows), canvas, _look(params))
    if window is not None:
        middle = (window.left + window.width / 2, window.top + window.height / 2)
        return MainPicture(index, *canvas, Crop(*middle, window.width, window.height))
    scale = min(canvas[0] / columns, canvas[1] / rows)
    # A picture within a couple of pixels of the canvas fills it: no line of blur at its edge.
    size = [
        side if abs(own * scale - side) <= 2 else own * scale
        for own, side in ((columns, canvas[0]), (rows, canvas[1]))
    ]
    return MainPicture(index, size[0], size[1])


def _shrunk(loaded: _Loaded, layout: GroupLayout, index: int) -> np.ndarray:
    """The picture at about the size its place shows it."""
    pixels, cell = loaded.still.pixels, layout.cells[index]
    by = _SPARE * cell.width / cell.crop.width / pixels.shape[1]
    if by >= 1:
        return pixels
    return cv2.resize(pixels, None, fx=by, fy=by, interpolation=cv2.INTER_AREA)
