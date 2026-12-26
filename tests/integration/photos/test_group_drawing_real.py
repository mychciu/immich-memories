"""Walls and mosaics drawn from real pictures, in every shape and colour a film can have.

Run: make test-integration-photos
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps

from immich_memories.analysis.dynamic.many_pictures import CLOSES, OPENS, SHOWN
from immich_memories.analysis.dynamic.units import GROUP, Need, Picture, Unit
from immich_memories.api.models import AssetFace, AssetType
from immich_memories.config.loader import Config
from immich_memories.generate import GenerationParams
from immich_memories.generate_dynamic import SourceMissing, Studio, UnitToDraw
from immich_memories.generate_extra_pictures import PictureFile
from immich_memories.generate_groups import draw_group
from immich_memories.processing.assembly_config import (
    AssemblyClip,
    AssemblySettings,
    standalone_assembly_encoding_plan,
)
from immich_memories.processing.encoding_plan import HdrTransfer
from immich_memories.processing.group_layout import MOSAIC, WALL
from tests.conftest import HDR_SAMPLES, lfs_fixture, make_clip
from tests.integration.conftest import requires_ffmpeg

pytestmark = [pytest.mark.integration, requires_ffmpeg]

LIBRARY = Path(__file__).resolve().parents[2] / "e2e/fixtures/library"
CANVASES = {"portrait": (360, 640), "landscape": (640, 360), "square": (400, 400)}
SECONDS, FPS = 9.0, 20
NAMES = sorted(path.stem for path in LIBRARY.glob("*.jpg"))[4:60:6]


class Scene:
    """A group of the fixture library's pictures, ready to be drawn."""

    def __init__(self, tmp_path: Path, canvas=(360, 640), *, hdr=False, names=NAMES):
        self.names = list(names)
        self.photos = tmp_path / "photos"
        self.photos.mkdir(parents=True)
        self.assets = {}
        clips = []
        for name in names:
            source = LIBRARY / f"{name}.jpg"
            if not source.exists():
                source = lfs_fixture(HDR_SAMPLES / f"{name}.jpg")
            self.path(name).write_bytes(source.read_bytes())
            clip = make_clip(name, file_created_at=datetime(2024, 5, 1, tzinfo=UTC))
            clip.asset.type = AssetType.IMAGE
            clip.asset.original_file_name = "picture.jpg"
            self.assets[name] = clip.asset
            clips.append(clip)
        params = GenerationParams(
            clips=[clips[0], clips[-1]],
            output_path=tmp_path / "film.mp4",
            config=Config(hardware={"enabled": False}, output={"codec": "h265"}),
            photo_fps=FPS,
        )
        plan = standalone_assembly_encoding_plan()
        if hdr:
            plan = replace(plan, target_transfer=HdrTransfer.HLG)
        drawings = tmp_path / ".dynamic"
        drawings.mkdir()
        self.studio = Studio(
            params,
            AssemblySettings(encoding_plan=plan, target_resolution=canvas),
            drawings,
            {n: PictureFile(self.assets[n], self.path(n)) for n in names[1:-1]},
        )

    def path(self, name: str) -> Path:
        """Where the run keeps a source: under the picture's id and its own suffix."""
        return self.photos / f"{name}.jpg"

    def draw(self, kind=WALL, seed=7, lean=6.0) -> AssemblyClip:
        count = len(self.names)
        enters = (0.0, *(2.4 + 0.6 * (n * 3 // (count - 1)) for n in range(count - 1)))
        pictures = (
            Picture(self.names[0], options={SHOWN: OPENS}),
            *(Picture(n, "extra", taken_at="2024-05-01T12:00:00") for n in self.names[1:-1]),
            Picture(self.names[-1], options={SHOWN: CLOSES}),
        )
        options = {"seed": seed, "mains": 2} | ({"lean": lean} if kind == MOSAIC else {})
        unit = Unit(GROUP, pictures, kind, needs=(Need(count, 12, 15),), options=options)
        clips = [
            AssemblyClip(self.path(name), 4.0, asset_id=name, is_photo=True)
            for name in (self.names[0], self.names[-1])
        ]
        return draw_group(UnitToDraw(unit, SECONDS, enters, 6.3), clips, self.studio)


def _frames(clip: AssemblyClip, canvas) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(clip.path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, canvas[1], canvas[0], 3)


def _stream(path: Path) -> tuple[str, str]:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_streams", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    stream = json.loads(probe.stdout)["streams"][0]
    return stream["color_transfer"], stream["pix_fmt"]


def _whole(name: str, canvas) -> tuple[np.ndarray, tuple[slice, slice]]:
    """The picture as a film shows it full screen, and where on the canvas that is."""
    picture = ImageOps.exif_transpose(Image.open(LIBRARY / f"{name}.jpg")).convert("RGB")
    scale = min(canvas[0] / picture.width, canvas[1] / picture.height)
    size = (round(picture.width * scale), round(picture.height * scale))
    left, top = (canvas[0] - size[0]) // 2, (canvas[1] - size[1]) // 2
    where = (slice(top, top + size[1]), slice(left, left + size[0]))
    return np.asarray(picture.resize(size, Image.Resampling.LANCZOS)), where


@pytest.mark.feature("photos.groups")
@pytest.mark.parametrize("canvas", CANVASES.values(), ids=CANVASES.keys())
@pytest.mark.parametrize("kind", [WALL, MOSAIC])
def test_a_group_opens_and_ends_on_the_films_own_photos(tmp_path, kind, canvas):
    scene = Scene(tmp_path, canvas)
    clip = scene.draw(kind)
    frames = _frames(clip, canvas)

    assert clip.duration == SECONDS
    assert len(frames) == SECONDS * FPS
    # The caption names the first photo: it is gone before the others come.
    assert clip.caption_shows is not None
    assert 0 < clip.caption_shows[1] < 3
    for frame, name in ((frames[2], scene.names[0]), (frames[-2], scene.names[-1])):
        photo, where = _whole(name, canvas)
        off = np.abs(frame[where].astype(int) - photo)[4:-4, 4:-4]
        assert off.mean() < 8, name


@pytest.mark.parametrize("kind", [WALL, MOSAIC])
def test_the_group_stands_still_to_be_looked_at(tmp_path, kind):
    frames = _frames(Scene(tmp_path).draw(kind), (360, 640)).astype(int)
    moving = [np.abs(b - a).mean() > 0.6 for a, b in zip(frames, frames[1:], strict=False)]
    assert not any(moving[round(4.6 * FPS) : round(6.2 * FPS)])
    assert any(moving[round(2.0 * FPS) : round(4.0 * FPS)])
    assert any(moving[round(6.4 * FPS) : round(7.4 * FPS)])


def test_pictures_of_every_colour_share_an_hdr_group(tmp_path):
    names = ["gain_mapped-photo-tokyo", *NAMES[1:-1], "gain_mapped-photo-phi_falls"]
    clip = Scene(tmp_path, hdr=True, names=names).draw()
    assert _stream(clip.path) == ("arib-std-b67", "yuv420p10le")


def test_an_hdr_picture_joins_an_sdr_group(tmp_path):
    names = ["gain_mapped-photo-tokyo", *NAMES[1:]]
    assert _stream(Scene(tmp_path, names=names).draw().path) == ("bt709", "yuv420p")


def test_an_extra_picture_that_cannot_be_read_is_named(tmp_path):
    scene = Scene(tmp_path)
    scene.path(scene.names[3]).write_bytes(b"not a picture")
    with pytest.raises(SourceMissing) as missing:
        scene.draw()
    assert missing.value.asset_ids == {scene.names[3]}


def test_a_picture_far_too_small_for_its_place_is_named(tmp_path):
    scene = Scene(tmp_path)
    Image.new("RGB", (40, 30), (90, 90, 90)).save(scene.path(scene.names[2]))
    with pytest.raises(SourceMissing) as missing:
        scene.draw()
    assert missing.value.asset_ids == {scene.names[2]}


def test_a_picture_with_faces_too_far_apart_for_any_place_is_named(tmp_path):
    scene = Scene(tmp_path)
    Image.new("RGB", (3000, 700), (90, 90, 90)).save(scene.path(scene.names[2]))
    scene.assets[scene.names[2]].faces = [
        AssetFace(
            id=f"face-{x}",
            boundingBoxX1=x,
            boundingBoxY1=200,
            boundingBoxX2=x + 200,
            boundingBoxY2=450,
            imageWidth=3000,
            imageHeight=700,
        )
        for x in (100, 2700)
    ]
    with pytest.raises(SourceMissing) as missing:
        scene.draw()
    assert missing.value.asset_ids == {scene.names[2]}


def test_a_group_without_its_photo_is_not_drawn(tmp_path):
    scene = Scene(tmp_path)
    scene.path(scene.names[0]).unlink()
    with pytest.raises(ValueError, match="not at hand"):
        scene.draw()


def test_the_same_seed_draws_the_same_film(tmp_path):
    first, second = (Scene(tmp_path / name).draw(MOSAIC) for name in "ab")
    assert (_frames(first, (360, 640)) == _frames(second, (360, 640))).all()
