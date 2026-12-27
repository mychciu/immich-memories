"""The RK3588 image's FFmpeg edits: same length, all found, or the build stops."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).parents[1] / "docker" / "patch_rkmpp_ffmpeg.py"
_SPEC = importlib.util.spec_from_file_location("patch_rkmpp_ffmpeg", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
patcher = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(patcher)
EDITS = patcher.CHIP_NAME + patcher.TONE_MAP


def _binary() -> bytes:
    return b"\x7fELF" + b"\n".join(old for old, _new, times in EDITS for _ in range(times))


def test_every_edit_lands_without_moving_a_byte():
    before = _binary()
    after = patcher.patched(before, EDITS)

    assert len(after) == len(before)
    assert not any(old in after for old, _new, _times in EDITS)
    assert after.count(b"* src1_sz_recip;") == before.count(b"* src1_sz_recip;")


def test_another_ffmpeg_build_stops_the_image():
    with pytest.raises(SystemExit, match="found 0 times"):
        patcher.patched(_binary().replace(b"3.17955f", b"3.20000f"), EDITS)
