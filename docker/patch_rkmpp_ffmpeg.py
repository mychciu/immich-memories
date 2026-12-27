"""Adjust jellyfin-ffmpeg's binaries for the RK3588 image (docker/Dockerfile.rkmpp).

Every edit keeps its length, so nothing in the file moves, and must be found exactly
as often as listed, so another FFmpeg build stops the image rather than being half-patched.

* The decoder reads the chip's name from a path Docker hides. It gets a copy in the image,
  which saves asking for `systempaths=unconfined`.
* `tonemap_opencl` ships as source text. These edits give it zscale's maths, the picture
  every film is judged against: a 100-nit white, tone mapping before the gamut change, no
  gamut compression or clipping, and chroma read at its left-sited position. The app
  compares the filter with zscale before it uses it.
"""

from __future__ import annotations

import sys
from pathlib import Path

CHIP_NAME = [(b"/proc/device-tree/compatible\0", b"/etc/rockchip-soc/compatible\0", 1)]

_CHANNELS = (b"c", b"c0", b"c1", b"c2", b"c3")
TONE_MAP = [
    (b"#define REFERENCE_WHITE_ALT 203.0f", b"#define REFERENCE_WHITE_ALT 100.0f", 1),
    (b"#define REFERENCE_WHITE_HLG 3.17955f", b"#define REFERENCE_WHITE_HLG 1.20000f", 1),
    (b"#define MAP_IN_DST_SPACE", b"#define MAP_IN_SRC_SPACE", 1),
    (b"sig = fmin(sig, 1.0f);", b"", 1),
    *((c + b" = gamut_compress(" + c + b");", b"", 1) for c in _CHANNELS),
    *(
        (b"= clamp(" + c + b", 0.0f, 1.0f);", b"= fmax(" + c + b", 0.0f);", 2 if c == b"c" else 1)
        for c in _CHANNELS
    ),
    *(
        (
            b"convert_float2((int2)(" + old + b")) * src1_sz_recip;",
            b"(float2)(" + new + b") * src1_sz_recip;",
            2,
        )
        for old, new in (
            (b"x,     y", b"x + 1, y + 0.5f"),
            (b"x + 1, y", b"x + 2, y + 0.5f"),
            (b"x,     y + 1", b"x + 1, y + 1.5f"),
            (b"x + 1, y + 1", b"x + 2, y + 1.5f"),
        )
    ),
]


def patched(data: bytes, edits: list[tuple[bytes, bytes, int]]) -> bytes:
    size = len(data)
    for old, new, times in edits:
        found = data.count(old)
        if found != times:
            raise SystemExit(f"{old!r}: found {found} times, expected {times}")
        data = data.replace(old, new.ljust(len(old)))
    if len(data) != size:
        raise SystemExit("an edit changed the file's length")
    return data


def main(directory: Path) -> None:
    for name, edits in (("ffmpeg", CHIP_NAME + TONE_MAP), ("ffprobe", CHIP_NAME)):
        program = directory / name
        program.write_bytes(patched(program.read_bytes(), edits))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
