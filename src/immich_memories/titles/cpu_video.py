"""Rasterize text once and animate with FFmpeg on machines without a rendering GPU."""

from __future__ import annotations

import logging
import math
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from immich_memories.processing.encoding_plan import EncodingPlan, HdrTransfer
from immich_memories.processing.ffmpeg_runner import run_ffmpeg
from immich_memories.processing.ffmpeg_threads import with_cpu_threads
from immich_memories.processing.hardware_encode import apply_hardware_encode
from immich_memories.processing.hdr_utilities import WHITE_10BIT, get_colorspace_filter

from .backgrounds import create_background_for_style
from .cpu_animation import text_animation
from .encoding import (
    frames_in_film_transfer,
    standalone_title_encoding_plan,
    title_color_filter,
    title_encoder_args,
)
from .renderer_pil import RenderSettings, TitleRenderer
from .styles import TitleStyle

logger = logging.getLogger(__name__)

# A card over the film's own pictures. The first one's blur turns into the second one's over the
# middle of the card, and the words are gone before the join out of it starts to clear.
_PICTURES_CHANGE = (0.30, 0.68)
_WORDS_IN, _WORDS_OUT, _WORDS_GONE_BEFORE = 0.3, 0.4, 0.2
# Words over a picture are white with a soft shadow, as shares of the frame's short side.
_SHADOW_BLUR, _SHADOW_OPACITY = 0.013, 0.45

# WHY 4:2:0 and not RGB: ten-bit RGB is a format FFmpeg's overlay doesn't have.
_FILM_LAYOUT = "yuv420p10le"
_RGB_TO_FILM = "scale=in_range=full:out_color_matrix=bt2020:out_range=tv"


def _still_input(path: Path, duration: float) -> list[str]:
    """A PNG as an FFmpeg input, bounded so the graph finishes without unbounded buffering.

    Its timestamps are whole seconds; round up to cover partial seconds.
    """
    return ["-t", str(math.ceil(duration)), "-loop", "1", "-framerate", "1", "-i", str(path)]


def _film_transfer_input(picture: np.ndarray, path: Path, fps: float) -> list[str]:
    """The picture as one raw 16-bit frame, which the graph repeats."""
    np.rint(picture * 65535).astype("<u2").tofile(path)
    height, width = picture.shape[:2]
    return [
        "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{width}x{height}",
        "-framerate", str(fps), "-i", str(path),
    ]  # fmt: skip


def _with_soft_shadow(plate: Image.Image) -> Image.Image:
    """The words over a blurred shadow of themselves, which keeps them readable on a light sky."""
    alpha = plate.getchannel("A").filter(
        ImageFilter.GaussianBlur(max(1.0, min(plate.size) * _SHADOW_BLUR))
    )
    shadow = Image.new("RGBA", plate.size, (0, 0, 0, 0))
    shadow.putalpha(alpha.point(lambda value: int(value * _SHADOW_OPACITY)))
    return Image.alpha_composite(shadow, plate)


def _second_picture(film_transfer: bool, fps: float, duration: float, tags: str) -> str:
    """The graph part that lays input 3 over the background, fading in over the card's middle."""
    start, end = (duration * share for share in _PICTURES_CHANGE)
    fade = f"fade=t=in:st={start}:d={end - start}:alpha=1"
    if film_transfer:
        return (
            f"[3:v]{_RGB_TO_FILM},format=yuva420p10le{tags},loop=loop=-1:size=1,"
            f"trim=duration={duration},{fade}[after];"
            "[bg][after]overlay=format=yuv420p10[both];[both]"
        )
    return (
        f"[3:v]fps={fps},format=rgba,{fade}[after];"
        "[bg][after]overlay=eof_action=repeat:format=rgb[both];[both]"
    )


def _moving_words(
    style: TitleStyle,
    plate: tuple[int, int],
    off_centre: tuple[float, float],
    fps: float,
    duration: float,
    over_pictures: bool,
) -> tuple[str, str]:
    """The graph part that brings the words in, moves and fades them, and where they stand."""
    fade_in, fade_out, words_end = min(0.5, duration / 3), min(1.0, duration / 3), duration
    if over_pictures:
        fade_in, fade_out = min(_WORDS_IN, duration / 5), min(_WORDS_OUT, duration / 4)
        words_end = duration - min(_WORDS_GONE_BEFORE, duration / 10)
    scale, offset_x, offset_y = text_animation(style.animation_preset, duration)
    text = (
        f"[1:v]fps={fps},format=rgba,"
        f"scale=w='max(1,round(iw*{scale}))':h='max(1,round(ih*{scale}))':eval=frame,"
        f"pad={max(2, plate[0] * 2)}:{max(2, plate[1] * 2)}:(ow-iw)/2:(oh-ih)/2:color=black@0:eval=frame,"
        f"fade=t=in:st=0:d={fade_in}:alpha=1,"
        f"fade=t=out:st={words_end - fade_out}:d={fade_out}:alpha=1"
    )
    position = (
        f"x='(W-w)/2+({off_centre[0]})*{scale}+{offset_x}':"
        f"y='(H-h)/2+({off_centre[1]})*{scale}+{offset_y}'"
    )
    return text, position


def _sdr_graph(
    text: str,
    position: str,
    plan: EncodingPlan,
    fps: float,
    fade_in: float,
    fade_out: tuple[float, float],
    fade_color: str,
    second: str = "[bg]",
) -> str:
    """Everything is drawn and faded in 8-bit SDR; the film's transfer comes last."""
    graph = (
        f"[0:v]fps={fps},format=rgb24[bg];{text}[text];{second}[text]overlay={position}:format=rgb"
    )
    if fade_in:
        graph += f",fade=t=in:st=0:d={fade_in}:color={fade_color}"
    start, seconds = fade_out
    if seconds:
        graph += f",fade=t=out:st={start}:d={seconds}:color={fade_color}"
    return f"{graph},{title_color_filter(plan)}[video]"


def _film_transfer_graph(
    text: str,
    position: str,
    plan: EncodingPlan,
    size: tuple[int, int],
    fps: float,
    duration: float,
    fade_in: float,
    fade_out: tuple[float, float],
    fade_color: str,
    second: str = "[bg]",
) -> str:
    """The picture and the text already hold the film's values: ten bits, nothing converted.

    The fade's colour is a layer of its own, because `fade` only knows 8-bit colours.
    """
    transfer = plan.target_transfer.value
    tags = f"{get_colorspace_filter(transfer)}:range=tv"
    luma = 64 if fade_color == "black" else WHITE_10BIT[transfer]
    graph = (
        f"[0:v]{_RGB_TO_FILM},format={_FILM_LAYOUT}{tags},loop=loop=-1:size=1,"
        f"trim=duration={duration}[bg];"
        f"{text},{_RGB_TO_FILM},format=yuva420p10le{tags}[text];"
        f"{second}[text]overlay={position}:format=yuv420p10"
    )

    def colour(name: str, seconds: float, fade: str) -> str:
        return (
            f"[under{name}];color=c=black:s={size[0]}x{size[1]}:r={fps}:d={seconds},"
            f"format={_FILM_LAYOUT},lutyuv=y={luma}:u=512:v=512,format=yuva420p10le{tags},"
            f"fade={fade}:alpha=1[{name}];"
            f"[under{name}][{name}]overlay=eof_action=pass:format=yuv420p10"
        )

    if fade_in:
        graph += colour("opening", fade_in, f"t=out:st=0:d={fade_in}")
    start, seconds = fade_out
    if seconds:
        graph += colour("closing", duration, f"t=in:st={start}:d={seconds}")
    return f"{graph}{tags},format={plan.pixel_format}[video]"


def create_title_video(
    title: str,
    subtitle: str | None,
    style: TitleStyle,
    output_path: Path,
    width: int = 1920,
    height: int = 1080,
    duration: float = 3.5,
    fps: float = 60.0,
    animated_background: bool = False,
    fade_from_white: bool = False,
    background_image: np.ndarray | None = None,
    encoding_plan: EncodingPlan | None = None,
    fade_to_white: bool = False,
    frame_progress: Callable[[int, int], None] | None = None,
    fade_color: str = "white",
    frame_transfer: HdrTransfer = HdrTransfer.NONE,
    background_after: np.ndarray | None = None,
    over_pictures: bool = False,
) -> Path:
    """Render typography once; FFmpeg moves the text over a still background.

    The resolved encoding plan owns codec, transfer, hardware upload, frame rate and
    silent audio. No full-size background or text is rebuilt in Python per frame.
    `frame_transfer` is what `background_image` is in, as in `create_title_video_gpu`.
    `background_after` is a second background the first turns into halfway; `over_pictures`
    gives the words a soft shadow and the shorter fades of a card between two shots.
    """
    started = time.perf_counter()
    plan = encoding_plan or standalone_title_encoding_plan()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_frames = int(duration * fps)
    if frame_progress:
        frame_progress(0, total_frames)

    if background_image is None:
        frame_transfer = HdrTransfer.NONE
        background = create_background_for_style(
            width, height, style.background_type, style.background_colors, style.background_angle
        ).convert("RGB")
        background_image = np.asarray(background, dtype=np.float32) / 255.0
    in_film_transfer = frames_in_film_transfer(plan, frame_transfer)

    renderer = TitleRenderer(
        style,
        RenderSettings(width, height, fps, duration, False, plan.hdr),
        background_image=background_image,
    )
    # Rasterize settled typography once; FFmpeg applies the preset transforms.
    plate = renderer.render_frame(
        title, subtitle, frame_number=int(10 * fps), transparent_background=True
    )
    if over_pictures:
        plate = _with_soft_shadow(plate)
    box = plate.getchannel("A").getbbox() or (0, 0, 1, 1)
    plate = plate.crop(box)
    center_x, center_y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2

    with tempfile.TemporaryDirectory(prefix="title-plates-", dir=output_path.parent) as scratch:
        plate_path = Path(scratch) / "text.png"

        def still(picture: np.ndarray, name: str) -> list[str]:
            path = Path(scratch) / name
            if in_film_transfer:
                return _film_transfer_input(picture, path, fps)
            Image.fromarray((picture * 255).astype(np.uint8)).save(path, format="PNG")
            return _still_input(path, duration)

        background_input = still(background_image, "background.png")
        second_input, second = [], "[bg]"
        if background_after is not None:
            second_input = still(background_after, "background_after.png")
            tags = f"{get_colorspace_filter(plan.target_transfer.value)}:range=tv"
            second = _second_picture(in_film_transfer, fps, duration, tags)
        plate.save(plate_path)
        synthesized = time.perf_counter()
        text, position = _moving_words(
            style, plate.size, (center_x - width / 2, center_y - height / 2),
            fps, duration, over_pictures,
        )  # fmt: skip
        opens = min(0.8, duration / 3) * fade_from_white
        ends = min(1.5, duration) * fade_to_white
        closes = (duration - ends, ends)
        if in_film_transfer:
            graph = _film_transfer_graph(
                text,
                position,
                plan,
                (width, height),
                fps,
                duration,
                opens,
                closes,
                fade_color,
                second,
            )
        else:
            graph = _sdr_graph(text, position, plan, fps, opens, closes, fade_color, second)
        cmd = [
            "ffmpeg", "-y", "-filter_complex_threads", "1",
            *background_input, *_still_input(plate_path, duration),
            "-f", "lavfi", "-i", f"anullsrc=r=48000:cl=stereo:d={duration}",
            *second_input,
            "-filter_complex", graph, "-map", "[video]", "-map", "2:a",
            *title_encoder_args(plan), "-c:a", "aac", "-b:a", "128k",
            "-t", str(duration), "-r", str(fps), "-movflags", "+faststart", str(output_path),
        ]  # fmt: skip
        cmd = with_cpu_threads(
            apply_hardware_encode(cmd, pixel_format=plan.pixel_format, video_label="video")
        )
        result = run_ffmpeg(cmd)
        if result.returncode:
            raise RuntimeError(f"CPU title encode failed: {result.stderr[-2000:]}")
    finished = time.perf_counter()
    logger.info(
        "CPU animated titles: synthesis %.2fs; encode %.2fs; %dx%d, %g fps, %.2fs",
        synthesized - started,
        finished - synthesized,
        width,
        height,
        fps,
        duration,
    )
    if frame_progress:
        frame_progress(total_frames, total_frames)
    return output_path
