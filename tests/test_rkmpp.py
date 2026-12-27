"""The Rockchip encoder: found by a real probe, H.264 only, fed from system memory."""

from __future__ import annotations

import pytest

from immich_memories.processing import hardware_detection
from immich_memories.processing.encoding_plan import (
    EncodingRequest,
    HdrMode,
    OutputCodec,
    resolve_encoding_plan,
)
from immich_memories.processing.hardware import (
    HWAccelBackend,
    HWAccelCapabilities,
    get_ffmpeg_encoder,
    get_ffmpeg_hwaccel_args,
)
from immich_memories.processing.hardware_encode import apply_hardware_encode
from immich_memories.processing.rate_control import quality_args
from immich_memories.processing.render_hardware import encoder_backend

ROCKCHIP = HWAccelCapabilities(backend=HWAccelBackend.RKMPP, supports_h264_encode=True)


@pytest.mark.parametrize("works", [True, False])
def test_detection_needs_a_frame_encoded(monkeypatch, works):
    # WHY: no Rockchip chip on CI; the FFmpeg listing and the one-frame probe are the boundary.
    monkeypatch.setattr(hardware_detection.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        hardware_detection, "check_ffmpeg_encoder", lambda name: name == "h264_rkmpp"
    )
    monkeypatch.setattr(hardware_detection, "probe_ffmpeg_encode", lambda *_, **__: works)
    monkeypatch.setattr(hardware_detection, "check_ffmpeg_hwaccel", lambda *_: False)
    monkeypatch.setattr(hardware_detection, "hardware_decode_matches", lambda *_: False)
    caps = hardware_detection._probe_hardware("rkmpp")
    assert caps.backend == (HWAccelBackend.RKMPP if works else HWAccelBackend.NONE)


@pytest.mark.parametrize("matching", [set(), {"h264"}, {"h264", "h265"}])
def test_a_codec_is_decoded_on_the_chip_only_when_its_frames_match(monkeypatch, matching):
    # WHY: no Rockchip chip on CI; the FFmpeg listing, encode probe and decode check are the boundary.
    monkeypatch.setattr(hardware_detection.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hardware_detection, "check_ffmpeg_encoder", lambda _name: True)
    monkeypatch.setattr(hardware_detection, "probe_ffmpeg_encode", lambda *_, **__: True)
    monkeypatch.setattr(
        hardware_detection,
        "hardware_decode_matches",
        lambda args, codec, _format: args == ("-hwaccel", "rkmpp") and codec in matching,
    )
    caps = hardware_detection._detect_rkmpp()
    assert caps is not None
    assert caps.supports_h264_encode
    assert (caps.supports_h264_decode, caps.supports_h265_decode) == (
        "h264" in matching,
        "h265" in matching,
    )


@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_decoded_frames_come_back_to_system_memory(codec):
    caps = HWAccelCapabilities(
        backend=HWAccelBackend.RKMPP, supports_h264_decode=True, supports_h265_decode=True
    )
    args = get_ffmpeg_hwaccel_args(caps, "decode", codec, for_software_filters=True)
    assert args == ["-hwaccel", "rkmpp"]
    assert get_ffmpeg_hwaccel_args(ROCKCHIP, "decode", codec, for_software_filters=True) == []


def test_h264_uses_the_chip_and_h265_stays_in_software():
    assert get_ffmpeg_encoder(ROCKCHIP, codec="h264") == ("h264_rkmpp", [])
    assert get_ffmpeg_encoder(ROCKCHIP, codec="h265")[0] == "libx265"


@pytest.mark.parametrize(("crf", "qp"), [(18, "19"), (24, "24")])
def test_the_quality_dial_lands_on_the_measured_qp(crf, qp):
    assert quality_args("h264_rkmpp", crf) == ["-rc_mode", "CQP", "-qp_init", qp]


def test_the_render_log_names_the_chip():
    assert encoder_backend("h264_rkmpp") == "rkmpp"


def test_the_plan_is_sdr_h264_and_needs_no_upload():
    request = EncodingRequest(
        codec=OutputCodec.H264,
        hdr_mode=HdrMode.AUTO,
        hardware_enabled=True,
        preset="balanced",
        crf=23,
        container="mp4",
    )
    plan = resolve_encoding_plan(request, ROCKCHIP, input_has_hdr=True)
    assert (plan.encoder, plan.pixel_format, plan.tone_map_to_sdr) == (
        "h264_rkmpp",
        "yuv420p",
        True,
    )
    cmd = ["ffmpeg", "-i", "in.mp4", "-c:v", plan.encoder, "out.mp4"]
    assert apply_hardware_encode(cmd) == cmd
