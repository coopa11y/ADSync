"""Render a verified alignment map to a standalone Matroska audio track."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from adsync.media.output import validate_output_path
from adsync.media.probe import probe

RATE = 48_000
BLOCK = 4 * RATE
FADE_SECONDS = 0.08


@dataclass(frozen=True)
class AudioMetadata:
    language: str = "und"
    title: str = "Audio Description"


@dataclass(frozen=True)
class Span:
    start: float
    end: float
    source_at: Callable


def finite(value) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite timing value.")
    return number


def linear_spans(report: dict, duration: float) -> list[Span]:
    spans = []
    for segment in report.get("segments", []):
        start, end = finite(segment["dst_start"]), finite(segment["dst_end"])
        source, stretch = finite(segment["src_start"]), finite(segment["stretch"])
        if not (end > start and source >= 0 and 0.97 <= stretch <= 1.03):
            raise ValueError("Unsupported linear timing segment.")
        visible_start, visible_end = max(0, start), min(duration, end)
        if visible_end > visible_start:
            spans.append(Span(visible_start, visible_end,
                              lambda t, start=start, source=source, stretch=stretch: source + (t - start) / stretch))
    return spans


def warp_spans(report: dict, duration: float) -> list[Span]:
    import numpy as np
    from scipy.interpolate import PchipInterpolator, PPoly

    timing = report["timing_debug"]
    spans = []
    for fitted, bounds in zip(timing["fitted_pchip"], timing["segment_ranges"], strict=True):
        x = np.asarray(fitted["x"], dtype=np.float64)
        c = np.asarray(fitted["c"], dtype=np.float64)
        lo, hi = map(finite, bounds)
        if not (2 <= len(x) <= 100_000 and c.shape == (4, len(x) - 1) and np.isfinite(c).all()
                and np.isfinite(x).all() and np.all(np.diff(x) > 0) and 0 <= lo < hi <= 43_200):
            raise ValueError("Invalid fitted warp map.")
        forward = PPoly(c, x)
        # Breakpoints plus a fixed grid preserve the exact fitted map to sub-ms precision.
        source = np.unique(np.r_[np.linspace(lo, hi, math.ceil((hi - lo) * 16) + 1), x[(x > lo) & (x < hi)]])
        dest = forward(source)
        if not np.isfinite(dest).all() or not np.all(np.diff(dest) > 0):
            raise ValueError("Warp map must be strictly monotonic within each segment.")
        inverse = PchipInterpolator(dest, source, extrapolate=False)
        midpoints = (dest[1:] + dest[:-1]) / 2
        if np.max(np.abs(forward(inverse(midpoints)) - midpoints)) > 0.001:
            raise ValueError("Inverse map exceeds 1 ms reconstruction tolerance.")
        start, end = max(0.0, float(dest[0])), min(duration, float(dest[-1]))
        if end > start:
            spans.append(Span(start, end, inverse))
    return spans


def metadata(layout: str, tags: AudioMetadata) -> list[str]:
    # AAC's program configuration for side surrounds can decode as an unknown
    # layout. AC-3 preserves the side layout; browser delivery handles AAC.
    codec = ["-c:a", "ac3", "-b:a", "640k"] if layout == "5.1(side)" else ["-c:a", "aac", "-b:a", "384k"]
    return ["-metadata:s:a:0", f"language={tags.language}", "-metadata:s:a:0", f"title={tags.title}",
            "-disposition:a:0", "visual_impaired", *codec]


def direct_offset(ad: Path, index: int, span: Span, duration: float, destination: Path, layout: str, tags: AudioMetadata) -> None:
    source_start = round(float(span.source_at(span.start)) * RATE)
    source_end = round(float(span.source_at(span.end)) * RATE)
    delay = round(span.start * RATE)
    frames = round(duration * RATE)
    filters = (f"aresample={RATE},atrim=start_sample={source_start}:end_sample={source_end},"
               f"asetpts=PTS-STARTPTS,adelay={delay}S:all=1,apad=whole_len={frames},atrim=end_sample={frames}")
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(ad), "-map", f"0:{index}",
                    "-vn", "-sn", "-dn", "-af", filters, *metadata(layout, tags), str(destination)], check=True)


def sample_block(source, positions, channels: int):
    import numpy as np

    # Cubic interpolation using only the current source window plus its neighbors.
    lower = np.floor(positions).astype(np.int64)
    first = max(0, int(lower.min()) - 1)
    last = min(source.frames, int(lower.max()) + 3)
    if last <= first or last - first > BLOCK * 3:
        raise ValueError("Timing map seeks outside the bounded audio window.")
    source.seek(first)
    samples = source.read(last - first, dtype="float32", always_2d=True)
    if len(samples) != last - first or samples.shape[1] != channels:
        raise ValueError("Audio decoder returned an incomplete block.")
    index = lower - first
    f = (positions - lower).astype(np.float32)[:, None]
    at = lambda offset: samples[np.clip(index + offset, 0, len(samples) - 1)]
    a, b, c, d = at(-1), at(0), at(1), at(2)
    return b + f * (0.5 * (c - a) + f * (a - 2.5 * b + 2 * c - 0.5 * d + f * (0.5 * (d - a) + 1.5 * (b - c))))


def blocks(source, spans: list[Span], duration: float):
    import numpy as np

    frames = round(duration * RATE)
    channels = source.channels
    for first in range(0, frames, BLOCK):
        last = min(frames, first + BLOCK)
        times = np.arange(first, last, dtype=np.float64) / RATE
        mixed = np.zeros((len(times), channels), dtype=np.float32)
        weights = np.zeros(len(times), dtype=np.float32)
        for span in spans:
            left, right = np.searchsorted(times, [span.start, span.end])
            if right <= left:
                continue
            t = times[left:right]
            positions = span.source_at(t) * RATE
            if not np.isfinite(positions).all() or (len(positions) > 1 and np.any((np.diff(positions) < 0.97) | (np.diff(positions) > 1.03))):
                raise ValueError("Timing map requires an unverified pitch-changing stretch.")
            valid = (positions >= 0) & (positions < source.frames)
            if not np.any(valid):
                continue
            target = np.arange(left, right)[valid]
            t = t[valid]
            weight = np.minimum(np.clip((t - span.start) / FADE_SECONDS, 0, 1),
                                np.clip((span.end - t) / FADE_SECONDS, 0, 1)).astype(np.float32)
            mixed[target] += sample_block(source, positions[valid], channels) * weight[:, None]
            weights[target] += weight
        mixed /= np.maximum(1, weights[:, None])
        np.clip(mixed, -0.99, 0.99, out=mixed)
        yield mixed.astype("<f4", copy=False).tobytes()


def encode_windows(ad: Path, index: int, spans: list[Span], duration: float, destination: Path, layout: str, tags: AudioMetadata) -> None:
    import soundfile as sf

    cache = destination.with_name("source.flac")
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(ad), "-map", f"0:{index}",
                    "-vn", "-sn", "-dn", "-ar", str(RATE), "-c:a", "flac", "-compression_level", "0", str(cache)], check=True)
    with sf.SoundFile(cache) as source:
        if not (1 <= source.channels <= 8) or not layout or source.samplerate != RATE:
            raise ValueError("Unsupported or unknown channel layout for bounded rendering.")
        with subprocess.Popen(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(RATE),
                               "-ac", str(source.channels), "-channel_layout", layout, "-i", "pipe:0",
                               *metadata(layout, tags), str(destination)], stdin=subprocess.PIPE) as encoder:
            try:
                for block in blocks(source, spans, duration):
                    encoder.stdin.write(block)
                encoder.stdin.close()
            except BaseException:
                encoder.kill()
                raise
            if encoder.wait():
                raise ValueError("Audio-only encoder failed.")


def _render_map(ad: Path, index: int, layout: str, report: dict, duration: float,
                output: Path, allow_warp: bool, verified_through: float | None,
                tags: AudioMetadata) -> None:
    if not 0 < duration <= 43_200 or abs(finite(report.get("speed_stretch") or 1) - 1) > 1e-6:
        raise ValueError("Duration or global speed correction is not supported by the audio-only renderer.")
    mode = report["mode"]
    if verified_through is not None and not 0 < verified_through < duration:
        raise ValueError("Verified ending must be within the movie runtime.")
    if mode == "warp":
        if not allow_warp:
            raise ValueError("Automatic warp rendering is disabled.")
        spans = warp_spans(report, verified_through if verified_through is not None else duration)
    elif mode in {"offset", "drift", "piecewise"}:
        spans = linear_spans(report, verified_through if verified_through is not None else duration)
    else:
        raise ValueError("Unsupported alignment mode.")
    if not spans:
        raise ValueError("The validated report has no playable timing spans.")
    if mode == "offset" and len(spans) == 1 and abs(float(report["segments"][0]["stretch"]) - 1) <= 1e-6:
        direct_offset(ad, index, spans[0], duration, output, layout, tags)
    else:
        encode_windows(ad, index, spans, duration, output, layout, tags)



def render_audio(ad: Path, report_path: Path, output: Path, *, stream_index: int, duration: float,
                 allow_warp: bool = False, verified_through: float | None = None,
                 tags: AudioMetadata = AudioMetadata()) -> None:
    """Encode a previously accepted report without opening or remuxing video."""
    validate_output_path(output, (ad, report_path))
    if output.suffix.lower() != ".mka" or output.exists() or output.is_symlink():
        raise ValueError("Audio output must be a new .mka file.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    identity = report.get("identity_check") if isinstance(report, dict) else None
    if not isinstance(identity, dict) or identity.get("status") != "pass":
        raise ValueError("Refusing to render a report without verified content identity.")
    source = probe(ad)
    stream = next((item for item in source.audio_streams if item.index == stream_index), None)
    if not stream or not stream.channels or not stream.channel_layout:
        raise ValueError("The selected audio stream has no known channel layout.")
    # Encode and verify in an isolated scratch directory; failed attempts leave no output.
    with TemporaryDirectory(prefix=".adsync-audio-", dir=output.parent) as scratch:
        stage = Path(scratch) / output.name
        _render_map(ad, stream.index, stream.channel_layout, report, duration,
                    stage, allow_warp, verified_through, tags)
        rendered = probe(stage)
        if (rendered.video_streams or len(rendered.audio_streams) != 1
                or rendered.audio_streams[0].channels != stream.channels
                or rendered.audio_streams[0].channel_layout != stream.channel_layout
                or rendered.duration is None or abs(rendered.duration - duration) > 0.12):
            raise ValueError("Rendered audio did not preserve the stream layout or duration.")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
