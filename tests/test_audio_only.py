"""The audio-only API publishes verified outputs, never overwriting inputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
import shutil
import subprocess

from adsync.media.probe import probe
from adsync.rebuild.audio_only import AudioMetadata, linear_spans, render_audio


class AudioOnlyTests(TestCase):
    def test_clips_a_negative_offset_to_the_output_timeline(self):
        report = {"segments": [{"dst_start": -0.5, "dst_end": 120.5, "src_start": 0, "stretch": 1}]}
        span, = linear_spans(report, 120)
        self.assertEqual((span.start, span.end, span.source_at(0)), (0, 120, 0.5))

    def test_rejects_unverified_reports_before_decoding(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            report, output = root / "report.json", root / "aligned.mka"
            report.write_text(json.dumps({"identity_check": {"status": "fail"}}))
            with patch("adsync.rebuild.audio_only.probe") as media_probe:
                with self.assertRaisesRegex(ValueError, "verified content identity"):
                    render_audio(root / "source.mka", report, output, stream_index=0, duration=3)
            media_probe.assert_not_called()
            self.assertFalse(output.exists())

    @skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg and ffprobe")
    def test_publishes_audio_only_without_overwriting(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            audio, report, output = (root / name for name in ("source.mka", "report.json", "aligned.mka"))
            subprocess.run([
                "ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                "sine=frequency=431:sample_rate=48000:duration=4", "-c:a", "flac", str(audio),
            ], check=True)
            report.write_text(json.dumps({
                "mode": "offset", "identity_check": {"status": "pass"},
                "segments": [{"dst_start": 0, "dst_end": 3, "src_start": 0.5, "stretch": 1.0}],
            }))
            render_audio(audio, report, output, stream_index=0, duration=3,
                         tags=AudioMetadata("spa", "Audio descriptivo"))
            result = probe(output)
            stream, = result.audio_streams
            self.assertFalse(result.video_streams)
            self.assertAlmostEqual(result.duration, 3.0, delta=0.12)
            self.assertEqual((stream.channels, stream.channel_layout), (1, "mono"))
            self.assertEqual((stream.language, stream.title, stream.visual_impaired),
                             ("spa", "Audio descriptivo", True))
            original = output.read_bytes()
            with self.assertRaisesRegex(ValueError, "new .mka"):
                render_audio(audio, report, output, stream_index=0, duration=3)
            self.assertEqual(output.read_bytes(), original)
