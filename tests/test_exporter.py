"""Tests for src/exporter.py — segment sanitization and SRT output."""

import pytest

from src.exporter import Exporter, _sanitize_segments


class TestSanitizeSegments:
    def test_passthrough_clean(self):
        segs = [
            {"start": 0.0, "end": 1.0, "text": "hi"},
            {"start": 1.0, "end": 2.0, "text": "there"},
        ]
        out = _sanitize_segments(segs)
        assert len(out) == 2
        assert out[0]["start"] == 0.0
        assert out[1]["end"] == 2.0

    def test_drops_empty_text(self):
        segs = [
            {"start": 0.0, "end": 1.0, "text": ""},
            {"start": 1.0, "end": 2.0, "text": "  "},
            {"start": 2.0, "end": 3.0, "text": "real"},
        ]
        out = _sanitize_segments(segs)
        assert len(out) == 1
        assert out[0]["text"] == "real"

    def test_keeps_translated_only(self):
        segs = [{"start": 0, "end": 1, "text": "", "translated_text": "hello"}]
        out = _sanitize_segments(segs)
        assert len(out) == 1

    def test_clamps_negative_start(self):
        segs = [{"start": -2.0, "end": 1.0, "text": "x"}]
        out = _sanitize_segments(segs)
        assert out[0]["start"] == 0.0
        assert out[0]["end"] == 1.0

    def test_zero_duration_extended(self):
        segs = [{"start": 5.0, "end": 5.0, "text": "x"}]
        out = _sanitize_segments(segs)
        assert out[0]["end"] > out[0]["start"]

    def test_overlap_shifted(self):
        segs = [
            {"start": 0.0, "end": 5.0, "text": "a"},
            {"start": 3.0, "end": 4.0, "text": "b"},  # overlaps
        ]
        out = _sanitize_segments(segs)
        assert out[1]["start"] >= out[0]["end"]
        assert out[1]["end"] > out[1]["start"]

    def test_does_not_mutate_input(self):
        segs = [{"start": -1.0, "end": 1.0, "text": "x"}]
        _sanitize_segments(segs)
        assert segs[0]["start"] == -1.0


class TestExportSrt:
    def _segs(self):
        return [
            {"start": 0.0, "end": 1.0, "text": "Hello"},
            {"start": 1.0, "end": 2.0, "text": "World"},
        ]

    def test_basic_srt(self, tmp_path):
        exp = Exporter(str(tmp_path))
        path = exp.export_srt(self._segs(), filename="t", mode="original")
        content = open(path, encoding="utf-8").read()
        assert "1\n00:00:00,000 --> 00:00:01,000\nHello" in content
        assert "2\n00:00:01,000 --> 00:00:02,000\nWorld" in content

    def test_bilingual_mode(self, tmp_path):
        segs = [{"start": 0, "end": 1, "text": "Hello", "translated_text": "안녕"}]
        exp = Exporter(str(tmp_path))
        path = exp.export_srt(segs, filename="b", mode="bilingual")
        content = open(path, encoding="utf-8").read()
        assert "Hello" in content
        assert "안녕" in content

    def test_speaker_prefix(self, tmp_path):
        segs = [{"start": 0, "end": 1, "text": "hi", "speaker": "SPEAKER_00"}]
        exp = Exporter(str(tmp_path))
        path = exp.export_srt(segs, filename="s", mode="original")
        content = open(path, encoding="utf-8").read()
        assert "[SPEAKER_00] hi" in content

    def test_skips_dirty_segments(self, tmp_path):
        segs = [
            {"start": 0, "end": 1, "text": ""},
            {"start": 1, "end": 2, "text": "kept"},
        ]
        exp = Exporter(str(tmp_path))
        path = exp.export_srt(segs, filename="d", mode="original")
        content = open(path, encoding="utf-8").read()
        assert "kept" in content
        # numbering should restart at 1 even though one was dropped
        assert content.startswith("1\n")
