"""Regression tests for Phase 1 data-integrity fixes."""

import pytest

from src.aligner import Aligner
from src.utils import _deep_merge, format_srt_timestamp, sanitize_filename, redact


class TestSrtTimestampCascade:
    def test_minute_carry(self):
        # 59.9996s should cascade through ms -> s -> m.
        assert format_srt_timestamp(59.9996) == "00:01:00,000"

    def test_hour_carry(self):
        assert format_srt_timestamp(3599.9996) == "01:00:00,000"

    def test_no_day_overflow(self):
        # Values beyond 24h should still render (no cap).
        assert format_srt_timestamp(90061.25) == "25:01:01,250"


class TestAlignerTieBreak:
    def test_equal_overlap_picks_lexicographic_speaker(self):
        diar = [
            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_01"},
            {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_00"},
        ]
        trans = [{"start": 0.5, "end": 1.5, "text": "hi"}]
        out = Aligner().align(trans, diar)
        # Equal 0.5s overlap — lexicographic tie-break selects SPEAKER_00.
        assert out[0]["speaker"] == "SPEAKER_00"

    def test_no_overlap_unknown(self):
        diar = [{"start": 10.0, "end": 11.0, "speaker": "SPEAKER_00"}]
        trans = [{"start": 0.0, "end": 1.0, "text": "x"}]
        out = Aligner().align(trans, diar)
        assert out[0]["speaker"] == "UNKNOWN"


class TestDiarizerShortSegmentMerge:
    def test_preserves_speaker_boundary(self):
        # Build a Diarizer instance without touching the GPU encoder by
        # constructing a bare object and only exercising the merge helper.
        from src.diarizer import Diarizer

        diar = Diarizer.__new__(Diarizer)
        diar.min_segment_duration = 0.3

        segments = [
            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
            {"start": 1.0, "end": 1.1, "speaker": "SPEAKER_01"},  # short, different
            {"start": 1.1, "end": 2.0, "speaker": "SPEAKER_01"},
        ]
        merged = diar._merge_short_segments(segments)
        # Short SPEAKER_01 segment must NOT be folded into SPEAKER_00.
        assert merged[0]["speaker"] == "SPEAKER_00"
        assert merged[0]["end"] == 1.0
        assert any(s["speaker"] == "SPEAKER_01" for s in merged[1:])

    def test_merges_same_speaker(self):
        from src.diarizer import Diarizer

        diar = Diarizer.__new__(Diarizer)
        diar.min_segment_duration = 0.3

        segments = [
            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
            {"start": 1.0, "end": 1.1, "speaker": "SPEAKER_00"},
        ]
        merged = diar._merge_short_segments(segments)
        assert len(merged) == 1
        assert merged[0]["end"] == 1.1


class TestSanitizeFilenameHardening:
    def test_strips_parent_traversal(self):
        out = sanitize_filename("../../etc/passwd")
        assert ".." not in out
        assert "/" not in out

    def test_strips_absolute_path(self):
        out = sanitize_filename("/etc/shadow")
        assert out == "shadow"


class TestRedactPatterns:
    def test_bearer_with_colon(self):
        out = redact("Bearer: hf_abcdefghijklmnopqrstuvwx")
        assert "hf_abcdefghijklmnopqrstuvwx" not in out

    def test_bearer_plain_token(self):
        out = redact("Bearer abc123def456ghi")
        assert "abc123def456ghi" not in out

    def test_token_query_param(self):
        s = redact("https://api.example.com/v1?token=hf_secret123&x=1")
        assert "hf_secret" not in s
        assert "token=[REDACTED]" in s


class TestDeepMergeNone:
    def test_none_does_not_clobber_default(self):
        base = {"a": {"b": 5}}
        override = {"a": {"b": None}}
        assert _deep_merge(base, override)["a"]["b"] == 5

    def test_value_overrides(self):
        base = {"a": 1}
        assert _deep_merge(base, {"a": 2})["a"] == 2
