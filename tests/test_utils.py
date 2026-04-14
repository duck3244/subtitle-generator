"""Tests for src/utils.py — pure-logic helpers, no GPU/network."""

import pytest

from src.utils import (
    _deep_merge,
    check_disk_space,
    cleanup_job_dir,
    format_srt_timestamp,
    format_timestamp,
    new_job_dir,
    redact,
    retry_with_backoff,
    sanitize_filename,
    set_seed,
)


class TestFormatSrtTimestamp:
    def test_zero(self):
        assert format_srt_timestamp(0) == "00:00:00,000"

    def test_basic(self):
        assert format_srt_timestamp(3661.5) == "01:01:01,500"

    def test_negative_clamped(self):
        assert format_srt_timestamp(-1.0) == "00:00:00,000"

    def test_milliseconds_rounding(self):
        # 0.9995s rounds up to 1000ms which should carry into seconds
        assert format_srt_timestamp(0.9995) == "00:00:01,000"

    def test_large(self):
        assert format_srt_timestamp(7325.123) == "02:02:05,123"


class TestFormatTimestamp:
    def test_basic(self):
        assert format_timestamp(125) == "00:02:05"

    def test_negative_clamped(self):
        assert format_timestamp(-5) == "00:00:00"


class TestSanitizeFilename:
    def test_strips_forbidden(self):
        assert sanitize_filename('hello<>:"|?*world') == "helloworld"

    def test_replaces_whitespace(self):
        assert sanitize_filename("hello world\tfoo") == "hello_world_foo"

    def test_blocks_path_traversal(self):
        out = sanitize_filename("../../etc/passwd")
        assert ".." not in out
        assert "/" not in out

    def test_empty_fallback(self):
        assert sanitize_filename("") == "subtitle"
        assert sanitize_filename("   ") == "subtitle"

    def test_truncates_long(self):
        assert len(sanitize_filename("a" * 500)) == 100

    def test_strips_control_chars(self):
        out = sanitize_filename("hi\x00\x01there")
        assert "\x00" not in out and "\x01" not in out
        assert "hi" in out and "there" in out


class TestRedact:
    def test_hf_token(self):
        out = redact("Authorization: hf_abcdefghij1234567890abc")
        assert "hf_" not in out
        assert "REDACTED" in out

    def test_bearer_token(self):
        out = redact("Bearer eyJhbGc.payload.sig")
        assert "eyJhbGc" not in out

    def test_user_path(self):
        out = redact("error at /home/duck/secret/file.txt")
        assert "/home/duck" not in out

    def test_truncates(self):
        out = redact("x" * 1000, max_len=50)
        assert len(out) <= 100
        assert "truncated" in out

    def test_none(self):
        assert redact(None) == ""


class TestDeepMerge:
    def test_overrides_scalar(self):
        result = _deep_merge({"a": 1}, {"a": 2})
        assert result == {"a": 2}

    def test_nested_merge(self):
        base = {"a": {"x": 1, "y": 2}}
        override = {"a": {"y": 99, "z": 3}}
        result = _deep_merge(base, override)
        assert result == {"a": {"x": 1, "y": 99, "z": 3}}

    def test_none_override(self):
        assert _deep_merge({"a": 1}, None) == {"a": 1}

    def test_does_not_mutate_base(self):
        base = {"a": {"x": 1}}
        _deep_merge(base, {"a": {"x": 2}})
        assert base == {"a": {"x": 1}}


class TestRetryWithBackoff:
    def test_returns_on_success(self):
        assert retry_with_backoff(lambda: 42, retries=3, base_delay=0) == 42

    def test_retries_then_succeeds(self):
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise ValueError("nope")
            return "ok"

        assert retry_with_backoff(flaky, retries=5, base_delay=0) == "ok"
        assert calls["n"] == 3

    def test_raises_after_exhaustion(self):
        with pytest.raises(RuntimeError, match="failed after"):
            retry_with_backoff(
                lambda: (_ for _ in ()).throw(ValueError("x")),
                retries=2,
                base_delay=0,
            )


class TestSetSeed:
    def test_none_is_noop(self):
        set_seed(None)  # must not raise

    def test_integer_seed(self):
        import random
        set_seed(123)
        a = random.random()
        set_seed(123)
        b = random.random()
        assert a == b


class TestJobDir:
    def test_create_and_cleanup(self, tmp_path):
        job = new_job_dir(base=tmp_path)
        assert job.exists()
        assert job.is_dir()
        (job / "f.txt").write_text("x")
        cleanup_job_dir(job)
        assert not job.exists()

    def test_unique(self, tmp_path):
        a = new_job_dir(base=tmp_path)
        b = new_job_dir(base=tmp_path)
        assert a != b


class TestCheckDiskSpace:
    def test_passes_when_plenty(self, tmp_path):
        check_disk_space(tmp_path, required_mb=1)  # 1 MB always available in tests

    def test_raises_when_insufficient(self, tmp_path):
        with pytest.raises(RuntimeError, match="Insufficient disk space"):
            check_disk_space(tmp_path, required_mb=10**12)
