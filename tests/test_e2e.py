"""End-to-end smoke tests against real fixture audio.

These tests are skipped unless the fixture files exist. Run
`python scripts/fetch_test_data.py` to populate them. Marked with both
`e2e` and `gpu` so they can be excluded from fast unit-test runs:

    pytest -m "not e2e"        # skip end-to-end (default for CI)
    pytest -m e2e              # run only end-to-end
"""

import os
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"

LIBRISPEECH = FIXTURES / "librispeech_sample.flac"
CV_KO = FIXTURES / "commonvoice_ko_sample.mp3"
CV_EN = FIXTURES / "commonvoice_en_sample.mp3"


pytestmark = [pytest.mark.e2e, pytest.mark.gpu]


def _require(path: Path):
    if path.exists():
        return
    msg = (
        f"fixture missing: {path.name}. "
        f"Run `python scripts/fetch_test_data.py` to populate."
    )
    # Set REQUIRE_FIXTURES=1 in CI to turn silent skips into failures.
    if os.environ.get("REQUIRE_FIXTURES") == "1":
        pytest.fail(msg)
    pytest.skip(msg)


@pytest.fixture(scope="module")
def config():
    from src.utils import load_config
    return load_config()


@pytest.fixture(scope="module")
def transcriber(config):
    from src.transcriber import Transcriber
    return Transcriber(config)


@pytest.fixture
def preprocessed_wav(tmp_path, config):
    """Convert a fixture file to 16 kHz mono WAV via the real preprocessor."""
    from src.preprocessor import AudioPreprocessor

    def _convert(src: Path) -> str:
        _require(src)
        pre = AudioPreprocessor(config, job_dir=tmp_path)
        return pre.process(str(src))

    return _convert


def test_transcribe_english_librispeech(transcriber, preprocessed_wav):
    wav = preprocessed_wav(LIBRISPEECH)
    segments = transcriber.transcribe(wav, language="en")
    assert len(segments) > 0
    full = " ".join(s["text"] for s in segments).lower()
    assert any(c.isalpha() for c in full), "expected alphabetic transcription"
    assert all(s["end"] >= s["start"] for s in segments)


def test_transcribe_english_commonvoice(transcriber, preprocessed_wav):
    wav = preprocessed_wav(CV_EN)
    segments = transcriber.transcribe(wav, language="en")
    assert len(segments) > 0
    assert sum(len(s["text"]) for s in segments) > 0


def test_transcribe_korean_commonvoice(transcriber, preprocessed_wav):
    wav = preprocessed_wav(CV_KO)
    segments = transcriber.transcribe(wav, language="ko")
    assert len(segments) > 0
    full = "".join(s["text"] for s in segments)
    assert any("\uac00" <= ch <= "\ud7a3" for ch in full), \
        "expected Hangul characters in Korean transcription"


def test_export_srt_roundtrip(transcriber, preprocessed_wav, tmp_path):
    from src.exporter import Exporter

    wav = preprocessed_wav(LIBRISPEECH)
    segments = transcriber.transcribe(wav, language="en")

    exporter = Exporter(str(tmp_path))
    srt_path = exporter.export_srt(segments, filename="e2e", mode="original")
    content = Path(srt_path).read_text(encoding="utf-8")

    assert content.startswith("1\n")
    assert "-->" in content
    lines = [ln for ln in content.splitlines() if " --> " in ln]
    assert len(lines) == len(
        [s for s in segments if s["text"].strip()]
    ) or len(lines) > 0
