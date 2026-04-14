"""ASR module using faster-whisper for speech-to-text conversion."""

import logging
import re
import threading

from faster_whisper import WhisperModel

from .utils import load_config

logger = logging.getLogger(__name__)


# Common Whisper hallucinations on silence/music
_HALLUCINATION_PATTERNS = [
    re.compile(r"^thank(s| you)( for watching)?\.?$", re.I),
    re.compile(r"^subscribe.*$", re.I),
    re.compile(r"^please subscribe.*$", re.I),
    re.compile(r"^bye[.! ]*$", re.I),
    re.compile(r"^\s*$"),
]


def _looks_hallucinated(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    for p in _HALLUCINATION_PATTERNS:
        if p.match(t):
            return True
    # Heavy character repetition (e.g. "아아아아아아" or "la la la la la")
    tokens = t.split()
    if len(tokens) >= 4 and len(set(tokens)) == 1:
        return True
    return False


class Transcriber:
    """Speech-to-text transcription using faster-whisper."""

    def __init__(self, config: dict = None):
        if config is None:
            config = load_config()
        asr_cfg = config["asr"]
        self.language = asr_cfg["language"]
        self.beam_size = asr_cfg["beam_size"]
        self.vad_filter = asr_cfg["vad_filter"]
        self.vad_min_silence_ms = asr_cfg["vad_min_silence_ms"]
        self.word_timestamps = asr_cfg["word_timestamps"]
        self.language_confidence_threshold = asr_cfg.get(
            "language_confidence_threshold", 0.5
        )
        self.hallucination_filter = asr_cfg.get("hallucination_filter", True)

        self.model = WhisperModel(
            asr_cfg["model_size"],
            device=asr_cfg["device"],
            compute_type=asr_cfg["compute_type"]
        )
        # faster-whisper's CTranslate2 backend holds thread-unsafe decoder
        # state, so concurrent Streamlit sessions sharing the cached
        # Transcriber singleton MUST serialize transcribe() calls.
        self._lock = threading.RLock()

    def transcribe(
        self,
        audio_path: str,
        language: str = None,
        progress_callback=None,
        cancel_check=None,
    ) -> list[dict]:
        """Transcribe audio file to text with timestamps.

        Args:
            audio_path: Path to the WAV audio file.
            language: Language code (e.g., 'ko', 'en'). Defaults to config value.
            progress_callback: Optional callable(fraction: float, message: str)
                called as segments stream in.
            cancel_check: Optional callable() -> bool. If it returns True, the
                transcription loop exits early and raises RuntimeError.

        Returns:
            List of segment dicts with keys: start, end, text, words.
        """
        lang = language or self.language

        with self._lock:
            return self._transcribe_locked(audio_path, lang, progress_callback, cancel_check)

    def _transcribe_locked(self, audio_path, lang, progress_callback, cancel_check):
        segments, info = self.model.transcribe(
            audio_path,
            language=lang,
            beam_size=self.beam_size,
            word_timestamps=self.word_timestamps,
            vad_filter=self.vad_filter,
            vad_parameters=dict(
                min_silence_duration_ms=self.vad_min_silence_ms
            ),
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
        )

        # Surface auto-detect confidence
        detected_lang = getattr(info, "language", lang)
        lang_prob = float(getattr(info, "language_probability", 1.0) or 1.0)
        if lang is None and lang_prob < self.language_confidence_threshold:
            logger.warning(
                "Low language detection confidence: %s @ %.2f "
                "(threshold %.2f). Consider specifying --language.",
                detected_lang, lang_prob, self.language_confidence_threshold,
            )

        total_duration = float(getattr(info, "duration", 0.0) or 0.0)

        results = []
        dropped = 0
        for seg in segments:
            if cancel_check and cancel_check():
                raise RuntimeError("Transcription cancelled by user")

            text = seg.text.strip()
            if self.hallucination_filter and _looks_hallucinated(text):
                dropped += 1
                continue

            words = []
            if seg.words:
                words = [
                    {
                        "word": w.word.strip(),
                        "start": w.start,
                        "end": w.end,
                    }
                    for w in seg.words
                ]

            results.append({
                "start": seg.start,
                "end": seg.end,
                "text": text,
                "words": words,
            })

            if progress_callback and total_duration > 0:
                frac = min(0.99, seg.end / total_duration)
                progress_callback(
                    frac,
                    f"Transcribing... {seg.end:.0f}s / {total_duration:.0f}s"
                )

        if dropped:
            logger.info("Filtered %d likely-hallucinated segments", dropped)

        return results

    def release(self):
        """Release model from GPU memory."""
        try:
            if getattr(self, "model", None) is not None:
                del self.model
        finally:
            self.model = None
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
