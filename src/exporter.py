"""Export module for saving subtitles in SRT and other formats."""

import json
import logging
from pathlib import Path

from .utils import format_srt_timestamp, ensure_dir

logger = logging.getLogger(__name__)

_MIN_DURATION = 0.05  # seconds — SRT players choke on near-zero cues


def _sanitize_segments(segments: list[dict]) -> list[dict]:
    """Return a copy of segments with valid, non-overlapping timestamps.

    - Negative timestamps are clamped to 0.
    - Zero-or-negative durations are extended to _MIN_DURATION.
    - Overlapping cues are nudged so each start >= previous end.
    - Segments with empty text are dropped.
    """
    cleaned = []
    prev_end = 0.0
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text and not (seg.get("translated_text") or "").strip():
            continue
        start = max(0.0, float(seg.get("start", 0.0)))
        end = max(0.0, float(seg.get("end", 0.0)))
        if end <= start:
            end = start + _MIN_DURATION
        if start < prev_end:
            shift = prev_end - start
            start = prev_end
            end = end + shift
        new_seg = dict(seg)
        new_seg["start"] = start
        new_seg["end"] = end
        cleaned.append(new_seg)
        prev_end = end
    if len(cleaned) != len(segments):
        logger.info(
            "Exporter dropped %d empty segments, kept %d",
            len(segments) - len(cleaned),
            len(cleaned),
        )
    return cleaned


class Exporter:
    """Export transcription results as subtitle files."""

    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        ensure_dir(str(self.output_dir))

    def export_srt(
        self,
        segments: list[dict],
        filename: str = "subtitle",
        mode: str = "original",
        speaker_names: dict[str, str] = None,
    ) -> str:
        """
        Export segments as SRT subtitle file.

        Args:
            segments: List of segment dicts (start, end, text, optionally
                      translated_text, speaker).
            filename: Output filename without extension.
            mode: 'original', 'translated', or 'bilingual'.
            speaker_names: Optional speaker ID to name mapping.

        Returns:
            Path to the generated SRT file.
        """
        segments = _sanitize_segments(segments)
        lines = []
        for i, seg in enumerate(segments, 1):
            start_ts = format_srt_timestamp(seg["start"])
            end_ts = format_srt_timestamp(seg["end"])

            lines.append(str(i))
            lines.append(f"{start_ts} --> {end_ts}")

            # Build subtitle text
            text_parts = []

            # Speaker label (only when diarization is used)
            speaker_prefix = ""
            if "speaker" in seg:
                speaker = seg["speaker"]
                if speaker_names and speaker in speaker_names:
                    speaker = speaker_names[speaker]
                speaker_prefix = f"[{speaker}] "

            if mode == "original":
                text_parts.append(f"{speaker_prefix}{seg['text']}")
            elif mode == "translated" and "translated_text" in seg:
                text_parts.append(f"{speaker_prefix}{seg['translated_text']}")
            elif mode == "bilingual" and "translated_text" in seg:
                text_parts.append(f"{speaker_prefix}{seg['text']}")
                text_parts.append(seg["translated_text"])
            else:
                text_parts.append(f"{speaker_prefix}{seg['text']}")

            lines.append("\n".join(text_parts))
            lines.append("")

        path = self.output_dir / f"{filename}.srt"
        path.write_text("\n".join(lines), encoding="utf-8")
        return str(path)

    def export_json(
        self,
        segments: list[dict],
        metadata: dict = None,
        filename: str = "subtitle",
    ) -> str:
        """Export segments as JSON file."""
        data = {
            "metadata": metadata or {},
            "segments": segments,
        }
        path = self.output_dir / f"{filename}.json"
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        return str(path)

    def export_txt(
        self,
        segments: list[dict],
        filename: str = "subtitle",
    ) -> str:
        """Export as plain text transcript."""
        lines = [seg["text"] for seg in segments]
        path = self.output_dir / f"{filename}.txt"
        path.write_text("\n".join(lines), encoding="utf-8")
        return str(path)
