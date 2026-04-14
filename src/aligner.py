"""Alignment module for matching ASR segments with speaker diarization results."""

from .utils import format_timestamp


class Aligner:
    """Align transcription segments with speaker diarization segments."""

    def align(
        self,
        transcription_segments: list[dict],
        diarization_segments: list[dict],
    ) -> list[dict]:
        """
        Match each ASR segment to the speaker with maximum temporal overlap.

        Args:
            transcription_segments: ASR results with start, end, text, words.
            diarization_segments: Diarization results with start, end, speaker.

        Returns:
            List of aligned dicts with: start, end, speaker, text.
        """
        aligned = []
        for seg in transcription_segments:
            best_speaker = self._find_best_speaker(
                seg["start"], seg["end"], diarization_segments
            )
            aligned.append({
                "start": seg["start"],
                "end": seg["end"],
                "speaker": best_speaker,
                "text": seg["text"],
            })

        aligned = self._merge_consecutive(aligned)
        return aligned

    def _find_best_speaker(
        self,
        start: float,
        end: float,
        diar_segments: list[dict],
    ) -> str:
        """Find the speaker with maximum overlap for a given time range."""
        max_overlap = 0.0
        best_speaker = "UNKNOWN"

        for d in diar_segments:
            overlap = min(end, d["end"]) - max(start, d["start"])
            if overlap <= 0:
                continue
            if overlap > max_overlap or (
                overlap == max_overlap and d["speaker"] < best_speaker
            ):
                max_overlap = overlap
                best_speaker = d["speaker"]

        return best_speaker

    def _merge_consecutive(self, aligned: list[dict]) -> list[dict]:
        """Merge consecutive segments from the same speaker."""
        if not aligned:
            return aligned

        merged = [aligned[0].copy()]
        for seg in aligned[1:]:
            if seg["speaker"] == merged[-1]["speaker"]:
                merged[-1]["end"] = seg["end"]
                merged[-1]["text"] += " " + seg["text"]
            else:
                merged.append(seg.copy())

        return merged

    def format_transcript(
        self,
        aligned_segments: list[dict],
        speaker_names: dict[str, str] = None,
    ) -> str:
        """Format aligned segments into readable transcript."""
        lines = []
        for seg in aligned_segments:
            ts = format_timestamp(seg["start"])
            speaker = seg["speaker"]
            if speaker_names and speaker in speaker_names:
                speaker = speaker_names[speaker]
            lines.append(f"[{ts}] {speaker}: {seg['text']}")

        return "\n".join(lines)
