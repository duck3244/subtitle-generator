"""Translation module using Helsinki-NLP MarianMT models."""

import logging
import threading

import torch
from transformers import MarianMTModel, MarianTokenizer

from .utils import load_config, retry_with_backoff

logger = logging.getLogger(__name__)

# Direct language pair models
LANGUAGE_PAIRS = {
    ("en", "ko"): "Helsinki-NLP/opus-mt-tc-big-en-ko",
    ("en", "ja"): "Helsinki-NLP/opus-mt-en-jap",
    ("en", "zh"): "Helsinki-NLP/opus-mt-en-zh",
    ("en", "es"): "Helsinki-NLP/opus-mt-en-es",
    ("en", "fr"): "Helsinki-NLP/opus-mt-en-fr",
    ("en", "de"): "Helsinki-NLP/opus-mt-en-de",
    ("en", "ru"): "Helsinki-NLP/opus-mt-en-ru",
    ("en", "ar"): "Helsinki-NLP/opus-mt-en-ar",
    ("ko", "en"): "Helsinki-NLP/opus-mt-ko-en",
    ("ja", "en"): "Helsinki-NLP/opus-mt-jap-en",
    ("zh", "en"): "Helsinki-NLP/opus-mt-zh-en",
    ("es", "en"): "Helsinki-NLP/opus-mt-es-en",
    ("fr", "en"): "Helsinki-NLP/opus-mt-fr-en",
    ("de", "en"): "Helsinki-NLP/opus-mt-de-en",
    ("ru", "en"): "Helsinki-NLP/opus-mt-ru-en",
    ("ar", "en"): "Helsinki-NLP/opus-mt-ar-en",
}


class Translator:
    """Multi-language translator using MarianMT."""

    def __init__(self, config: dict = None):
        if config is None:
            config = load_config()
        trans_cfg = config["translation"]
        self.device = torch.device(
            trans_cfg["device"] if torch.cuda.is_available() else "cpu"
        )
        self.max_length = trans_cfg["max_length"]
        self.batch_size = trans_cfg["batch_size"]
        self._model = None
        self._tokenizer = None
        self._loaded_pair = None
        # Serializes model swap + inference so concurrent Streamlit sessions
        # cannot observe a half-loaded pair or cross-contaminate batches.
        self._lock = threading.RLock()

    def _load_model(self, source_lang: str, target_lang: str):
        """Load the appropriate MarianMT model for the language pair."""
        pair = (source_lang, target_lang)

        if self._loaded_pair == pair:
            return

        # Release previous model
        if self._model is not None:
            self.release()

        model_name = LANGUAGE_PAIRS.get(pair)
        if model_name is None:
            raise ValueError(
                f"Unsupported language pair: {source_lang} → {target_lang}. "
                f"Supported pairs: {list(LANGUAGE_PAIRS.keys())}"
            )

        logger.info(f"Loading translation model: {model_name}")
        self._tokenizer = retry_with_backoff(
            lambda: MarianTokenizer.from_pretrained(model_name),
            label=f"download tokenizer {model_name}",
        )
        self._model = retry_with_backoff(
            lambda: MarianMTModel.from_pretrained(model_name).to(self.device),
            label=f"download model {model_name}",
        )
        self._model.eval()
        self._loaded_pair = pair

    def translate_text(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate a single text string."""
        with self._lock:
            self._load_model(source_lang, target_lang)

            inputs = self._tokenizer(
                text, return_tensors="pt",
                padding=True, truncation=True,
                max_length=self.max_length
            ).to(self.device)

            with torch.no_grad():
                outputs = self._model.generate(**inputs, max_length=self.max_length)

            return self._tokenizer.decode(outputs[0], skip_special_tokens=True)

    def translate_segments(
        self,
        segments: list[dict],
        source_lang: str,
        target_lang: str,
    ) -> list[dict]:
        """
        Translate all segments, adding 'translated_text' to each.

        Supports pivot translation through English for unsupported direct pairs.
        """
        with self._lock:
            return self._translate_segments_locked(segments, source_lang, target_lang)

    def _translate_segments_locked(
        self,
        segments: list[dict],
        source_lang: str,
        target_lang: str,
    ) -> list[dict]:
        if source_lang == target_lang:
            logger.info(
                "Source and target languages are identical (%s); "
                "copying text without translation.", source_lang
            )
            for seg in segments:
                seg["translated_text"] = seg.get("text", "")
            return segments

        pair = (source_lang, target_lang)
        needs_pivot = pair not in LANGUAGE_PAIRS

        if needs_pivot:
            # Pivot through English
            if (source_lang, "en") not in LANGUAGE_PAIRS:
                raise ValueError(
                    f"Cannot translate {source_lang} → {target_lang}: "
                    f"no path through English pivot."
                )
            if ("en", target_lang) not in LANGUAGE_PAIRS:
                raise ValueError(
                    f"Cannot translate {source_lang} → {target_lang}: "
                    f"no English → {target_lang} model available."
                )
            logger.warning(
                f"Direct model not available for {source_lang} → {target_lang}. "
                f"Using pivot translation through English (quality may degrade)."
            )
            segments = self._batch_translate(segments, source_lang, "en", "text", "_pivot_en")
            segments = self._batch_translate(segments, "en", target_lang, "_pivot_en", "translated_text")
            # Clean up pivot field
            for seg in segments:
                seg.pop("_pivot_en", None)
        else:
            segments = self._batch_translate(segments, source_lang, target_lang, "text", "translated_text")

        return segments

    def _batch_translate(
        self,
        segments: list[dict],
        source_lang: str,
        target_lang: str,
        input_key: str,
        output_key: str,
    ) -> list[dict]:
        """Batch-translate segments for throughput.

        Empty/whitespace-only inputs are passed through as empty strings so
        the tokenizer never sees a degenerate batch. Writes go back by
        positional index captured at batch build time, so a re-entry (e.g.
        pivot second pass) cannot cross-wire indices.
        """
        self._load_model(source_lang, target_lang)

        translatable_idx = [
            i for i, seg in enumerate(segments)
            if (seg.get(input_key) or "").strip()
        ]
        translatable_set = set(translatable_idx)
        for i, seg in enumerate(segments):
            if i not in translatable_set:
                seg[output_key] = ""

        for batch_start in range(0, len(translatable_idx), self.batch_size):
            idx_batch = translatable_idx[batch_start:batch_start + self.batch_size]
            batch = [segments[i][input_key] for i in idx_batch]

            inputs = self._tokenizer(
                batch, return_tensors="pt",
                padding=True, truncation=True,
                max_length=self.max_length
            ).to(self.device)

            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs, max_length=self.max_length
                )

            translations = self._tokenizer.batch_decode(
                outputs, skip_special_tokens=True
            )

            for j, trans in enumerate(translations):
                segments[idx_batch[j]][output_key] = trans

            del inputs, outputs

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return segments

    def get_supported_pairs(self) -> list[tuple[str, str]]:
        """Return list of supported language pairs."""
        return list(LANGUAGE_PAIRS.keys())

    def release(self):
        """Release model from GPU memory.

        Safe to call from any state — attribute rebind + empty_cache are
        always executed, even if the initial `del` raises, so a partial
        failure can't strand the tokenizer on GPU.
        """
        try:
            if self._model is not None:
                del self._model
            if self._tokenizer is not None:
                del self._tokenizer
        finally:
            self._model = None
            self._tokenizer = None
            self._loaded_pair = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
