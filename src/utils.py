"""Utility functions for subtitle generator."""

import logging
import os
import random
import re
import shutil
import time
import uuid
import yaml
from pathlib import Path

logger = logging.getLogger(__name__)


CONFIG_DEFAULTS = {
    "download": {
        "output_dir": "temp",
        "format": "bestaudio/best",
        "max_duration_minutes": 180,
        "cookies_file": None,
    },
    "asr": {
        "model_size": "large-v3-turbo",
        "device": "cuda",
        "compute_type": "int8",
        "language": None,
        "beam_size": 5,
        "vad_filter": True,
        "vad_min_silence_ms": 500,
        "word_timestamps": True,
        "language_confidence_threshold": 0.5,
        "hallucination_filter": True,
    },
    "translation": {
        "device": "cuda",
        "max_length": 512,
        "batch_size": 32,
    },
    "diarization": {
        "model": "speechbrain/spkrec-ecapa-voxceleb",
        "device": "cuda",
        "num_speakers": None,
        "min_segment_duration": 0.3,
        "window_duration": 1.5,
        "step_duration": 0.75,
        # Mean cosine distance below which a clip is judged single-speaker
        # instead of force-clustered. Lower = stricter (more likely to split).
        "single_speaker_distance_threshold": 0.15,
        # Minimum embedding samples required to trust the distance metric.
        "single_speaker_min_samples": 5,
    },
    "preprocessing": {
        "sample_rate": 16000,
        "channels": 1,
    },
    "gpu": {
        "max_vram_usage": 0.85,
    },
    "export": {
        "output_dir": "output",
        "srt_mode": "bilingual",
    },
    "upload": {
        "max_mb": 500,
    },
    "logging": {
        "redact_pii": True,
        "level": "INFO",
        "log_dir": "logs",
        "max_bytes": 5242880,
        "backup_count": 3,
    },
    "reproducibility": {
        "seed": None,
    },
    "runtime": {
        "min_free_disk_mb": 1024,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, returning a new dict.

    A ``None`` value in the override is treated as "not set" and leaves the
    base default in place — this matches YAML files that declare keys
    without values (``language:``) and prevents accidental type changes
    from None to a non-None default downstream.
    """
    result = dict(base)
    for key, val in (override or {}).items():
        if val is None and key in result:
            continue
        if isinstance(val, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = val
    return result


def load_config(config_path: str = None) -> dict:
    """Load YAML config and merge over built-in defaults.

    Missing keys are filled from CONFIG_DEFAULTS so callers can rely on
    the full schema being present.
    """
    if config_path is None:
        config_path = Path(__file__).parent.parent / "config" / "config.yaml"
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
    except FileNotFoundError:
        user_cfg = {}
    if not isinstance(user_cfg, dict):
        raise ValueError(f"Config file is not a mapping: {config_path}")
    return _deep_merge(CONFIG_DEFAULTS, user_cfg)


def format_timestamp(seconds: float) -> str:
    """Convert seconds to HH:MM:SS format."""
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_srt_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp format (HH:MM:SS,mmm).

    Rounds to the nearest millisecond and cascades ms→s→m→h carry-over so
    inputs like 59.9996 become 00:01:00,000 instead of 00:00:60,000.
    """
    total_ms = int(round(max(0.0, float(seconds)) * 1000))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def ensure_dir(path: str):
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def sanitize_filename(title: str) -> str:
    """Clean a string for use as a safe filename.

    Always returns a bare basename — absolute paths, drive letters, and
    parent-directory traversal are stripped so a malicious title can never
    escape the intended output directory.
    """
    raw = title or ""
    # Collapse any path structure first (handles ``../`` and absolute paths).
    raw = Path(raw).name
    clean = re.sub(r'[\x00-\x1f]', ' ', raw)
    clean = re.sub(r'[<>:"/\\|?*]', '', clean)
    clean = clean.replace("..", "_")
    clean = re.sub(r'\s+', '_', clean.strip())
    clean = clean.strip("._")
    if len(clean) > 100:
        clean = clean[:100]
    return clean or "subtitle"


def new_job_dir(base: str = None) -> Path:
    """Create a unique sub-directory for a single processing job.

    Each pipeline run gets its own UUID-named directory so concurrent jobs
    cannot stomp on each other's intermediate files.
    """
    if base is None:
        base = Path(__file__).parent.parent / "temp"
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    job_dir = base / f"job_{uuid.uuid4().hex[:12]}"
    job_dir.mkdir(parents=True, exist_ok=False)
    return job_dir


def cleanup_job_dir(job_dir) -> None:
    """Remove a job directory and everything inside it.

    ignore_errors=True means shutil.rmtree will never raise on transient
    file-in-use issues, but we still catch the outer call so a pathological
    path (permissions, symlink loop) degrades to a warning instead of
    tearing down the request that finally-called us.
    """
    if job_dir is None:
        return
    try:
        shutil.rmtree(job_dir, ignore_errors=True)
    except Exception as e:
        logger.warning("Failed to clean up job dir %s: %s", job_dir, redact(e))


_REDACT_PATTERNS = [
    (re.compile(r'(?i)hf_[A-Za-z0-9]{20,}'), '[REDACTED_HF_TOKEN]'),
    (re.compile(r'(?i)bearer[\s:]+[A-Za-z0-9._\-=]+'), 'Bearer [REDACTED]'),
    (re.compile(r'(?i)(authorization|api[_-]?key|token|password)=[^\s&"\']+'),
     r'\1=[REDACTED]'),
    (re.compile(r'/home/[^/\s]+'), '/home/[USER]'),
    (re.compile(r'/Users/[^/\s]+'), '/Users/[USER]'),
]


def retry_with_backoff(
    func,
    *,
    retries: int = 3,
    base_delay: float = 2.0,
    exceptions: tuple = (Exception,),
    label: str = "operation",
):
    """Call ``func()`` with exponential-backoff retry on failure.

    The HuggingFace hub frequently returns transient 5xx / connection errors
    when many users hit it at once; a short retry chain hides most of these.
    """
    last = None
    for attempt in range(retries):
        try:
            return func()
        except exceptions as e:
            last = e
            if attempt == retries - 1:
                break
            delay = base_delay * (2 ** attempt)
            logger.warning(
                "%s failed (attempt %d/%d): %s. Retrying in %.1fs",
                label, attempt + 1, retries, redact(e), delay,
            )
            time.sleep(delay)
    raise RuntimeError(f"{label} failed after {retries} attempts: {redact(last)}")


def check_disk_space(path, required_mb: int) -> None:
    """Raise RuntimeError if ``path``'s filesystem has less than required free."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(str(target)).free
    free_mb = free_bytes // (1024 * 1024)
    if free_mb < required_mb:
        raise RuntimeError(
            f"Insufficient disk space at {target}: "
            f"{free_mb} MB free, need {required_mb} MB"
        )


def set_seed(seed) -> None:
    """Seed Python/NumPy/Torch RNGs for reproducible runs.

    A ``None`` seed is a no-op so callers can pass the config value directly.
    """
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def redact(text: str, max_len: int = 200) -> str:
    """Strip secrets and user paths from a string for safe logging."""
    if text is None:
        return ""
    s = str(text)
    for pat, repl in _REDACT_PATTERNS:
        s = pat.sub(repl, s)
    if len(s) > max_len:
        s = s[:max_len] + "...[truncated]"
    return s
