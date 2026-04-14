"""YouTube audio downloader using yt-dlp."""

import logging
import re
import time
from pathlib import Path

from .utils import load_config, ensure_dir, sanitize_filename, redact

logger = logging.getLogger(__name__)

YOUTUBE_URL_PATTERN = re.compile(
    r'(https?://)?(www\.)?(youtube\.com/watch\?v=|youtu\.be/|youtube\.com/shorts/)[\w-]+'
)


class YouTubeDownloader:
    """Download audio from YouTube videos using yt-dlp."""

    def __init__(self, config: dict = None, job_dir=None):
        if config is None:
            config = load_config()
        dl_cfg = config["download"]
        if job_dir is not None:
            self.output_dir = Path(job_dir)
        else:
            self.output_dir = Path(__file__).parent.parent / dl_cfg["output_dir"]
        ensure_dir(str(self.output_dir))
        self.format = dl_cfg["format"]
        self.max_duration = dl_cfg["max_duration_minutes"] * 60
        self.cookies_file = dl_cfg.get("cookies_file")

    def validate_url(self, url: str) -> bool:
        """Check if the URL is a valid YouTube URL."""
        return bool(YOUTUBE_URL_PATTERN.match(url))

    def get_info(self, url: str) -> dict:
        """Fetch video metadata without downloading.

        Rejects playlists, livestreams, and clearly-unsupported entries up
        front so the user gets an actionable error before yt-dlp burns time.
        """
        import yt_dlp

        opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "noplaylist": True,
        }
        if self.cookies_file:
            opts["cookiefile"] = self.cookies_file

        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)

        if info.get("_type") == "playlist" or "entries" in info:
            raise ValueError(
                "Playlist URLs are not supported. Pass a single video URL."
            )
        if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
            raise ValueError(
                "Livestreams and upcoming streams are not supported."
            )
        if info.get("age_limit", 0) >= 18 and not self.cookies_file:
            raise ValueError(
                "Age-restricted video. Provide a cookies.txt via "
                "download.cookies_file in config.yaml."
            )

        duration = info.get("duration", 0)
        if not duration:
            raise ValueError("Video duration unavailable; refusing to proceed.")

        return {
            "title": info.get("title", "Unknown"),
            "duration": duration,
            "language": info.get("language"),
            "uploader": info.get("uploader"),
        }

    def download(self, url: str, progress_callback=None) -> dict:
        """
        Download audio from a YouTube URL with retry logic.

        Args:
            url: YouTube video URL.
            progress_callback: Optional callable(percent, status_msg).

        Returns:
            Dict with keys: audio_path, title, duration, language.

        Raises:
            ValueError: If URL is invalid or video exceeds max duration.
            RuntimeError: If download fails after retries.
        """
        if not self.validate_url(url):
            raise ValueError(f"Invalid YouTube URL: {url}")

        info = self.get_info(url)
        if info["duration"] > self.max_duration:
            max_min = self.max_duration // 60
            raise ValueError(
                f"Video duration ({info['duration'] // 60}min) exceeds "
                f"maximum allowed ({max_min}min)."
            )

        filename = sanitize_filename(info["title"])
        output_template = str(self.output_dir / f"{filename}.%(ext)s")

        opts = {
            "format": self.format,
            "outtmpl": output_template,
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "0",
            }],
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "socket_timeout": 30,
        }
        if self.cookies_file:
            opts["cookiefile"] = self.cookies_file

        if progress_callback:
            def hook(d):
                if d["status"] == "downloading":
                    total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                    downloaded = d.get("downloaded_bytes", 0)
                    if total > 0:
                        pct = downloaded / total * 100
                        progress_callback(pct, f"Downloading: {pct:.0f}%")
                elif d["status"] == "finished":
                    progress_callback(100, "Download complete, converting...")

            opts["progress_hooks"] = [hook]

        # Retry with exponential backoff
        delays = [5, 15, 45]
        last_error = None

        import yt_dlp

        # Only retry on transient network/yt-dlp errors. Everything else
        # (KeyboardInterrupt, SystemExit, programming bugs) must propagate.
        retryable = (
            yt_dlp.utils.DownloadError,
            ConnectionError,
            TimeoutError,
            OSError,
        )
        for attempt in range(len(delays) + 1):
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    ydl.download([url])

                audio_path = self.output_dir / f"{filename}.wav"
                if not audio_path.exists():
                    raise RuntimeError(
                        f"Download completed but output file not found: {audio_path}"
                    )

                return {
                    "audio_path": str(audio_path),
                    "title": info["title"],
                    "duration": info["duration"],
                    "language": info.get("language"),
                }

            except retryable as e:
                last_error = e
                if attempt < len(delays):
                    delay = delays[attempt]
                    logger.warning(
                        f"Download attempt {attempt + 1} failed: {redact(e)}. "
                        f"Retrying in {delay}s..."
                    )
                    time.sleep(delay)

        raise RuntimeError(
            f"Download failed after {len(delays) + 1} attempts. "
            f"Last error: {redact(last_error)}\n"
            f"Try updating yt-dlp: pip install --upgrade yt-dlp"
        )

    def cleanup(self, audio_path: str):
        """Remove downloaded audio file."""
        path = Path(audio_path)
        if path.exists():
            path.unlink()
            logger.info(f"Cleaned up: {path}")
