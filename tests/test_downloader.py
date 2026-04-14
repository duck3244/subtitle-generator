"""Tests for src/downloader.py — pure logic, no network calls."""

import pytest

from src.downloader import YouTubeDownloader


@pytest.fixture
def downloader(tmp_path):
    cfg = {
        "download": {
            "output_dir": str(tmp_path),
            "format": "bestaudio/best",
            "max_duration_minutes": 60,
            "cookies_file": None,
        }
    }
    return YouTubeDownloader(cfg, job_dir=tmp_path)


class TestValidateUrl:
    @pytest.mark.parametrize("url", [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "http://youtube.com/watch?v=abc123_-",
        "https://youtu.be/abcdEFG1234",
        "https://www.youtube.com/shorts/xyz789",
    ])
    def test_valid(self, downloader, url):
        assert downloader.validate_url(url) is True

    @pytest.mark.parametrize("url", [
        "",
        "not a url",
        "https://vimeo.com/12345",
        "https://example.com/watch?v=abc",
        "ftp://youtube.com/watch?v=abc",
    ])
    def test_invalid(self, downloader, url):
        assert downloader.validate_url(url) is False
