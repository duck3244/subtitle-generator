"""AI Subtitle Generator - CLI entry point."""

import argparse
import logging
import sys
import time
from pathlib import Path

from src.logging_setup import setup_logging
from src.utils import (
    check_disk_space,
    cleanup_job_dir,
    load_config,
    new_job_dir,
    redact,
    sanitize_filename,
    set_seed,
)

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI-based automatic subtitle generator"
    )

    # Input source (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--url", help="YouTube video URL")
    input_group.add_argument("--file", help="Local audio/video file path")

    # Language settings
    parser.add_argument(
        "--language", default=None,
        help="Source language code (e.g., ko, en). Default: auto-detect"
    )
    parser.add_argument(
        "--translate-to", default=None,
        help="Target language for translation (e.g., ko, en, ja)"
    )

    # Subtitle output mode
    parser.add_argument(
        "--mode", choices=["original", "translated", "bilingual"],
        default="original",
        help="SRT output mode (default: original)"
    )

    # Speaker diarization
    parser.add_argument(
        "--diarize", action="store_true",
        help="Enable speaker diarization"
    )
    parser.add_argument(
        "--num-speakers", type=int, default=None,
        help="Number of speakers (for diarization)"
    )

    # Output
    parser.add_argument(
        "--output", default=None,
        help="Output filename (without extension)"
    )
    parser.add_argument(
        "--output-dir", default="output",
        help="Output directory (default: output)"
    )

    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config()
    log_cfg = config.get("logging", {})
    setup_logging(
        level=log_cfg.get("level", "INFO"),
        log_dir=log_cfg.get("log_dir"),
        max_bytes=log_cfg.get("max_bytes", 5 * 1024 * 1024),
        backup_count=log_cfg.get("backup_count", 3),
    )
    start_time = time.time()

    set_seed(config.get("reproducibility", {}).get("seed"))

    audio_path = None
    title = "subtitle"
    job_dir = new_job_dir()
    check_disk_space(
        job_dir, config.get("runtime", {}).get("min_free_disk_mb", 1024)
    )

    try:
        if args.url:
            logger.info("[1/5] YouTube 오디오 다운로드 중...")
            from src.downloader import YouTubeDownloader

            downloader = YouTubeDownloader(config, job_dir=job_dir)
            result = downloader.download(
                args.url,
                progress_callback=lambda p, m: logger.info(m)
            )
            audio_path = result["audio_path"]
            title = sanitize_filename(result["title"])
            safe_title = redact(result["title"], max_len=80)
            logger.info(f"  다운로드 완료: {safe_title} ({result['duration'] // 60}분)")
        else:
            logger.info("[1/5] 로컬 파일 로드 중...")
            audio_path = args.file
            if not Path(audio_path).exists():
                logger.error("파일을 찾을 수 없습니다")
                sys.exit(1)
            title = sanitize_filename(Path(audio_path).stem)

        output_name = args.output or title

        logger.info("[2/5] 오디오 전처리 중...")
        from src.preprocessor import AudioPreprocessor

        preprocessor = AudioPreprocessor(config, job_dir=job_dir)
        processed_path = preprocessor.process(audio_path)
        audio_info = preprocessor.get_audio_info(processed_path)
        logger.info(f"  전처리 완료 (길이: {audio_info['duration']:.0f}초)")

        logger.info("[3/5] 음성인식(STT) 중...")
        from src.transcriber import Transcriber

        transcriber = Transcriber(config)
        segments = transcriber.transcribe(processed_path, language=args.language)
        transcriber.release()
        logger.info(f"  음성인식 완료: {len(segments)}개 세그먼트")

        if args.diarize:
            logger.info("[4/5] 화자분리 중...")
            from src.diarizer import Diarizer
            from src.aligner import Aligner

            diarizer = Diarizer(config)
            diar_segments = diarizer.diarize(
                processed_path, num_speakers=args.num_speakers
            )
            diarizer.release()

            aligner = Aligner()
            segments = aligner.align(segments, diar_segments)
            n_speakers = len(set(s["speaker"] for s in segments))
            logger.info(f"  화자분리 완료: {n_speakers}명 감지")
        else:
            logger.info("[4/5] 화자분리 건너뜀")

        srt_mode = args.mode
        if args.translate_to:
            logger.info(f"[5/5] 번역 중 (→ {args.translate_to})...")
            from src.translator import Translator

            source_lang = args.language or "en"
            translator = Translator(config)
            segments = translator.translate_segments(
                segments, source_lang, args.translate_to
            )
            translator.release()
            logger.info(f"  번역 완료: {len(segments)}개 세그먼트")

            if srt_mode == "original":
                srt_mode = "bilingual"
        else:
            logger.info("[5/5] 번역 건너뜀")

        from src.exporter import Exporter

        exporter = Exporter(args.output_dir)
        srt_path = exporter.export_srt(
            segments, filename=output_name, mode=srt_mode
        )

        elapsed = time.time() - start_time
        logger.info(f"\n{'=' * 50}")
        logger.info(f"자막 생성 완료!")
        logger.info(f"  출력 파일: {srt_path}")
        logger.info(f"  소요 시간: {elapsed:.1f}초")
        logger.info(f"{'=' * 50}")

    except KeyboardInterrupt:
        logger.info("\n사용자에 의해 중단됨")
        sys.exit(1)
    except Exception as e:
        logger.exception("오류 발생")
        logger.error(f"오류 요약: {redact(e)}")
        sys.exit(1)
    finally:
        cleanup_job_dir(job_dir)


if __name__ == "__main__":
    main()
