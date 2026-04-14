"""Streamlit web UI for AI Subtitle Generator."""

import logging
import tempfile
import time
import traceback
from pathlib import Path

import streamlit as st

from src.logging_setup import setup_logging
from src.utils import (
    check_disk_space,
    cleanup_job_dir,
    format_srt_timestamp,
    load_config,
    new_job_dir,
    redact,
    sanitize_filename,
    set_seed,
)

logger = logging.getLogger(__name__)


st.set_page_config(
    page_title="AI Subtitle Generator",
    page_icon="CC",
    layout="wide",
)


@st.cache_resource
def _cached_config():
    """Cached YAML load. Logging setup lives outside the cache so that
    level changes on rerun are picked up and the handler is installed
    exactly once per process."""
    return load_config()


_LOGGING_INITIALIZED = {"done": False}


def get_config():
    cfg = _cached_config()
    if not _LOGGING_INITIALIZED["done"]:
        log_cfg = cfg.get("logging", {})
        setup_logging(
            level=log_cfg.get("level", "INFO"),
            log_dir=log_cfg.get("log_dir"),
            max_bytes=log_cfg.get("max_bytes", 5 * 1024 * 1024),
            backup_count=log_cfg.get("backup_count", 3),
        )
        _LOGGING_INITIALIZED["done"] = True
    return cfg


# Model singletons are shared across Streamlit sessions. Each model class
# owns a threading.Lock that serializes inference, so concurrent users
# observe sequential throughput but never cross-contaminated state.
@st.cache_resource
def get_transcriber():
    from src.transcriber import Transcriber
    return Transcriber(get_config())


@st.cache_resource
def get_diarizer():
    from src.diarizer import Diarizer
    return Diarizer(get_config())


@st.cache_resource
def get_translator():
    from src.translator import Translator
    return Translator(get_config())


def init_session_state():
    defaults = {
        "segments": None,
        "metadata": None,
        "title": None,
        "mode": "original",
        "processing": False,
        "cancel_requested": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


class CancelledError(RuntimeError):
    """Raised when the user cancels a running pipeline."""


def _check_cancel():
    if st.session_state.get("cancel_requested"):
        raise CancelledError("Cancelled by user")


def render_sidebar():
    st.sidebar.title("AI Subtitle Generator")

    cfg = get_config()
    max_mb = cfg.get("upload", {}).get("max_mb", 500)

    input_method = st.sidebar.radio("Input Method", ["YouTube URL", "File Upload"])

    url = None
    uploaded_file = None
    if input_method == "YouTube URL":
        url = st.sidebar.text_input("YouTube URL", placeholder="https://youtube.com/watch?v=...")
    else:
        uploaded_file = st.sidebar.file_uploader(
            f"Upload audio/video (max {max_mb} MB)",
            type=["mp3", "wav", "flac", "ogg", "mp4", "webm", "m4a"],
        )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Language")

    source_lang = st.sidebar.selectbox(
        "Source Language",
        ["auto", "ko", "en", "ja", "zh", "es", "fr", "de", "ru", "ar"],
        index=0,
        help="auto = auto-detect"
    )

    enable_translation = st.sidebar.checkbox("Enable Translation", value=False)

    target_lang = None
    srt_mode = "original"
    if enable_translation:
        target_lang = st.sidebar.selectbox(
            "Target Language",
            ["ko", "en", "ja", "zh", "es", "fr", "de", "ru", "ar"],
            index=0,
        )
        srt_mode = st.sidebar.radio(
            "Subtitle Mode",
            ["bilingual", "original", "translated"],
            index=0,
        )

    st.sidebar.markdown("---")
    enable_diarization = st.sidebar.checkbox("Enable Speaker Diarization", value=False)

    num_speakers = None
    if enable_diarization:
        speaker_option = st.sidebar.selectbox(
            "Number of Speakers",
            ["Auto (2)", "2", "3", "4", "5", "6"],
        )
        num_speakers = None if speaker_option.startswith("Auto") else int(speaker_option)

    run_button = st.sidebar.button(
        "Generate Subtitles", use_container_width=True, type="primary"
    )

    return {
        "url": url,
        "uploaded_file": uploaded_file,
        "source_lang": source_lang if source_lang != "auto" else None,
        "target_lang": target_lang,
        "srt_mode": srt_mode,
        "enable_diarization": enable_diarization,
        "num_speakers": num_speakers,
        "run_button": run_button,
        "max_mb": max_mb,
    }


def process_subtitle(params, progress_bar, status_text):
    """Run the full subtitle generation pipeline inside an isolated job dir."""
    config = get_config()
    set_seed(config.get("reproducibility", {}).get("seed"))
    job_dir = new_job_dir()
    check_disk_space(
        job_dir, config.get("runtime", {}).get("min_free_disk_mb", 1024)
    )
    title = "subtitle"

    try:
        _check_cancel()
        # Step 1: Get audio
        if params["url"]:
            status_text.text("[1/5] YouTube downloading...")
            progress_bar.progress(0.05)
            from src.downloader import YouTubeDownloader

            downloader = YouTubeDownloader(config, job_dir=job_dir)
            result = downloader.download(params["url"])
            audio_path = result["audio_path"]
            title = sanitize_filename(result["title"])
            metadata = {
                "title": result["title"],
                "duration": result["duration"],
                "source": "youtube",
            }
        else:
            status_text.text("[1/5] Loading uploaded file...")
            progress_bar.progress(0.05)
            upload = params["uploaded_file"]
            suffix = Path(upload.name).suffix
            # delete=False is required on Windows so we can reopen by name;
            # the surrounding finally: cleanup_job_dir(job_dir) still wipes
            # the file because it lives inside job_dir.
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=suffix, dir=str(job_dir)
            ) as tmp:
                upload.seek(0)
                for chunk in iter(lambda: upload.read(1024 * 1024), b""):
                    tmp.write(chunk)
                audio_path = tmp.name
            title = sanitize_filename(Path(upload.name).stem)
            metadata = {"title": title, "source": "upload"}

        _check_cancel()
        # Step 2: Preprocess
        status_text.text("[2/5] Audio preprocessing (FFmpeg)...")
        progress_bar.progress(0.15)
        from src.preprocessor import AudioPreprocessor

        preprocessor = AudioPreprocessor(config, job_dir=job_dir)
        processed_path = preprocessor.process(audio_path)
        audio_info = preprocessor.get_audio_info(processed_path)
        metadata["duration"] = audio_info["duration"]

        _check_cancel()
        # Step 3: STT (cached singleton, streaming progress)
        status_text.text("[3/5] Speech recognition (faster-whisper)...")
        progress_bar.progress(0.30)
        transcriber = get_transcriber()

        last_ui_update = [0.0]

        def _stt_progress(frac, msg):
            now = time.monotonic()
            if now - last_ui_update[0] < 0.1 and frac < 0.99:
                return
            last_ui_update[0] = now
            progress_bar.progress(0.30 + frac * 0.25)
            status_text.text(f"[3/5] {msg}")

        segments = transcriber.transcribe(
            processed_path,
            language=params["source_lang"],
            progress_callback=_stt_progress,
            cancel_check=lambda: st.session_state.get("cancel_requested", False),
        )

        _check_cancel()
        # Step 4: Diarization (optional, cached singleton)
        if params["enable_diarization"]:
            status_text.text("[4/5] Speaker diarization...")
            progress_bar.progress(0.55)
            from src.aligner import Aligner

            diarizer = get_diarizer()
            diar_segments = diarizer.diarize(
                processed_path, num_speakers=params["num_speakers"]
            )

            aligner = Aligner()
            segments = aligner.align(segments, diar_segments)
        else:
            status_text.text("[4/5] Skipping diarization...")
            progress_bar.progress(0.55)

        _check_cancel()
        # Step 5: Translation (optional, cached singleton)
        if params["target_lang"]:
            status_text.text(f"[5/5] Translating (-> {params['target_lang']})...")
            progress_bar.progress(0.75)
            source = params["source_lang"] or "en"
            translator = get_translator()
            segments = translator.translate_segments(
                segments, source, params["target_lang"]
            )
        else:
            status_text.text("[5/5] Skipping translation...")
            progress_bar.progress(0.75)

        progress_bar.progress(1.0)
        status_text.text("Complete!")

        return segments, metadata, title

    finally:
        cleanup_job_dir(job_dir)


def render_subtitle_preview(segments, mode):
    """Render subtitle preview with timestamps."""
    for i, seg in enumerate(segments[:50], 1):
        start = format_srt_timestamp(seg["start"])
        end = format_srt_timestamp(seg["end"])

        speaker_html = ""
        if "speaker" in seg:
            speaker_html = (
                f'<span style="color: #4ECDC4; font-weight: bold;">'
                f'[{seg["speaker"]}]</span> '
            )

        text_html = seg["text"]
        if mode == "translated" and "translated_text" in seg:
            text_html = seg["translated_text"]
        elif mode == "bilingual" and "translated_text" in seg:
            text_html = (
                f'{seg["text"]}<br/>'
                f'<span style="color: #96CEB4;">{seg["translated_text"]}</span>'
            )

        st.markdown(
            f'<div style="margin-bottom: 8px; padding: 6px; '
            f'border-left: 3px solid #555; word-wrap: break-word;">'
            f'<span style="color: gray; font-size: 0.8em;">'
            f'{i}. {start} --> {end}</span><br/>'
            f'{speaker_html}{text_html}</div>',
            unsafe_allow_html=True,
        )

    if len(segments) > 50:
        st.info(f"Showing 50 / {len(segments)} segments. Download SRT for full subtitles.")


def render_downloads(segments, metadata, title, mode):
    """Render download buttons for subtitle files."""
    from src.exporter import Exporter

    exporter = Exporter("output")

    st.subheader("Download")
    col1, col2, col3 = st.columns(3)

    srt_path = exporter.export_srt(segments, filename=title, mode=mode)
    with col1:
        with open(srt_path, "r", encoding="utf-8") as f:
            st.download_button(
                "SRT Subtitle", f.read(),
                f"{title}.srt", mime="text/srt"
            )

    txt_path = exporter.export_txt(segments, filename=title)
    with col2:
        with open(txt_path, "r", encoding="utf-8") as f:
            st.download_button(
                "TXT Transcript", f.read(),
                f"{title}.txt", mime="text/plain"
            )

    json_path = exporter.export_json(segments, metadata=metadata, filename=title)
    with col3:
        with open(json_path, "r", encoding="utf-8") as f:
            st.download_button(
                "JSON Data", f.read(),
                f"{title}.json", mime="application/json"
            )


def main():
    init_session_state()
    params = render_sidebar()

    st.title("AI Subtitle Generator")
    st.caption(
        "YouTube URL or audio/video file -> multi-language subtitles (.srt)"
    )

    if params["run_button"]:
        if not params["url"] and not params["uploaded_file"]:
            st.warning("Please enter a YouTube URL or upload a file.")
        elif params["uploaded_file"] is not None and (
            params["uploaded_file"].size > params["max_mb"] * 1024 * 1024
        ):
            st.error(
                f"Uploaded file is too large "
                f"({params['uploaded_file'].size / (1024 * 1024):.1f} MB). "
                f"Maximum allowed: {params['max_mb']} MB."
            )
        else:
            st.session_state["cancel_requested"] = False
            st.session_state["processing"] = True
            progress_bar = st.progress(0)
            status_text = st.empty()
            cancel_slot = st.empty()
            cancel_slot.button(
                "Cancel",
                key="cancel_btn",
                on_click=lambda: st.session_state.update(cancel_requested=True),
            )

            try:
                with st.spinner("Processing..."):
                    segments, metadata, title = process_subtitle(
                        params, progress_bar, status_text
                    )
                    st.session_state["segments"] = segments
                    st.session_state["metadata"] = metadata
                    st.session_state["title"] = title
                    st.session_state["mode"] = params["srt_mode"]

                st.success(
                    f"Subtitle generation complete! "
                    f"({len(segments)} segments, "
                    f"{metadata.get('duration', 0):.0f}s)"
                )
            except CancelledError:
                logger.info("Pipeline cancelled by user")
                st.warning("Cancelled. Partial work has been discarded.")
            except Exception as e:
                logger.exception("Pipeline failed")
                st.error(f"Subtitle generation failed: {redact(e)}")
                with st.expander("Error details"):
                    st.code(redact(traceback.format_exc(), max_len=4000))
            finally:
                st.session_state["processing"] = False
                st.session_state["cancel_requested"] = False
                cancel_slot.empty()

    if st.session_state["segments"] is not None:
        segments = st.session_state["segments"]
        metadata = st.session_state["metadata"]
        title = st.session_state["title"]
        mode = st.session_state["mode"]

        tab1, tab2 = st.tabs(["Subtitle Preview", "Download"])

        with tab1:
            render_subtitle_preview(segments, mode)

        with tab2:
            render_downloads(segments, metadata, title, mode)

    else:
        st.info(
            "Enter a YouTube URL or upload an audio/video file, "
            "then click 'Generate Subtitles' to begin.\n\n"
            "**Supported formats:** mp3, wav, flac, ogg, mp4, webm, m4a\n\n"
            "**Features:**\n"
            "- Speech-to-text (faster-whisper large-v3-turbo)\n"
            "- Multi-language translation (MarianMT)\n"
            "- Speaker diarization (SpeechBrain)\n"
            "- Bilingual subtitle output"
        )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "This tool is for personal/educational use only. "
        "Users are responsible for complying with YouTube's "
        "Terms of Service and applicable copyright laws. "
        "Machine translations may contain errors."
    )


if __name__ == "__main__":
    main()
