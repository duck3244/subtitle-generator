# AI Subtitle Generator

YouTube URL 또는 로컬 오디오/비디오 파일에서 자막(.srt)을 자동 생성합니다. 음성인식, 화자분리, 다국어 번역을 단일 파이프라인으로 실행합니다.

![Streamlit UI](docs/images/streamlit_main.png)

## 기능

- **음성인식 (STT)**: faster-whisper `large-v3-turbo`, 단어 단위 타임스탬프, VAD 필터
- **화자분리**: SpeechBrain ECAPA-TDNN 임베딩 + agglomerative clustering
- **번역**: Helsinki-NLP MarianMT, 영어 피벗을 통한 비지원 페어 자동 처리
- **자막 출력**: SRT(원문 / 번역 / 이중언어), TXT 전사, JSON 메타데이터
- **입력 소스**: YouTube URL (yt-dlp), 로컬 mp3/wav/flac/ogg/mp4/webm/m4a
- **인터페이스**: Streamlit 웹 UI + CLI(`main.py`)

## 빠른 시작

### 1. 설치

```bash
# PyTorch (CUDA 12.x)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# 프로젝트 의존성
pip install -r requirements.txt

# FFmpeg (시스템 패키지)
sudo apt install -y ffmpeg
```

### 2. Streamlit 웹 UI

```bash
streamlit run app.py
```

브라우저에서 http://localhost:8501 접속 → YouTube URL 입력 또는 파일 업로드 → "Generate Subtitles".

### 3. CLI

```bash
# YouTube에서 영어 자막 생성
python main.py --url "https://youtu.be/<id>" --language en

# 로컬 파일에서 한국어 → 영어 번역, 이중언어 SRT
python main.py --file input.mp4 --language ko --translate-to en --mode bilingual

# 화자분리 + 번역
python main.py --file meeting.wav --diarize --num-speakers 3 \
               --language en --translate-to ko
```

전체 옵션: `python main.py --help`

## 설정

`config/config.yaml`이 모든 모델·런타임 파라미터를 관리합니다. 누락된 키는 `src/utils.py`의 `CONFIG_DEFAULTS`에서 자동 보완됩니다.

```yaml
asr:
  model_size: "large-v3-turbo"
  device: "cuda"
  compute_type: "int8"
  language: null                       # null = auto-detect
  language_confidence_threshold: 0.5   # 자동감지 신뢰도 경고 임계값
  hallucination_filter: true           # 침묵·반복 환각 후처리 필터

translation:
  device: "cuda"
  batch_size: 32

diarization:
  model: "speechbrain/spkrec-ecapa-voxceleb"
  num_speakers: null                   # null = 자동 (단일화자 fallback 포함)

upload:
  max_mb: 500                          # Streamlit 업로드 한도

reproducibility:
  seed: null                           # 정수 지정 시 결정론적 실행

runtime:
  min_free_disk_mb: 1024               # 디스크 여유 미만이면 실행 거부

logging:
  level: "INFO"
  log_dir: "logs"
  max_bytes: 5242880                   # 로그 파일당 5 MB
  backup_count: 3
  redact_pii: true                     # 토큰·홈 경로 마스킹
```

Streamlit 업로드 한도는 `.streamlit/config.toml`의 `maxUploadSize`와도 일치해야 합니다.

## 아키텍처

```
              ┌───────────────┐
 YouTube URL ─┤ Downloader    │─┐
              │ (yt-dlp)      │ │
              └───────────────┘ │
              ┌───────────────┐ │   ┌─────────────┐   ┌────────────┐
 Local file ──┤ Preprocessor  │─┴──>│ Transcriber │──>│  Aligner   │
              │ (FFmpeg→16kHz)│     │  (whisper)  │   │ (optional) │
              └───────────────┘     └─────────────┘   └─────┬──────┘
                                          ┌─────────────┐  │
                                          │  Diarizer   │──┘
                                          │ (speechbrain)│
                                          └─────────────┘
                                                              │
                                                              ▼
                                                       ┌────────────┐
                                                       │ Translator │
                                                       │ (MarianMT) │
                                                       └─────┬──────┘
                                                              │
                                                              ▼
                                                       ┌────────────┐
                                                       │  Exporter  │
                                                       │ srt/txt/json│
                                                       └────────────┘
```

| 모듈 | 책임 |
|------|------|
| `src/downloader.py` | YouTube 메타데이터 검증·다운로드 (playlist/live/age-gate 거부, 재시도) |
| `src/preprocessor.py` | FFmpeg로 16 kHz mono WAV 변환, 입력 파일 검증, 30분 timeout |
| `src/transcriber.py` | Whisper 호출, 진행률 콜백, 취소 체크, 환각 필터, 언어감지 신뢰도 |
| `src/diarizer.py` | 슬라이딩 윈도우 임베딩 → cosine clustering, 단일화자 fallback |
| `src/aligner.py` | STT 세그먼트와 화자 라벨 정렬 |
| `src/translator.py` | MarianMT 페어 로딩, 영어 피벗, 동일 언어 passthrough, 빈 텍스트 skip |
| `src/exporter.py` | SRT 직렬화 + 음수·겹침·빈 세그먼트 sanitization |
| `src/utils.py` | config 머지, job dir 격리, retry, redact, 시드, 디스크 체크 |
| `src/logging_setup.py` | 회전형 파일 로그 + 콘솔 로그 (멱등) |

## 안전성 / 견고성

- **격리된 작업 디렉토리**: 매 실행마다 `temp/job_<uuid>/` 생성, 종료 시 전체 삭제. 동시 사용자 충돌 방지.
- **모델 캐싱**: Streamlit `@st.cache_resource`로 Transcriber/Diarizer/Translator 싱글톤화. GPU 재로드 제거.
- **취소 가능**: 처리 중 "Cancel" 버튼으로 STT 루프 중간 종료 + 정리.
- **환각 억제**: `condition_on_previous_text=False`, 정규식 기반 "Thank you for watching" 류 후처리 제거.
- **타임스탬프 sanitization**: 음수 clamp, zero-duration 보정, 인접 cue 겹침 이동.
- **PII 마스킹**: HF 토큰, Bearer, `/home/<user>` 경로를 로그·에러 메시지에서 redact.
- **HuggingFace 재시도**: 모델 다운로드 실패 시 지수 백오프 (3회).
- **디스크 여유 검증**: 파이프라인 시작 전 `min_free_disk_mb` 확인.

## 테스트

```bash
# 단위 테스트 (53개, 빠름)
pytest

# 통합 테스트 (실제 모델 로딩, GPU 필요)
python scripts/fetch_test_data.py        # 픽스처 다운로드 (최초 1회)
pytest -m e2e                            # e2e 마커만 실행
```

테스트 카테고리:

- `tests/test_utils.py` (38개): 타임스탬프, 파일명 sanitize, redact, deep merge, retry, set_seed, job dir, disk 체크
- `tests/test_exporter.py` (10개): segment sanitization, SRT 출력 형식, 화자 라벨, bilingual 모드
- `tests/test_downloader.py` (9개): YouTube URL validation
- `tests/test_e2e.py`: 실제 LibriSpeech / Common Voice 클립으로 STT → SRT 라운드트립 (픽스처 부재 시 자동 skip)

테스트 픽스처 라이센스 정보는 `tests/fixtures/LICENSES.md` 참조. CC-BY 4.0 / CC0 클립만 사용합니다.

## 디렉토리 구조

```
.
├── app.py                      # Streamlit 진입점
├── main.py                     # CLI 진입점
├── config/
│   └── config.yaml             # 런타임 설정 (스키마는 src/utils.py)
├── src/
│   ├── aligner.py
│   ├── diarizer.py
│   ├── downloader.py
│   ├── exporter.py
│   ├── logging_setup.py
│   ├── preprocessor.py
│   ├── transcriber.py
│   ├── translator.py
│   └── utils.py
├── tests/
│   ├── conftest.py
│   ├── fixtures/               # CC-BY/CC0 audio (gitignored, LICENSES.md 추적)
│   ├── test_downloader.py
│   ├── test_e2e.py
│   ├── test_exporter.py
│   └── test_utils.py
├── scripts/
│   └── fetch_test_data.py      # 테스트 픽스처 다운로드
├── .streamlit/
│   └── config.toml             # maxUploadSize 등 Streamlit 옵션
├── pytest.ini
├── requirements.txt
└── README.md
```

## 지원 번역 페어

영어를 허브로 하는 Helsinki-NLP MarianMT 모델 사용. 비지원 직접 페어는 영어 피벗으로 자동 처리합니다.

| 직접 지원 | 모델 |
|-----------|------|
| en ↔ ko | `Helsinki-NLP/opus-mt-tc-big-en-ko`, `Helsinki-NLP/opus-mt-ko-en` |
| en ↔ ja | `Helsinki-NLP/opus-mt-en-jap`, `Helsinki-NLP/opus-mt-jap-en` |
| en ↔ zh, es, fr, de, ru, ar | `Helsinki-NLP/opus-mt-en-{lang}`, `Helsinki-NLP/opus-mt-{lang}-en` |

`source_lang == target_lang`인 경우 모델을 로딩하지 않고 텍스트를 그대로 복사합니다.

## 면책 / 라이센스 안내

- 본 도구는 개인·교육 목적에 한합니다. 사용자는 YouTube 약관 및 적용 가능한 저작권법 준수 책임이 있습니다.
- 기계 번역 결과에는 오류가 포함될 수 있습니다.
- 의존 라이브러리 라이센스: faster-whisper(MIT), transformers(Apache 2.0), SpeechBrain(Apache 2.0), yt-dlp(Unlicense), Streamlit(Apache 2.0).
