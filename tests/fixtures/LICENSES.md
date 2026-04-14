# Test Fixture Licenses

Every audio/video file under `tests/fixtures/` must be listed here with its
source URL, license, and (if required) attribution string.

If a file is added without a corresponding entry here, treat it as **not safe
to ship** and remove it before committing.

---

## Files

### `librispeech_sample.flac`

- **Source**: LibriSpeech `dev-clean` corpus, file `1272/128104/1272-128104-0000.flac`
- **URL**: https://www.openslr.org/12 (`dev-clean.tar.gz`)
- **License**: Creative Commons Attribution 4.0 International (CC-BY 4.0)
- **Attribution required**: yes
- **Attribution text**: "LibriSpeech ASR corpus, derived from LibriVox public-domain audiobooks. Vassil Panayotov, Daniel Povey, et al. CC-BY 4.0."
- **Content**: ~10 seconds of read English speech, 16 kHz mono FLAC
- **Used by**: `tests/test_e2e.py::test_transcribe_english`

### `commonvoice_ko_sample.mp3`

- **Source**: Mozilla Common Voice (Korean validated set)
- **URL**: https://commonvoice.mozilla.org/datasets
- **License**: CC0 1.0 Universal (Public Domain Dedication)
- **Attribution required**: no
- **Content**: ~5 seconds of Korean speech, 48 kHz mono MP3
- **Used by**: `tests/test_e2e.py::test_transcribe_korean`

### `commonvoice_en_sample.mp3`

- **Source**: Mozilla Common Voice (English validated set)
- **URL**: https://commonvoice.mozilla.org/datasets
- **License**: CC0 1.0 Universal (Public Domain Dedication)
- **Attribution required**: no
- **Content**: ~5 seconds of English speech, 48 kHz mono MP3
- **Used by**: `tests/test_e2e.py::test_transcribe_english_cv`

---

## How fixtures get here

These files are **not committed** to the repository. Run:

```bash
python scripts/fetch_test_data.py
```

The script downloads from the URLs above into `tests/fixtures/`. Files are
gitignored so they never enter source control.

## Why this list exists

CC-BY requires attribution on redistribution. CC0 does not, but documenting
provenance is still good practice. Keeping every fixture's origin written
down means we can answer "where did this audio come from?" without guessing.
