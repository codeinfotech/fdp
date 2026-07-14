# Unified Environment (audit Dependency #0)

**Date:** 2026-07-02 · **Branch:** `phase6-7-completion`

One Python environment now runs the whole system — real PDF parsing, classical
DCT forensics, real-weights neural inference, and OCR — ending the split-env
world the audit flagged (`.venv` had torch but no jpegio/OCR; Anaconda had
jpegio/OCR but was Python 3.10, below the project's 3.11 floor).

## The environment

- **Interpreter:** project `.venv` at repo root — CPython **3.13.5**, arm64.
- **Install:** `pip install -e '.[dev,forensic,ocr,mps,viewer]'` then verify
  against `requirements.lock` (repo root, `pip freeze` of the working env).
- **Reproduce exactly:** `pip install -r requirements.lock` into a fresh
  3.13 venv, then `pip install -e . --no-deps`.
- **Smoke test:** `.venv/bin/python scripts/smoke_unified_env.py` — one
  process does (1) pikepdf+pdfplumber parse of `tampered43.pdf`,
  (2) real-weights CAT-Net inference (torch forward + jpegio DCT read) on
  `tampered.jpg`, (3) pytesseract OCR of an invoice crop with word-level
  confidences. All three must print `[PASS]`.

Key pins (full list in `requirements.lock`):

| Package | Version | Note |
|---|---|---|
| torch / torchvision | 2.11.0 / 0.26.0 | **CPU wheels** — see MPS note below |
| jpegio | 0.2.8 | Builds from source (Cython + bundled libjpeg); verified build on cp313 macosx-arm64. Clears the 6 `test_classical_forensics.py` failures. |
| pikepdf | 10.8.0 | |
| pdfplumber | 0.11.10 | |
| pytesseract | 0.3.13 | chosen OCR engine (below) |
| PyExifTool | 0.5.6 | wraps the brew `exiftool` binary |
| yacs | 0.1.8 | vendored CAT-Net config reader |

## System (brew) dependencies

| Binary | Version | Status |
|---|---|---|
| tesseract | 5.5.0 | installed (OCR engine) |
| exiftool | 13.55 | installed |
| pdfsig (poppler) | — | **not installed** — cryptographic signature digest check stays structural-only (audit GAP #7 / ROADMAP B10). **Install attempted 2026-07-10:** `brew install poppler` ran ~1.5h building poppler's full from-source dependency chain (this machine is a Homebrew Tier 2/3 configuration — macOS 13.6.7, below their supported floor, no precompiled bottles). 17 of 18 dependencies built successfully; poppler itself failed to configure — its CMake build requires libcurl ≥ 8.5, this macOS only ships 7.87.0, and poppler's formula doesn't declare `curl` as a dependency. Homebrew's own `curl` formula is also unbottled here (would need 8 more from-source builds: brotli, libnghttp2, libnghttp3, libngtcp2, libpsl, libssh2, openssl@3 already built, zstd) with no guaranteed fix at the end. Deferred — revisit on macOS 14+ (where poppler is bottled) or via MacPorts. `signature.py`'s structural-only fallback path (confidence 0.7) is verified correct end-to-end in the interim (see `tests/test_pipelines.py`'s `build_signed_pdf`/`build_shadow_attack_pdf` fixtures, ROADMAP B10). |
| pngcheck | — | not installed (graceful degrade) |
| libmagic | — | not needed — `python-magic` is not imported anywhere in `src/`; format detection is in-house magic-byte code |
| postgresql@16 (brew) | 16 | installed, running locally (`brew services start postgresql@16`) — optional, only needed for `tests/test_store_sql.py` (ROADMAP B11 indexed-lookup + EXPLAIN tests). Suite default is `FDP_STORE_BACKEND=memory` (conftest.py); this file skips cleanly if no Postgres is reachable at `FDP_TEST_POSTGRES_URL` (default `postgresql+psycopg2://fdp:fdp@localhost:5432/fdp_test`). Local scratch role/db: `CREATE ROLE fdp LOGIN PASSWORD 'fdp' SUPERUSER; CREATE DATABASE fdp_test OWNER fdp;` — never point this at the compose stack's real `fdp` database, the fixture drops tables. |

## OCR engine decision: Tesseract (via pytesseract)

Evaluated against the three criteria from the Foundation-Phase brief:

1. **Install reliability on this machine:** pytesseract is a pure-Python
   wrapper over the already-installed brew `tesseract` 5.5.0 — nothing to
   compile, no model downloads at import or first run. PaddleOCR: a
   `paddlepaddle` cp313/arm64 wheel *does* now exist (3.3.1, verified via
   `pip download`), but PaddleOCR pulls a heavy dependency chain and
   downloads detection/recognition models over the network on first use —
   which would break the hermetic no-network stub-mode test baseline.
   EasyOCR/docTR: installable, torch-native, but also download weights at
   first run and EasyOCR pulls non-headless `opencv-python`, conflicting
   with the pinned `opencv-python-headless`.
2. **Accuracy on printed invoice text with numbers/tables:** Tesseract 5's
   LSTM engine is strong on clean printed Latin text and digits, and —
   decisive for the arithmetic work — `image_to_data` returns word-level
   boxes **and per-word confidences** natively, which the OCR-uncertainty
   handling in the arithmetic checker requires. PaddleOCR is generally
   better on rotated/dense/multilingual layouts; that advantage is not the
   current bottleneck.
3. **License:** Tesseract and pytesseract are Apache-2.0. (PaddleOCR and
   EasyOCR are also Apache-2.0 — no discriminator.)

Additional tiebreaker: `pipelines/common/content_extract.py` already
implements the Tesseract fallback path; installing pytesseract required zero
code change. The engine-preference order in code is unchanged (PaddleOCR
first when importable), so a later `pip install -e '.[ocr-paddle]'` upgrades
the engine with no code edits.

**Fixed-stack flag (CLAUDE.md):** the stack pins "PaddleOCR (Tesseract
fallback)". The unified env installs only the fallback engine as primary —
flagged here per the "do not substitute without flagging" rule. Rationale:
hermetic tests + first-run network downloads + this box's constraints.

## Known constraints

- **No torch MPS on this box:** macOS 13.6.7 is below torch's macOS-14 floor
  for MPS. `FDP_MODEL_BACKEND=mps` still works — the device resolver falls
  back to CPU — so "mps" here means *real weights on the M1 CPU*, slower but
  correct. Do not chase MPS acceleration until the OS is upgraded.
- **3 MLLM-class models stay stubbed** (ForgerySleuth, FakeShield, TextSleuth
  — plus SDiFL): `mps_capable=False` in `models/registry.py`; 7B-class /
  SD3-class does not fit the 16 GB unified-memory budget on any backend here.
- **TruFor weights are not on disk** (only vendored sources under
  `models/weights/trufor/`); CAT-Net, IML-ViT and ManTraNet have real
  checkpoints. This is why the smoke script uses CAT-Net, not TruFor.
- **Anaconda env (`~/anaconda3`, py3.10):** now redundant for this project;
  kept untouched. The old memory that "pikepdf cannot install under
  Anaconda" is moot — pikepdf 10.8.0 installs fine on py3.13 in `.venv`.

## Test-suite status in this one env

- Before unification: **498 passed, 6 failed** (all six = jpegio absent),
  1 skipped.
- After: **504 passed, 0 failed, 1 skipped.**
- The single remaining skip is `tests/test_models.py:241` — "torch present —
  clean-raise path is for torch-free envs". It is **by design**: it tests the
  error message users get in a torch-free install and can never run in the
  unified env. It is *not* an exiftool skip — the exiftool binary (13.55) and
  PyExifTool are both installed; no test skips on exiftool. (The audit
  prompt's "exiftool clears the 1 skip" assumption was stale — documented
  here per acceptance (c).)

## Conflicts encountered

None. No two required packages conflicted at resolution time; the previous
two-env split was purely historical (jpegio had never been built for the
project venv's Python), not a real dependency conflict.
