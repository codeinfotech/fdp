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

## SUPERSEDED (2026-07-17): PaddleOCR is now installed and primary

User-authorized reversal of the decision above — Paddle should be the engine
that actually processes uploads, restoring the spec's documented default.
`pip install -e '.[ocr-paddle]'` (installs `paddlepaddle` + `paddleocr`; see
`pyproject.toml`'s `ocr-paddle` extra). `content_extract.py`'s engine
preference was already Paddle-first with zero code change required — this
was purely an install gap.

**Three problems hit during install, all resolved:**

1. **`paddleocr` does not pull in `paddlepaddle`** (the actual inference
   framework) as a dependency at all — `import paddleocr` succeeds but
   inference fails without it. Pinned `paddlepaddle>=2.6.0` explicitly
   alongside `paddleocr` in the `ocr-paddle` extra.
2. **`paddleocr`'s unpinned latest (3.7.0) is a ground-up incompatible
   rewrite.** 3.x replaced the monolithic package with a paddlex-based
   pipeline architecture: a completely different `PaddleOCR()` constructor
   (`show_log`/`use_angle_cls` don't exist anymore), and its own internal
   `paddlex.utils.deps.require_extra()` gate that isn't satisfied by normal
   pip installs even when every individual dependency is importable
   (`DependencyError: OCR requires additional dependencies... paddlex[ocr]`).
   Rewriting `_ocr_paddle` for the new API was judged higher-risk than
   pinning down. **Fix: pin `paddleocr==2.10.0`** (latest 2.x) — matches the
   existing code's constructor call and `.ocr()` legacy tuple output exactly,
   verified against a real scanned document page (found real text, e.g.
   `POLSCH_4236112104476575_V1.0`, matching what Tesseract found on the same
   page).
3. **opencv variant collision — hit twice, once per paddleocr line tried:**
   - On 3.x: `paddlex[ocr-core]` unconditionally pins the **GUI-enabled**
     `opencv-contrib-python` at an exact version.
   - On 2.10.0 (after pinning down for problem 2): the package itself
     unconditionally requires **both** plain `opencv-python` and
     `opencv-contrib-python` (GUI, unpinned versions) directly in its own
     `Requires-Dist` — a different flavor of the same conflict.
   - In both cases: this project's core deps pinned `opencv-python-headless`
     (no GUI/Qt deps, server-safe), and pip installs every opencv variant's
     files into the *same* `site-packages/cv2/` directory, so whichever
     installs last silently wins; the loser's `pip show` metadata becomes a
     lie about what's actually on disk. Caught live both times via
     `cv2.__version__` not matching any declared package.

   **Fix:** the project's core opencv dependency is now
   `opencv-contrib-python-headless` (not plain `opencv-python-headless`) —
   a strict superset of the standard API, still headless. Since paddleocr
   2.10.0 has no exact-version pin on opencv (unlike 3.x's paddlex extra),
   any recent `opencv-contrib-python-headless` works — no exact version
   coupling needed this time. Because paddleocr's own `Requires-Dist` directly
   names the GUI packages, `pip install -e '.[ocr-paddle]'` alone **will**
   reintroduce them — **install paddleocr itself with `--no-deps`** instead
   (its other real dependencies — albucore, albumentations, beautifulsoup4,
   cython, fire, fonttools, lmdb, numpy, Pillow, pyclipper, python-docx,
   pyyaml, rapidfuzz, requests, scikit-image, shapely, tqdm — are all already
   satisfied by the rest of the unified env) then restore headless opencv:
   ```
   pip install --no-deps paddleocr==2.10.0
   pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
   pip install --force-reinstall --no-deps "opencv-contrib-python-headless>=4.10.0.84"
   ```
   Verify: `python3 -c "import cv2, paddleocr; print(cv2.__file__)"` should
   resolve into `opencv_contrib_python_headless-*`'s dist-info, and a real
   `.ocr()` call on an actual document must succeed (not just import).
   `pip check` afterward will still complain that `opencv-python`,
   `opencv-python-headless`, and `opencv-contrib-python` are "not installed"
   for `albumentations`/`albucore`/`paddleocr` — **expected, verified-harmless
   false positives**: `pip check` only compares declared package *names*, not
   whether an installed package's API actually satisfies the import (which it
   does here — confirmed by `import albumentations, albucore` succeeding and
   by paddleocr running real inference).

**Orphaned packages from the abandoned 3.x attempt** (paddlex and its full
transitive chain — aiohttp, aistudio-sdk, modelscope, modelscope-hub,
bce-python-sdk, pandas, and ~15 smaller packages) were uninstalled once 2.10.0
was confirmed working; `pip check` is clean apart from the four expected
opencv name warnings above.

**Consequence accepted, not silently dropped:** PaddleOCR downloads
detection/recognition models over the network on first use — the exact
hermeticity concern that kept it out originally. Stub-mode tests that
exercise `content_extract` on image input are no longer guaranteed
network-free in a *fresh* environment (a first-use model-cache warm is
required); they do not assert on model weights so they still pass once
warm. This is a deliberate, user-directed tradeoff, not an oversight.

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
