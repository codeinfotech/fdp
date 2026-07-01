"""
Crash-isolated jpegio reads.

`jpegio` wraps libjpeg, whose default error handler calls `exit()` — an
"Improper call to JPEG library in state NNN" abort takes down the ENTIRE
process, not just the call. In a long-lived API/worker that reads many JPEGs,
this fragility eventually kills the server mid-request, violating CLAUDE.md
invariant #7 (no single module failure may fail the job, let alone the service).

So we read the DCT coefficients + quantization tables in a FRESH short-lived
subprocess. If libjpeg aborts, only that child dies; the parent sees a non-zero
exit and raises `JpegioReadError`, which the model adapters already catch on the
§11 per-module error path (module → errored, job continues, API stays up).

The child interpreter imports only jpegio + numpy (no torch / no fdp), so it is
cheap to spawn and cannot be poisoned by the parent's already-initialized MPS
state. The ORIGINAL bytes are written through unchanged (invariant #2 — never
re-encode before reading the double-quantization signal).
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import tempfile
from typing import Any

# Runs in a clean interpreter. argv: <in_jpeg_path> <out_pickle_path>.
# Emits {coef_arrays: [np.ndarray], quant_tables: [np.ndarray],
#        quant_tbl_no: [int]} — only what CAT-Net / DocTamper need.
_CHILD = r"""
import sys, pickle
import numpy as np
import jpegio
jpg = jpegio.read(sys.argv[1])
out = {
    "coef_arrays": [np.array(c, dtype=np.float32) for c in jpg.coef_arrays],
    "quant_tables": [np.array(q, dtype=np.float32) for q in jpg.quant_tables],
    "quant_tbl_no": [int(ci.quant_tbl_no) for ci in jpg.comp_info],
}
with open(sys.argv[2], "wb") as f:
    pickle.dump(out, f)
"""


class JpegioReadError(RuntimeError):
    """jpegio could not read the bytes (missing engine, not a JPEG, or a
    libjpeg abort in the isolated child)."""


def read_jpeg_dct(jpeg_bytes: bytes, timeout: float = 20.0) -> dict[str, Any]:
    """Return {coef_arrays, quant_tables, quant_tbl_no} from original JPEG bytes.

    Raises `JpegioReadError` on any failure — a crashed/timed-out child, a
    non-JPEG, or jpegio not installed — never aborts the calling process.
    """
    in_path = out_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(jpeg_bytes)
            in_path = tmp.name
        out_fd, out_path = tempfile.mkstemp(suffix=".pkl")
        os.close(out_fd)

        proc = subprocess.run(
            [sys.executable, "-c", _CHILD, in_path, out_path],
            capture_output=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise JpegioReadError(
                f"jpegio subprocess failed (rc={proc.returncode}): "
                f"{proc.stderr.decode('utf-8', 'replace').strip()[-500:]}"
            )
        with open(out_path, "rb") as f:
            return pickle.load(f)
    except subprocess.TimeoutExpired as exc:
        raise JpegioReadError(f"jpegio subprocess timed out after {timeout}s") from exc
    except JpegioReadError:
        raise
    except Exception as exc:  # noqa: BLE001 - any failure is a clean read error
        raise JpegioReadError(f"jpegio read failed: {exc}") from exc
    finally:
        for path in (in_path, out_path):
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass
