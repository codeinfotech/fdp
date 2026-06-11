"""Test environment: in-process stores, local blobs, eager Celery.

Must run before any `fdp` import — fdp.config.Settings and the Celery app
read these at import time.
"""

import os
import tempfile

os.environ.setdefault("FDP_STORE_BACKEND", "memory")
os.environ.setdefault("FDP_BLOB_BACKEND", "local")
os.environ.setdefault("FDP_CELERY_EAGER", "true")
os.environ.setdefault("FDP_BLOB_DIR", tempfile.mkdtemp(prefix="fdp_test_blobs_"))
os.environ.setdefault("FDP_MODEL_BACKEND", "stub")
