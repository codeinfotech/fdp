from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from fdp.api.documents import router as documents_router
from fdp.api.health import router as health_router
from fdp.api.review import router as review_router
from fdp.config import settings

_log = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # Warm models at startup (outside any request's per-module timeout window)
    # when FDP_WARMUP_ON_BOOT is set. With the stub backend warmup is a no-op;
    # with mps/forensichub it loads weights once into the cached instances so the
    # first real upload doesn't cold-load inside the 30s budget. Opt-in: most
    # dev/test runs leave it off and let models lazy-load on first use.
    if settings.warmup_on_boot:
        from fdp.models.registry import warmup_all

        warmed, failed = warmup_all()
        _log.info("model warmup on boot: %d warmed, %d failed", warmed, failed)
    yield


app = FastAPI(
    title="FDP — Document Forgery Detection Pipeline",
    version="0.1.0",
    description="Async forgery detection for Portability Documents (invoice, receipt, bill, etc.)",
    lifespan=_lifespan,
)

app.include_router(health_router)
app.include_router(documents_router)
app.include_router(review_router)

# Browser UI (upload → poll → evidence overlays). Served same-origin so the
# X-FDP-Key header reaches the API with no CORS dance.
_STATIC_DIR = Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
async def ui() -> FileResponse:
    return FileResponse(_STATIC_DIR / "index.html")
