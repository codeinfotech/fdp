from __future__ import annotations

from fastapi import FastAPI

from fdp.api.documents import router as documents_router
from fdp.api.health import router as health_router
from fdp.api.review import router as review_router

app = FastAPI(
    title="FDP — Document Forgery Detection Pipeline",
    version="0.1.0",
    description="Async forgery detection for Portability Documents (invoice, receipt, bill, etc.)",
)

app.include_router(health_router)
app.include_router(documents_router)
app.include_router(review_router)
