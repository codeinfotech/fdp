from __future__ import annotations

import structlog
from celery import Celery
from celery.signals import worker_ready

from fdp.config import settings

log = structlog.get_logger(__name__)

app = Celery(
    "fdp",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["fdp.worker.tasks"],
)

app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_default_queue="cpu",
    task_queues={
        "cpu": {"exchange": "cpu", "routing_key": "cpu"},
        "gpu": {"exchange": "gpu", "routing_key": "gpu"},
    },
    # Queue split (§2, CLAUDE.md invariant #5): deterministic tasks → cpu
    # workers; neural image pipelines → gpu workers. Enforced here by routing.
    task_routes={
        "fdp.triage.*": {"queue": "cpu"},
        "fdp.pipeline.pdf": {"queue": "cpu"},
        "fdp.pipeline.jpeg": {"queue": "gpu"},
        "fdp.pipeline.png": {"queue": "gpu"},
        # Synthesis (§10) is deterministic aggregation — cpu queue.
        "fdp.synthesis.*": {"queue": "cpu"},
    },
    # Tests / single-process dev: run tasks inline, no broker needed.
    task_always_eager=settings.celery_eager,
    task_eager_propagates=settings.celery_eager,
)


@worker_ready.connect
def _warmup_models(sender=None, **_kwargs) -> None:
    """Warm all neural models once at worker boot (ARCHITECTURE.md §7).

    Gated by FDP_WARMUP_ON_BOOT (set on the GPU worker). With real ForensicHub
    weights this loads each model before the first inference; in stub mode every
    warmup() is a no-op. A per-model failure is logged and skipped — it must NOT
    crash-loop the worker. A model left unwarmed raises in infer(), which the
    §11 per-module error path (pipelines/common/neural.py) catches, degrading the
    job gracefully rather than failing it. Eager/test mode boots no worker, so
    this signal never fires.
    """
    if not settings.warmup_on_boot:
        return

    from fdp.models import MODEL_NAMES, get_model

    warmed, failed = 0, 0
    for name in MODEL_NAMES:
        try:
            get_model(name).warmup()
            warmed += 1
        except Exception as exc:  # noqa: BLE001 — boot must survive any warmup error
            failed += 1
            log.warning("model.warmup_failed", model=name, error=str(exc))
    log.info("model.warmup_complete", warmed=warmed, failed=failed,
             total=len(MODEL_NAMES), backend=settings.model_backend)
