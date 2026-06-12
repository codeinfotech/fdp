from __future__ import annotations

from celery import Celery

from fdp.config import settings

app = Celery(
    "fdp",
    broker=settings.redis_url,
    backend=settings.redis_url,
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
