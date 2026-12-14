import logging

from pathlib import Path
from threading import Lock

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from app.persistence import (
    open_graph,
    run_ticket
)

logger = logging.getLogger(__name__)

execution_lock = Lock()

app = FastAPI(
    title="CommerceOps AI",
    description=(
        "Multi-Agent E-commerce Support Platform"
    ),
    version="1.0.0"
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)


class TicketRequest(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )
    thread_id: str = Field(
        min_length=1,
        max_length=100
    )
    query: str = Field(
        min_length=1,
        max_length=4000
    )


class WorkerOutcome(BaseModel):

    task_id: int | None = None
    worker: str
    status: str
    iterations: int | None = None
    stop_reason: str | None = None


class TicketResponse(BaseModel):

    thread_id: str
    response: str
    delegations: int = 0
    iterations: int = 0
    workers: list[WorkerOutcome] = Field(
        default_factory=list
    )
    stop_reason: str | None = None
    input_allowed: bool
    input_reason: str | None = None
    pii_entities: list[str] = Field(
        default_factory=list
    )
    output_pii_entities: list[str] = Field(
        default_factory=list
    )
    output_reason: str | None = None


def project_response(
    thread_id: str,
    state: dict
) -> TicketResponse:

    workers = [
        WorkerOutcome(
            task_id=finding.get("task_id"),
            worker=finding["worker"],
            status=finding["status"],
            iterations=finding.get("iterations"),
            stop_reason=finding.get("stop_reason")
        )
        for finding in state.get("latest_findings", [])
    ]

    return TicketResponse(
        thread_id=thread_id,
        response=state["response"],
        delegations=state.get("delegations", 0),
        iterations=state.get("iterations", 0),
        workers=workers,
        stop_reason=state.get("stop_reason"),
        input_allowed=state["input_allowed"],
        input_reason=state.get("input_reason"),
        pii_entities=state.get("pii_entities", []),
        output_pii_entities=state.get(
            "output_pii_entities", []
        ),
        output_reason=state.get("output_reason")
    )


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(
        STATIC_DIR / "index.html"
    )


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "commerceops-ai"
    }


@app.post(
    "/api/run",
    response_model=TicketResponse
)
def run(request: TicketRequest):
    try:
        with execution_lock:
            with open_graph() as graph:

                result = run_ticket(
                    graph,
                    request.query,
                    request.thread_id
                )
        return project_response(
            request.thread_id,
            result
        )
    except Exception as exc:
        logger.error(
            "Graph execution failed: %s",
            type(exc).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to complete the support request."
        ) from exc