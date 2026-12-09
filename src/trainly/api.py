"""Local, single-process HTTP backend. Polling never starts or retries work."""

import hashlib
import logging
import os
import shutil
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import copy_context
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp
from threading import RLock
from typing import Annotated, Literal, cast
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from trainly import backend
from trainly.api_models import (
    AssociatedDocument,
    DocumentVersion,
    DraftList,
    FeedbackInput,
    GenerationInput,
    KnowledgeBase,
    KnowledgeBaseCreate,
    OperationRun,
    RevisionProposal,
    TrainingResult,
    UploadResult,
)
from trainly.config import MAX_PDF_SIZE
from trainly.document_upload import process_and_associate_upload
from trainly.knowledge_base_documents import list_documents_for_knowledge_base
from trainly.knowledge_bases import create_knowledge_base, list_knowledge_bases
from trainly.tracing import flush_traces, trace_operation
from trainly.training_drafts import (
    TrainingDraft,
    list_training_drafts,
    load_training_draft,
    save_training_draft,
    save_training_revision,
)
from trainly.uploaded_sources import register_uploaded_document

logger = logging.getLogger(__name__)
Progress = Callable[[dict[str, str | None]], None]
Result = UploadResult | TrainingResult | RevisionProposal


@dataclass
class ApiState:
    # One executor serializes existing file-backed workflows and latest-run audits.
    executor: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(max_workers=1))
    lock: RLock = field(default_factory=RLock)
    runs: dict[UUID, OperationRun] = field(default_factory=dict)
    fingerprints: dict[UUID, str] = field(default_factory=dict)


def state_for(request: Request) -> ApiState:
    return cast(ApiState, request.app.state.backend)


def require_knowledge_base(identifier: UUID) -> KnowledgeBase:
    for record in list_knowledge_bases():
        if record["knowledge_base_id"] == str(identifier):
            return KnowledgeBase.model_validate(record)
    raise HTTPException(404, "Knowledge base not found")


def run_snapshot(state: ApiState, identifier: UUID) -> OperationRun:
    with state.lock:
        if identifier not in state.runs:
            raise HTTPException(404, "Run not found; runs are retained until backend restart")
        return state.runs[identifier].model_copy(deep=True)


def execute_run(state: ApiState, identifier: UUID, work: Callable[[Progress], Result]) -> None:
    def progress(event: dict[str, str | None]) -> None:
        with state.lock:
            record = state.runs[identifier]
            record.progress.update(event)
            record.events.append(record.progress.copy())

    with state.lock:
        state.runs[identifier].status = "running"
    try:
        result = work(progress)
    except Exception as error:
        logger.exception("Backend operation failed: %s", identifier)
        with state.lock:
            record = state.runs[identifier]
            message = (
                str(error).partition("\n")[0][:240]
                if isinstance(error, ValueError)
                else (
                    "Processing or storage failed."
                    if record.operation == "upload"
                    else "Operation failed. Check the model/database connection and backend logs."
                )
            )
            if record.progress.get("source_id"):
                message += (
                    f" Registered source {record.progress['source_id']}"
                    " was retained for troubleshooting."
                )
            record.status, record.error = "failed", message
    else:
        with state.lock:
            state.runs[identifier].result = result
            state.runs[identifier].status = "completed"


def start_run(
    state: ApiState,
    identifier: UUID,
    operation: Literal["upload", "generation", "feedback"],
    fingerprint: str,
    work: Callable[[Progress], Result],
) -> OperationRun:
    with state.lock:
        if identifier in state.runs:
            if state.fingerprints[identifier] != fingerprint:
                raise HTTPException(409, "Run ID already belongs to a different request")
            return run_snapshot(state, identifier)
        state.runs[identifier] = OperationRun(run_id=identifier, operation=operation)
        state.fingerprints[identifier] = fingerprint
        context = copy_context()
        state.executor.submit(context.run, execute_run, state, identifier, work)
        return run_snapshot(state, identifier)


@trace_operation("document.upload")
def process_upload(path: Path, knowledge_base_id: UUID, progress: Progress) -> UploadResult:
    try:
        schema = os.getenv("TRAINLY_VECTOR_SCHEMA")
        if not schema:
            raise ValueError("Set TRAINLY_VECTOR_SCHEMA before uploading")
        registration = register_uploaded_document(path)
        progress(
            {
                "status": "Uploaded",
                "source_id": registration["source_id"],
                "operation": "PDF registered",
            }
        )
        progress(
            {
                "status": "Processing",
                "operation": "Processing document and associating knowledge base",
            }
        )
        result = process_and_associate_upload(
            registration["source_id"], str(knowledge_base_id), schema
        )
        progress(
            {"status": "Indexed", "operation": "Indexing and knowledge-base association completed"}
        )
        return UploadResult.model_validate(result)
    finally:
        shutil.rmtree(path.parent)


def generate_training(inputs: GenerationInput, progress: Progress) -> TrainingResult:
    def stages(event: dict[str, str | None]) -> None:
        stage = event.get("stage")
        if stage:
            progress({stage: event.get("status")})

    plan, lesson, presentation, request = backend.generate_training_plan(
        str(inputs.knowledge_base_id),
        inputs.topic,
        inputs.target_audience,
        inputs.duration_minutes,
        stages,
        additional_instructions=inputs.additional_instructions,
    )
    return TrainingResult(
        training_plan=plan, lesson=lesson, presentation_plan=presentation, training_request=request
    )


@trace_operation("feedback.revision")
def generate_proposal(inputs: FeedbackInput, progress: Progress) -> RevisionProposal:
    progress({"operation": "Interpreting feedback and preparing a verified proposal"})
    draft = load_training_draft(str(inputs.feedback.draft_id))
    lesson, presentation = backend.generate_feedback_proposal(draft, inputs.feedback)
    return RevisionProposal(
        proposal_id=inputs.run_id,
        feedback=inputs.feedback,
        lesson=lesson,
        presentation_plan=presentation,
    )


def completed_result(state: ApiState, identifier: UUID) -> Result:
    record = run_snapshot(state, identifier)
    if record.status != "completed" or record.result is None:
        raise HTTPException(409, record.error or "Run has not completed")
    return record.result


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.backend = ApiState()
        try:
            yield
        finally:
            # Finish accepted local work before process shutdown; never restart it.
            app.state.backend.executor.shutdown(wait=True)
            flush_traces()

    app = FastAPI(title="Trainly MVP API", lifespan=lifespan)

    @app.exception_handler(ValueError)
    async def invalid(request: Request, error: ValueError) -> JSONResponse:
        return JSONResponse(
            status_code=400, content={"detail": str(error).partition("\n")[0][:240]}
        )

    @app.exception_handler(OSError)
    async def unavailable(request: Request, error: OSError) -> JSONResponse:
        logger.warning("Backend storage unavailable (%s)", type(error).__name__)
        return JSONResponse(
            status_code=503, content={"detail": "Storage is unavailable or invalid."}
        )

    @app.post("/knowledge-bases", response_model=KnowledgeBase, status_code=201)
    def create_catalog_entry(inputs: KnowledgeBaseCreate, request: Request) -> KnowledgeBase:
        with state_for(request).lock:
            return KnowledgeBase.model_validate(
                create_knowledge_base(inputs.name, inputs.description)
            )

    @app.get("/knowledge-bases", response_model=list[KnowledgeBase])
    def catalog(request: Request) -> list[KnowledgeBase]:
        with state_for(request).lock:
            return [KnowledgeBase.model_validate(row) for row in list_knowledge_bases()]

    @app.get(
        "/knowledge-bases/{knowledge_base_id}/documents", response_model=list[AssociatedDocument]
    )
    def documents(knowledge_base_id: UUID, request: Request) -> list[AssociatedDocument]:
        with state_for(request).lock:
            require_knowledge_base(knowledge_base_id)
            rows = list_documents_for_knowledge_base(str(knowledge_base_id))
            return [
                AssociatedDocument(
                    document_id=str(row["document_id"]),
                    versions=[
                        DocumentVersion.model_validate(
                            dict(
                                source_id=v["source_id"],
                                edition=v["edition"],
                                pdf_sha256=v["sha256"],
                                title=v["title"],
                                url=v["url"],
                                registered_at=v["registered_at"],
                            )
                        )
                        for v in cast(list[dict[str, str]], row["versions"])
                    ],
                )
                for row in rows
            ]

    @app.post(
        "/knowledge-bases/{knowledge_base_id}/uploads", response_model=OperationRun, status_code=202
    )
    async def upload(
        knowledge_base_id: UUID,
        request: Request,
        file: Annotated[UploadFile, File()],
        run_id: Annotated[UUID | None, Form()] = None,
    ) -> OperationRun:
        require_knowledge_base(knowledge_base_id)
        filename = Path((file.filename or "").replace("\\", "/")).name
        if Path(filename).suffix.lower() != ".pdf":
            await file.close()
            raise HTTPException(400, "Choose a PDF file")
        path = Path(mkdtemp(prefix="trainly-api-upload-")) / filename
        try:
            size = 0
            digest = hashlib.sha256()
            with path.open("wb") as destination:
                while chunk := await file.read(65536):
                    size += len(chunk)
                    if size > MAX_PDF_SIZE:
                        raise HTTPException(413, "PDF exceeds the configured size limit")
                    digest.update(chunk)
                    destination.write(chunk)
            state = state_for(request)
            identifier = run_id or uuid4()
            fingerprint = f"upload:{knowledge_base_id}:{filename}:{digest.hexdigest()}"
            with state.lock:
                reused = identifier in state.runs
                record = start_run(
                    state,
                    identifier,
                    "upload",
                    fingerprint,
                    lambda p: process_upload(path, knowledge_base_id, p),
                )
            if reused:
                shutil.rmtree(path.parent)
            return record
        except Exception:
            shutil.rmtree(path.parent, ignore_errors=True)
            raise
        finally:
            await file.close()

    @app.post("/training-runs", response_model=OperationRun, status_code=202)
    def training(inputs: GenerationInput, request: Request) -> OperationRun:
        require_knowledge_base(inputs.knowledge_base_id)
        return start_run(
            state_for(request),
            inputs.run_id,
            "generation",
            inputs.model_dump_json(),
            lambda p: generate_training(inputs, p),
        )

    @app.get("/runs/{run_id}", response_model=OperationRun)
    def progress(run_id: UUID, request: Request) -> OperationRun:
        return run_snapshot(state_for(request), run_id)

    @app.get(
        "/runs/{run_id}/result", response_model=UploadResult | TrainingResult | RevisionProposal
    )
    def result(run_id: UUID, request: Request) -> Result:
        return completed_result(state_for(request), run_id)

    @app.post("/training-runs/{run_id}/draft", response_model=TrainingDraft)
    @trace_operation("draft.save-current")
    def save_result(run_id: UUID, request: Request) -> TrainingDraft:
        state = state_for(request)
        with state.lock:
            result = completed_result(state, run_id)
            if not isinstance(result, TrainingResult) or result.presentation_plan is None:
                raise HTTPException(
                    409, "A completed training result and valid presentation plan are required"
                )
            inputs = result.training_request
            # The selected KB belongs to the stored request, not a client-supplied lesson.
            original = GenerationInput.model_validate_json(state.fingerprints[run_id])
            kb = require_knowledge_base(original.knowledge_base_id)
            return save_training_draft(
                result.lesson,
                result.presentation_plan,
                inputs,
                str(kb.knowledge_base_id),
                draft_id=str(run_id),
                knowledge_base_name=kb.name,
            )

    @app.get("/drafts", response_model=DraftList)
    def drafts(request: Request) -> DraftList:
        with state_for(request).lock:
            items, unreadable = list_training_drafts()
            return DraftList(drafts=items, unreadable=unreadable)

    @app.get("/drafts/{draft_id}", response_model=TrainingDraft)
    @trace_operation("draft.reopen")
    def draft(draft_id: UUID, request: Request) -> TrainingDraft:
        with state_for(request).lock:
            try:
                return load_training_draft(str(draft_id))
            except FileNotFoundError:
                raise HTTPException(404, "Saved draft not found") from None

    @app.post("/feedback-runs", response_model=OperationRun, status_code=202)
    def feedback(inputs: FeedbackInput, request: Request) -> OperationRun:
        try:
            parent = load_training_draft(str(inputs.feedback.draft_id))
        except FileNotFoundError:
            raise HTTPException(404, "Saved draft not found") from None
        number = inputs.feedback.screen_number
        if number is None or number > len(parent.lesson.screens):
            raise HTTPException(422, "Select one existing screen")
        if inputs.run_id == inputs.feedback.draft_id:
            raise HTTPException(422, "Proposal ID must differ from its parent draft ID")
        return start_run(
            state_for(request),
            inputs.run_id,
            "feedback",
            inputs.model_dump_json(),
            lambda p: generate_proposal(inputs, p),
        )

    @app.post("/proposals/{proposal_id}/accept", response_model=TrainingDraft)
    def accept(proposal_id: UUID, request: Request) -> TrainingDraft:
        state = state_for(request)
        with state.lock:
            proposal = completed_result(state, proposal_id)
            if not isinstance(proposal, RevisionProposal) or proposal.status == "discarded":
                raise HTTPException(409, "No reviewable proposal is available")
            if proposal.status == "accepted":
                return load_training_draft(str(proposal.accepted_draft_id))
            assert proposal.feedback.screen_number is not None
            saved = save_training_revision(
                str(proposal.feedback.draft_id),
                proposal.lesson,
                proposal.presentation_plan,
                proposal.feedback.feedback_text,
                proposal.feedback.screen_number,
                draft_id=str(proposal_id),
            )
            proposal.status, proposal.accepted_draft_id = "accepted", saved.draft_id
            state.runs[proposal_id].result = proposal
            return saved

    @app.delete("/proposals/{proposal_id}", response_model=RevisionProposal)
    @trace_operation("feedback.discard")
    def discard(proposal_id: UUID, request: Request) -> RevisionProposal:
        state = state_for(request)
        with state.lock:
            proposal = completed_result(state, proposal_id)
            if not isinstance(proposal, RevisionProposal) or proposal.status == "accepted":
                raise HTTPException(409, "Accepted revisions cannot be discarded")
            proposal.status = "discarded"
            state.runs[proposal_id].result = proposal
            return proposal

    return app


app = create_app()
