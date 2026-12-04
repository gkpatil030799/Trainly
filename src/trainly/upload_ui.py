"""A single-PDF upload dialog that delegates processing to existing Python functions."""

import logging
import os
from collections.abc import Callable
from contextvars import copy_context
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from nicegui import events, run, ui
from nicegui.elements.upload_files import FileUpload

from trainly.config import MAX_PDF_SIZE
from trainly.document_upload import process_and_associate_upload
from trainly.tracing import trace_metadata, trace_operation
from trainly.uploaded_sources import register_uploaded_document

logger = logging.getLogger(__name__)


async def register_pdf_upload(file: FileUpload) -> dict[str, str]:
    filename = Path(file.name.replace("\\", "/")).name
    if Path(filename).suffix.lower() != ".pdf":
        raise ValueError("Choose a PDF file")
    if file.size() > MAX_PDF_SIZE:
        raise ValueError("PDF exceeds the configured size limit")
    with TemporaryDirectory(prefix="trainly-upload-") as directory:
        path = Path(directory) / filename
        await file.save(path)
        registration = await run.io_bound(copy_context().run, register_uploaded_document, path)
        if registration is None:
            raise RuntimeError("PDF registration was interrupted")
        return registration


def show_upload_dialog(
    state: dict[str, str | None], on_progress: Callable[[dict[str, str | None]], None]
) -> ui.dialog:
    busy = False
    storage = ui.context.client.storage
    with ui.dialog().props("persistent").mark("pdf-upload-dialog") as dialog:
        with ui.card().classes("w-full max-w-lg gap-4 p-6"):
            ui.label("Upload PDF").classes("text-xl font-bold")
            status = ui.label("Select one PDF to process.").mark("pdf-upload-status")

            @trace_operation("document.upload")
            async def handle_upload(event: events.UploadEventArguments) -> None:
                nonlocal busy
                if busy:
                    return
                busy = True
                uploader.disable()
                source_id = None
                run_id = str(uuid4())
                storage["upload_dialog_run_id"] = run_id
                knowledge_base_id = state["selected_knowledge_base_id"]
                progress: dict[str, str | None] = {
                    "kind": "ingestion",
                    "run_id": run_id,
                    "event": "start",
                    "filename": Path(event.file.name.replace("\\", "/")).name,
                    "knowledge_base_id": knowledge_base_id,
                    "knowledge_base_name": state.get("selected_knowledge_base_name")
                    or knowledge_base_id,
                    "source_id": None,
                }

                def report(phase: str | None, operation: str, error: str | None = None) -> None:
                    progress.update(status=phase, operation=operation, error=error)
                    on_progress(progress.copy())
                    progress["event"] = "update"

                status.set_text("Processing")
                report(None, "File received; registering PDF")
                try:
                    if not knowledge_base_id:
                        raise ValueError("Select a knowledge base before uploading")
                    schema_name = os.getenv("TRAINLY_VECTOR_SCHEMA")
                    if not schema_name:
                        raise ValueError("Set TRAINLY_VECTOR_SCHEMA before uploading")
                    registration = await register_pdf_upload(event.file)
                    source_id = registration["source_id"]
                    progress["source_id"] = source_id
                    trace_metadata(
                        source_id=source_id, knowledge_base_id=knowledge_base_id, run_id=run_id
                    )
                    report("Uploaded", "PDF registered")
                    report("Processing", "Processing document and associating knowledge base")
                    result = await run.io_bound(
                        copy_context().run,
                        process_and_associate_upload,
                        source_id,
                        knowledge_base_id,
                        schema_name,
                    )
                    if result is None:
                        raise RuntimeError("PDF processing was interrupted")
                    status.set_text(
                        f"Success: processed and associated source {source_id} "
                        f"({result['chunks_upserted']} chunks)."
                    )
                    report("Indexed", "Indexing and knowledge-base association completed")
                except Exception as error:
                    trace_metadata(error=error, status="failed", source_id=source_id)
                    logger.exception("PDF upload failed; registered source: %s", source_id)
                    detail = (
                        str(error)
                        if isinstance(error, ValueError)
                        else "Processing or storage failed."
                    )
                    retained = (
                        f" Registered source {source_id} was retained for troubleshooting."
                        if source_id
                        else ""
                    )
                    message = f"Failed: {detail}{retained}"
                    status.set_text(message)
                    report("Failed", "Ingestion failed", message)
                finally:
                    busy = False
                    uploader.reset()
                    uploader.enable()

            uploader = (
                ui.upload(
                    label="Choose one PDF",
                    multiple=False,
                    max_files=1,
                    max_file_size=MAX_PDF_SIZE,
                    auto_upload=True,
                    on_upload=handle_upload,
                    on_rejected=lambda: status.set_text(
                        "Failed: choose one PDF within the size limit."
                    ),
                )
                .props("accept=.pdf")
                .classes("w-full")
                .mark("pdf-uploader")
            )
            uploader.on("start", lambda: status.set_text("Uploading file…"))
            ui.button("Close", on_click=dialog.close).props("flat no-caps").mark(
                "close-upload-dialog"
            )
    storage["upload_dialog"] = dialog
    dialog.open()
    return dialog


def show_upload_button(
    state: dict[str, str | None], on_progress: Callable[[dict[str, str | None]], None]
) -> None:
    opened = False
    processing = False
    dialog: ui.dialog | None = None

    def dialog_changed(value: bool) -> None:
        nonlocal opened
        opened = value
        button.set_enabled(bool(state["selected_knowledge_base_id"]) and not opened)

    def report(progress: dict[str, str | None]) -> None:
        nonlocal processing
        processing = progress["status"] not in ("Indexed", "Failed")
        on_progress(progress)
        button.set_enabled(bool(state["selected_knowledge_base_id"]) and not opened)

    def open_dialog() -> None:
        nonlocal opened, dialog
        if opened:
            return
        opened = True
        button.disable()
        if processing and dialog is not None:
            dialog.open()
            return
        if dialog is not None:
            dialog.delete()
        dialog = show_upload_dialog(state, report)
        dialog.on_value_change(lambda event: dialog_changed(event.value))

    button = (
        ui.button("Add Documents", icon="upload_file", on_click=open_dialog)
        .props("outline no-caps")
        .bind_enabled_from(
            state,
            "selected_knowledge_base_id",
            backward=lambda selected: bool(selected) and not opened,
        )
        .mark("upload-documents")
    )
