"""A single-PDF upload dialog that delegates processing to existing Python functions."""

import asyncio
import logging
from collections.abc import Callable
from contextvars import copy_context
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from nicegui import events, run, ui
from nicegui.elements.upload_files import FileUpload

from trainly.api_client import upload_document
from trainly.api_models import OperationRun, UploadResult
from trainly.config import MAX_PDF_SIZE
from trainly.tracing import trace_metadata

logger = logging.getLogger(__name__)


async def send_pdf_upload(
    file: FileUpload,
    knowledge_base_id: str,
    run_id: str,
    on_progress: Callable[[dict[str, str | None]], None],
) -> OperationRun | None:
    filename = Path(file.name.replace("\\", "/")).name
    if Path(filename).suffix.lower() != ".pdf":
        raise ValueError("Choose a PDF file")
    if file.size() > MAX_PDF_SIZE:
        raise ValueError("PDF exceeds the configured size limit")
    with TemporaryDirectory(prefix="trainly-upload-") as directory:
        path = Path(directory) / filename
        await file.save(path)
        return await run.io_bound(
            copy_context().run, upload_document, path, knowledge_base_id, run_id, on_progress
        )


def show_upload_dialog(
    state: dict[str, str | None], on_progress: Callable[[dict[str, str | None]], None]
) -> ui.dialog:
    busy = False
    storage = ui.context.client.storage
    with ui.dialog().props("persistent").mark("pdf-upload-dialog") as dialog:
        with ui.card().classes("w-full max-w-lg gap-4 p-6"):
            ui.label("Upload PDF").classes("text-xl font-bold")
            status = ui.label("Select one PDF to process.").mark("pdf-upload-status")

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
                    loop = asyncio.get_running_loop()

                    def backend_progress(event: dict[str, str | None]) -> None:
                        # Publish Indexed once, after the completed response is validated below.
                        if event.get("status") == "Indexed":
                            return

                        def update() -> None:
                            nonlocal source_id
                            source_id = event.get("source_id") or source_id
                            progress["source_id"] = source_id
                            report(event.get("status"), event.get("operation") or "Processing")

                        loop.call_soon_threadsafe(update)

                    result = await send_pdf_upload(
                        event.file, knowledge_base_id, run_id, backend_progress
                    )
                    if result is None:
                        raise RuntimeError("PDF processing was interrupted")
                    if not isinstance(result.result, UploadResult):
                        raise RuntimeError("Upload returned no result")
                    source_id = result.result.source_id
                    status.set_text(
                        f"Success: processed and associated source {source_id} "
                        f"({result.result.chunks_upserted} chunks)."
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
                        if source_id and not isinstance(error, ValueError)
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
