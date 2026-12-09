"""Use real local registration/version/membership functions with mocked processing services."""

import asyncio
import threading
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from nicegui.elements.upload_files import SmallFileUpload
from nicegui.testing.user import User
from nicegui.testing.user_simulation import user_simulation

from trainly import api, document_upload, home_ui, upload_ui
from trainly.config import SourceDocument
from trainly.knowledge_base_documents import (
    assign_document_to_knowledge_base,
    list_documents_for_knowledge_base,
)
from trainly.knowledge_bases import create_knowledge_base, list_knowledge_bases
from trainly.uploaded_sources import get_uploaded_document, register_uploaded_document
from trainly.versioning import record_version


@pytest.fixture
def upload_setup(tmp_path, monkeypatch, http_backend):
    catalog = tmp_path / "knowledge_bases.json"
    uploaded = tmp_path / "uploaded"
    documents = tmp_path / "documents"
    mapping = tmp_path / "mapping.json"
    kb = create_knowledge_base("Technical guides", catalog_path=catalog)
    reader = partial(list_knowledge_bases, catalog_path=catalog)
    monkeypatch.setattr(home_ui, "list_knowledge_bases", reader)
    monkeypatch.setattr(api, "list_knowledge_bases", reader)
    monkeypatch.setattr(document_upload, "list_knowledge_bases", reader)
    registrar = partial(register_uploaded_document, directory=uploaded)
    monkeypatch.setattr(api, "register_uploaded_document", registrar)
    paths = {
        "catalog_path": catalog,
        "manifest_path": documents / "manifest.json",
        "mapping_path": mapping,
    }
    associate = MagicMock(wraps=partial(assign_document_to_knowledge_base, **paths))
    monkeypatch.setattr(document_upload, "assign_document_to_knowledge_base", associate)
    engine = MagicMock()
    engine.close = AsyncMock()
    monkeypatch.setattr(document_upload, "create_engine", MagicMock(return_value=engine))
    store = MagicMock()
    setup = MagicMock(return_value=store)
    monkeypatch.setattr(document_upload, "setup_vector_store", setup)
    sdk = MagicMock()
    monkeypatch.setattr(document_upload, "OpenAI", sdk)
    worker_threads = []

    def process(source_id, vector_store, client):
        worker_threads.append(threading.current_thread())
        registration = get_uploaded_document(source_id, directory=uploaded)
        source = SourceDocument(source_id, registration["original_filename"], "", "")
        record = record_version(source, Path(registration["local_path"]).read_bytes(), documents)
        return {
            "source_id": source_id,
            "pdf_sha256": record["sha256"],
            "chunks_upserted": 2,
            "parsed_batches": 1,
        }

    processor = MagicMock(side_effect=process)
    monkeypatch.setattr(document_upload, "process_uploaded_document", processor)
    monkeypatch.setenv("TRAINLY_VECTOR_SCHEMA", "isolated_upload_test")
    return (
        kb["knowledge_base_id"],
        uploaded,
        paths,
        processor,
        associate,
        engine,
        setup,
        sdk,
        worker_threads,
    )


async def upload_fixture(user, content=None, filename="guide.pdf"):
    user.find(marker="upload-documents").click()
    uploader = next(iter(user.find(marker="pdf-uploader").elements))
    data = Path("tests/fixtures/blank.pdf").read_bytes() if content is None else content
    await uploader.handle_uploads([SmallFileUpload(filename, "application/pdf", data)])
    return uploader


def test_ui_registers_processes_and_associates_in_worker_thread(upload_setup):
    kb_id, uploaded, paths, processor, associate, engine, setup, sdk, worker_threads = upload_setup

    async def scenario():
        async with user_simulation(root=home_ui.show_homepage) as user:
            await user.open("/")
            button = next(iter(user.find(marker="upload-documents").elements))
            assert not button.enabled
            user.find(marker="knowledge-base-selector").trigger("update:model-value", {"value": 0})
            assert button.enabled
            await upload_fixture(user, filename="../../guide.pdf")
            await user.should_see("Success: processed and associated source", retries=10)
            assert next(iter(user.find(marker="current-run-status").elements)).text == "Indexed"
            assert (
                next(iter(user.find(marker="ingestion-stage-indexed").elements)).text == "Completed"
            )
            await user.should_see("Knowledge Base: Technical guides", retries=10)
            assert next(iter(user.find(marker="generate-training").elements)).enabled

    asyncio.run(scenario())
    documents = list_documents_for_knowledge_base(kb_id, **paths)
    assert len(documents) == 1
    source_id = documents[0]["document_id"]
    registration = get_uploaded_document(source_id, directory=uploaded)
    assert registration["original_filename"] == "guide.pdf"
    assert Path(registration["local_path"]).exists()
    assert worker_threads and worker_threads[0] is not threading.main_thread()
    processor.assert_called_once_with(
        source_id, setup.return_value, sdk.return_value.__enter__.return_value
    )
    associate.assert_called_once_with(kb_id, source_id)
    setup.assert_called_once_with(engine, "isolated_upload_test")
    engine.close.assert_awaited_once()
    sdk.return_value.__exit__.assert_called_once()


def test_processing_failure_retains_source_without_association(upload_setup):
    kb_id, uploaded, paths, processor, associate, engine, *_ = upload_setup
    processor.side_effect = RuntimeError("Private provider error")

    async def scenario():
        async with user_simulation(root=home_ui.show_homepage) as user:
            await user.open("/")
            user.find(marker="knowledge-base-selector").trigger("update:model-value", {"value": 0})
            await upload_fixture(user)
            await user.should_see("retained for troubleshooting", retries=10)
            await user.should_not_see("Success:")
            await user.should_not_see("Private provider error")
            assert next(iter(user.find(marker="current-run-status").elements)).text == "Failed"
            assert (
                next(iter(user.find(marker="ingestion-stage-uploaded").elements)).text
                == "Completed"
            )
            assert (
                next(iter(user.find(marker="ingestion-stage-processing").elements)).text == "Failed"
            )
            assert (
                next(iter(user.find(marker="ingestion-stage-indexed").elements)).text == "Pending"
            )
            await user.should_see("Failed: Processing or storage failed.", retries=10)

    asyncio.run(scenario())
    assert list_documents_for_knowledge_base(kb_id, **paths) == []
    assert len(list(uploaded.glob("*.pdf"))) == 1
    associate.assert_not_called()
    engine.close.assert_awaited_once()


def test_processing_does_not_block_ui_and_keeps_original_knowledge_base(upload_setup):
    kb_id, _, paths, processor, associate, *_ = upload_setup
    create_knowledge_base("Other guides", catalog_path=paths["catalog_path"])
    finish = threading.Event()
    original_process = processor.side_effect

    def wait_then_process(*args):
        if not finish.wait(timeout=5):
            raise RuntimeError("Technical test timed out")
        return original_process(*args)

    processor.side_effect = wait_then_process

    async def scenario():
        async with user_simulation(root=home_ui.show_homepage) as user:
            await user.open("/")
            user.find(marker="knowledge-base-selector").trigger("update:model-value", {"value": 0})
            uploader = await upload_fixture(user)
            try:
                await user.should_see(
                    "Processing document and associating knowledge base", retries=10
                )
                assert (
                    next(iter(user.find(marker="current-run-status").elements)).text == "Processing"
                )
                assert (
                    next(iter(user.find(marker="ingestion-stage-uploaded").elements)).text
                    == "Completed"
                )
                assert (
                    next(iter(user.find(marker="ingestion-stage-processing").elements)).text
                    == "Active"
                )
                assert (
                    next(iter(user.find(marker="ingestion-stage-indexed").elements)).text
                    == "Pending"
                )
                associate.assert_not_called()
                assert not uploader.enabled
                user.find(marker="knowledge-base-selector").trigger(
                    "update:model-value", {"value": 1}
                )
                assert not next(iter(user.find(marker="upload-documents").elements)).enabled
                await user.should_see("Knowledge Base: Technical guides", retries=10)
                user.find(marker="close-upload-dialog").click()
                assert not next(iter(user.find(marker="pdf-upload-dialog").elements)).value
                assert next(iter(user.find(marker="upload-documents").elements)).enabled
                user.find(marker="upload-documents").click()
                assert next(iter(user.find(marker="pdf-upload-dialog").elements)).value
                user.find(marker="close-upload-dialog").click()
                assert (
                    next(iter(user.find(marker="current-run-status").elements)).text == "Processing"
                )
                # A queued second upload must not start another registration/job.
                await uploader.handle_uploads(
                    [SmallFileUpload("second.pdf", "application/pdf", b"unused")]
                )
                await asyncio.sleep(0)
            finally:
                finish.set()
            await user.should_see("Indexing and knowledge-base association completed", retries=10)
            assert next(iter(user.find(marker="upload-documents").elements)).enabled

    asyncio.run(scenario())
    processor.assert_called_once()
    assert associate.call_args.args[0] == kb_id
    assert len(list_documents_for_knowledge_base(kb_id, **paths)) == 1


def test_oversized_upload_is_rejected_before_registration(upload_setup, monkeypatch):
    _, uploaded, _, processor, associate, *_ = upload_setup
    monkeypatch.setattr(upload_ui, "MAX_PDF_SIZE", 4)

    async def scenario():
        async with user_simulation(root=home_ui.show_homepage) as user:
            await user.open("/")
            user.find(marker="knowledge-base-selector").trigger("update:model-value", {"value": 0})
            await upload_fixture(user)
            await user.should_see("Failed: PDF exceeds the configured size limit", retries=10)

    asyncio.run(scenario())
    assert not uploaded.exists()
    processor.assert_not_called()
    associate.assert_not_called()


@pytest.mark.parametrize(
    "content,filename",
    [(b"not a pdf", "guide.pdf"), (b"%PDF-invalid", "guide.pdf"), (b"text", "guide.txt")],
)
def test_invalid_uploads_show_errors_without_processing(upload_setup, content, filename):
    _, uploaded, _, processor, associate, *_ = upload_setup

    async def scenario():
        async with user_simulation(root=home_ui.show_homepage) as user:
            await user.open("/")
            user.find(marker="knowledge-base-selector").trigger("update:model-value", {"value": 0})
            await upload_fixture(user, content, filename)
            await user.should_see("Failed:", retries=10)
            assert next(iter(user.find(marker="current-run-status").elements)).text == "Failed"
            assert (
                next(iter(user.find(marker="ingestion-stage-uploaded").elements)).text == "Failed"
            )
            assert (
                next(iter(user.find(marker="ingestion-stage-indexed").elements)).text == "Pending"
            )

    asyncio.run(scenario())
    assert not uploaded.exists()
    processor.assert_not_called()
    associate.assert_not_called()


def test_missing_schema_is_reported_before_registering(upload_setup, monkeypatch):
    _, uploaded, _, processor, associate, *_ = upload_setup
    monkeypatch.delenv("TRAINLY_VECTOR_SCHEMA")

    async def scenario():
        async with user_simulation(root=home_ui.show_homepage) as user:
            await user.open("/")
            user.find(marker="knowledge-base-selector").trigger("update:model-value", {"value": 0})
            await upload_fixture(user)
            await user.should_see("Failed: Set TRAINLY_VECTOR_SCHEMA before uploading", retries=10)

    asyncio.run(scenario())
    assert not uploaded.exists()
    processor.assert_not_called()
    associate.assert_not_called()


def test_association_failure_is_not_presented_as_success(upload_setup):
    _, uploaded, _, _, associate, engine, *_ = upload_setup
    associate.side_effect = PermissionError("Cannot write mapping")

    async def scenario():
        async with user_simulation(root=home_ui.show_homepage) as user:
            await user.open("/")
            user.find(marker="knowledge-base-selector").trigger("update:model-value", {"value": 0})
            await upload_fixture(user)
            await user.should_see("Failed:", retries=10)
            await user.should_see("retained for troubleshooting", retries=10)
            await user.should_not_see("Success:")
            assert next(iter(user.find(marker="current-run-status").elements)).text == "Failed"
            assert (
                next(iter(user.find(marker="ingestion-stage-indexed").elements)).text == "Pending"
            )

    asyncio.run(scenario())
    assert len(list(uploaded.glob("*.pdf"))) == 1
    engine.close.assert_awaited_once()


def test_registration_and_processing_emit_only_observed_milestones(upload_setup, monkeypatch):
    kb_id, uploaded, _, _, associate, *_ = upload_setup
    snapshots = []

    def show_button(state, on_progress):
        def record_progress(progress):
            assert threading.current_thread() is threading.main_thread()
            snapshots.append(progress.copy())
            if progress["status"] == "Uploaded":
                assert get_uploaded_document(progress["source_id"], directory=uploaded)
            if progress["status"] == "Indexed":
                associate.assert_called_once_with(kb_id, progress["source_id"])
            on_progress(progress)

        upload_ui.show_upload_button(state, record_progress)

    monkeypatch.setattr(home_ui, "show_upload_button", show_button)

    async def scenario():
        async with user_simulation(root=home_ui.show_homepage) as user:
            await user.open("/")
            user.find(marker="knowledge-base-selector").trigger("update:model-value", {"value": 0})
            await upload_fixture(user)
            await user.should_see("Success: processed and associated source", retries=10)

    asyncio.run(scenario())
    assert [snapshot["status"] for snapshot in snapshots] == [
        None,
        "Uploaded",
        "Processing",
        "Indexed",
    ]
    assert all(snapshot["knowledge_base_id"] == kb_id for snapshot in snapshots)
    assert all(snapshot["filename"] == "guide.pdf" for snapshot in snapshots)
    assert snapshots[0]["source_id"] is None
    assert snapshots[0]["event"] == "start"
    assert all(snapshot["event"] == "update" for snapshot in snapshots[1:])
    assert len({snapshot["run_id"] for snapshot in snapshots}) == 1
    assert all(snapshot["kind"] == "ingestion" for snapshot in snapshots)
    assert snapshots[0]["operation"] == "File received; registering PDF"
    assert len({snapshot["source_id"] for snapshot in snapshots[1:]}) == 1


def test_current_run_is_isolated_between_clients(upload_setup):
    async def scenario():
        async with user_simulation(root=home_ui.show_homepage) as first:
            await first.open("/")
            second = User(first.http_client)
            await second.open("/")
            first.find(marker="knowledge-base-selector").trigger("update:model-value", {"value": 0})
            await upload_fixture(first)
            await first.should_see("Success: processed and associated source", retries=10)
            assert next(iter(first.find(marker="current-run-status").elements)).text == "Indexed"
            await second.should_see("No operation started on this page.")
            await second.should_not_see("Indexing and knowledge-base association completed")
            assert not next(iter(second.find(marker="upload-documents").elements)).enabled

    asyncio.run(scenario())
