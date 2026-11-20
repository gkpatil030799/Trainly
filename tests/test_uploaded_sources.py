"""Register technical PDF fixtures in isolated storage, never real source catalogs."""

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from uuid import UUID

import pytest

from trainly import uploaded_sources
from trainly.uploaded_sources import get_uploaded_document, register_uploaded_document


@pytest.fixture
def local_pdf(tmp_path):
    path = tmp_path / "temporary-upload.pdf"
    shutil.copyfile(Path(__file__).parent / "fixtures" / "blank.pdf", path)
    return path


def test_registration_copies_pdf_and_records_only_source_metadata(local_pdf, tmp_path):
    directory = tmp_path / "registered"
    record = register_uploaded_document(local_pdf, directory=directory)

    assert UUID(record["source_id"]).version == 4
    assert record["original_filename"] == local_pdf.name
    assert datetime.fromisoformat(record["registered_at"]).utcoffset().total_seconds() == 0
    stored = Path(record["local_path"])
    assert stored == directory / f"{record['source_id']}.pdf"
    assert stored.read_bytes() == local_pdf.read_bytes()
    assert json.loads((directory / "registry.json").read_text()) == [record]
    assert set(path.name for path in directory.iterdir()) == {stored.name, "registry.json"}
    assert set(record) == {"source_id", "original_filename", "local_path", "registered_at"}


def test_same_filename_and_bytes_can_register_distinct_logical_sources(local_pdf, tmp_path):
    directory = tmp_path / "registered"
    first = register_uploaded_document(local_pdf, directory=directory)
    second = register_uploaded_document(local_pdf, directory=directory)
    assert first["source_id"] != second["source_id"]
    assert first["local_path"] != second["local_path"]
    assert get_uploaded_document(first["source_id"], directory=directory) == first
    assert get_uploaded_document(first["source_id"], directory=directory) == first
    assert get_uploaded_document(second["source_id"], directory=directory) == second


def test_stored_pdf_survives_removal_of_original_upload(local_pdf, tmp_path):
    content = local_pdf.read_bytes()
    directory = tmp_path / "registered"
    record = register_uploaded_document(local_pdf, directory=directory)
    local_pdf.unlink()
    retrieved = get_uploaded_document(record["source_id"], directory=directory)
    assert retrieved == record
    assert Path(retrieved["local_path"]).read_bytes() == content


def test_registration_and_identity_persist_in_a_new_python_process(local_pdf, tmp_path):
    directory = tmp_path / "registered"
    record = register_uploaded_document(local_pdf, directory=directory)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys; from pathlib import Path; "
            "from trainly.uploaded_sources import get_uploaded_document; "
            "print(json.dumps(get_uploaded_document(sys.argv[1], directory=Path(sys.argv[2]))))",
            record["source_id"],
            str(directory),
        ],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == record


@pytest.mark.parametrize(
    "content", [b"", b"<html>Not a PDF</html>", b"%PDF-1.7\nnot a valid document"]
)
def test_invalid_files_are_rejected_without_creating_registry(content, tmp_path):
    path = tmp_path / "pretend.pdf"
    path.write_bytes(content)
    directory = tmp_path / "registered"
    with pytest.raises(ValueError, match="PDF"):
        register_uploaded_document(path, directory=directory)
    assert not directory.exists()


@pytest.mark.parametrize("is_directory", [False, True])
def test_missing_paths_and_directories_are_rejected(is_directory, tmp_path):
    path = tmp_path / "invalid.pdf"
    if is_directory:
        path.mkdir()
    with pytest.raises(OSError):
        register_uploaded_document(path, directory=tmp_path / "registered")
    assert not (tmp_path / "registered").exists()


def test_file_size_limit_is_reused(local_pdf, tmp_path, monkeypatch):
    monkeypatch.setattr(uploaded_sources, "MAX_PDF_SIZE", local_pdf.stat().st_size - 1)
    with pytest.raises(ValueError, match="size limit"):
        register_uploaded_document(local_pdf, directory=tmp_path / "registered")


def test_unknown_identity_is_reported_without_creating_registry(tmp_path):
    directory = tmp_path / "registered"
    with pytest.raises(ValueError, match="Unknown uploaded source ID"):
        get_uploaded_document("missing", directory=directory)
    assert not directory.exists()


def test_registry_failure_preserves_earlier_sources_and_removes_new_copy(
    local_pdf, tmp_path, monkeypatch
):
    directory = tmp_path / "registered"
    first = register_uploaded_document(local_pdf, directory=directory)
    before = (directory / "registry.json").read_bytes()

    def fail_replace(self, target):
        raise PermissionError("Technical fixture: cannot replace registry")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(PermissionError):
        register_uploaded_document(local_pdf, directory=directory)
    assert (directory / "registry.json").read_bytes() == before
    assert list(directory.glob("*.pdf")) == [Path(first["local_path"])]
    assert not (directory / "registry.tmp").exists()
