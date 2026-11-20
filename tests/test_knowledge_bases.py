"""Exercise the local catalog without modifying real application data."""

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from uuid import UUID

import pytest

from trainly.knowledge_bases import create_knowledge_base, list_knowledge_bases


def test_create_stores_name_description_id_and_timestamp(tmp_path):
    path = tmp_path / "catalog" / "knowledge_bases.json"
    record = create_knowledge_base("  Technical guides  ", "Local documentation", catalog_path=path)

    assert record["name"] == "Technical guides"
    assert record["description"] == "Local documentation"
    assert UUID(record["knowledge_base_id"]).version == 4
    assert datetime.fromisoformat(record["created_at"]).utcoffset().total_seconds() == 0
    assert json.loads(path.read_text()) == [record]


def test_list_returns_empty_without_creating_a_catalog(tmp_path):
    path = tmp_path / "knowledge_bases.json"
    assert list_knowledge_bases(catalog_path=path) == []
    assert not path.exists()


def test_list_preserves_multiple_records_and_optional_description(tmp_path):
    path = tmp_path / "knowledge_bases.json"
    first = create_knowledge_base("Technical guides", catalog_path=path)
    second = create_knowledge_base("Equipment manuals", "Référence", catalog_path=path)

    assert first["description"] is None
    assert first["knowledge_base_id"] != second["knowledge_base_id"]
    assert list_knowledge_bases(catalog_path=path) == [first, second]


def test_catalog_survives_a_new_python_process(tmp_path):
    path = tmp_path / "knowledge_bases.json"
    record = create_knowledge_base("Technical guides", catalog_path=path)
    source_directory = str(Path(__file__).resolve().parents[1] / "src")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys; from pathlib import Path; "
            "from trainly.knowledge_bases import list_knowledge_bases; "
            "print(json.dumps(list_knowledge_bases(catalog_path=Path(sys.argv[1]))))",
            str(path),
        ],
        env={**os.environ, "PYTHONPATH": source_directory},
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == [record]


@pytest.mark.parametrize("name", ["", "   ", "\t\n"])
def test_empty_names_are_rejected_without_writing(name, tmp_path):
    path = tmp_path / "knowledge_bases.json"
    with pytest.raises(ValueError, match="name must not be empty"):
        create_knowledge_base(name, catalog_path=path)
    assert not path.exists()


@pytest.mark.parametrize("name", ["Technical guides", "technical GUIDES", "  Technical guides  "])
def test_duplicate_names_are_rejected_without_changing_existing_records(name, tmp_path):
    path = tmp_path / "knowledge_bases.json"
    record = create_knowledge_base("Technical guides", catalog_path=path)
    original_bytes = path.read_bytes()

    with pytest.raises(ValueError, match="name already exists"):
        create_knowledge_base(name, "Different description", catalog_path=path)

    assert path.read_bytes() == original_bytes
    assert list_knowledge_bases(catalog_path=path) == [record]


def test_invalid_json_is_reported_without_overwriting_catalog(tmp_path):
    path = tmp_path / "knowledge_bases.json"
    path.write_text("invalid json")

    with pytest.raises(json.JSONDecodeError):
        list_knowledge_bases(catalog_path=path)
    with pytest.raises(json.JSONDecodeError):
        create_knowledge_base("Technical guides", catalog_path=path)
    assert path.read_text() == "invalid json"
