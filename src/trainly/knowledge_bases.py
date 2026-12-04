"""Create and list knowledge bases in a local JSON catalog."""

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from trainly.config import KNOWLEDGE_BASE_CATALOG_PATH
from trainly.tracing import trace_operation


@trace_operation("knowledge-base.list")
def list_knowledge_bases(
    *, catalog_path: Path = KNOWLEDGE_BASE_CATALOG_PATH
) -> list[dict[str, str | None]]:
    if not catalog_path.exists():
        return []
    records: list[dict[str, str | None]] = json.loads(catalog_path.read_text(encoding="utf-8"))
    return records


@trace_operation("knowledge-base.create")
def create_knowledge_base(
    name: str,
    description: str | None = None,
    *,
    catalog_path: Path = KNOWLEDGE_BASE_CATALOG_PATH,
) -> dict[str, str | None]:
    name = name.strip()
    if not name:
        raise ValueError("Knowledge base name must not be empty")

    records = list_knowledge_bases(catalog_path=catalog_path)
    if any((record["name"] or "").casefold() == name.casefold() for record in records):
        raise ValueError(f"Knowledge base name already exists: {name}")

    record = {
        "knowledge_base_id": str(uuid4()),
        "name": name,
        "description": description,
        "created_at": datetime.now(UTC).isoformat(),
    }
    records.append(record)
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return record
