"""Central retrieval CI path detection and fail-closed final status; stdlib only."""

import argparse
import fnmatch
import json
import os
import subprocess
from pathlib import Path

RETRIEVAL_MODULES = {
    "config",
    "database",
    "ingestion",
    "versioning",
    "uploaded_sources",
    "document_upload",
    "parsing",
    "chunking",
    "embeddings",
    "pipeline",
    "retrieval",
    "hybrid_retrieval",
    "knowledge_bases",
    "knowledge_base_documents",
    "tracing",
    "training_tools",
    "training_design",
    "retrieval_evaluation",
    "retrieval_regression",
    "retrieval_live",
    "retrieval_ci",
}
RETRIEVAL_PATHS = {
    "pyproject.toml",
    "uv.lock",
    "docker-compose.yml",
    "src/trainly/schema.sql",
    ".github/workflows/ci.yml",
    ".github/workflows/*retrieval*.yml",
    ".github/workflows/*retrieval*.yaml",
    "migrations/*.sql",
    "tests/fixtures/retrieval_*.json",
    "tests/fixtures/dimensional_modeling_retrieval_cases.json",
    "tests/test_retrieval*.py",
    "tests/test_hybrid_retrieval*.py",
    *{f"src/trainly/{name}.py" for name in RETRIEVAL_MODULES},
    *{f"tests/test_{name}*.py" for name in RETRIEVAL_MODULES},
}


def retrieval_paths(paths: list[str]) -> list[str]:
    return sorted(
        {p for p in paths if any(fnmatch.fnmatchcase(p, rule) for rule in RETRIEVAL_PATHS)}
    )


def changed_paths(base: str, head: str) -> list[str]:
    # Disable rename detection so a rename exposes BOTH the deleted and added paths.
    output = subprocess.check_output(
        ["git", "diff", "--name-only", "--no-renames", "-z", f"{base}...{head}"]
    )
    return [p.decode("utf-8", errors="surrogateescape") for p in output.split(b"\0") if p]


def live_required(event: str, changed: str) -> bool:
    if event == "pull_request":
        if changed not in {"true", "false"}:
            raise ValueError("Retrieval change detection is missing or invalid")
        return changed == "true"
    if event == "push":
        return False
    raise ValueError("Unsupported CI event")


def status_errors(event: str, changed: str, checks: str, live: str) -> list[str]:
    errors = []
    if checks != "success":
        errors.append(f"Standard checks did not succeed: {checks or 'missing'}")
    try:
        required = live_required(event, changed)
    except ValueError as error:
        return [*errors, str(error)]
    expected = "success" if required else "skipped"
    if live != expected:
        errors.append(f"Live retrieval expected {expected}, got {live or 'missing'}")
    return errors


def append_summary(text: str) -> None:
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        with Path(path).open("a", encoding="utf-8") as stream:
            stream.write(text + "\n")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["detect", "status"])
    args = parser.parse_args()
    event = os.environ["CI_EVENT"]
    if args.command == "detect":
        matched = (
            retrieval_paths(changed_paths(os.environ["BASE_SHA"], os.environ["HEAD_SHA"]))
            if event == "pull_request"
            else []
        )
        changed = "true" if matched else "false"
        reason = (
            f"Retrieval-related PR ({len(matched)} changed paths)"
            if matched
            else (
                "Unrelated PR" if event == "pull_request" else "Push: standard/offline checks only"
            )
        )
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as stream:
            stream.write(f"retrieval_changed={changed}\nretrieval_reason={reason}\n")
        append_summary("## Live retrieval trigger\n\n" + reason + "\n\n" + json.dumps(matched))
        return
    errors = status_errors(
        event,
        os.getenv("RETRIEVAL_CHANGED", ""),
        os.getenv("CHECKS_RESULT", ""),
        os.getenv("LIVE_RESULT", ""),
    )
    append_summary(
        "## CI status\n\nTrigger: "
        + os.getenv("RETRIEVAL_REASON", "Trigger reason unavailable")
        + "\n\n"
        + ("FAILED\n\n" + "\n".join(errors) if errors else "PASSED")
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
