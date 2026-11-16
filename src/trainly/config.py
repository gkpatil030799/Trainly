"""Official source documents maintained by the project."""

from dataclasses import dataclass

MAX_PDF_SIZE = 25 * 1024 * 1024


@dataclass(frozen=True)
class SourceDocument:
    source_id: str
    title: str
    edition: str
    url: str


FDA_DOCUMENTS = {
    "fda-food-code-2022": SourceDocument(
        source_id="fda-food-code-2022",
        title="FDA Food Code 2022",
        edition="2022",
        url="https://www.fda.gov/media/164194/download",
    ),
    "fda-food-code-2026": SourceDocument(
        source_id="fda-food-code-2026",
        title="FDA Food Code 2026",
        edition="2026",
        url="https://www.fda.gov/media/194741/download",
    ),
}
