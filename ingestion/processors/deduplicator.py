
from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "data" / "metadata"
REPORT_FILE = REPORT_DIR / "deduplication_report.json"

LOG = logging.getLogger(__name__)


def normalize_text(text: str) -> str:
    """
    Normalize text for duplicate comparison only.
    Original text is never modified.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def calculate_hash(text: str) -> str:
    normalized = normalize_text(text)

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def get_source_metadata(document: dict[str, Any]) -> dict[str, Any]:
    metadata = document.get("source_metadata")

    return metadata if isinstance(metadata, dict) else {}


def get_document_text(document: dict[str, Any]) -> str:
    pages = document.get("pages", [])

    if not isinstance(pages, list):
        return ""

    return "\n".join(
        page.get("text", "")
        for page in pages
        if isinstance(page, dict)
        and isinstance(page.get("text"), str)
    )


def load_documents() -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    documents = []
    errors = []

    files = sorted(INPUT_DIR.glob("*.json"))

    for file_path in files:
        try:
            with file_path.open("r", encoding="utf-8") as file:
                document = json.load(file)

            if not isinstance(document, dict):
                raise ValueError("JSON root must be an object")

            if document.get("cleaning_status") != "completed":
                raise ValueError("Document is not successfully cleaned")

            documents.append({
                "file_name": file_path.name,
                "document": document,
            })

        except Exception as exc:
            errors.append({
                "file_name": file_path.name,
                "error": str(exc),
            })

            LOG.exception("Failed to read %s", file_path.name)

    return documents, errors


def detect_duplicate_documents(
    documents: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    groups = defaultdict(list)

    for item in documents:
        document = item["document"]
        text = get_document_text(document)

        if not normalize_text(text):
            continue

        text_hash = calculate_hash(text)

        groups[text_hash].append({
            "file_name": item["file_name"],
            "document_id": document.get("document_id"),
            "title": get_source_metadata(document).get("title"),
            "source": get_source_metadata(document).get("source"),
            "source_url": get_source_metadata(document).get("source_url"),
            "characters": len(text),
            "pages": document.get("page_count", len(document.get("pages", []))),
        })

    return [
        {
            "hash": text_hash,
            "duplicate_count": len(items),
            "documents": items,
        }
        for text_hash, items in groups.items()
        if len(items) > 1
    ]


def detect_duplicate_pages(
    documents: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    groups = defaultdict(list)

    for item in documents:
        document = item["document"]
        pages = document.get("pages", [])

        if not isinstance(pages, list):
            continue

        for page in pages:
            if not isinstance(page, dict):
                continue

            text = page.get("text", "")

            if not isinstance(text, str):
                continue

            normalized = normalize_text(text)

            # Ignore empty or very short pages to avoid
            # treating page numbers and short headers as duplicates.
            if len(normalized) < 100:
                continue

            page_hash = calculate_hash(text)

            groups[page_hash].append({
                "file_name": item["file_name"],
                "document_id": document.get("document_id"),
                "page_number": page.get("page_number"),
                "source": get_source_metadata(document).get("source"),
                "title": get_source_metadata(document).get("title"),
                "characters": len(text),
            })

    return [
        {
            "hash": page_hash,
            "duplicate_count": len(items),
            "pages": items,
        }
        for page_hash, items in groups.items()
        if len(items) > 1
    ]


def build_report(
    documents: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> dict[str, Any]:

    duplicate_documents = detect_duplicate_documents(documents)
    duplicate_pages = detect_duplicate_pages(documents)

    total_pages = sum(
        len(item["document"].get("pages", []))
        for item in documents
    )

    duplicate_document_copies = sum(
        group["duplicate_count"] - 1
        for group in duplicate_documents
    )

    duplicate_page_copies = sum(
        group["duplicate_count"] - 1
        for group in duplicate_pages
    )

    return {
        "report_created_at": datetime.now(timezone.utc).isoformat(),
        "method": "sha256_after_unicode_and_whitespace_normalization",
        "input_directory": str(INPUT_DIR),
        "total_documents_scanned": len(documents),
        "total_pages_scanned": total_pages,
        "failed_documents": len(errors),

        "document_duplicates": {
            "duplicate_groups": len(duplicate_documents),
            "extra_copies": duplicate_document_copies,
            "groups": duplicate_documents,
        },

        "page_duplicates": {
            "duplicate_groups": len(duplicate_pages),
            "extra_copies": duplicate_page_copies,
            "groups": duplicate_pages,
        },

        "errors": errors,

        "deletion_performed": False,
        "original_files_modified": False,
    }


def save_report(report: dict[str, Any]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    temporary_file = REPORT_FILE.with_suffix(".tmp")

    with temporary_file.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    temporary_file.replace(REPORT_FILE)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    print("=" * 60)
    print("SPACEVERSE AI - DUPLICATE DETECTION")
    print("=" * 60)

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Input directory not found: {INPUT_DIR}"
        )

    documents, errors = load_documents()

    print(f"Documents scanned: {len(documents)}")
    print(f"Failed documents: {len(errors)}")

    report = build_report(documents, errors)

    save_report(report)

    document_results = report["document_duplicates"]
    page_results = report["page_duplicates"]

    print("\n" + "=" * 60)
    print("DEDUPLICATION SUMMARY")
    print("=" * 60)

    print(
        f"Duplicate document groups: "
        f"{document_results['duplicate_groups']}"
    )
    print(
        f"Extra duplicate documents: "
        f"{document_results['extra_copies']}"
    )

    print(
        f"Duplicate page groups: "
        f"{page_results['duplicate_groups']}"
    )
    print(
        f"Extra duplicate pages: "
        f"{page_results['extra_copies']}"
    )

    print("\nNo files were deleted or modified.")
    print(f"Report saved to: {REPORT_FILE}")

    print("=" * 60)


if __name__ == "__main__":
    main()
