
from __future__ import annotations

import json
import logging
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "data" / "interim"
OUTPUT_DIR = ROOT / "data" / "processed"
LOG_FILE = OUTPUT_DIR / "cleaning_errors.log"


def setup_logging() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=LOG_FILE,
        level=logging.ERROR,
        format="%(asctime)s | %(levelname)s | %(message)s",
        encoding="utf-8",
    )


def clean_text(text: str) -> tuple[str, dict[str, int]]:
    """
    Clean extracted scientific text conservatively.

    Preserves scientific symbols, equations, numbers, references,
    captions, and paragraph boundaries.
    """

    original_length = len(text)

    # Normalize Unicode without removing scientific characters.
    cleaned = unicodedata.normalize("NFC", text)

    # Remove null characters and soft hyphens.
    cleaned = cleaned.replace("\x00", "")
    cleaned = cleaned.replace("\u00ad", "")

    # Normalize line endings.
    cleaned = cleaned.replace("\r\n", "\n")
    cleaned = cleaned.replace("\r", "\n")

    # Replace tabs with spaces.
    cleaned = cleaned.replace("\t", " ")

    # Join words split by PDF line wrapping.
    # Example: explo-
    #          ration -> exploration
    cleaned = re.sub(
        r"(?<=[A-Za-z])-[ \t]*\n[ \t]*(?=[a-z])",
        "",
        cleaned,
    )

    # Remove unnecessary spaces at the beginning/end of lines.
    lines = [line.strip() for line in cleaned.split("\n")]

    # Collapse consecutive empty lines, keeping paragraph separation.
    normalized_lines: list[str] = []
    empty_line_count = 0

    for line in lines:
        if not line:
            empty_line_count += 1

            if empty_line_count <= 2:
                normalized_lines.append("")
        else:
            empty_line_count = 0
            normalized_lines.append(line)

    cleaned = "\n".join(normalized_lines).strip()

    # Remove excessive blank lines without merging paragraphs.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    stats = {
        "original_characters": original_length,
        "cleaned_characters": len(cleaned),
        "removed_characters": max(0, original_length - len(cleaned)),
    }

    return cleaned, stats


def clean_document(document: dict[str, Any]) -> dict[str, Any]:
    """Clean page text while preserving document metadata and structure."""

    pages = document.get("pages")

    if not isinstance(pages, list):
        raise ValueError("Document does not contain a valid pages list.")

    cleaned_pages = []
    total_original = 0
    total_cleaned = 0
    pages_processed = 0

    for page in pages:
        if not isinstance(page, dict):
            cleaned_pages.append(page)
            continue

        original_text = page.get("text", "")

        if not isinstance(original_text, str):
            original_text = str(original_text)

        cleaned_text, stats = clean_text(original_text)

        # Copy the page so other page fields remain unchanged.
        cleaned_page = page.copy()
        cleaned_page["text"] = cleaned_text

        cleaned_pages.append(cleaned_page)

        total_original += stats["original_characters"]
        total_cleaned += stats["cleaned_characters"]
        pages_processed += 1

    # Copy the original document to preserve all its metadata.
    result = document.copy()
    result["pages"] = cleaned_pages

    result["cleaning_status"] = "completed"
    result["cleaning_method"] = "conservative_text_cleaning"
    result["cleaned_at"] = datetime.now(timezone.utc).isoformat()

    result["cleaning_stats"] = {
        "pages_processed": pages_processed,
        "original_characters": total_original,
        "cleaned_characters": total_cleaned,
        "removed_characters": max(0, total_original - total_cleaned),
    }

    return result


def save_document(document: dict[str, Any], output_path: Path) -> None:
    """Save JSON safely using a temporary file."""

    temporary_path = output_path.with_suffix(".tmp")

    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                document,
                file,
                ensure_ascii=False,
                indent=2,
            )

        temporary_path.replace(output_path)

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def process_document(input_path: Path) -> dict[str, Any]:
    """Load, clean, and save one extracted PDF document."""

    with input_path.open("r", encoding="utf-8") as file:
        document = json.load(file)

    if not isinstance(document, dict):
        raise ValueError("Invalid document JSON structure.")

    cleaned_document = clean_document(document)

    output_path = OUTPUT_DIR / input_path.name
    save_document(cleaned_document, output_path)

    return cleaned_document["cleaning_stats"]


def run_cleaning() -> None:
    setup_logging()

    print("=" * 60)
    print("SPACEVERSE AI - SCIENTIFIC TEXT CLEANING")
    print("=" * 60)

    input_files = sorted(INPUT_DIR.glob("*.json"))

    if not input_files:
        print("No extracted JSON files found.")
        return

    successful = 0
    failed = 0
    total_pages = 0
    total_original_chars = 0
    total_cleaned_chars = 0

    for index, input_path in enumerate(input_files, start=1):
        try:
            stats = process_document(input_path)

            successful += 1
            total_pages += stats["pages_processed"]
            total_original_chars += stats["original_characters"]
            total_cleaned_chars += stats["cleaned_characters"]

            print(
                f"[{index}/{len(input_files)}] "
                f"Processed: {input_path.name}"
            )

        except Exception as error:
            failed += 1

            logging.exception(
                "Failed to process %s: %s",
                input_path.name,
                error,
            )

            print(
                f"[{index}/{len(input_files)}] "
                f"FAILED: {input_path.name}"
            )

    removed_chars = max(
        0,
        total_original_chars - total_cleaned_chars,
    )

    print("\n" + "=" * 60)
    print("CLEANING SUMMARY")
    print("=" * 60)
    print(f"Input documents       : {len(input_files)}")
    print(f"Successfully cleaned  : {successful}")
    print(f"Failed                : {failed}")
    print(f"Pages processed       : {total_pages}")
    print(f"Original characters  : {total_original_chars:,}")
    print(f"Cleaned characters   : {total_cleaned_chars:,}")
    print(f"Characters removed   : {removed_chars:,}")
    print(f"Output directory      : {OUTPUT_DIR}")
    print(f"Error log             : {LOG_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    run_cleaning()
