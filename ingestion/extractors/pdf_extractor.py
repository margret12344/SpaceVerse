
from __future__ import annotations

import json
import logging
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf


ROOT = Path(__file__).resolve().parents[2]

METADATA_FILE = ROOT / "data" / "metadata" / "papers.jsonl"
INPUT_DIR = ROOT / "data" / "raw" / "papers"
OUTPUT_DIR = ROOT / "data" / "interim"
LOG_FILE = OUTPUT_DIR / "pdf_extraction_errors.log"

COMPLETED_STATUSES = {"completed", "completed_no_text"}

# Re-extract existing documents after creating a verified backup.
FORCE_REEXTRACTION = True

# Minimum number of blocks on each side to consider a page multi-column.
MIN_COLUMN_BLOCKS = 2

# Tolerance around the page center.
COLUMN_TOLERANCE = 8.0


def setup_logging() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=str(LOG_FILE),
        level=logging.ERROR,
        format="%(asctime)s | %(levelname)s | %(message)s",
        encoding="utf-8",
    )


def load_metadata() -> list[dict[str, Any]]:
    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    records = []

    with METADATA_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logging.error(
                    "Invalid JSON at line %s: %s",
                    line_number,
                    exc,
                )

    return records


def get_output_path(document_id: str) -> Path:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", document_id)
    return OUTPUT_DIR / f"{safe_id}.json"


def already_extracted(output_path: Path) -> bool:
    if not output_path.is_file():
        return False

    try:
        with output_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        return data.get("extraction_status") in COMPLETED_STATUSES

    except (json.JSONDecodeError, OSError, AttributeError):
        return False


def resolve_pdf_path(local_path: str) -> Path:
    path = Path(local_path)

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def get_text_blocks(page: pymupdf.Page) -> list[dict[str, Any]]:
    """Extract valid text blocks with their page coordinates."""

    raw_blocks = page.get_text("blocks", sort=False)
    blocks = []

    for block in raw_blocks:
        if len(block) < 7:
            continue

        x0, y0, x1, y1, text, _, block_type = block[:7]

        # Ignore images and other non-text blocks.
        if block_type != 0:
            continue

        text = text.strip()

        if not text:
            continue

        blocks.append({
            "x0": float(x0),
            "y0": float(y0),
            "x1": float(x1),
            "y1": float(y1),
            "center_y": (float(y0) + float(y1)) / 2,
            "text": text,
        })

    return blocks


def order_single_column(
    blocks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Order blocks vertically, then horizontally."""

    return sorted(
        blocks,
        key=lambda block: (
            round(block["y0"], 1),
            block["x0"],
        ),
    )


def order_multi_column(
    blocks: list[dict[str, Any]],
    page_width: float,
) -> list[dict[str, Any]]:
    """
    Order clearly separated two-column layouts.

    Full-width blocks are used as separators.
    Within each section, the left column is read before
    the right column.
    """

    middle = page_width / 2

    left_blocks = []
    right_blocks = []
    spanning_blocks = []

    for block in blocks:
        if block["x1"] <= middle + COLUMN_TOLERANCE:
            left_blocks.append(block)

        elif block["x0"] >= middle - COLUMN_TOLERANCE:
            right_blocks.append(block)

        else:
            spanning_blocks.append(block)

    # If the layout is not clearly two-column, use normal ordering.
    if (
        len(left_blocks) < MIN_COLUMN_BLOCKS
        or len(right_blocks) < MIN_COLUMN_BLOCKS
    ):
        return order_single_column(blocks)

    left_blocks.sort(key=lambda block: block["y0"])
    right_blocks.sort(key=lambda block: block["y0"])
    spanning_blocks.sort(key=lambda block: block["y0"])

    ordered = []
    used_left = set()
    used_right = set()

    previous_boundary = float("-inf")

    def add_column_section(next_boundary: float) -> None:
        """Add left-column text followed by right-column text."""

        section_left = [
            (index, block)
            for index, block in enumerate(left_blocks)
            if index not in used_left
            and previous_boundary <= block["center_y"] < next_boundary
        ]

        section_right = [
            (index, block)
            for index, block in enumerate(right_blocks)
            if index not in used_right
            and previous_boundary <= block["center_y"] < next_boundary
        ]

        for index, block in section_left:
            ordered.append(block)
            used_left.add(index)

        for index, block in section_right:
            ordered.append(block)
            used_right.add(index)

    for spanning in spanning_blocks:
        boundary = spanning["center_y"]

        add_column_section(boundary)

        ordered.append(spanning)

        previous_boundary = boundary

    add_column_section(float("inf"))

    return ordered


def extract_page_text(page: pymupdf.Page) -> tuple[str, str]:
    """Extract text and choose an ordering strategy."""

    blocks = get_text_blocks(page)

    if not blocks:
        return "", "text_blocks"

    page_width = float(page.rect.width)

    middle = page_width / 2

    left_count = sum(
        1 for block in blocks
        if block["x1"] <= middle + COLUMN_TOLERANCE
    )

    right_count = sum(
        1 for block in blocks
        if block["x0"] >= middle - COLUMN_TOLERANCE
    )

    if (
        left_count >= MIN_COLUMN_BLOCKS
        and right_count >= MIN_COLUMN_BLOCKS
    ):
        ordered_blocks = order_multi_column(
            blocks,
            page_width,
        )
        method = "text_blocks_two_column_heuristic"

    else:
        ordered_blocks = order_single_column(blocks)
        method = "text_blocks_spatial_order"

    text = "\n\n".join(
        block["text"] for block in ordered_blocks
    ).strip()

    return text, method


def extract_pdf(record: dict[str, Any]) -> dict[str, Any]:
    document_id = record["document_id"]
    local_path = resolve_pdf_path(record["local_path"])

    if not local_path.is_file():
        raise FileNotFoundError(
            f"PDF file not found: {local_path}"
        )

    with local_path.open("rb") as file:
        if file.read(5) != b"%PDF-":
            raise ValueError("File does not have a valid PDF signature")

    pages = []
    total_characters = 0
    pages_with_text = 0
    extraction_methods = {}

    with pymupdf.open(local_path) as pdf:
        page_count = len(pdf)

        for page_index, page in enumerate(pdf):
            text, method = extract_page_text(page)

            if text:
                pages_with_text += 1

            total_characters += len(text)

            extraction_methods[method] = (
                extraction_methods.get(method, 0) + 1
            )

            pages.append({
                "page_number": page_index + 1,
                "text": text,
            })

    extraction_status = (
        "completed" if total_characters > 0
        else "completed_no_text"
    )

    return {
        "document_id": document_id,
        "source_metadata": record,
        "local_path": str(local_path.relative_to(ROOT)),
        "extraction_method": "PyMuPDF Text Blocks",
        "extraction_methods_by_page": extraction_methods,
        "extraction_status": extraction_status,
        "page_count": page_count,
        "pages_with_text": pages_with_text,
        "total_characters": total_characters,
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        "pages": pages,
    }


def create_verified_backup() -> Path:
    """
    Back up every existing extracted JSON file before replacement.
    Abort if the backup does not match the original files.
    """

    existing_files = sorted(OUTPUT_DIR.glob("*.json"))

    if not existing_files:
        raise RuntimeError(
            "No existing extraction files found. "
            "Expected the previous 113 JSON files."
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    backup_dir = ROOT / "data" / f"interim_backup_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=False)

    for source_file in existing_files:
        shutil.copy2(
            source_file,
            backup_dir / source_file.name,
        )

    backup_files = sorted(backup_dir.glob("*.json"))

    original_names = {file.name for file in existing_files}
    backup_names = {file.name for file in backup_files}

    if (
        len(existing_files) != len(backup_files)
        or original_names != backup_names
    ):
        raise RuntimeError(
            "Backup verification failed. "
            "Original files were not replaced."
        )

    for backup_file in backup_files:
        with backup_file.open("r", encoding="utf-8") as file:
            json.load(file)

    print(f"Backup verified: {len(backup_files)} files")
    print(f"Backup directory: {backup_dir}")

    return backup_dir


def save_result(
    output_path: Path,
    result: dict[str, Any],
) -> None:
    temporary_path = output_path.with_suffix(".tmp")

    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=2,
            )

        temporary_path.replace(output_path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def run_extraction() -> None:
    setup_logging()

    records = load_metadata()

    total = len(records)
    eligible = 0
    extracted = 0
    skipped = 0
    failed = 0
    unavailable = 0
    no_text = 0

    print("=" * 60)
    print("SPACEVERSE AI - PDF TEXT EXTRACTION")
    print("=" * 60)
    print(f"Metadata records: {total}")

    if FORCE_REEXTRACTION:
        create_verified_backup()

    for index, record in enumerate(records, start=1):
        document_id = record.get("document_id")

        if not document_id:
            failed += 1
            logging.error(
                "Record %s has no document_id",
                index,
            )
            continue

        local_path_value = record.get("local_path")

        if not local_path_value:
            unavailable += 1
            continue

        if (
            record.get("download_status") != "downloaded"
            or record.get("pdf_status") != "available"
        ):
            unavailable += 1
            continue

        eligible += 1
        output_path = get_output_path(document_id)

        if (
            not FORCE_REEXTRACTION
            and already_extracted(output_path)
        ):
            skipped += 1
            continue

        try:
            result = extract_pdf(record)
            save_result(output_path, result)

            if result["extraction_status"] == "completed_no_text":
                no_text += 1
            else:
                extracted += 1

            print(
                f"[{index}/{total}] Extracted: {document_id} "
                f"| Pages: {result['page_count']} "
                f"| Characters: {result['total_characters']}"
            )

        except Exception as exc:
            failed += 1

            logging.exception(
                "Extraction failed for %s: %s",
                document_id,
                exc,
            )

            print(
                f"[{index}/{total}] FAILED: {document_id} "
                f"| {exc}"
            )

    print("\n" + "=" * 60)
    print("EXTRACTION SUMMARY")
    print("=" * 60)
    print(f"Total metadata records : {total}")
    print(f"Eligible PDFs          : {eligible}")
    print(f"Successfully extracted : {extracted}")
    print(f"Completed without text : {no_text}")
    print(f"Already extracted      : {skipped}")
    print(f"Unavailable PDFs       : {unavailable}")
    print(f"Failed                 : {failed}")
    print(f"Output directory       : {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    run_extraction()
