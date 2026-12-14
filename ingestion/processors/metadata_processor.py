
from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "metadata" / "images.jsonl"
OUTPUT_FILE = ROOT / "data" / "processed" / "images_metadata.jsonl"
REPORT_FILE = ROOT / "data" / "metadata" / "metadata_processing_report.json"

REQUIRED_FIELDS = [
    "document_id",
    "source_id",
    "title",
    "topic",
    "local_path",
    "download_status",
]

OPTIONAL_FIELDS = [
    "source_name",
    "external_id",
    "description",
    "source_url",
    "original_url",
    "sha256",
    "mime_type",
    "width",
    "height",
    "license",
    "license_url",
    "license_status",
    "author",
    "credit",
    "attribution",
    "download_purpose",
    "created_at",
]

VALID_TOPICS = {
    "solar_system",
    "stars_and_galaxies",
    "black_holes",
    "exoplanets",
    "space_exploration",
    "cosmology",
    "space_technology",
    "space_weather",
    "cosmic_events",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

logger = logging.getLogger(__name__)


def load_jsonl(file_path: Path) -> list[dict[str, Any]]:
    """Load JSONL records without modifying the original file."""

    records = []

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)

                if not isinstance(record, dict):
                    raise ValueError("Record must be a JSON object.")

                records.append(record)

            except (json.JSONDecodeError, ValueError) as exc:
                logger.warning(
                    "Invalid record at line %s: %s",
                    line_number,
                    exc,
                )

    return records


def validate_record(
    record: dict[str, Any],
) -> list[str]:
    """Return validation errors for a metadata record."""

    errors = []

    for field in REQUIRED_FIELDS:
        value = record.get(field)

        if value is None or (
            isinstance(value, str) and not value.strip()
        ):
            errors.append(f"Missing required field: {field}")

    topic = record.get("topic")

    if topic and topic not in VALID_TOPICS:
        errors.append(f"Unknown topic: {topic}")

    if record.get("download_status") != "downloaded":
        errors.append("Image is not marked as downloaded.")

    local_path = record.get("local_path")

    if local_path:
        image_path = ROOT / Path(local_path)

        if not image_path.is_file():
            errors.append(f"Image file not found: {local_path}")

    return errors


def build_image_record(
    record: dict[str, Any],
) -> dict[str, Any]:
    """
    Build a structured image catalog record.

    Original metadata values are preserved.
    No OCR or image modification is performed.
    """

    processed_record = {
        "document_id": record.get("document_id"),
        "content_type": "image",
        "title": record.get("title"),
        "description": record.get("description", ""),
        "topic": record.get("topic"),
        "source": {
            "source_id": record.get("source_id"),
            "source_name": record.get("source_name"),
            "external_id": record.get("external_id"),
            "source_url": record.get("source_url"),
            "original_url": record.get("original_url"),
        },
        "file": {
            "local_path": record.get("local_path"),
            "sha256": record.get("sha256"),
            "mime_type": record.get("mime_type"),
            "width": record.get("width"),
            "height": record.get("height"),
        },
        "rights": {
            "license": record.get("license"),
            "license_url": record.get("license_url"),
            "license_status": record.get("license_status"),
            "author": record.get("author"),
            "credit": record.get("credit"),
            "attribution": record.get("attribution"),
        },
        "download": {
            "status": record.get("download_status"),
            "purpose": record.get("download_purpose"),
            "created_at": record.get("created_at"),
        },
        "retrieval": {
            "searchable": True,
            "search_fields": [
                "title",
                "description",
                "topic",
                "source.source_name",
            ],
        },
    }

    return processed_record


def save_jsonl(
    records: list[dict[str, Any]],
    output_file: Path,
) -> None:
    """Save processed records as UTF-8 JSONL."""

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_file.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:

        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )


def save_report(
    report: dict[str, Any],
) -> None:
    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report["processed_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    with REPORT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4,
        )


def process_metadata() -> None:
    logger.info("Starting image metadata processing.")

    if not INPUT_FILE.is_file():
        raise FileNotFoundError(
            f"Input metadata file not found: {INPUT_FILE}"
        )

    original_records = load_jsonl(INPUT_FILE)

    logger.info(
        "Loaded %s metadata records.",
        len(original_records),
    )

    processed_records = []
    failed_records = []

    topic_distribution = Counter()
    source_distribution = Counter()
    license_distribution = Counter()
    license_status_distribution = Counter()

    seen_ids = set()

    for index, record in enumerate(
        original_records,
        start=1,
    ):
        errors = validate_record(record)

        document_id = record.get("document_id")

        if document_id in seen_ids:
            errors.append(
                f"Duplicate document_id: {document_id}"
            )

        if document_id:
            seen_ids.add(document_id)

        if errors:
            failed_records.append({
                "record_number": index,
                "document_id": document_id,
                "errors": errors,
            })
            continue

        processed_record = build_image_record(record)

        processed_records.append(processed_record)

        topic_distribution[record.get("topic")] += 1
        source_distribution[record.get("source_id")] += 1
        license_distribution[
            record.get("license") or "unknown"
        ] += 1
        license_status_distribution[
            record.get("license_status") or "unknown"
        ] += 1

    save_jsonl(
        processed_records,
        OUTPUT_FILE,
    )

    report = {
        "input_file": str(INPUT_FILE.relative_to(ROOT)),
        "output_file": str(OUTPUT_FILE.relative_to(ROOT)),
        "total_records": len(original_records),
        "successfully_processed": len(processed_records),
        "failed_records": len(failed_records),
        "topic_distribution": dict(topic_distribution),
        "source_distribution": dict(source_distribution),
        "license_distribution": dict(license_distribution),
        "license_status_distribution": dict(
            license_status_distribution
        ),
        "failed_details": failed_records,
        "original_metadata_modified": False,
        "original_images_modified": False,
        "ocr_performed": False,
    }

    save_report(report)

    print("\n" + "=" * 55)
    print("IMAGE METADATA PROCESSING COMPLETED")
    print("=" * 55)

    print(f"Input records       : {len(original_records)}")
    print(f"Successfully processed: {len(processed_records)}")
    print(f"Failed records      : {len(failed_records)}")

    print("\nTopic distribution:")

    for topic, count in sorted(topic_distribution.items()):
        print(f"  {topic:<25} {count}")

    print("\nSource distribution:")

    for source, count in sorted(source_distribution.items()):
        print(f"  {source:<25} {count}")

    print("\nLicense status distribution:")

    for status, count in sorted(
        license_status_distribution.items()
    ):
        print(f"  {status:<35} {count}")

    print("\nOutput files:")
    print(f"  Catalog: {OUTPUT_FILE}")
    print(f"  Report : {REPORT_FILE}")

    print("\nOriginal images and metadata were not modified.")
    print("=" * 55)


if __name__ == "__main__":
    process_metadata()
