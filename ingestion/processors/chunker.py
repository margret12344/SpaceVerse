import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "interim" / "chunks"
CLASSIFICATION_REPORT = (
    PROJECT_ROOT / "data" / "metadata" / "topic_classification_report.json"
)
REPORT_PATH = (
    PROJECT_ROOT / "data" / "metadata" / "chunking_report.json"
)

MODEL_NAME = "google/embeddinggemma-300m"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
MIN_CHUNK_SIZE = 50

logger = logging.getLogger("chunker")


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def load_classifications() -> dict[str, dict[str, Any]]:
    report = load_json(CLASSIFICATION_REPORT)
    records = report.get("documents", [])

    if isinstance(records, dict):
        return records

    if not isinstance(records, list):
        raise ValueError("Invalid documents field in classification report.")

    return {
        record["document_id"]: record
        for record in records
        if isinstance(record, dict) and record.get("document_id")
    }


def tokenize(tokenizer: Any, text: str) -> list[int]:
    return tokenizer.encode(text).ids


def decode(tokenizer: Any, token_ids: list[int]) -> str:
    return tokenizer.decode(token_ids).strip()


def split_into_segments(text: str) -> list[str]:
    paragraphs = re.split(r"\n\s*\n", text)
    segments: list[str] = []

    for paragraph in paragraphs:
        paragraph = re.sub(r"\s+", " ", paragraph).strip()

        if not paragraph:
            continue

        sentences = re.split(
            r"(?<=[.!?])\s+(?=[A-Z0-9])",
            paragraph,
        )

        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                segments.append(sentence)

    return segments


def split_long_segment(
    tokenizer: Any,
    segment: str,
) -> list[str]:
    token_ids = tokenize(tokenizer, segment)

    if len(token_ids) <= CHUNK_SIZE:
        return [segment]

    parts = []
    start = 0
    step = CHUNK_SIZE - CHUNK_OVERLAP

    while start < len(token_ids):
        end = min(start + CHUNK_SIZE, len(token_ids))
        part = decode(tokenizer, token_ids[start:end])

        if part:
            parts.append(part)

        if end == len(token_ids):
            break

        start += step

    return parts


def create_page_chunks(
    tokenizer: Any,
    page_text: str,
) -> list[str]:
    segments = split_into_segments(page_text)

    expanded_segments: list[str] = []

    for segment in segments:
        expanded_segments.extend(
            split_long_segment(tokenizer, segment)
        )

    chunks: list[str] = []
    current_ids: list[int] = []

    def flush() -> None:
        nonlocal current_ids

        if not current_ids:
            return

        text = decode(tokenizer, current_ids)

        if text and len(current_ids) >= MIN_CHUNK_SIZE:
            chunks.append(text)

        current_ids = current_ids[-CHUNK_OVERLAP:]

    for segment in expanded_segments:
        segment_ids = tokenize(tokenizer, segment)

        if not segment_ids:
            continue

        if len(current_ids) + len(segment_ids) <= CHUNK_SIZE:
            if current_ids:
                separator_ids = tokenize(tokenizer, "\n\n")
                current_ids.extend(separator_ids)

            current_ids.extend(segment_ids)
            continue

        flush()

        separator_ids = tokenize(tokenizer, "\n\n")
        available = CHUNK_SIZE - len(current_ids) - len(separator_ids)

        if available > 0:
            current_ids.extend(separator_ids)
            current_ids.extend(segment_ids[:available])

        remaining = segment_ids[max(available, 0):]

        while remaining:
            if len(current_ids) >= CHUNK_SIZE:
                flush()

            capacity = CHUNK_SIZE - len(current_ids)
            current_ids.extend(remaining[:capacity])
            remaining = remaining[capacity:]

            if remaining:
                flush()

    if current_ids:
        text = decode(tokenizer, current_ids)

        if text and len(current_ids) >= MIN_CHUNK_SIZE:
            chunks.append(text)

    return chunks


def build_chunk_record(
    document: dict[str, Any],
    classification: dict[str, Any],
    page_number: int,
    chunk_index: int,
    chunk_text: str,
    tokenizer: Any,
) -> dict[str, Any]:
    metadata = document.get("source_metadata", {})
    document_id = document["document_id"]

    return {
        "chunk_id": f"{document_id}_p{page_number}_c{chunk_index}",
        "document_id": document_id,
        "text": chunk_text,
        "token_count": len(tokenize(tokenizer, chunk_text)),
        "page_number": page_number,
        "chunk_index": chunk_index,
        "title": metadata.get("title"),
        "authors": metadata.get("authors", []),
        "source_id": metadata.get("source_id"),
        "source_name": metadata.get("source_name"),
        "source_url": metadata.get("source_url"),
        "pdf_url": metadata.get("pdf_url"),
        "published_at": metadata.get("published_at"),
        "license": metadata.get("license"),
        "license_url": metadata.get("license_url"),
        "content_type": metadata.get("content_type"),
        "language": metadata.get("language"),
        "topic": classification.get(
            "primary_category",
            metadata.get("topic"),
        ),
        "classification_confidence": classification.get("confidence"),
        "classification_is_tie": classification.get("is_tie"),
    }


def process_document(
    path: Path,
    tokenizer: Any,
    classifications: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    document = load_json(path)
    document_id = document.get("document_id")

    if not document_id:
        raise ValueError("Missing document_id.")

    pages = document.get("pages")

    if not isinstance(pages, list):
        raise ValueError("Invalid or missing pages list.")

    classification = classifications.get(document_id, {})
    document_chunks = []
    chunk_number = 0

    for page in pages:
        page_number = page.get("page_number")
        page_text = page.get("text", "")

        if not isinstance(page_text, str) or not page_text.strip():
            continue

        page_chunks = create_page_chunks(tokenizer, page_text)

        for page_chunk_index, chunk_text in enumerate(page_chunks, start=1):
            chunk_number += 1

            document_chunks.append(
                build_chunk_record(
                    document=document,
                    classification=classification,
                    page_number=page_number,
                    chunk_index=page_chunk_index,
                    chunk_text=chunk_text,
                    tokenizer=tokenizer,
                )
            )

    output = {
        "document_id": document_id,
        "title": document.get("source_metadata", {}).get("title"),
        "chunk_count": len(document_chunks),
        "chunks": document_chunks,
    }

    save_json(OUTPUT_DIR / f"{document_id}.json", output)

    return {
        "document_id": document_id,
        "chunk_count": len(document_chunks),
        "pages_processed": len(pages),
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading EmbeddingGemma tokenizer...")
    model = TextEmbedding(model_name=MODEL_NAME)
    tokenizer = model.model.tokenizer

    print("Loading topic classifications...")
    classifications = load_classifications()

    input_files = sorted(INPUT_DIR.glob("*.json"))

    if not input_files:
        raise RuntimeError(f"No JSON documents found in {INPUT_DIR}")

    print(f"Found {len(input_files)} input documents.")
    print(f"Chunk size: {CHUNK_SIZE} tokens")
    print(f"Overlap: {CHUNK_OVERLAP} tokens")
    print(f"Output: {OUTPUT_DIR}")

    successful = []
    failed = []

    for index, path in enumerate(input_files, start=1):
        try:
            result = process_document(
                path,
                tokenizer,
                classifications,
            )
            successful.append(result)

            print(
                f"[{index}/{len(input_files)}] "
                f"{result['document_id']}: "
                f"{result['chunk_count']} chunks"
            )

        except Exception as exc:
            logger.exception("Failed processing %s", path.name)
            failed.append({
                "file": path.name,
                "error": str(exc),
            })

    total_chunks = sum(
        item["chunk_count"] for item in successful
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_name": MODEL_NAME,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "minimum_chunk_size": MIN_CHUNK_SIZE,
        "input_documents": len(input_files),
        "successful_documents": len(successful),
        "failed_documents": len(failed),
        "total_chunks": total_chunks,
        "documents": successful,
        "failed": failed,
    }

    save_json(REPORT_PATH, report)

    print("\n" + "=" * 55)
    print("CHUNKING COMPLETED")
    print("=" * 55)
    print(f"Input documents      : {len(input_files)}")
    print(f"Successful documents : {len(successful)}")
    print(f"Failed documents     : {len(failed)}")
    print(f"Total chunks         : {total_chunks}")
    print(f"Output directory    : {OUTPUT_DIR}")
    print(f"Report               : {REPORT_PATH}")
    print("=" * 55)


if __name__ == "__main__":
    main()
