
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "metadata"
REPORT_FILE = OUTPUT_DIR / "language_detection_report.json"

# Classification thresholds
MIN_LETTERS = 20
DOMINANT_LANGUAGE_THRESHOLD = 0.70
MIXED_LANGUAGE_THRESHOLD = 0.15

ARABIC_PATTERN = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF"
    r"\uFB50-\uFDFF\uFE70-\uFEFF]"
)

LATIN_PATTERN = re.compile(r"[A-Za-z]")

LOG = logging.getLogger(__name__)


def count_letters(text: str) -> dict[str, int]:
    """Count Arabic and Latin letters in text."""

    arabic_count = len(ARABIC_PATTERN.findall(text))
    latin_count = len(LATIN_PATTERN.findall(text))

    return {
        "arabic": arabic_count,
        "english": latin_count,
        "total": arabic_count + latin_count,
    }


def classify_language(counts: dict[str, int]) -> dict[str, Any]:
    """Classify text using Arabic and Latin letter proportions."""

    arabic = counts["arabic"]
    english = counts["english"]
    total = counts["total"]

    if total < MIN_LETTERS:
        return {
            "language": "Unknown",
            "arabic_percentage": 0.0,
            "english_percentage": 0.0,
        }

    arabic_ratio = arabic / total
    english_ratio = english / total

    if arabic_ratio >= DOMINANT_LANGUAGE_THRESHOLD:
        language = "Arabic"

    elif english_ratio >= DOMINANT_LANGUAGE_THRESHOLD:
        language = "English"

    elif (
        arabic_ratio >= MIXED_LANGUAGE_THRESHOLD
        and english_ratio >= MIXED_LANGUAGE_THRESHOLD
    ):
        language = "Mixed"

    elif arabic > english:
        language = "Arabic"

    else:
        language = "English"

    return {
        "language": language,
        "arabic_percentage": round(arabic_ratio * 100, 2),
        "english_percentage": round(english_ratio * 100, 2),
    }


def get_page_text(page: dict[str, Any]) -> str:
    text = page.get("text", "")
    return text if isinstance(text, str) else ""


def analyze_page(
    page: dict[str, Any],
    page_index: int,
) -> dict[str, Any]:

    text = get_page_text(page)
    counts = count_letters(text)
    classification = classify_language(counts)

    return {
        "page_number": page.get("page_number", page_index + 1),
        "language": classification["language"],
        "arabic_percentage": classification["arabic_percentage"],
        "english_percentage": classification["english_percentage"],
        "arabic_characters": counts["arabic"],
        "english_characters": counts["english"],
        "total_letters": counts["total"],
    }


def analyze_document(document: dict[str, Any]) -> dict[str, Any]:
    pages = document.get("pages", [])

    if not isinstance(pages, list):
        pages = []

    page_results = [
        analyze_page(page, index)
        for index, page in enumerate(pages)
        if isinstance(page, dict)
    ]

    total_arabic = sum(
        page["arabic_characters"] for page in page_results
    )

    total_english = sum(
        page["english_characters"] for page in page_results
    )

    total_letters = total_arabic + total_english

    document_counts = {
        "arabic": total_arabic,
        "english": total_english,
        "total": total_letters,
    }

    classification = classify_language(document_counts)

    page_distribution = Counter(
        page["language"] for page in page_results
    )

    return {
        "document_id": document.get("document_id"),
        "document_language": classification["language"],
        "arabic_percentage": classification["arabic_percentage"],
        "english_percentage": classification["english_percentage"],
        "arabic_characters": total_arabic,
        "english_characters": total_english,
        "total_letters": total_letters,
        "total_pages": len(page_results),
        "page_language_distribution": dict(page_distribution),
        "pages": page_results,
    }


def load_and_analyze() -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    results = []
    errors = []

    files = sorted(INPUT_DIR.glob("*.json"))

    for index, file_path in enumerate(files, start=1):
        try:
            with file_path.open("r", encoding="utf-8") as file:
                document = json.load(file)

            if not isinstance(document, dict):
                raise ValueError("JSON root must be an object")

            if document.get("cleaning_status") != "completed":
                raise ValueError("Document is not successfully cleaned")

            result = analyze_document(document)
            result["file_name"] = file_path.name

            results.append(result)

            print(
                f"[{index}/{len(files)}] "
                f"{file_path.name}: {result['document_language']}"
            )

        except Exception as exc:
            errors.append({
                "file_name": file_path.name,
                "error": str(exc),
            })

            LOG.exception("Failed to analyze %s", file_path.name)

    return results, errors


def build_report(
    results: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> dict[str, Any]:

    document_distribution = Counter(
        item["document_language"] for item in results
    )

    page_distribution = Counter()

    for item in results:
        page_distribution.update(
            item["page_language_distribution"]
        )

    total_arabic = sum(
        item["arabic_characters"] for item in results
    )

    total_english = sum(
        item["english_characters"] for item in results
    )

    total_letters = total_arabic + total_english

    return {
        "report_created_at": datetime.now(timezone.utc).isoformat(),
        "method": "unicode_arabic_and_latin_character_ratio",
        "thresholds": {
            "minimum_letters": MIN_LETTERS,
            "dominant_language": DOMINANT_LANGUAGE_THRESHOLD,
            "mixed_language": MIXED_LANGUAGE_THRESHOLD,
        },
        "total_documents": len(results),
        "failed_documents": len(errors),
        "total_pages": sum(
            item["total_pages"] for item in results
        ),
        "overall_language_distribution": {
            "documents": dict(document_distribution),
            "pages": dict(page_distribution),
        },
        "overall_character_distribution": {
            "arabic": total_arabic,
            "english": total_english,
            "total": total_letters,
            "arabic_percentage": round(
                total_arabic / total_letters * 100, 2
            ) if total_letters else 0.0,
            "english_percentage": round(
                total_english / total_letters * 100, 2
            ) if total_letters else 0.0,
        },
        "documents": results,
        "errors": errors,
        "original_files_modified": False,
    }


def save_report(report: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
    print("SPACEVERSE AI - LANGUAGE DETECTION")
    print("=" * 60)

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Input directory not found: {INPUT_DIR}"
        )

    results, errors = load_and_analyze()

    report = build_report(results, errors)
    save_report(report)

    print("\n" + "=" * 60)
    print("LANGUAGE DETECTION SUMMARY")
    print("=" * 60)

    print(f"Documents analyzed: {len(results)}")
    print(f"Failed documents: {len(errors)}")
    print(f"Pages analyzed: {report['total_pages']}")

    print("\nDocument language distribution:")

    for language, count in sorted(
        report["overall_language_distribution"]["documents"].items()
    ):
        print(f"  {language}: {count}")

    print("\nPage language distribution:")

    for language, count in sorted(
        report["overall_language_distribution"]["pages"].items()
    ):
        print(f"  {language}: {count}")

    print("\nOriginal files were not modified.")
    print(f"Report saved to: {REPORT_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    main()
