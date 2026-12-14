
from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "data" / "processed"
CONFIG_FILE = ROOT / "config" / "categories.yaml"
OUTPUT_FILE = ROOT / "data" / "metadata" / "topic_classification_report.json"

MIN_SCORE = 1
TOP_MATCHES = 3

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

logger = logging.getLogger(__name__)


def normalize_text(text: str) -> str:
    """Normalize text for keyword matching."""
    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()
    text = re.sub(r"[\u2010-\u2015]", "-", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_categories() -> dict[str, dict[str, Any]]:
    """Load category names and keywords from YAML."""
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Categories configuration not found: {CONFIG_FILE}"
        )

    with CONFIG_FILE.open("r", encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid categories.yaml structure.")

    categories = config.get("categories")

    if not isinstance(categories, dict) or not categories:
        raise ValueError("No categories found in categories.yaml.")

    validated = {}

    for category_id, details in categories.items():
        if not isinstance(details, dict):
            raise ValueError(
                f"Invalid configuration for category: {category_id}"
            )

        name = details.get("name", category_id)
        keywords = details.get("keywords", [])

        if not isinstance(keywords, list) or not keywords:
            raise ValueError(
                f"Category '{category_id}' has no valid keywords."
            )

        normalized_keywords = []

        for keyword in keywords:
            if not isinstance(keyword, str) or not keyword.strip():
                continue

            normalized_keywords.append(
                normalize_text(keyword)
            )

        if not normalized_keywords:
            raise ValueError(
                f"Category '{category_id}' has no usable keywords."
            )

        validated[category_id] = {
            "name": name,
            "keywords": list(dict.fromkeys(normalized_keywords)),
        }

    return validated


def load_document(file_path: Path) -> dict[str, Any]:
    """Read a processed document JSON file."""
    with file_path.open("r", encoding="utf-8-sig") as file:
        document = json.load(file)

    if not isinstance(document, dict):
        raise ValueError("Document must be a JSON object.")

    document_id = document.get("document_id")

    if not document_id:
        raise ValueError("Missing document_id.")

    pages = document.get("pages")

    if not isinstance(pages, list):
        raise ValueError("Document pages must be a list.")

    return document


def extract_document_text(document: dict[str, Any]) -> str:
    """Combine all page text into one searchable document."""
    page_texts = []

    for page in document.get("pages", []):
        if not isinstance(page, dict):
            continue

        text = page.get("text", "")

        if isinstance(text, str) and text.strip():
            page_texts.append(text)

    return normalize_text(" ".join(page_texts))


def count_keyword_matches(
    text: str,
    keyword: str,
) -> int:
    """Count whole-word or whole-phrase occurrences."""
    pattern = (
        r"(?<!\w)"
        + re.escape(keyword)
        + r"(?!\w)"
    )

    return len(re.findall(pattern, text))


def classify_document(
    text: str,
    categories: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Calculate category scores and select the best match."""
    scores = {}

    for category_id, details in categories.items():
        score = 0
        matched_keywords = []

        for keyword in details["keywords"]:
            occurrences = count_keyword_matches(text, keyword)

            if occurrences > 0:
                # Longer phrases receive slightly higher weight.
                weight = 2 if " " in keyword else 1

                score += occurrences * weight

                matched_keywords.append({
                    "keyword": keyword,
                    "occurrences": occurrences,
                    "weight": weight,
                })

        scores[category_id] = {
            "category_name": details["name"],
            "score": score,
            "matched_keywords": matched_keywords,
        }

    ranked = sorted(
        scores.items(),
        key=lambda item: (
            item[1]["score"],
            len(item[1]["matched_keywords"]),
        ),
        reverse=True,
    )

    positive_matches = [
        item for item in ranked
        if item[1]["score"] >= MIN_SCORE
    ]

    if not positive_matches:
        return {
            "primary_category": "unclassified",
            "primary_category_name": "Unclassified",
            "confidence": 0.0,
            "is_tie": False,
            "matched_categories": [],
            "all_category_scores": scores,
        }

    best_category_id, best_result = positive_matches[0]

    second_score = (
        positive_matches[1][1]["score"]
        if len(positive_matches) > 1
        else 0
    )

    total_score = sum(
        result["score"]
        for _, result in positive_matches
    )

    confidence = (
        best_result["score"] / total_score
        if total_score > 0
        else 0.0
    )

    is_tie = (
        len(positive_matches) > 1
        and best_result["score"] == second_score
    )

    matched_categories = []

    for category_id, result in positive_matches[:TOP_MATCHES]:
        matched_categories.append({
            "category_id": category_id,
            "category_name": result["category_name"],
            "score": result["score"],
            "matched_keywords": result["matched_keywords"],
        })

    return {
        "primary_category": best_category_id,
        "primary_category_name": best_result["category_name"],
        "confidence": round(confidence, 4),
        "is_tie": is_tie,
        "matched_categories": matched_categories,
        "all_category_scores": scores,
    }


def process_documents() -> dict[str, Any]:
    """Classify all processed documents without modifying them."""
    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Processed directory not found: {INPUT_DIR}"
        )

    categories = load_categories()

    files = sorted(INPUT_DIR.glob("*.json"))

    if not files:
        raise FileNotFoundError(
            f"No JSON documents found in {INPUT_DIR}"
        )

    results = []
    failed_documents = []

    logger.info("Loaded %d categories.", len(categories))
    logger.info("Found %d processed documents.", len(files))

    for index, file_path in enumerate(files, start=1):
        try:
            document = load_document(file_path)

            text = extract_document_text(document)

            if not text:
                raise ValueError("Document contains no searchable text.")

            classification = classify_document(
                text,
                categories,
            )

            results.append({
                "document_id": document["document_id"],
                "file_name": file_path.name,
                "total_pages": len(document["pages"]),
                **classification,
            })

        except Exception as exc:
            logger.error(
                "Failed to classify %s: %s",
                file_path.name,
                exc,
            )

            failed_documents.append({
                "file_name": file_path.name,
                "error": str(exc),
            })

        if index % 10 == 0 or index == len(files):
            logger.info(
                "Processed %d/%d documents.",
                index,
                len(files),
            )

    category_distribution = Counter(
        result["primary_category"]
        for result in results
    )

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_input_documents": len(files),

        "successfully_classified": len(results),

        "failed_documents_count": len(failed_documents),

        "unclassified_documents": category_distribution.get(
            "unclassified", 0
        ),

        "documents_with_ties": sum(
            1 for result in results if result["is_tie"]
        ),

        "category_distribution": dict(
            category_distribution
        ),

        "documents": results,

        "failed_documents": failed_documents,
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_file = OUTPUT_FILE.with_suffix(".tmp")

    with temporary_file.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    temporary_file.replace(OUTPUT_FILE)

    logger.info("=" * 55)
    logger.info("TOPIC CLASSIFICATION COMPLETED")
    logger.info("Input documents: %d", len(files))
    logger.info("Successfully classified: %d", len(results))
    logger.info("Failed: %d", len(failed_documents))
    logger.info(
        "Unclassified: %d",
        report["unclassified_documents"],
    )
    logger.info("Output: %s", OUTPUT_FILE)
    logger.info("=" * 55)

    return report


if __name__ == "__main__":
    process_documents()
