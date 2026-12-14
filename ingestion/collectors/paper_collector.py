from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "sources.yaml"
OUTPUT_DIR = ROOT / "data" / "metadata"
OUTPUT_FILE = OUTPUT_DIR / "papers.jsonl"

ARXIV_API = "https://export.arxiv.org/api/query"
NTRS_API = "https://ntrs.nasa.gov/api"

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"

USER_AGENT = "SpaceVerseAI/1.0 (educational research project)"
LIMIT_PER_TOPIC = 10
REQUEST_TIMEOUT = 45

TOPICS = {
    "solar_system": {
        "terms": ["solar system", "planetary science", "planets", "planetary bodies"],
        "category": "astro-ph.EP",
    },
    "stars_and_galaxies": {
        "terms": ["stars", "galaxies", "stellar evolution", "galactic astronomy"],
        "category": "astro-ph.GA",
    },
    "black_holes": {
        "terms": ["black holes", "gravitational waves", "event horizon"],
        "category": "astro-ph.HE",
    },
    "exoplanets": {
        "terms": ["exoplanets", "extrasolar planets", "planet detection"],
        "category": "astro-ph.EP",
    },
    "space_exploration": {
        "terms": ["space exploration", "spacecraft", "space missions"],
        "category": "astro-ph.IM",
    },
    "cosmology": {
        "terms": ["cosmology", "dark matter", "dark energy", "early universe"],
        "category": "astro-ph.CO",
    },
    "space_technology": {
        "terms": ["space technology", "space propulsion", "satellite technology"],
        "category": "astro-ph.IM",
    },
    "space_weather": {
        "terms": ["space weather", "solar wind", "geomagnetic storms"],
        "category": "astro-ph.SR",
    },
    "cosmic_events": {
        "terms": ["supernova", "gamma ray bursts", "cosmic events"],
        "category": "astro-ph.HE",
    },
}

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})


def now():
    return datetime.now(timezone.utc).isoformat()


def clean_text(value):
    if isinstance(value, list):
        value = " ".join(str(x) for x in value)
    return re.sub(r"\s+", " ", str(value or "")).strip()


def load_config():
    with CONFIG_PATH.open("r", encoding="utf-8-sig") as file:
        return yaml.safe_load(file) or {}


def make_id(source, url):
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    return f"{source}_{digest}"


def load_existing_records():
    records = {}

    if not OUTPUT_FILE.exists():
        return records

    with OUTPUT_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                record = json.loads(line)
                if record.get("document_id"):
                    records[record["document_id"]] = record
            except (json.JSONDecodeError, TypeError):
                continue

    return records


def save_all_records(records):
    temporary = OUTPUT_FILE.with_suffix(".jsonl.tmp")

    with temporary.open("w", encoding="utf-8") as file:
        for record in records.values():
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    temporary.replace(OUTPUT_FILE)


def update_pdf_status(record):
    if record.get("pdf_url"):
        record["pdf_status"] = "available"
        if record.get("download_status") not in ("downloaded", "download_failed"):
            record["download_status"] = "pending_download"
    else:
        record["pdf_status"] = "unavailable"
        if record.get("download_status") != "downloaded":
            record["download_status"] = "not_available"


def merge_record(records, new_record):
    document_id = new_record["document_id"]

    if document_id not in records:
        update_pdf_status(new_record)
        records[document_id] = new_record
        return "added"

    old = records[document_id]
    changed = False

    for key, value in new_record.items():
        if value is None or value == "" or value == []:
            continue

        old_value = old.get(key)

        if old_value is None or old_value == "" or old_value == []:
            old[key] = value
            changed = True
        elif key == "abstract" and len(str(value)) > len(str(old_value)):
            old[key] = value
            changed = True
        elif key == "authors" and len(value) > len(old_value):
            old[key] = value
            changed = True

    # A newly discovered PDF URL should update an old record.
    if new_record.get("pdf_url") and not old.get("pdf_url"):
        old["pdf_url"] = new_record["pdf_url"]
        changed = True

    previous_pdf_status = old.get("pdf_status")
    previous_download_status = old.get("download_status")

    update_pdf_status(old)

    if (
        old.get("pdf_status") != previous_pdf_status
        or old.get("download_status") != previous_download_status
    ):
        changed = True

    if changed:
        old["updated_metadata_at"] = now()
        return "updated"

    return "unchanged"


def request_json(url, params=None):
    response = session.get(
        url,
        params=params,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def find_value(obj, possible_keys):
    if isinstance(obj, dict):
        for key in possible_keys:
            value = obj.get(key)
            if value not in (None, "", [], {}):
                return value

        for value in obj.values():
            found = find_value(value, possible_keys)
            if found not in (None, "", [], {}):
                return found

    elif isinstance(obj, list):
        for item in obj:
            found = find_value(item, possible_keys)
            if found not in (None, "", [], {}):
                return found

    return None


def extract_authors(data):
    raw = find_value(
        data,
        ["authors", "authorMeta", "authorNames", "author"],
    )

    if not raw:
        return []

    if isinstance(raw, str):
        return [clean_text(raw)] if clean_text(raw) else []

    if isinstance(raw, dict):
        raw = [raw]

    authors = []

    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                name = clean_text(item)
            elif isinstance(item, dict):
                name = clean_text(
                    item.get("name")
                    or item.get("fullName")
                    or item.get("firstName")
                    or item.get("displayName")
                )
            else:
                continue

            if name and name not in authors:
                authors.append(name)

    return authors


def extract_pdf_url(data):
    if isinstance(data, str):
        candidate = data.strip()
        if candidate.startswith("https://") or candidate.startswith("http://"):
            return candidate
        return None

    if isinstance(data, list):
        for item in data:
            result = extract_pdf_url(item)
            if result:
                return result
        return None

    if isinstance(data, dict):
        # Prefer explicit PDF/download fields.
        for key in ("pdfUrl", "pdf_url", "downloadUrl", "fileUrl", "href", "url"):
            value = data.get(key)
            if isinstance(value, str) and value.startswith(("http://", "https://")):
                return value

        # Some NASA responses contain nested download objects.
        for value in data.values():
            result = extract_pdf_url(value)
            if result:
                return result

    return None


def enrich_ntrs_record(record):
    record_id = record.get("external_id")
    if not record_id:
        return record

    detail_url = f"{NTRS_API}/citations/{record_id}"
    downloads_url = f"{NTRS_API}/citations/{record_id}/downloads"

    try:
        detail = request_json(detail_url)

        if isinstance(detail, dict):
            abstract = find_value(detail, ["abstract", "abstractText"])
            if abstract:
                record["abstract"] = clean_text(abstract)

            authors = extract_authors(detail)
            if authors:
                record["authors"] = authors

            published = find_value(
                detail,
                ["published", "publicationDate", "publishedDate"],
            )
            if published:
                record["published_at"] = published

            record["ntrs_details_checked"] = True

    except (requests.RequestException, ValueError) as error:
        logging.warning(
            "NTRS details failed for %s: %s",
            record_id,
            error,
        )

    time.sleep(0.3)

    try:
        downloads = request_json(downloads_url)
        pdf_url = extract_pdf_url(downloads)

        if pdf_url:
            record["pdf_url"] = pdf_url

        record["ntrs_downloads_checked"] = True

    except (requests.RequestException, ValueError) as error:
        logging.warning(
            "NTRS downloads failed for %s: %s",
            record_id,
            error,
        )

    record["metadata_checked_at"] = now()
    update_pdf_status(record)

    return record


def collect_arxiv(topic, settings, records):
    terms = settings["terms"]
    category = settings["category"]

    term_query = " OR ".join(
        f'all:"{term}"' for term in terms
    )
    search_query = f"({term_query}) AND cat:{category}"

    params = {
        "search_query": search_query,
        "start": 0,
        "max_results": LIMIT_PER_TOPIC,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    response = session.get(
        ARXIV_API,
        params=params,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()

    root = ET.fromstring(response.content)
    added = updated = 0

    for entry in root.findall(f"{ATOM}entry"):
        entry_id = clean_text(entry.findtext(f"{ATOM}id"))
        title = clean_text(entry.findtext(f"{ATOM}title"))
        abstract = clean_text(entry.findtext(f"{ATOM}summary"))

        if not entry_id or not title:
            continue

        arxiv_id = entry_id.rsplit("/", 1)[-1]
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

        authors = [
            clean_text(author.findtext(f"{ATOM}name"))
            for author in entry.findall(f"{ATOM}author")
        ]

        categories = [
            item.get("term")
            for item in entry.findall(f"{ARXIV_NS}primary_category")
            if item.get("term")
        ]

        record = {
            "document_id": make_id("arxiv", entry_id),
            "source_id": "arxiv",
            "source_name": "arXiv",
            "external_id": arxiv_id,
            "title": title,
            "abstract": abstract,
            "authors": authors,
            "source_url": entry_id,
            "pdf_url": pdf_url,
            "content_type": "research_paper",
            "topic": topic,
            "language": "en",
            "published_at": clean_text(entry.findtext(f"{ATOM}published")),
            "updated_at": clean_text(entry.findtext(f"{ATOM}updated")),
            "categories": categories,
            "license": "unknown",
            "license_url": None,
            "collection_status": "metadata_collected",
            "collected_at": now(),
        }

        result = merge_record(records, record)

        if result == "added":
            added += 1
        elif result == "updated":
            updated += 1

    return added, updated


def collect_ntrs(topic, settings, records):
    query = " OR ".join(settings["terms"])

    params = {
        "q": query,
        "page.size": LIMIT_PER_TOPIC,
        "page.from": 0,
        "disseminated": "DOCUMENT_AND_METADATA",
    }

    payload = request_json(
        f"{NTRS_API}/citations/search",
        params=params,
    )

    results = payload.get("results", []) if isinstance(payload, dict) else []

    added = updated = 0
    records_to_enrich = []

    for item in results:
        if not isinstance(item, dict):
            continue

        record_id = str(item.get("id") or item.get("stiId") or "")
        title = clean_text(item.get("title"))

        if not record_id or not title:
            continue

        source_url = f"https://ntrs.nasa.gov/citations/{record_id}"

        record = {
            "document_id": make_id("ntrs", source_url),
            "source_id": "nasa_ntrs",
            "source_name": "NASA Technical Reports Server",
            "external_id": record_id,
            "title": title,
            "abstract": clean_text(item.get("abstract")),
            "authors": extract_authors(item),
            "source_url": source_url,
            "pdf_url": extract_pdf_url(item),
            "content_type": "technical_report",
            "topic": topic,
            "language": "en",
            "published_at": (
                item.get("published")
                or item.get("publicationDate")
                or item.get("publishedDate")
            ),
            "license": "review_required",
            "license_url": None,
            "collection_status": "metadata_collected",
            "collected_at": now(),
        }

        result = merge_record(records, record)

        if result == "added":
            added += 1
        elif result == "updated":
            updated += 1

        records_to_enrich.append(record["document_id"])

    for document_id in records_to_enrich:
        existing = records[document_id]

        if (
            existing.get("ntrs_details_checked")
            and existing.get("ntrs_downloads_checked")
        ):
            continue

        enrich_ntrs_record(existing)
        time.sleep(0.3)

    return added, updated


def main():
    config = load_config()

    sources = {
        item["id"]: item
        for item in config.get("sources", [])
    }

    for source_id in ("arxiv", "nasa_ntrs"):
        if not sources.get(source_id, {}).get("enabled", False):
            raise SystemExit(f"{source_id} is disabled in sources.yaml.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = load_existing_records()

    # Add download-status fields to previously collected records.
    for record in records.values():
        update_pdf_status(record)

    total_added = 0
    total_updated = 0
    failures = []

    print("SpaceVerse AI - Paper Collector")
    print("=" * 55)
    print(f"Existing records: {len(records)}")

    for topic, settings in TOPICS.items():
        print(f"\nTopic: {topic}")

        try:
            added, updated = collect_arxiv(topic, settings, records)
            total_added += added
            total_updated += updated
            print(f"  arXiv: {added} added, {updated} updated")

        except (requests.RequestException, ET.ParseError, ValueError) as error:
            failures.append(f"arXiv / {topic}: {error}")
            logging.exception("arXiv failed for %s", topic)
            print(f"  arXiv FAILED: {error}")

        time.sleep(3)

        try:
            added, updated = collect_ntrs(topic, settings, records)
            total_added += added
            total_updated += updated
            print(f"  NASA NTRS: {added} added, {updated} updated")

        except (requests.RequestException, ValueError, KeyError) as error:
            failures.append(f"NASA NTRS / {topic}: {error}")
            logging.exception("NASA NTRS failed for %s", topic)
            print(f"  NASA NTRS FAILED: {error}")

        save_all_records(records)

    save_all_records(records)

    pdf_available = sum(
        1 for record in records.values()
        if record.get("pdf_status") == "available"
    )

    pending_download = sum(
        1 for record in records.values()
        if record.get("download_status") == "pending_download"
    )

    print("\n" + "=" * 55)
    print(f"New records: {total_added}")
    print(f"Updated records: {total_updated}")
    print(f"Total records: {len(records)}")
    print(f"PDFs available: {pdf_available}")
    print(f"Pending downloads: {pending_download}")
    print(f"Failed searches: {len(failures)}")
    print(f"Output: {OUTPUT_FILE}")

    if failures:
        print("\nSome requests failed. Review the errors before proceeding.")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    main()
