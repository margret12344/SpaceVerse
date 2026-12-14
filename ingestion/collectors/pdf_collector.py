from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

import requests


ROOT = Path(__file__).resolve().parents[2]

METADATA_FILE = ROOT / "data" / "metadata" / "papers.jsonl"
OUTPUT_DIR = ROOT / "data" / "raw" / "papers"

USER_AGENT = "SpaceVerseAI/1.0 (educational research project)"
REQUEST_TIMEOUT = (15, 90)
MAX_FILE_SIZE = 200 * 1024 * 1024
MAX_RETRIES = 3
CHUNK_SIZE = 64 * 1024

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})


def now():
    return datetime.now(timezone.utc).isoformat()


def load_records():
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
                record = json.loads(line)

                if isinstance(record, dict):
                    records.append(record)

            except json.JSONDecodeError:
                logging.warning(
                    "Skipping invalid JSON at line %s",
                    line_number,
                )

    return records


def save_records(records):
    temporary = METADATA_FILE.with_suffix(".jsonl.tmp")

    with temporary.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    temporary.replace(METADATA_FILE)


def is_pdf_file(path):
    if not path.exists() or path.stat().st_size < 5:
        return False

    try:
        with path.open("rb") as file:
            header = file.read(1024)

        return b"%PDF-" in header

    except OSError:
        return False


def get_output_path(record):
    document_id = str(record.get("document_id", "")).strip()

    if not document_id:
        raise ValueError("Record has no document_id.")

    safe_id = "".join(
        char for char in document_id
        if char.isalnum() or char in ("_", "-")
    )

    if not safe_id:
        raise ValueError("Invalid document_id.")

    return OUTPUT_DIR / f"{safe_id}.pdf"


from urllib.parse import urljoin

def resolve_ntrs_pdf_url(record):
    """
    Resolve NASA PDF URL using the actual external_id.
    Handles both dictionary and list API responses.
    """

    if record.get("source_id") != "nasa_ntrs":
        return record.get("pdf_url")

    external_id = str(
        record.get("external_id", "")
    ).strip()

    if not external_id.isdigit():
        logging.warning(
            "Invalid NASA external_id for %s",
            record.get("document_id"),
        )
        return record.get("pdf_url")

    api_url = (
        "https://ntrs.nasa.gov/api/citations/"
        f"{external_id}/downloads"
    )

    try:
        response = session.get(
            api_url,
            headers={"Accept": "application/json"},
            timeout=(15, 30),
        )
        response.raise_for_status()

        data = response.json()

        # NASA may return a list instead of a dictionary.
        if isinstance(data, list):
            pdf_items = [
                item for item in data
                if isinstance(item, dict)
                and str(item.get("mimetype", "")).lower().startswith(
                    "application/pdf"
                )
            ]

            if not pdf_items:
                logging.warning(
                    "No PDF entry in NASA response for %s",
                    external_id,
                )
                return record.get("pdf_url")

            data = pdf_items[0]

        if not isinstance(data, dict):
            logging.warning(
                "Unexpected NASA API response for %s: %s",
                external_id,
                type(data).__name__,
            )
            return record.get("pdf_url")

        mimetype = str(
            data.get("mimetype", "")
        ).lower()

        if not mimetype.startswith("application/pdf"):
            logging.warning(
                "NASA response is not a PDF for %s: %s",
                external_id,
                mimetype,
            )
            return record.get("pdf_url")

        links = data.get("links", {})

        if not isinstance(links, dict):
            links = {}

        pdf_path = (
            links.get("pdf")
            or links.get("original")
        )

        if not pdf_path:
            logging.warning(
                "No PDF link found for NASA ID %s",
                external_id,
            )
            return record.get("pdf_url")

        pdf_url = urljoin(
            "https://ntrs.nasa.gov",
            pdf_path,
        )

        record["pdf_url"] = pdf_url
        record["pdf_url_source"] = "NASA NTRS Downloads API"
        record["pdf_status"] = "available"

        print(
            f"  Resolved NASA PDF URL: {external_id}"
        )

        return pdf_url

    except (
        requests.RequestException,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        logging.warning(
            "NASA URL resolution failed for %s: %s",
            external_id,
            error,
        )
        return record.get("pdf_url")

def download_pdf(record):
    url = resolve_ntrs_pdf_url(record)

    if not url:
        record["pdf_status"] = "unavailable"
        record["download_status"] = "not_available"
        return "unavailable"

    if not str(url).startswith(("https://", "http://")):
        record["download_status"] = "download_failed"
        record["download_error"] = "Invalid PDF URL."
        return "failed"

    output_path = get_output_path(record)
    temporary_path = output_path.with_suffix(".pdf.part")

    if is_pdf_file(output_path):
        record["pdf_status"] = "available"
        record["download_status"] = "downloaded"
        record["local_path"] = output_path.relative_to(
            ROOT
        ).as_posix()
        record["file_size_bytes"] = output_path.stat().st_size

        return "already_downloaded"

    output_path.unlink(missing_ok=True)
    temporary_path.unlink(missing_ok=True)

    record["pdf_status"] = "available"
    record["download_status"] = "downloading"
    record["download_attempts"] = record.get(
        "download_attempts", 0
    )

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        record["download_attempts"] += 1
        record["last_download_attempt_at"] = now()

        try:
            print(
                f"  Attempt {attempt}/{MAX_RETRIES}: "
                f"{record.get('title', 'Untitled')[:75]}"
            )

            total_bytes = 0
            first_bytes = b""

            with session.get(
                url,
                stream=True,
                timeout=REQUEST_TIMEOUT,
                allow_redirects=True,
            ) as response:

                response.raise_for_status()

                content_length = response.headers.get(
                    "Content-Length"
                )

                if content_length:
                    try:
                        if int(content_length) > MAX_FILE_SIZE:
                            raise ValueError(
                                "File exceeds the 200 MB size limit."
                            )
                    except ValueError as error:
                        if "size limit" in str(error):
                            raise

                with temporary_path.open("wb") as file:
                    for chunk in response.iter_content(
                        chunk_size=CHUNK_SIZE
                    ):
                        if not chunk:
                            continue

                        total_bytes += len(chunk)

                        if total_bytes > MAX_FILE_SIZE:
                            raise ValueError(
                                "File exceeded the 200 MB size limit."
                            )

                        if len(first_bytes) < 1024:
                            first_bytes += chunk[
                                :1024 - len(first_bytes)
                            ]

                        file.write(chunk)

            if b"%PDF-" not in first_bytes:
                raise ValueError(
                    "Downloaded response is not a valid PDF file."
                )

            if total_bytes == 0:
                raise ValueError("Downloaded file is empty.")

            temporary_path.replace(output_path)

            record["pdf_status"] = "available"
            record["download_status"] = "downloaded"
            record["local_path"] = output_path.relative_to(
                ROOT
            ).as_posix()
            record["file_size_bytes"] = total_bytes
            record["downloaded_at"] = now()

            record.pop("download_error", None)

            print(f"  Downloaded: {total_bytes:,} bytes")

            return "downloaded"

        except (
            requests.RequestException,
            OSError,
            ValueError,
        ) as error:

            last_error = str(error)
            temporary_path.unlink(missing_ok=True)

            logging.warning(
                "Download attempt %s failed for %s: %s",
                attempt,
                record.get("document_id"),
                error,
            )

            if attempt < MAX_RETRIES:
                time.sleep(2 * attempt)

    record["download_status"] = "download_failed"
    record["download_error"] = (
        last_error or "Unknown download error."
    )
    record["last_download_failure_at"] = now()

    temporary_path.unlink(missing_ok=True)

    print(f"  FAILED: {record['download_error']}")

    return "failed"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = load_records()

    stats = {
        "downloaded": 0,
        "already_downloaded": 0,
        "failed": 0,
        "unavailable": 0,
        "skipped": 0,
    }

    candidates = []

    for record in records:

        # Preserve valid local PDFs.
        try:
            existing_path = get_output_path(record)

            if is_pdf_file(existing_path):
                record["pdf_status"] = "available"
                record["download_status"] = "downloaded"
                record["local_path"] = (
                    existing_path.relative_to(ROOT).as_posix()
                )
                record["file_size_bytes"] = (
                    existing_path.stat().st_size
                )
                stats["already_downloaded"] += 1
                continue

        except (ValueError, OSError):
            pass

        # Include failed NASA records even if their old URL is invalid.
        is_nasa = record.get("source_id") == "nasa_ntrs"

        if not record.get("pdf_url") and not is_nasa:
            record["pdf_status"] = "unavailable"

            if record.get("download_status") != "downloaded":
                record["download_status"] = "not_available"

            stats["unavailable"] += 1
            continue

        status = record.get("download_status")

        if status in (
            "pending_download",
            "download_failed",
            "downloading",
            None,
        ):
            candidates.append(record)

        else:
            stats["skipped"] += 1

    print("SpaceVerse AI - PDF Collector")
    print("=" * 55)
    print(f"Total metadata records: {len(records)}")
    print(f"PDF candidates: {len(candidates)}")
    print(f"Already downloaded: {stats['already_downloaded']}")
    print("=" * 55)

    for index, record in enumerate(candidates, start=1):

        print(
            f"\n[{index}/{len(candidates)}] "
            f"{record.get('source_name', 'Unknown source')}"
        )

        result = download_pdf(record)

        stats[result] = stats.get(result, 0) + 1

        # Save progress after each record.
        save_records(records)

    save_records(records)

    print("\n" + "=" * 55)
    print("PDF Collection Summary")
    print("=" * 55)
    print(f"Downloaded successfully: {stats['downloaded']}")
    print(f"Already downloaded: {stats['already_downloaded']}")
    print(f"Failed: {stats['failed']}")
    print(f"PDF unavailable: {stats['unavailable']}")
    print(f"Skipped: {stats['skipped']}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Metadata file: {METADATA_FILE}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    main()

