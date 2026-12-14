from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse, unquote

import requests
import yaml


ROOT = Path(__file__).resolve().parents[2]

CONFIG_FILE = ROOT / "config" / "sources.yaml"
OUTPUT_DIR = ROOT / "data" / "raw" / "images"
METADATA_FILE = ROOT / "data" / "metadata" / "images.jsonl"
ERROR_LOG = ROOT / "data" / "metadata" / "image_collection_errors.log"

NASA_API = "https://images-api.nasa.gov"
WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"

SAMPLE_PER_TOPIC = 5
MAX_IMAGE_SIZE = 30 * 1024 * 1024
CHUNK_SIZE = 64 * 1024
MAX_RETRIES = 3

ALLOWED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".gif",
    ".webp", ".tif", ".tiff",
}

ALLOWED_IMAGE_MIMES = {
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
    "image/tiff",
}

ALLOWED_WIKIMEDIA_LICENSES = {
    "cc0",
    "public domain",
    "public domain mark",
    "cc by 1.0",
    "cc by 2.0",
    "cc by 2.5",
    "cc by 3.0",
    "cc by 4.0",
    "cc by-sa 1.0",
    "cc by-sa 2.0",
    "cc by-sa 2.5",
    "cc by-sa 3.0",
    "cc by-sa 4.0",
}

TOPIC_QUERIES = {
    "solar_system": [
        "solar system planets",
        "Sun planets",
        "Mars Jupiter Saturn",
    ],
    "stars_and_galaxies": [
        "stars galaxies nebula",
        "Milky Way galaxy",
        "stellar formation",
    ],
    "black_holes": [
        "black holes",
        "supermassive black hole",
        "black hole accretion disk",
    ],
    "exoplanets": [
        "exoplanets",
        "extrasolar planets",
        "planet transit",
    ],
    "space_exploration": [
        "space exploration",
        "spacecraft mission",
        "astronaut space mission",
    ],
    "cosmology": [
        "cosmology universe",
        "cosmic microwave background",
        "observable universe",
    ],
    "space_technology": [
        "space technology",
        "satellite spacecraft",
        "space telescope",
    ],
    "space_weather": [
        "space weather",
        "solar wind",
        "solar flare",
    ],
    "cosmic_events": [
        "supernova",
        "solar eclipse meteor",
        "comet astronomical event",
    ],
}


# Ensure the log directory exists before initializing FileHandler.
ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(ERROR_LOG, encoding="utf-8"),
    ],
)

logger = logging.getLogger("SpaceVerseImageCollector")

session = requests.Session()

session.headers.update({
    "User-Agent": (
        "SpaceVerseAI-EducationalResearch/1.0 "
        "(educational project)"
    )
})


def now():
    return datetime.now(timezone.utc).isoformat()


def load_config():
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(CONFIG_FILE)

    with CONFIG_FILE.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid sources.yaml")

    return config


def get_policy(config):
    return config.get("collection_policy", {})


def get_enabled_sources(config):
    return {
        source["id"]: source
        for source in config.get("sources", [])
        if source.get("enabled", False)
    }


def get_retry_delay(response, attempt):
    """Return a safe delay for rate limits and temporary failures."""

    retry_after = response.headers.get("Retry-After")

    if retry_after:
        try:
            return min(max(float(retry_after), 2), 120)
        except ValueError:
            try:
                retry_date = parsedate_to_datetime(retry_after)
                seconds = (
                    retry_date - datetime.now(timezone.utc)
                ).total_seconds()

                return min(max(seconds, 2), 120)
            except (TypeError, ValueError):
                pass

    return min(10 * (attempt + 1), 60)


def request_json(url, params=None, retries=MAX_RETRIES, timeout=30):
    for attempt in range(retries):
        response = None

        try:
            response = session.get(
                url,
                params=params,
                timeout=timeout,
            )

            if response.status_code == 429:
                delay = get_retry_delay(response, attempt)

                logger.warning(
                    "Rate limited (429). Waiting %.1f seconds: %s",
                    delay,
                    url,
                )

                if attempt + 1 < retries:
                    time.sleep(delay)
                    continue

                return None

            response.raise_for_status()
            return response.json()

        except (requests.RequestException, ValueError) as exc:
            logger.warning(
                "Request attempt %s/%s failed: %s",
                attempt + 1,
                retries,
                exc,
            )

            if attempt + 1 < retries:
                time.sleep(min(2 ** attempt, 10))

        finally:
            if response is not None:
                response.close()

    return None


def load_existing_records():
    records = []

    if not METADATA_FILE.exists():
        return records

    with METADATA_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                record = json.loads(line)

                if isinstance(record, dict):
                    records.append(record)

            except json.JSONDecodeError:
                logger.warning("Invalid JSON metadata line skipped.")

    return records


def save_records(records):
    temporary = METADATA_FILE.with_suffix(".jsonl.tmp")

    with temporary.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    temporary.replace(METADATA_FILE)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            chunk = file.read(CHUNK_SIZE)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def safe_filename(value):
    value = unquote(str(value))

    value = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        value,
    )

    return value[:120].strip("_") or "image"


def get_extension(url, mime=None):
    extension = Path(urlparse(url).path).suffix.lower()

    if extension in ALLOWED_EXTENSIONS:
        return extension

    mime_extensions = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/gif": ".gif",
        "image/webp": ".webp",
        "image/tiff": ".tif",
    }

    return mime_extensions.get(mime, ".jpg")


def normalize_image_url(url):
    """Normalize NASA asset URLs to HTTPS."""

    if not url:
        return None

    parsed = urlparse(url)

    if (
        parsed.scheme == "http"
        and parsed.hostname == "images-assets.nasa.gov"
    ):
        parsed = parsed._replace(scheme="https")
        url = parsed.geturl()

    if urlparse(url).scheme != "https":
        return None

    return url


def load_existing_hashes(records):
    hashes = {
        record.get("sha256")
        for record in records
        if record.get("sha256")
    }

    for path in OUTPUT_DIR.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue

        try:
            hashes.add(sha256_file(path))
        except OSError as exc:
            logger.warning("Cannot hash %s: %s", path, exc)

    return hashes


def download_image(url, source_id, identifier, mime=None):
    url = normalize_image_url(url)

    if not url:
        logger.warning("Rejected unsupported image URL: %s", url)
        return None

    output_path = None
    temporary_path = None

    try:
        extension = get_extension(url, mime)

        filename = (
            f"{source_id}_"
            f"{safe_filename(identifier)}"
            f"{extension}"
        )

        output_path = OUTPUT_DIR / filename
        temporary_path = output_path.with_suffix(
            output_path.suffix + ".part"
        )

        # Reuse existing files without overwriting or deleting them.
        if output_path.exists() and output_path.stat().st_size > 0:
            return {
                "path": output_path,
                "sha256": sha256_file(output_path),
                "already_exists": True,
            }

        temporary_path.unlink(missing_ok=True)

        for attempt in range(MAX_RETRIES):
            response = None

            try:
                response = session.get(
                    url,
                    stream=True,
                    timeout=(15, 60),
                )

                if response.status_code == 429:
                    delay = get_retry_delay(response, attempt)

                    logger.warning(
                        "Image download rate limited. "
                        "Waiting %.1f seconds: %s",
                        delay,
                        url,
                    )

                    if attempt + 1 < MAX_RETRIES:
                        time.sleep(delay)
                        continue

                    return None

                response.raise_for_status()

                content_type = (
                    response.headers.get("Content-Type", "")
                    .split(";")[0]
                    .lower()
                )

                if content_type not in ALLOWED_IMAGE_MIMES:
                    logger.warning(
                        "Unsupported image MIME type %s: %s",
                        content_type,
                        url,
                    )
                    return None

                content_length = int(
                    response.headers.get("Content-Length", 0)
                )

                if content_length > MAX_IMAGE_SIZE:
                    logger.warning(
                        "Image exceeds size limit: %s",
                        url,
                    )
                    return None

                total_size = 0

                with temporary_path.open("wb") as file:
                    for chunk in response.iter_content(CHUNK_SIZE):
                        if not chunk:
                            continue

                        total_size += len(chunk)

                        if total_size > MAX_IMAGE_SIZE:
                            raise ValueError(
                                "Image exceeds size limit."
                            )

                        file.write(chunk)

                if total_size < 100:
                    temporary_path.unlink(missing_ok=True)
                    return None

                digest = sha256_file(temporary_path)

                temporary_path.replace(output_path)

                return {
                    "path": output_path,
                    "sha256": digest,
                    "already_exists": False,
                }

            except (
                requests.RequestException,
                ValueError,
                OSError,
            ) as exc:
                logger.warning(
                    "Image download attempt %s/%s failed: %s | %s",
                    attempt + 1,
                    MAX_RETRIES,
                    url,
                    exc,
                )

                temporary_path.unlink(missing_ok=True)

                if attempt + 1 < MAX_RETRIES:
                    time.sleep(min(2 ** attempt, 10))

            finally:
                if response is not None:
                    response.close()

        return None

    except Exception as exc:
        logger.exception(
            "Unexpected image download error: %s | %s",
            url,
            exc,
        )

        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

        return None


def extract_nasa_images(query, page_size=30):
    data = request_json(
        f"{NASA_API}/search",
        params={
            "q": query,
            "media_type": "image",
            "page_size": page_size,
        },
    )

    if not data:
        return []

    return data.get("collection", {}).get("items", [])


def get_nasa_asset_urls(nasa_id):
    data = request_json(
        f"{NASA_API}/asset/{nasa_id}"
    )

    if not data:
        return []

    items = data.get("collection", {}).get("items", [])

    urls = []

    for item in items:
        url = item.get("href", "")

        if not url:
            continue

        extension = Path(urlparse(url).path).suffix.lower()

        if extension in ALLOWED_EXTENSIONS:
            urls.append(url)

    # Prefer practical web image sizes instead of huge original TIFFs.
    def image_priority(url):
        name = urlparse(url).path.lower()

        if "~large." in name:
            return 0
        if "~medium." in name:
            return 1
        if "~small." in name:
            return 2
        if "~orig." in name and name.endswith(
            (".jpg", ".jpeg", ".png", ".webp")
        ):
            return 3
        if name.endswith((".jpg", ".jpeg", ".png", ".webp")):
            return 4

        return 5

    return sorted(urls, key=image_priority)


def get_nasa_rights_flags(data):
    """Flag possible third-party rights without silently discarding images."""

    text = " ".join([
        str(data.get("title", "")),
        str(data.get("description", "")),
        str(data.get("photographer", "")),
        str(data.get("secondary_creator", "")),
    ]).lower()

    warning_terms = [
        "copyright",
        "all rights reserved",
        "©",
        "courtesy of",
    ]

    return [
        term
        for term in warning_terms
        if term in text
    ]


def collect_nasa(topic, query, records, hashes, policy, remaining):
    if remaining <= 0:
        return 0

    items = extract_nasa_images(query, 30)

    if not items:
        logger.info("NASA returned no items for query: %s", query)
        return 0

    downloaded = 0

    for item in items:
        if downloaded >= remaining:
            break

        data_items = item.get("data", [])

        if not data_items:
            continue

        data = data_items[0]
        nasa_id = data.get("nasa_id")

        if not nasa_id:
            continue

        existing = next(
            (
                record for record in records
                if record.get("source_id") == "nasa_images"
                and record.get("external_id") == nasa_id
                and record.get("download_status") == "downloaded"
            ),
            None,
        )

        if existing:
            continue

        asset_urls = get_nasa_asset_urls(nasa_id)

        if not asset_urls:
            logger.info(
                "No supported NASA image assets found: %s",
                nasa_id,
            )
            continue

        result = None
        selected_url = None

        for image_url in asset_urls:
            result = download_image(
                image_url,
                "nasa",
                nasa_id,
            )

            if result:
                selected_url = normalize_image_url(image_url)
                break

        if not result:
            continue

        if result["sha256"] in hashes:
            # Never delete a file that existed before this download.
            if not result["already_exists"]:
                result["path"].unlink(missing_ok=True)

            logger.info("Duplicate NASA image skipped: %s", nasa_id)
            continue

        rights_flags = get_nasa_rights_flags(data)

        record = {
            "document_id": f"nasa_image_{nasa_id}",
            "source_id": "nasa_images",
            "source_name": "NASA Image and Video Library",
            "external_id": nasa_id,
            "title": data.get("title"),
            "description": data.get("description"),
            "topic": topic,
            "keywords": data.get("keywords", []),
            "date_created": data.get("date_created"),
            "center": data.get("center"),
            "photographer": data.get("photographer"),
            "secondary_creator": data.get("secondary_creator"),
            "source_url": (
                f"https://images.nasa.gov/details/{nasa_id}"
            ),
            "original_url": selected_url,
            "local_path": str(
                result["path"].relative_to(ROOT)
            ).replace("\\", "/"),
            "sha256": result["sha256"],
            "mime_type": result["path"].suffix.lower(),
            "license": (
                "NASA Media Usage Guidelines; "
                "third-party rights must be checked"
            ),
            "license_status": "provisional_review_required",
            "rights_review_flags": rights_flags,
            "attribution": (
                f"NASA / {data.get('center') or 'NASA Image Library'}"
            ),
            "download_status": "downloaded",
            "download_purpose": "internal educational research",
            "created_at": now(),
        }

        records.append(record)
        hashes.add(result["sha256"])
        downloaded += 1

        logger.info(
            "NASA downloaded: %s | Topic: %s",
            nasa_id,
            topic,
        )

        time.sleep(
            float(policy.get("request_delay_seconds", 2))
        )

    return downloaded


def extract_wikimedia_images(query, limit=30):
    search_data = request_json(
        WIKIMEDIA_API,
        params={
            "action": "query",
            "format": "json",
            "list": "search",
            "srnamespace": 6,
            "srsearch": query,
            "srlimit": limit,
        },
    )

    if not search_data:
        return []

    results = search_data.get("query", {}).get("search", [])

    titles = [
        item.get("title")
        for item in results
        if item.get("title")
    ]

    if not titles:
        return []

    image_data = request_json(
        WIKIMEDIA_API,
        params={
            "action": "query",
            "format": "json",
            "prop": "imageinfo",
            "titles": "|".join(titles),
            "iiprop": "url|mime|size|extmetadata",
            "iiurlwidth": 1600,
        },
    )

    if not image_data:
        return []

    pages = (
        image_data.get("query", {})
        .get("pages", {})
    )

    return list(pages.values())


def get_metadata_value(metadata, key):
    value = metadata.get(key, {})

    if isinstance(value, dict):
        return value.get("value", "")

    return str(value)


def is_allowed_wikimedia_license(license_name):
    normalized = (
        str(license_name)
        .lower()
        .replace("-", " ")
        .strip()
    )

    if normalized in ALLOWED_WIKIMEDIA_LICENSES:
        return True

    if normalized.startswith("cc by 4.0"):
        return True

    if normalized.startswith("cc by sa 4.0"):
        return True

    return False


def collect_wikimedia(
    topic,
    query,
    records,
    hashes,
    policy,
    remaining,
):
    if remaining <= 0:
        return 0

    pages = extract_wikimedia_images(query)

    downloaded = 0

    for page in pages:
        if downloaded >= remaining:
            break

        title = page.get("title", "")

        image_info = page.get("imageinfo", [])

        if not image_info:
            continue

        info = image_info[0]
        metadata = info.get("extmetadata", {})

        # Exclude PDFs, DJVU, videos, SVG and unsupported file types.
        mime = str(info.get("mime", "")).lower()

        if mime not in ALLOWED_IMAGE_MIMES:
            continue

        original_url = info.get("url")

        if not original_url:
            continue

        original_extension = Path(
            urlparse(original_url).path
        ).suffix.lower()

        if original_extension not in ALLOWED_EXTENSIONS:
            continue

        license_name = get_metadata_value(
            metadata,
            "LicenseShortName",
        )

        if not is_allowed_wikimedia_license(license_name):
            continue

        existing = next(
            (
                record for record in records
                if record.get("source_id") == "wikimedia_commons"
                and record.get("external_id") == title
                and record.get("download_status") == "downloaded"
            ),
            None,
        )

        if existing:
            continue

        # Prefer a 1600px thumbnail to reduce bandwidth and file size.
        download_url = info.get("thumburl") or original_url

        identifier = hashlib.sha256(
            title.encode("utf-8")
        ).hexdigest()[:16]

        result = download_image(
            download_url,
            "wikimedia",
            identifier,
            info.get("thumbmime") or mime,
        )

        if not result:
            continue

        if result["sha256"] in hashes:
            if not result["already_exists"]:
                result["path"].unlink(missing_ok=True)

            logger.info("Duplicate Wikimedia image skipped: %s", title)
            continue

        artist = get_metadata_value(metadata, "Artist")
        credit = get_metadata_value(metadata, "Credit")
        attribution = get_metadata_value(
            metadata,
            "Attribution",
        )
        license_url = get_metadata_value(
            metadata,
            "LicenseUrl",
        )

        record = {
            "document_id": f"wikimedia_image_{identifier}",
            "source_id": "wikimedia_commons",
            "source_name": "Wikimedia Commons",
            "external_id": title,
            "title": title,
            "description": get_metadata_value(
                metadata,
                "ImageDescription",
            ),
            "topic": topic,
            "source_url": (
                "https://commons.wikimedia.org/wiki/"
                + title.replace(" ", "_")
            ),
            "original_url": original_url,
            "download_url": download_url,
            "local_path": str(
                result["path"].relative_to(ROOT)
            ).replace("\\", "/"),
            "sha256": result["sha256"],
            "mime_type": mime,
            "width": info.get("width"),
            "height": info.get("height"),
            "license": license_name,
            "license_url": license_url,
            "license_status": "approved_license_recorded",
            "author": artist,
            "credit": credit,
            "attribution": attribution or artist or credit,
            "download_status": "downloaded",
            "download_purpose": "internal educational research",
            "created_at": now(),
        }

        records.append(record)
        hashes.add(result["sha256"])
        downloaded += 1

        logger.info(
            "Wikimedia downloaded: %s | Topic: %s",
            title,
            topic,
        )

        time.sleep(
            float(policy.get("request_delay_seconds", 2))
        )

    return downloaded


def count_existing_topic_images(records, source_id, topic):
    return sum(
        1
        for record in records
        if record.get("source_id") == source_id
        and record.get("topic") == topic
        and record.get("download_status") == "downloaded"
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_FILE.parent.mkdir(parents=True, exist_ok=True)

    config = load_config()
    policy = get_policy(config)
    sources = get_enabled_sources(config)

    records = load_existing_records()
    hashes = load_existing_hashes(records)

    topics = config.get("topics", [])

    stats = {
        "nasa_images": 0,
        "wikimedia_commons": 0,
        "errors": 0,
    }

    logger.info("Starting SpaceVerse image collection")
    logger.info("Topics: %s", len(topics))
    logger.info("Existing metadata records: %s", len(records))

    for topic in topics:
        queries = TOPIC_QUERIES.get(topic, [])

        if not queries:
            logger.warning("No search query defined for %s", topic)
            continue

        logger.info("========== TOPIC: %s ==========", topic)

        nasa_count = count_existing_topic_images(
            records,
            "nasa_images",
            topic,
        )

        wikimedia_count = count_existing_topic_images(
            records,
            "wikimedia_commons",
            topic,
        )

        for query in queries:
            try:
                if "nasa_images" in sources:
                    remaining = max(
                        0,
                        SAMPLE_PER_TOPIC - nasa_count,
                    )

                    if remaining:
                        collected = collect_nasa(
                            topic,
                            query,
                            records,
                            hashes,
                            policy,
                            remaining,
                        )

                        nasa_count += collected
                        stats["nasa_images"] += collected

                if "wikimedia_commons" in sources:
                    remaining = max(
                        0,
                        SAMPLE_PER_TOPIC - wikimedia_count,
                    )

                    if remaining:
                        collected = collect_wikimedia(
                            topic,
                            query,
                            records,
                            hashes,
                            policy,
                            remaining,
                        )

                        wikimedia_count += collected
                        stats["wikimedia_commons"] += collected

                save_records(records)

            except Exception:
                stats["errors"] += 1

                logger.exception(
                    "Collection failed for topic=%s query=%s",
                    topic,
                    query,
                )

            time.sleep(
                float(policy.get("request_delay_seconds", 2))
            )

    save_records(records)

    print("\n========== IMAGE COLLECTION SUMMARY ==========")
    print(f"NASA images downloaded      : {stats['nasa_images']}")
    print(f"Wikimedia images downloaded : {stats['wikimedia_commons']}")
    print(f"Total metadata records      : {len(records)}")
    print(f"Collection errors           : {stats['errors']}")
    print(f"Output directory            : {OUTPUT_DIR}")
    print(f"Metadata file               : {METADATA_FILE}")
    print("================================================")

    print("\n========== TOPIC DISTRIBUTION ==========")

    for topic in topics:
        nasa_count = count_existing_topic_images(
            records,
            "nasa_images",
            topic,
        )

        wikimedia_count = count_existing_topic_images(
            records,
            "wikimedia_commons",
            topic,
        )

        print(
            f"{topic:22} | "
            f"NASA: {nasa_count} | "
            f"Wikimedia: {wikimedia_count}"
        )


if __name__ == "__main__":
    main()
