import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from fastembed import TextEmbedding


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNKS_DIR = PROJECT_ROOT / "data" / "interim" / "chunks"
VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store" / "chroma"
REPORT_PATH = PROJECT_ROOT / "data" / "metadata" / "vector_index_report.json"

MODEL_NAME = "google/embeddinggemma-300m"
EMBEDDING_DIMENSIONS = 768

COLLECTION_NAME = "spaceverse_knowledge"
BATCH_SIZE = 32

REQUIRED_FIELDS = [
    "chunk_id",
    "document_id",
    "text",
    "page_number",
    "title",
    "source_url",
    "topic",
    "language",
]


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)

logger = logging.getLogger(__name__)


# ============================================================
# DATA LOADING
# ============================================================

def load_chunks():
    if not CHUNKS_DIR.exists():
        raise FileNotFoundError(
            f"Chunks directory not found: {CHUNKS_DIR}"
        )

    files = sorted(CHUNKS_DIR.glob("*.json"))

    if not files:
        raise ValueError("No chunk files found.")

    chunks = []

    for file_path in files:
        try:
            data = json.loads(
                file_path.read_text(encoding="utf-8")
            )

            document_chunks = data.get("chunks", [])

            for chunk in document_chunks:
                missing = [
                    field
                    for field in REQUIRED_FIELDS
                    if chunk.get(field) is None
                ]

                if missing:
                    raise ValueError(
                        f"{chunk.get('chunk_id', 'unknown')}: "
                        f"Missing fields {missing}"
                    )

                if not chunk["text"].strip():
                    raise ValueError(
                        f"Empty chunk: {chunk['chunk_id']}"
                    )

                chunks.append(chunk)

        except Exception as exc:
            raise RuntimeError(
                f"Failed loading {file_path.name}: {exc}"
            ) from exc

    ids = [chunk["chunk_id"] for chunk in chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    logger.info("Documents loaded: %d", len(files))
    logger.info("Chunks loaded: %d", len(chunks))

    return chunks


# ============================================================
# CHROMA METADATA
# ============================================================

def build_metadata(chunk):
    authors = chunk.get("authors") or []

    if isinstance(authors, list):
        authors = "; ".join(str(author) for author in authors)
    else:
        authors = str(authors)

    metadata = {
        "document_id": str(chunk["document_id"]),
        "page_number": int(chunk["page_number"]),
        "chunk_index": int(chunk["chunk_index"]),
        "token_count": int(chunk["token_count"]),
        "title": str(chunk["title"]),
        "authors": authors,
        "source_id": str(chunk.get("source_id") or ""),
        "source_name": str(chunk.get("source_name") or ""),
        "source_url": str(chunk["source_url"]),
        "pdf_url": str(chunk.get("pdf_url") or ""),
        "content_type": str(chunk.get("content_type") or ""),
        "language": str(chunk["language"]),
        "topic": str(chunk["topic"]),
        "classification_confidence": float(
            chunk.get("classification_confidence") or 0.0
        ),
        "classification_is_tie": bool(
            chunk.get("classification_is_tie", False)
        ),
    }

    for field in [
        "published_at",
        "license",
        "license_url",
    ]:
        value = chunk.get(field)

        if value is not None:
            metadata[field] = str(value)

    return metadata


# ============================================================
# DOCUMENT PREFIX
# ============================================================

def prepare_document(chunk):
    title = chunk.get("title") or "none"
    content = chunk["text"]

    return f"title: {title} | text: {content}"


# ============================================================
# MAIN INDEXING
# ============================================================

def build_index():
    started_at = datetime.now(timezone.utc)

    logger.info("Starting SpaceVerse vector indexing.")

    # Load chunks
    chunks = load_chunks()

    # Initialize embedding model
    logger.info("Loading embedding model: %s", MODEL_NAME)

    model = TextEmbedding(
        model_name=MODEL_NAME
    )

    # Initialize persistent ChromaDB
    VECTOR_STORE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(VECTOR_STORE_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": MODEL_NAME,
            "embedding_dimensions": EMBEDDING_DIMENSIONS,
        },
    )

    # Validate collection configuration
    collection_metadata = collection.metadata or {}

    if collection_metadata.get("hnsw:space") != "cosine":
        raise ValueError(
            "Existing collection does not use cosine distance."
        )

    existing_count = collection.count()

    logger.info("Existing vectors: %d", existing_count)

    # Read existing IDs to support safe resume
    existing_data = collection.get(
        include=[]
    )

    existing_ids = set(existing_data["ids"])

    pending_chunks = [
        chunk
        for chunk in chunks
        if chunk["chunk_id"] not in existing_ids
    ]

    logger.info("New chunks to index: %d", len(pending_chunks))
    logger.info("Already indexed: %d", len(existing_ids))

    added_count = 0

    # Process batches
    for start in range(0, len(pending_chunks), BATCH_SIZE):
        batch = pending_chunks[
            start:start + BATCH_SIZE
        ]

        texts = [
            prepare_document(chunk)
            for chunk in batch
        ]

        ids = [
            chunk["chunk_id"]
            for chunk in batch
        ]

        metadatas = [
            build_metadata(chunk)
            for chunk in batch
        ]

        # Generate embeddings
        embeddings = list(
            model.embed(
                texts,
                batch_size=BATCH_SIZE
            )
        )

        if len(embeddings) != len(batch):
            raise RuntimeError(
                "Embedding count does not match batch size."
            )

        vectors = [
            embedding.tolist()
            for embedding in embeddings
        ]

        if any(
            len(vector) != EMBEDDING_DIMENSIONS
            for vector in vectors
        ):
            raise ValueError(
                "Unexpected embedding dimensions."
            )

        # Store vectors, original text and metadata
        collection.add(
            ids=ids,
            embeddings=vectors,
            documents=[
                chunk["text"]
                for chunk in batch
            ],
            metadatas=metadatas,
        )

        added_count += len(batch)

        logger.info(
            "Indexed %d / %d chunks",
            added_count,
            len(pending_chunks),
        )

    # Final validation
    final_count = collection.count()

    expected_ids = {chunk["chunk_id"] for chunk in chunks}

    if final_count != len(expected_ids):
        raise RuntimeError(
            f"Index count mismatch. "
            f"Expected {len(expected_ids)}, got {final_count}."
        )

    # Verify a sample vector
    sample = collection.get(
        ids=[chunks[0]["chunk_id"]],
        include=["embeddings", "documents", "metadatas"],
    )

    if not sample["ids"]:
        raise RuntimeError("Sample verification failed.")

    sample_vector = sample["embeddings"][0]

    if len(sample_vector) != EMBEDDING_DIMENSIONS:
        raise RuntimeError(
            "Stored embedding dimensions are incorrect."
        )

    completed_at = datetime.now(timezone.utc)

    report = {
        "generated_at": completed_at.isoformat(),
        "model_name": MODEL_NAME,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "collection_name": COLLECTION_NAME,
        "distance_metric": "cosine",
        "batch_size": BATCH_SIZE,
        "input_documents": len(
            list(CHUNKS_DIR.glob("*.json"))
        ),
        "input_chunks": len(chunks),
        "existing_vectors_before": existing_count,
        "new_vectors_added": added_count,
        "final_vector_count": final_count,
        "failed": 0,
        "sample_verification": {
            "success": True,
            "dimensions": len(sample_vector),
            "metadata_present": bool(sample["metadatas"][0]),
            "document_present": bool(sample["documents"][0]),
        },
        "duration_seconds": (
            completed_at - started_at
        ).total_seconds(),
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    logger.info("=" * 55)
    logger.info("VECTOR INDEXING COMPLETED")
    logger.info("=" * 55)
    logger.info("Input chunks       : %d", len(chunks))
    logger.info("Previously indexed : %d", existing_count)
    logger.info("New vectors added  : %d", added_count)
    logger.info("Final vector count : %d", final_count)
    logger.info("Dimensions         : %d", EMBEDDING_DIMENSIONS)
    logger.info("Collection         : %s", COLLECTION_NAME)
    logger.info("Report             : %s", REPORT_PATH)
    logger.info("Duration           : %.2f seconds", report["duration_seconds"])


if __name__ == "__main__":
    try:
        build_index()
    except Exception:
        logger.exception("Vector indexing failed.")
        raise
