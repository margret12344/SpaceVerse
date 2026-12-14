from typing import Any


def normalize_authors(authors: Any) -> list[str]:
    if isinstance(authors, str):
        return [
            author.strip()
            for author in authors.split(";")
            if author.strip()
        ]

    if isinstance(authors, list):
        return [
            author.strip()
            for author in authors
            if isinstance(author, str) and author.strip()
        ]

    return []


def build_citations(
    retrieved_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    citations = []
    document_map = {}

    for index, chunk in enumerate(retrieved_chunks, start=1):
        metadata = chunk.get("metadata", {})
        document_id = metadata.get("document_id")

        if not document_id:
            continue

        if document_id in document_map:
            citation = document_map[document_id]

            if index not in citation["references"]:
                citation["references"].append(index)

            page = metadata.get("page_number")
            if page is not None and page not in citation["pages"]:
                citation["pages"].append(page)

            continue

        citation = {
            "document_id": document_id,
            "references": [index],
            "title": metadata.get("title"),
            "authors": normalize_authors(metadata.get("authors")),
            "source_name": metadata.get("source_name"),
            "source_url": metadata.get("source_url"),
            "pdf_url": metadata.get("pdf_url"),
            "pages": (
                [metadata["page_number"]]
                if metadata.get("page_number") is not None
                else []
            ),
            "published_at": metadata.get("published_at"),
            "license": metadata.get("license"),
            "license_url": metadata.get("license_url"),
        }

        document_map[document_id] = citation
        citations.append(citation)

    return citations
