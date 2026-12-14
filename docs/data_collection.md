# SpaceVerse AI - Data Collection

## Objective
Build a reliable, traceable, multilingual space-science knowledge base.

## Approved source registry
All collection sources must be registered in config/sources.yaml.

## Collection methods
1. Prefer official APIs.
2. Use web extraction only when permitted.
3. Respect robots.txt and website terms.
4. Never bypass authentication or access restrictions.
5. Apply request delays and retry limits.
6. Do not download content with unknown or unsuitable reuse rights.

## Supported content
- Web articles
- PDF documents
- Research papers
- Images and diagrams
- Structured scientific data

## Storage
- data/raw/web
- data/raw/pdf
- data/raw/images
- data/raw/papers
- data/interim
- data/processed
- data/metadata

## Required metadata
- document_id
- title
- source_name
- source_url
- content_type
- topic
- language
- author
- published_at
- collected_at
- license
- license_url
- attribution
- local_path
- content_hash
- collection_status

## License policy
- Preserve the original source and license information.
- Review licenses per item when required.
- Do not assume that publicly accessible content is reusable.
- Do not redistribute restricted content.
- Keep attribution and license links.

## Quality rules
- Deduplicate using content hashes.
- Preserve original files.
- Keep extraction results separate from raw files.
- Record extraction failures.
- Never silently discard source metadata.

## RAG preparation
Data collection does not create embeddings.
Text cleaning, deduplication, language detection, metadata processing,
topic classification, and chunking are handled by ingestion/processors.

Embedding generation and ChromaDB indexing are handled by scripts/build_index.py.

The runtime retrieval pipeline is implemented in backend/app/services/rag/.

