# Architecture

## Components
- **FastAPI app**: API endpoints for ingestion, QA, health, stats, reindex, and clear-index. Hosts minimal `/try` UI.
- **LangChain ingestion**: Loaders for PDF/DOCX/TXT/MD/URL -> `RecursiveCharacterTextSplitter` (chunk size/env configurable) -> embeddings (Ollama or HF) -> Weaviate.
- **Weaviate**: Vector store with class `DocumentChunk` (vectorizer disabled). Stores text, source, page, chunk_id, ingestion_ts.
- **QA pipeline**: `Weaviate` retriever (`top_k` configurable) + LLM (Ollama preferred, HF fallback). Optional HyDE step to synthesize hypothetical answer and re-retrieve. Caching to avoid re-embedding frequent questions.
- **Docker Compose**: Weaviate + app. Optional Ollama container commented; recommended to run Ollama locally.

## Data Flow
1. User uploads files or provides URLs.
2. Ingestion loads raw text, splits into overlapping chunks, annotates metadata (source/page/chunk_id/ingestion_ts).
3. Embeddings computed in batches and stored in Weaviate with metadata.
4. Query: question (and optional HyDE hypothetical) -> embedding -> top-k retrieval from Weaviate -> LLM summarizes with prompt that cites chunk ids.
5. Response returns answer, sources, and metadata (retrieved count, model, latency).

## Operational Notes
- Schema auto-created on startup/first request if missing.
- `reindex` replays stored uploads (`data/uploads`) and URLs (`data/urls.txt`).
- `clear-index` drops and recreates `DocumentChunk`.
- Env vars control models, chunk sizes, caching, CORS, and limits. See `.env.example`.

