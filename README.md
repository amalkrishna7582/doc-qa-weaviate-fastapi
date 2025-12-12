# Document QA with LangChain, Ollama, and Weaviate

Production-like document ingestion and retrieval QA stack using LangChain, local LLM inference (Ollama preferred; HF pipeline fallback), Weaviate for vector storage, and FastAPI for the API surface. Containerized with Docker and docker-compose.

## Features
- Ingest PDFs, DOCX, TXT/MD files or URLs; chunking with overlap, metadata tracked.
- Vector embeddings via Ollama embeddings or sentence-transformers fallback; stored in Weaviate class `DocumentChunk`.
- RetrievalQA with optional HyDE expansion, caching, and source attribution.
- FastAPI endpoints: `/ingest`, `/ask`, `/stats`, `/health`, `/reindex`, `/clear-index`, `/try`.
- Docker Compose spins up Weaviate + app (optional Ollama container commented).
- Sample PDF and example scripts (`scripts/ingest.sh`, `scripts/ask.sh`, `scripts/run_locally.sh`, `scripts/run_docker.sh`).

## Architecture
See `arch/architecture.md` and `arch/diagram.png`. Flow: Upload/URL -> loaders -> splitter -> embeddings -> Weaviate store. For QA: question -> (optional HyDE) -> embed -> retrieve -> LLM answer -> sources returned.

## Quickstart (local with Ollama)
1. Install [Ollama](https://ollama.com/download) and pull a model:  
   `ollama pull llama3`  
   For embeddings, `OLLAMA_MODEL` is the LLM; `EMBEDDING_MODEL` defaults to `sentence-transformers/all-MiniLM-L6-v2`. To use Ollama embeddings set `EMBEDDING_MODEL` to an Ollama-served embedding model.
2. Copy env template: `cp .env.example .env` and adjust if needed.
3. Start Weaviate + app: `docker-compose up -d`.
4. Ingest sample: `curl -F "files=@samples/sample_doc.pdf" http://localhost:8000/ingest`.
5. Ask a question:  
   `curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"question":"What is this project?", "top_k":4, "use_hyde":false}'`.

## Running without Ollama
- Set `OLLAMA_HOST` to empty and the app will fall back to HuggingFace `fallback_model` (default `HuggingFaceH4/zephyr-7b-beta`) using `transformers` pipeline. Ensure you have GPU/CPU resources accordingly.
- Alternatively point to a Text Generation Inference (TGI) server by setting `FALLBACK_MODEL` to your deployed model id.

## Endpoints
- `POST /ingest` — multipart `files` or JSON `urls`. Returns job id + count.
- `POST /ask` — `{"question":"...","top_k":4,"use_hyde":false}` -> answer, sources, metadata.
- `GET /stats` — vector/document counts.
- `GET /health` — health summary.
- `POST /reindex` — re-run ingestion from stored uploads/urls.
- `POST /clear-index` — clear Weaviate class and recreate schema.
- `GET /try` — minimal HTML prompt.

## Environment variables
See `.env.example` for defaults: `WEAVIATE_URL`, `WEAVIATE_API_KEY`, `OLLAMA_HOST`, `OLLAMA_MODEL`, `FALLBACK_MODEL`, `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `BATCH_SIZE`, `PORT`, `LOG_LEVEL`, `MAX_UPLOAD_MB`, `ALLOW_ORIGINS`, `CACHE_SIZE`, `DATA_DIR`, `URL_MANIFEST`.

## Development (no Docker)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Docker
- Build and run: `docker-compose up -d --build`
- Logs: `docker-compose logs -f app`
- Stop: `docker-compose down`

## Example scripts
- `./scripts/run_locally.sh` (venv setup + uvicorn)
- `./scripts/run_docker.sh` (compose up)
- `./scripts/ingest.sh samples/sample_doc.pdf`
- `./scripts/ask.sh "What is this project?"`

## Testing
- Unit/integration tests under `tests/`. Requires running Weaviate + app (for integration).  
  `pytest -q`

## Troubleshooting
- Ensure Ollama reachable at `OLLAMA_HOST`; otherwise fallback kicks in (slower).
- If Weaviate schema missing, `/health` should still recreate on next request; restart app to force.
- Large files rejected (> `MAX_UPLOAD_MB`).
- Performance knobs: `CHUNK_SIZE`, `CHUNK_OVERLAP`, `BATCH_SIZE`, `CACHE_SIZE`.

## Sample curl outputs
- Ingest: `{"job_id":"<uuid>","status":"completed","ingested":12}`
- Ask: `{"answer":"...","sources":[{"source":"sample_doc.pdf","page":1,"chunk_id":"sample_doc.pdf_0","text":"..."}],"metadata":{"retrieved_count":1,"llm_model":"ollama::llama3","response_time_ms":250}}`


