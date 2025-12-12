import asyncio
import logging
import os
import pathlib
import time
import uuid
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from app.config import settings
from app.ingest import ingest_documents, reindex_from_disk, sanitize_filename
from app.models import (
    AskRequest,
    AskResponse,
    AskMetadata,
    HealthResponse,
    IngestResponse,
    SourceDocument,
    StatsResponse,
)
from app.qa_pipeline import QAPipeline
from app.weaviate_client import WeaviateClientWrapper


# Logging setup
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)

# FastAPI app
app = FastAPI(title="Doc QA with Weaviate + LangChain")

# ✅ FIXED CORS CONFIGURATION
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.allow_origins.split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Dependency injections
def get_pipeline():
    return QAPipeline()


def get_weaviate_client():
    return WeaviateClientWrapper()


@app.get("/health", response_model=HealthResponse)
async def health():
    """Non-blocking health check. Does not raise if deps are down."""
    client = WeaviateClientWrapper(fail_gracefully=True)
    weaviate_status = client.health()
    return HealthResponse(status="ok", weaviate=weaviate_status, model=settings.ollama_model)


@app.get("/stats", response_model=StatsResponse)
async def stats(client: WeaviateClientWrapper = Depends(get_weaviate_client)):
    count = client.count()
    return StatsResponse(vectors=count, documents=count)


# Save uploaded files
async def _save_upload(upload: UploadFile) -> str:
    data = await upload.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024

    if len(data) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File too large",
        )

    pathlib.Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
    filename = sanitize_filename(upload.filename or f"upload-{uuid.uuid4()}")
    dest = os.path.join(settings.data_dir, filename)

    with open(dest, "wb") as fp:
        fp.write(data)

    return dest


# Ingest endpoint
@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    files: List[UploadFile] = File(
        ..., description="Upload one or more documents (pdf, docx, txt, md)"
    ),
    urls: Optional[List[str]] = Form(
        default=None,
        description="Optional list of URLs to ingest (submit multiple form fields named 'urls')",
    ),
):
    saved_files: List[str] = []

    if files:
        save_jobs = [_save_upload(f) for f in files]
        saved_files = await asyncio.gather(*save_jobs)

    job_id, count = ingest_documents(saved_files, urls or [])
    return IngestResponse(job_id=job_id, status="completed", ingested=count)


# Ask LLM
@app.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest, pipeline: QAPipeline = Depends(get_pipeline)):
    if not payload.question:
        raise HTTPException(status_code=400, detail="Question required")

    answer, sources, elapsed, model_name = pipeline.ask(
        payload.question,
        payload.top_k,
        payload.use_hyde,
    )

    return AskResponse(
        answer=answer,
        sources=[SourceDocument(**src) for src in sources],
        metadata=AskMetadata(
            retrieved_count=len(sources),
            llm_model=model_name,
            response_time_ms=elapsed,
        ),
    )


@app.post("/reindex")
async def reindex():
    count = reindex_from_disk()
    return {"status": "ok", "reindexed": count}


@app.post("/clear-index")
async def clear_index(client: WeaviateClientWrapper = Depends(get_weaviate_client)):
    client.delete_all()
    return {"status": "cleared"}


# Simple HTML UI
@app.get("/try", response_class=HTMLResponse)
async def try_ui():
    html = """
    <html>
    <body>
      <h2>Doc QA Demo</h2>
      <form action="/ask" method="post">
        Question: <input type="text" name="question" size="60"/>
        <input type="hidden" name="top_k" value="4"/>
        <input type="submit" value="Ask"/>
      </form>
      <p>Use curl instead: 
      <code>
      curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" 
      -d '{"question":"What is in the sample?"}'
      </code></p>
    </body>
    </html>
    """
    return HTMLResponse(content=html)
