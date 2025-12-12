import datetime as dt
import logging
import os
import pathlib
import re
import uuid
from typing import Iterable, List, Optional, Tuple

import requests
from bs4 import BeautifulSoup
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings

from app.config import settings
from app.weaviate_client import WeaviateClientWrapper


logger = logging.getLogger(__name__)


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.basename(name))
    return cleaned[:200]


def _build_text_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )


def _load_from_path(path: str) -> List[Document]:
    suffix = pathlib.Path(path).suffix.lower()
    if suffix in [".pdf"]:
        loader = PyPDFLoader(path)
    elif suffix in [".docx"]:
        loader = Docx2txtLoader(path)
    elif suffix in [".txt", ".md"]:
        loader = TextLoader(path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    return loader.load()


def _load_from_url(url: str) -> List[Document]:
    resp = requests.get(url, timeout=settings.request_timeout)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    text = soup.get_text()
    return [
        Document(
            page_content=text,
            metadata={"source": url, "page": 1},
        )
    ]


def _get_embedder():
    try:
        return OllamaEmbeddings(
            base_url=settings.ollama_host, model=settings.embedding_model
        )
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("Falling back to sentence-transformers embeddings: %s", exc)
        return HuggingFaceEmbeddings(model_name=settings.embedding_model)


def ingest_documents(
    file_paths: Optional[List[str]] = None, urls: Optional[List[str]] = None
) -> Tuple[str, int]:
    """Ingest documents from file paths or URLs into Weaviate."""
    job_id = str(uuid.uuid4())
    client = WeaviateClientWrapper()
    embedder = _get_embedder()
    splitter = _build_text_splitter()

    docs: List[Document] = []
    sources: List[str] = file_paths or []

    if urls:
        for url in urls:
            try:
                docs.extend(_load_from_url(url))
            except Exception as exc:  # pylint: disable=broad-except
                logger.error("Failed to fetch url %s: %s", url, exc)
            else:
                sources.append(url)

    for path in file_paths or []:
        try:
            loaded = _load_from_path(path)
            docs.extend(loaded)
        except Exception as exc:  # pylint: disable=broad-except
            logger.error("Failed to load %s: %s", path, exc)

    chunked_docs: List[Document] = []
    for doc in docs:
        splits = splitter.split_text(doc.page_content)
        for idx, chunk in enumerate(splits):
            meta = doc.metadata.copy()
            meta.update(
                {
                    "chunk_id": f"{meta.get('source','source')}_{idx}",
                    "ingestion_ts": dt.datetime.utcnow().isoformat(),
                }
            )
            chunked_docs.append(Document(page_content=chunk, metadata=meta))

    if not chunked_docs:
        return job_id, 0

    texts = [d.page_content for d in chunked_docs]
    try:
        embeddings = embedder.embed_documents(texts)
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("Primary embedder failed (%s); falling back to HF.", exc)
        fallback = HuggingFaceEmbeddings(model_name=settings.embedding_model)
        embeddings = fallback.embed_documents(texts)
    stored = client.batch_upsert(chunked_docs, embeddings)
    _persist_sources(sources)
    return job_id, stored


def _persist_sources(sources: Iterable[str]) -> None:
    pathlib.Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
    pathlib.Path(settings.url_manifest).parent.mkdir(parents=True, exist_ok=True)
    with open(settings.url_manifest, "a", encoding="utf-8") as fp:
        for src in sources:
            fp.write(f"{src}\n")


def reindex_from_disk() -> int:
    """Re-run ingestion from stored files and URLs."""
    files: List[str] = []
    if pathlib.Path(settings.data_dir).exists():
        for path in pathlib.Path(settings.data_dir).glob("*"):
            if path.is_file():
                files.append(str(path))
    urls: List[str] = []
    if pathlib.Path(settings.url_manifest).exists():
        with open(settings.url_manifest, "r", encoding="utf-8") as fp:
            urls = [line.strip() for line in fp if line.strip()]

    _, count = ingest_documents(files, urls)
    return count

