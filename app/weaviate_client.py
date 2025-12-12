import logging
import time
from typing import List, Optional

import weaviate
from weaviate.exceptions import UnexpectedStatusCodeException
from weaviate.util import generate_uuid5
from langchain_community.vectorstores import Weaviate as LCWeaviate
from langchain.schema import Document

from app.config import settings


logger = logging.getLogger(__name__)


CLASS_NAME = "DocumentChunk"


class WeaviateClientWrapper:
    """Thin wrapper around Weaviate client and LangChain vector store."""

    def __init__(self, fail_gracefully: bool = False):
        self.client = None
        auth = (
            weaviate.auth.AuthApiKey(settings.weaviate_api_key)
            if settings.weaviate_api_key
            else None
        )
        try:
            self.client = weaviate.Client(
                url=settings.weaviate_url,
                auth_client_secret=auth,
                timeout_config=(2, 5) if fail_gracefully else (5, 15),
                additional_headers={"X-OpenAI-Api-Key": settings.weaviate_api_key}
                if settings.weaviate_api_key
                else None,
            )
            # Quick connectivity check for friendlier errors
            self.client.get_meta()
            if not fail_gracefully:
                self._ensure_schema()
        except Exception as exc:  # pylint: disable=broad-except
            if fail_gracefully:
                logger.warning("Weaviate unreachable at %s: %s", settings.weaviate_url, exc)
                self.client = None
            else:
                raise RuntimeError(
                    f"Could not connect to Weaviate at {settings.weaviate_url}. "
                    "Ensure the container name/host is correct (e.g., http://weaviate:8080 inside Docker) "
                    "and that the service is running."
                ) from exc

    def _ensure_schema(self) -> None:
        """Create the schema if it does not exist."""
        try:
            existing = self.client.schema.get()
            if any(c["class"] == CLASS_NAME for c in existing.get("classes", [])):
                return
        except UnexpectedStatusCodeException as exc:
            logger.error("Schema retrieval failed: %s", exc)
            raise

        logger.info("Creating Weaviate class %s", CLASS_NAME)
        schema = {
            "class": CLASS_NAME,
            "description": "Document chunks for QA retrieval",
            "vectorizer": "none",
            "properties": [
                {"name": "text", "dataType": ["text"]},
                {"name": "source", "dataType": ["text"]},
                {"name": "page", "dataType": ["int"]},
                {"name": "chunk_id", "dataType": ["text"]},
                {"name": "ingestion_ts", "dataType": ["text"]},
            ],
        }
        self.client.schema.create_class(schema)

    def as_vector_store(self, embedding) -> LCWeaviate:
        if not self.client:
            raise RuntimeError("Weaviate client not available")
        return LCWeaviate(
            client=self.client,
            index_name=CLASS_NAME,
            text_key="text",
            embedding=embedding,
            by_text=False,
            attributes=["source", "page", "chunk_id", "ingestion_ts"],
        )

    def batch_upsert(self, docs: List[Document], embeddings: List[List[float]]) -> int:
        """Batch import documents with provided embeddings."""
        if not self.client:
            raise RuntimeError("Weaviate client not available")
        count = 0
        with self.client.batch(batch_size=settings.batch_size) as batch:
            for doc, vector in zip(docs, embeddings):
                props = doc.metadata.copy()
                props["text"] = doc.page_content
                uuid = generate_uuid5(doc.page_content + props.get("chunk_id", ""))
                batch.add_data_object(props, CLASS_NAME, uuid=uuid, vector=vector)
                count += 1
        return count

    def query(self, embedding: List[float], k: int = 4) -> List[dict]:
        """Query by vector."""
        if not self.client:
            return []
        result = (
            self.client.query.get(
                CLASS_NAME, ["text", "source", "page", "chunk_id", "ingestion_ts"]
            )
            .with_near_vector({"vector": embedding})
            .with_limit(k)
            .with_additional(["id", "distance", "certainty"])
            .do()
        )
        return result.get("data", {}).get("Get", {}).get(CLASS_NAME, [])  # type: ignore

    def delete_all(self) -> None:
        if not self.client:
            return
        self.client.schema.delete_class(CLASS_NAME)
        time.sleep(0.5)
        self._ensure_schema()

    def count(self) -> int:
        if not self.client:
            return 0
        aggregate = self.client.query.aggregate(CLASS_NAME).with_meta_count().do()
        return (
            aggregate.get("data", {})
            .get("Aggregate", {})
            .get(CLASS_NAME, [{}])[0]
            .get("meta", {})
            .get("count", 0)
        )

    def health(self) -> str:
        if not self.client:
            return "unreachable"
        try:
            meta = self.client.get_meta()
            return meta.get("status", "unknown")
        except Exception as exc:  # pylint: disable=broad-except
            logger.error("Weaviate health check failed: %s", exc)
            return "error"

