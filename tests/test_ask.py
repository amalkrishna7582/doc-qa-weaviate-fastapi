import json
import os
import pathlib

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.weaviate_client import WeaviateClientWrapper
from app.ingest import ingest_documents


client = TestClient(app)
SAMPLE = pathlib.Path(__file__).parent.parent / "samples" / "sample_doc.pdf"


def _weaviate_available() -> bool:
    try:
        client = WeaviateClientWrapper()
        return client.health() != "error"
    except Exception:
        return False


@pytest.mark.skipif(not _weaviate_available(), reason="Weaviate not reachable")
def test_ask_endpoint():
    # Ensure something is ingested
    ingest_documents([str(SAMPLE)], [])
    resp = client.post(
        "/ask", json={"question": "What is this project?", "top_k": 2, "use_hyde": False}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "answer" in data
    assert data["sources"]

