import os
import pathlib

import pytest

from app.ingest import ingest_documents
from app.weaviate_client import WeaviateClientWrapper


SAMPLE = pathlib.Path(__file__).parent.parent / "samples" / "sample_doc.pdf"


def _weaviate_available() -> bool:
    try:
        client = WeaviateClientWrapper()
        return client.health() != "error"
    except Exception:
        return False


@pytest.mark.skipif(not _weaviate_available(), reason="Weaviate not reachable")
def test_ingest_sample_pdf():
    job_id, count = ingest_documents([str(SAMPLE)], [])
    assert job_id
    assert count > 0
    client = WeaviateClientWrapper()
    assert client.count() >= count

