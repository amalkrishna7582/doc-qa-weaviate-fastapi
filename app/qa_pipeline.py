import logging
import time
from typing import Dict, List, Tuple

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
from transformers import pipeline

from app.config import settings
from app.weaviate_client import WeaviateClientWrapper


logger = logging.getLogger(__name__)


QA_PROMPT = """You are an expert assistant. Use the provided context snippets to answer the question.
If the answer is not present in the context, reply with "I don't know".
Provide concise answers and cite sources by chunk_id. Use bullet list for sources.

Question: {question}
Context:
{context}

Answer:
"""

HYDE_PROMPT = """Given the question, generate a short hypothetical answer (2-3 sentences) that could be true.
Question: {question}
Hypothetical answer:"""


class QAPipeline:
    def __init__(self):
        self.client = WeaviateClientWrapper()
        self.embedder = self._get_embedder()
        self.llm, self.llm_model_name = self._get_llm()
        self.cache: Dict[str, Tuple[str, List[dict]]] = {}
        self.cache_size = settings.cache_size

    def _get_embedder(self):
        try:
            emb = OllamaEmbeddings(
                base_url=settings.ollama_host, model=settings.embedding_model
            )
            # quick connectivity probe
            emb.embed_query("healthcheck")
            return emb
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("Falling back to HF embeddings: %s", exc)
            return HuggingFaceEmbeddings(model_name=settings.embedding_model)

    def _get_llm(self):
        try:
            llm = Ollama(model=settings.ollama_model, base_url=settings.ollama_host)
            return llm, f"ollama::{settings.ollama_model}"
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("Falling back to HF pipeline for LLM: %s", exc)
            return self._hf_llm()

    def _hf_llm(self):
        generator = pipeline(
            "text-generation",
            model=settings.fallback_model,
            trust_remote_code=True,
            max_new_tokens=256,
        )
        llm = HuggingFacePipeline(pipeline=generator)
        return llm, f"hf::{settings.fallback_model}"

    def _build_chain(self, top_k: int):
        retriever = self.client.as_vector_store(self.embedder).as_retriever(
            search_kwargs={"k": top_k}
        )
        return RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=retriever,
            chain_type="stuff",
            chain_type_kwargs={
                "prompt": PromptTemplate(
                    template=QA_PROMPT, input_variables=["context", "question"]
                )
            },
            return_source_documents=True,
        )

    def _hydrate_sources(self, docs: List) -> List[dict]:
        sources = []
        for doc in docs:
            meta = doc.metadata
            sources.append(
                {
                    "source": meta.get("source"),
                    "page": meta.get("page"),
                    "chunk_id": meta.get("chunk_id"),
                    "text": doc.page_content[:1000],
                }
            )
        return sources

    def _cache_put(self, key: str, value: Tuple[str, List[dict]]) -> None:
        if len(self.cache) >= self.cache_size:
            # simple FIFO eviction
            first_key = next(iter(self.cache))
            self.cache.pop(first_key, None)
        self.cache[key] = value

    def ask(self, question: str, top_k: int = 4, use_hyde: bool = False):
        start = time.time()
        cache_key = f"{question}-{top_k}-{use_hyde}"
        if cache_key in self.cache:
            answer, sources = self.cache[cache_key]
            elapsed = (time.time() - start) * 1000
            return answer, sources, elapsed, self.llm_model_name

        chain = self._build_chain(top_k)

        retrieved_docs = []
        if use_hyde:
            hypo = chain.combine_documents_chain.llm_chain.run(
                HYDE_PROMPT.format(question=question)
            )
            hyde_embedding = self.embedder.embed_query(hypo)
            hyde_results = self.client.query(hyde_embedding, k=top_k)
            # Convert to Document instances to reuse formatting
            from langchain.schema import Document

            for item in hyde_results:
                retrieved_docs.append(
                    Document(
                        page_content=item.get("text", ""),
                        metadata={
                            "source": item.get("source"),
                            "page": item.get("page"),
                            "chunk_id": item.get("chunk_id"),
                        },
                    )
                )

        try:
            result = chain({"query": question, "k": top_k})
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("Primary LLM failed, falling back. Error: %s", exc)
            self.llm, self.llm_model_name = self._hf_llm()
            chain = self._build_chain(top_k)
            result = chain({"query": question, "k": top_k})
        answer = result["result"]
        docs = result.get("source_documents", [])
        docs.extend(retrieved_docs)
        sources = self._hydrate_sources(docs)[:top_k]
        elapsed = (time.time() - start) * 1000
        self._cache_put(cache_key, (answer, sources))
        return answer, sources, elapsed, self.llm_model_name

