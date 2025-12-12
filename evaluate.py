#!/usr/bin/env python3
import argparse
import json
import requests
from pathlib import Path
from pypdf import PdfReader
from time import sleep
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    faithfulness,
    context_precision,
    context_recall
)
from datasets import Dataset

OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"
RAG_ENDPOINT = "http://localhost:8000/ask"
OLLAMA_MODEL = "llama3.2"

# ---------------- PDF READING ----------------
def extract_text_from_pdf(path: str) -> str:
    reader = PdfReader(path)
    pages = []
    for p in reader.pages:
        pages.append(p.extract_text() or "")
    return "\n\n".join(pages)

# ---------------- CHUNKING ----------------
def chunk_text(text, chunk_size=800, overlap=150):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+chunk_size]
        if not chunk:
            break
        chunks.append(" ".join(chunk))
        i += (chunk_size - overlap)
    return chunks

# ---------------- OLLAMA CALL ----------------
def call_ollama(prompt: str):
    body = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }
    r = requests.post(OLLAMA_ENDPOINT, json=body)
    data = r.json()

    txt = data.get("response", "")

    try:
        idx1 = txt.index("{")
        idx2 = txt.rindex("}")
        json_text = txt[idx1:idx2+1]
        parsed = json.loads(json_text)
        return parsed
    except:
        return None

# ---------------- QA GENERATION ----------------
def generate_qa(text):
    prompt = (
        "Generate ONE JSON object with keys 'question' and 'answer'. "
        "NO markdown, NO explanation.\n\nTEXT:\n" + text
    )
    return call_ollama(prompt)

# ---------------- TOKEN METRICS ----------------
def token_metrics(pred, gold):
    p = pred.lower().split()
    g = gold.lower().split()
    if not p or not g:
        return 0.0, 0.0, 0.0
    
    overlap = len(set(p) & set(g))
    precision = overlap / len(p)
    recall = overlap / len(g)

    if precision + recall == 0:
        f1 = 0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return precision, recall, f1

# ---------------- MAIN EVALUATION ----------------
def evaluate_app(pdf_path, questions_per_chunk):
    print("Extracting:", pdf_path)
    text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(text)

    results = {
        "retrieval_accuracy": [],
        "retrieval_precision": [],
        "contextual_precision": [],
        "contextual_accuracy_f1": []
    }

    ragas_rows = []

    for chunk in chunks:
        for _ in range(questions_per_chunk):

            qa = generate_qa(chunk)
            if not qa or "question" not in qa:
                continue

            question = qa["question"]
            gold_answer = qa["answer"]

            # Call RAG
            response = requests.post(RAG_ENDPOINT, json={"question": question, "top_k": 4}).json()
            pred_answer = response.get("answer", "")
            retrieved_chunks = [s["text"] for s in response.get("sources", [])]

            # ---------------- RETRIEVAL ACCURACY ----------------
            relevant = [c for c in retrieved_chunks if gold_answer.lower() in c.lower()]
            retrieval_accuracy = 1 if len(relevant) > 0 else 0
            results["retrieval_accuracy"].append(retrieval_accuracy)

            # ---------------- RETRIEVAL PRECISION ----------------
            if len(retrieved_chunks) > 0:
                retrieval_precision = len(relevant) / len(retrieved_chunks)
            else:
                retrieval_precision = 0
            results["retrieval_precision"].append(retrieval_precision)

            # ---------------- CONTEXTUAL METRICS ----------------
            precision, recall, f1 = token_metrics(pred_answer, gold_answer)
            results["contextual_precision"].append(precision)
            results["contextual_accuracy_f1"].append(f1)

            # ---------------- RAGAS ROW BUILD ----------------
            ragas_rows.append({
                "question": question,
                "answer": pred_answer,
                "ground_truth": gold_answer,
                "contexts": retrieved_chunks
            })

            sleep(0.2)

    # ---------------- PRINT METRICS ----------------
    print("\n===== FINAL METRICS =====")
    for key in results:
        avg = sum(results[key]) / len(results[key])
        print(f"{key}: {avg:.4f}")

    # ---------------- RAGAS ----------------
    ds = Dataset.from_list(ragas_rows)
    ragas_scores = evaluate(ds, metrics=[answer_relevancy, faithfulness, context_precision, context_recall])

    print("\n===== RAGAS RESULTS =====")
    print(ragas_scores)

    # Save everything
    with open("evaluation_full_metrics.json", "w") as f:
        json.dump({
            "metrics": results,
            "ragas": ragas_scores.to_dict()
        }, f)

    print("Saved evaluation_full_metrics.json")

# ---------------- CLI ----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--questions-per-chunk", type=int, default=1)
    args = parser.parse_args()

    evaluate_app(args.pdf, args.questions_per_chunk)

if __name__ == "__main__":
    main()
