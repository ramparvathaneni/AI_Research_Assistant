# path: ai_research_assistant/implementation.py
"""
AI Research Assistant - Minimal MVP implementation (LLama local summarizer)

Updates from previous version:
- Replaced OpenAI summarization with a local Llama-based summarizer using `llama_cpp` (llama.cpp Python bindings) when available.
- If `llama_cpp` is not available or a model path is not provided, falls back to the transformers summarization pipeline.

Environment variables:
- LLM_BACKEND: 'llama_cpp' or 'transformers' (optional). If not set, auto-detects.
- LLM_MODEL_PATH: path to your local Llama model file (e.g. ./models/llama-13b-q4_0.bin) — required for llama_cpp backend.

Install example:
pip install pdfplumber PyPDF2 nltk sentence-transformers faiss-cpu scikit-learn tqdm transformers pandas llama-cpp-python

Notes:
- `llama-cpp-python` requires a local compiled llama.cpp compatible model (e.g. Q4_K_M quantized .bin file). Adjust `LLM_MODEL_PATH` accordingly.
- The summarization prompt is kept concise and the local LLM call is synchronous.

Usage:
python implementation.py --pdf_dir ./papers --query "Summarize steer-by-wire safety trends" --out_dir ./outputs

"""

import os
import argparse
import glob
import json
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from tqdm import tqdm

# Text extraction
try:
    import pdfplumber
    _HAS_PDFPLUMBER = True
except Exception:
    _HAS_PDFPLUMBER = False
    import PyPDF2

# NLP & embeddings
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# Local Llama support
_LLM_BACKEND = os.getenv('LLM_BACKEND', '').lower()
_LLM_MODEL_PATH = os.getenv('LLM_MODEL_PATH', '')

_HAS_LLAMA_CPP = False
try:
    if _LLM_BACKEND in ('', 'llama_cpp'):
        from llama_cpp import Llama
        _HAS_LLAMA_CPP = True
except Exception:
    _HAS_LLAMA_CPP = False

# Summarization fallback
from transformers import pipeline

# Clustering & TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

# Utilities
import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
from nltk.tokenize import sent_tokenize


# ------------------------
# Ingestion & extraction
# ------------------------

def extract_text_from_pdf(path: str) -> str:
    """Extract full text from a PDF file."""
    if _HAS_PDFPLUMBER:
        text = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)
        return " ".join(text)
    else:
        reader = PyPDF2.PdfReader(path)
        text = []
        for p in reader.pages:
            page_text = p.extract_text()
            if page_text:
                text.append(page_text)
        return " ".join(text)


def ingest_pdfs(folder: str) -> List[dict]:
    """Return list of dicts: {id, path, title, text} """
    files = sorted(glob.glob(os.path.join(folder, '*.pdf')))
    out = []
    for i, f in enumerate(tqdm(files, desc='Ingesting PDFs')):
        text = extract_text_from_pdf(f)
        title = Path(f).stem
        out.append({'id': str(i), 'path': f, 'title': title, 'text': text})
    return out


# ------------------------
# Chunking
# ------------------------

def chunk_text(text: str, max_tokens: int = 400) -> List[str]:
    """Simple sentence-based chunking by approximate token count."""
    sents = sent_tokenize(text)
    chunks = []
    cur = []
    cur_len = 0
    for s in sents:
        slen = len(s.split())
        if cur_len + slen > max_tokens and cur:
            chunks.append(' '.join(cur))
            cur = [s]
            cur_len = slen
        else:
            cur.append(s)
            cur_len += slen
    if cur:
        chunks.append(' '.join(cur))
    return chunks


def build_corpus(docs: List[dict], chunk_size: int = 300) -> Tuple[List[str], List[dict]]:
    """Return list of passages and mapping metadata."""
    passages = []
    meta = []
    for d in docs:
        chunks = chunk_text(d['text'], max_tokens=chunk_size)
        for i, c in enumerate(chunks):
            passages.append(c)
            meta.append({'doc_id': d['id'], 'title': d['title'], 'source': d['path'], 'chunk_id': i})
    return passages, meta


# ------------------------
# Embeddings & FAISS
# ------------------------

def build_embeddings(passages: List[str], model_name: str = 'all-MiniLM-L6-v2') -> np.ndarray:
    model = SentenceTransformer(model_name)
    embeddings = model.encode(passages, show_progress_bar=True, convert_to_numpy=True)
    return embeddings


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    # normalize for cosine similarity with inner product
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    return index


def search_index(query: str, index: faiss.IndexFlatIP, passages: List[str], meta: List[dict], model: SentenceTransformer, top_k: int = 5):
    q_emb = model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, top_k)
    results = []
    for score, idx in zip(D[0], I[0]):
        results.append({'score': float(score), 'passage': passages[idx], **meta[idx]})
    return results


# ------------------------
# Local Ollama summarization
# ------------------------

import requests

_OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://localhost:11434')
_OLLAMA_MODEL = os.getenv('OLLAMA_MODEL', '')  # e.g. 'llama2' or a model name you registered


def _ollama_available() -> bool:
    """Check whether an Ollama daemon is reachable and the requested model is available.
    Returns True if the HTTP endpoint responds and the model is listed (if OLLAMA_MODEL set).
    """
    try:
        r = requests.get(f"{_OLLAMA_URL}/api/models", timeout=2)
        if r.status_code != 200:
            return False
        models = r.json()
        # If user specified a model, check it's present; otherwise at least Ollama is running
        if _OLLAMA_MODEL:
            # models is expected to be a list of model dicts with 'name' fields
            names = [m.get('name') or m.get('model') or m.get('id') for m in models]
            return any(_OLLAMA_MODEL in str(n) for n in names if n)
        return True
    except Exception:
        return False


def summarize_with_ollama(text: str, max_tokens: int = 256, temperature: float = 0.2) -> str:
    """Call local Ollama /api/generate to summarise text into bullet points.

    The Ollama API expects a POST to /api/generate with a JSON body like:
    {"model": "<model>", "prompt": "...", "max_tokens": N, "temperature": T}

    We parse the returned JSON and extract text from the first choice.
    """
    if not _ollama_available():
        raise RuntimeError('Ollama not available or model missing')

    prompt = (
        "You are a helpful assistant. Summarize the following research text into concise bullet points, "
        "focusing on main findings, methods, and implications. Use 5-8 bullets.Text:" + text
    )

    payload = {
        "model": _OLLAMA_MODEL or None,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    # Remove None values (some Ollama versions accept omission of model)
    payload = {k: v for k, v in payload.items() if v is not None}

    resp = requests.post(f"{_OLLAMA_URL}/api/generate", json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    # Parse response: Ollama returns structured choices -> message -> content list
    # We try several safe extraction patterns to be robust to API shape differences.
    text_out = ''
    try:
        # Common format: data['choices'][0]['message']['content'] -> list of dicts with 'text'
        choices = data.get('choices') or []
        if choices and isinstance(choices, list):
            first = choices[0]
            # Newer: first['message']['content'] -> list
            msg = first.get('message') or {}
            content = msg.get('content') if isinstance(msg, dict) else None
            if isinstance(content, list) and len(content) > 0:
                # find first item with 'text' or 'type'=='output_text'
                for item in content:
                    if isinstance(item, dict) and item.get('type') in (None, 'output_text') and item.get('text'):
                        text_out = item.get('text')
                        break
            # Older: first['text'] directly
            if not text_out and first.get('text'):
                text_out = first.get('text')
    except Exception:
        text_out = ''

    # Last-resort: try top-level 'text' or join structured outputs
    if not text_out:
        text_out = data.get('text') or ''
        if not text_out:
            # join any string pieces in choices
            parts = []
            for c in data.get('choices', []):
                if isinstance(c, dict):
                    t = c.get('text') or (c.get('message') or {}).get('content')
                    if isinstance(t, str):
                        parts.append(t)
                    elif isinstance(t, list):
                        for it in t:
                            if isinstance(it, dict) and it.get('text'):
                                parts.append(it.get('text'))
            text_out = ''.join(parts)

    return (text_out or '').strip()


def summarize_with_transformers(text: str, max_length: int = 150) -> str:
    summarizer = pipeline('summarization', model='facebook/bart-large-cnn')
    # chunk if too long
    if len(text.split()) > 800:
        parts = []
        sents = sent_tokenize(text)
        cur = []
        for s in sents:
            if len(' '.join(cur).split()) + len(s.split()) > 700 and cur:
                parts.append(' '.join(cur))
                cur = [s]
            else:
                cur.append(s)
        if cur:
            parts.append(' '.join(cur))
        outs = [summarizer(p, max_length=max_length, min_length=30, do_sample=False)[0]['summary_text'] for p in parts]
        return ''.join(outs)
    else:
        return summarizer(text, max_length=max_length, min_length=30, do_sample=False)[0]['summary_text']


def summarize_text(text: str) -> str:
    """High-level summarization router: prefer Ollama if available, otherwise transformers."""
    backend = os.getenv('LLM_BACKEND', '').lower() or ('ollama' if _ollama_available() else 'transformers')
    if backend == 'ollama' and _ollama_available():
        try:
            return summarize_with_ollama(text)
        except Exception as e:
            print('Ollama summarization failed, falling back to transformers:', str(e))
            return summarize_with_transformers(text)
    else:
        return summarize_with_transformers(text)

# ------------------------
# Trend detection
# ------------------------

def detect_trends(passages: List[str], n_clusters: int = 6) -> List[dict]:
    tfidf = TfidfVectorizer(max_df=0.8, min_df=2, stop_words='english', ngram_range=(1,2))
    X = tfidf.fit_transform(passages)
    k = min(n_clusters, X.shape[0])
    km = KMeans(n_clusters=k, random_state=42)
    labels = km.fit_predict(X)
    terms = tfidf.get_feature_names_out()

    clusters = []
    for i in range(k):
        idxs = np.where(labels == i)[0]
        if len(idxs) == 0:
            continue
        centroid = km.cluster_centers_[i]
        top_terms_idx = centroid.argsort()[-10:][::-1]
        top_terms = [terms[t] for t in top_terms_idx]
        clusters.append({'cluster_id': i, 'size': int(len(idxs)), 'top_terms': top_terms, 'sample_passage': passages[int(idxs[0])]})
    return clusters


# ------------------------
# Runner / CLI
# ------------------------

def run(pdf_dir: str, query: str, out_dir: str, chunk_size: int = 300, top_k: int = 5):
    os.makedirs(out_dir, exist_ok=True)
    docs = ingest_pdfs(pdf_dir)
    passages, meta = build_corpus(docs, chunk_size=chunk_size)
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = build_embeddings(passages, model_name='all-MiniLM-L6-v2')
    index = build_faiss_index(embeddings)

    results = search_index(query, index, passages, meta, model, top_k=top_k)

    # Summarize retrieved passages
    for r in results:
        try:
            r['summary'] = summarize_text(r['passage'])
        except Exception as e:
            r['summary'] = f"Summarization failed: {e}"

    # Trend detection on full corpus
    trends = detect_trends(passages, n_clusters=8)

    # Save outputs
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(out_dir, 'query_results.csv'), index=False)
    with open(os.path.join(out_dir, 'trends.json'), 'w', encoding='utf-8') as f:
        json.dump(trends, f, indent=2)

    print('Top retrievals saved to:', os.path.join(out_dir, 'query_results.csv'))
    print('Trends saved to:', os.path.join(out_dir, 'trends.json'))


# ------------------------
# Entrypoint
# ------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AI Research Assistant - MVP (Local Llama)')
    parser.add_argument('--pdf_dir', required=True, help='Folder with PDFs')
    parser.add_argument('--query', required=True, help='Query to search/summarize')
    parser.add_argument('--out_dir', required=True, help='Output directory')
    parser.add_argument('--chunk_size', type=int, default=300)
    parser.add_argument('--top_k', type=int, default=5)
    args = parser.parse_args()
    run(args.pdf_dir, args.query, args.out_dir, chunk_size=args.chunk_size, top_k=args.top_k)
