#!/usr/bin/env python3
"""
AI Research Assistant - Deep Document Analysis with Map-Reduce Summarization
Enhanced intent parser to correctly identify specific document queries

This enhanced version uses:
1. Intelligent query parsing to detect which specific document is requested
2. Map-Reduce Summarization for whole documents
3. Section-aware analysis (Abstract, Methods, Results, etc.)
4. Hierarchical synthesis (Section summaries → Master summary)
"""

import os
import argparse
import glob
import json
import re
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import requests
from tqdm import tqdm
import numpy as np
import faiss

# --- OPTIONAL IMPORTS WITH FALLBACKS ---
try:
    import pdfplumber

    _HAS_PDFPLUMBER = True
except ImportError:
    _HAS_PDFPLUMBER = False
    import PyPDF2

from sentence_transformers import SentenceTransformer
from transformers import pipeline
import nltk
from nltk.tokenize import sent_tokenize

# Quiet NLTK downloads
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

# --- CONFIGURATION ---
_OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://localhost:11434')
_OLLAMA_MODEL = os.getenv('OLLAMA_MODEL', 'llama3.2')


# ============================================================================
# 1. ROBUST OLLAMA CLIENT
# ============================================================================

class OllamaClient:
    """Robust client for Ollama that handles Windows/Linux differences."""

    def __init__(self, base_url=_OLLAMA_URL, model=_OLLAMA_MODEL):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.is_available = self._check_availability()

    def _check_availability(self) -> bool:
        """Check multiple endpoints to find Ollama."""
        endpoints = [
            f"{self.base_url}/api/tags",  # Windows standard
            f"{self.base_url}/api/models",  # Linux/Mac standard
            f"{self.base_url}/"  # Health check
        ]
        for ep in endpoints:
            try:
                resp = requests.get(ep, timeout=2)
                if resp.status_code == 200:
                    return True
            except:
                continue
        return False

    def chat(self, messages: List[Dict], temperature: float = 0.3) -> Optional[str]:
        """Send chat request to Ollama."""
        if not self.is_available:
            return None

        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": -1,  # Force unlimited generation length
                "num_ctx": 4096  # Ensure context window is large enough
            }
        }
        try:
            resp = requests.post(url, json=payload, timeout=120)
            if resp.status_code == 200:
                return resp.json().get('message', {}).get('content', '')
            return self.generate(messages[-1]['content'])
        except Exception as e:
            print(f"[Ollama Error] Chat failed: {e}")
            return None

    def generate(self, prompt: str, temperature: float = 0.3) -> Optional[str]:
        """Send completion request to Ollama."""
        if not self.is_available:
            return None

        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": -1,  # Force unlimited generation length
                "num_ctx": 4096  # Ensure context window is large enough
            }
        }
        try:
            resp = requests.post(url, json=payload, timeout=120)
            if resp.status_code == 200:
                return resp.json().get('response', '')
        except Exception as e:
            print(f"[Ollama Error] Generate failed: {e}")
        return None


# ============================================================================
# 2. ENHANCED INTENT PARSER - Detect Specific Documents
# ============================================================================

class QueryIntentParser:
    """Determine if query is specific (Search) or broad (Deep Summary)"""

    BROAD_KEYWORDS = ['summarize', 'overview', 'summary', 'explain', 'teach', 'what is', 'describe']
    SPECIFIC_KEYWORDS = ['what is', 'how does', 'find', 'where', 'which', 'compare']

    def __init__(self, client: OllamaClient):
        self.client = client

    def get_available_papers(self, pdf_dir: str) -> List[Dict]:
        files = sorted(glob.glob(os.path.join(pdf_dir, '*.pdf')))
        return [{'filename': os.path.basename(f), 'path': f} for f in files]

    def detect_query_type(self, query: str) -> str:
        """Detect if query is 'BROAD' (needs full doc) or 'SPECIFIC' (needs search)"""
        query_lower = query.lower()

        # Check for broad summarization queries
        if any(kw in query_lower for kw in self.BROAD_KEYWORDS):
            return "BROAD"

        # Default to specific search
        return "SPECIFIC"

    def extract_document_names(self, query: str, papers: List[Dict]) -> List[str]:
        """Extract which specific documents are mentioned in the query."""
        query_lower = query.lower()
        matched_papers = []

        for paper in papers:
            filename = paper['filename'].lower()
            stem = Path(paper['filename']).stem.lower()

            # Direct filename match (case-insensitive)
            if filename in query_lower or stem in query_lower:
                matched_papers.append(paper['filename'])
                continue

            # Key term matches
            key_terms = [
                ('kalman', ['kalman']),
                ('can crc', ['can', 'crc']),
                ('software deployment', ['software', 'deployment']),
                ('thinking in systems', ['thinking', 'systems', 'meadows']),
                ('binder', ['binder']),
            ]

            for term_name, keywords in key_terms:
                if all(kw in query_lower for kw in keywords):
                    if any(kw in stem for kw in keywords):
                        matched_papers.append(paper['filename'])
                        break

        return list(dict.fromkeys(matched_papers))  # Remove duplicates, preserve order

    def parse(self, query: str, papers: List[Dict]) -> Dict:
        """Parse query and return analysis intent."""

        # Try to extract specific document names first
        specific_docs = self.extract_document_names(query, papers)

        # Default result
        result = {
            "mode": "all",
            "targets": specific_docs if specific_docs else [],
            "query_type": "BROAD"
        }

        if specific_docs:
            # User asked about specific document(s)
            result["query_type"] = "BROAD"  # Deep analysis of the specific doc
            if len(specific_docs) == 1:
                result["mode"] = "single"
            else:
                result["mode"] = "compare"
            return result

        # If no specific document mentioned, try LLM parsing
        if not self.client.is_available:
            result["query_type"] = self.detect_query_type(query)
            return result

        paper_list = "\n".join([f"- {p['filename']}" for p in papers])
        prompt = f"""
        User Query: "{query}"
        Available Files:
        {paper_list}

        Task: Does the user ask about specific files? If yes, which ones (exact filenames)?
        Return ONLY valid JSON:
        {{
            "mode": "single" | "compare" | "all",
            "targets": ["exact_filename.pdf"] or []
        }}
        """

        response = self.client.chat([{"role": "user", "content": prompt}])
        if response:
            try:
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    parsed = json.loads(json_match.group())
                    valid_files = [p['filename'] for p in papers]
                    parsed['targets'] = [t for t in parsed.get('targets', []) if t in valid_files]
                    if parsed['targets']:
                        parsed['query_type'] = "BROAD"
                        return parsed
            except:
                pass

        result['query_type'] = self.detect_query_type(query)
        return result


# ============================================================================
# 3. TEXT PROCESSING
# ============================================================================

def extract_text(path: str) -> str:
    """Extract text from PDF with fallback."""
    text = ""
    try:
        if _HAS_PDFPLUMBER:
            with pdfplumber.open(path) as pdf:
                text = "\n".join([p.extract_text() or "" for p in pdf.pages])
        else:
            reader = PyPDF2.PdfReader(path)
            text = "\n".join([p.extract_text() or "" for p in reader.pages])
    except Exception as e:
        print(f"Error reading {path}: {e}")
    return text


def chunk_text(text: str, chunk_size=500) -> List[str]:
    """Robust sentence-based chunking."""
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = []
    current_len = 0

    for sent in sentences:
        words = len(sent.split())
        if current_len + words > chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_len = 0
        current_chunk.append(sent)
        current_len += words

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def identify_sections(text: str) -> Dict[str, str]:
    """Try to identify major sections (Abstract, Introduction, Methods, etc.)"""
    sections = {}
    section_patterns = {
        'abstract': r'(?:ABSTRACT|Abstract)(.*?)(?:INTRODUCTION|Introduction|1\.|$)',
        'introduction': r'(?:INTRODUCTION|Introduction|1\.)(.*?)(?:METHODS|METHOD|BACKGROUND|2\.|$)',
        'methods': r'(?:METHODS|METHOD|METHODOLOGY|2\.)(.*?)(?:RESULTS|EVALUATION|3\.|$)',
        'results': r'(?:RESULTS|RESULTS AND DISCUSSION|EVALUATION|3\.)(.*?)(?:CONCLUSION|DISCUSSION|4\.|$)',
        'conclusion': r'(?:CONCLUSION|CONCLUSIONS|DISCUSSION|4\.)(.*?)(?:REFERENCES|Bibliography|$)'
    }

    for section_name, pattern in section_patterns.items():
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            sections[section_name] = match.group(1)[:2000]  # Limit to 2000 chars per section

    return sections


# ============================================================================
# 4. MAP-REDUCE SUMMARIZATION (for BROAD queries)
# ============================================================================

class MapReduceSummarizer:
    """Map-Reduce style summarization for entire documents."""

    def __init__(self, ollama_client: OllamaClient):
        self.client = ollama_client

    def summarize_section(self, section_text: str, section_name: str) -> str:
        """Summarize a single section."""
        if len(section_text) < 100:
            return section_text

        prompt = f"""
        Summarize the following section in 2-3 key points:

        Section: {section_name.upper()}

        {section_text}

        Summary:
        """

        if self.client.is_available:
            response = self.client.chat([{"role": "user", "content": prompt}], temperature=0.2)
            return response if response else f"[Error summarizing {section_name}]"
        else:
            # Fallback: return first 3 sentences
            return ". ".join(sent_tokenize(section_text)[:3])

    def map_phase(self, text: str, document_name: str) -> Dict[str, str]:
        """MAP: Summarize each section independently."""
        print(f"\n📍 MAP Phase: Summarizing sections of {document_name}...")

        sections = identify_sections(text)
        if not sections:
            # Fallback: chunk the text and summarize each chunk
            chunks = chunk_text(text, chunk_size=3000)
            sections = {f"section_{i}": chunk for i, chunk in enumerate(chunks[:5])}

        section_summaries = {}
        for section_name, section_text in tqdm(sections.items(), desc="Summarizing sections"):
            section_summaries[section_name] = self.summarize_section(section_text, section_name)

        return section_summaries

    def reduce_phase(self, section_summaries: Dict[str, str], query: str) -> str:
        """REDUCE: Combine section summaries into master summary."""
        print(f"\n🔗 REDUCE Phase: Synthesizing master summary...")

        combined = "\n\n".join([
            f"**{name.title()}:**\n{summary}"
            for name, summary in section_summaries.items()
        ])

        prompt = f"""
        You are an expert research analyst. Using the following section summaries, 
        create a comprehensive, detailed analysis that answers this query:

        Query: {query}

        Section Summaries:
        {combined}

        Comprehensive Analysis:
        - Start with a brief overview
        - Cover key concepts and findings
        - Highlight important relationships and implications
        - End with key takeaways

        Analysis:
        """

        if self.client.is_available:
            response = self.client.chat([{"role": "user", "content": prompt}], temperature=0.3)
            return response if response else "Error generating synthesis"
        else:
            return combined

    def summarize_document(self, text: str, document_name: str, query: str) -> str:
        """Execute full Map-Reduce pipeline."""
        section_summaries = self.map_phase(text, document_name)
        master_summary = self.reduce_phase(section_summaries, query)
        return master_summary


# ============================================================================
# 5. RAG SEARCH (for SPECIFIC queries)
# ============================================================================

def search_and_synthesize(corpus: List[Dict], query: str, client: OllamaClient, top_k: int = 10) -> str:
    """RAG search for specific queries."""
    print(f"\n🔍 Searching for relevant content...")

    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode([c['text'] for c in corpus])
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings.astype('float32'))

    query_vec = model.encode([query])
    D, I = index.search(query_vec.astype('float32'), k=min(top_k, len(corpus)))

    results = [corpus[i] for i in I[0] if i < len(corpus)]
    context = "\n\n".join([f"[Source: {r['source']}]\n{r['text']}" for r in results])

    print(f"📝 Synthesizing answer from {len(results)} retrieved passages...")

    if client.is_available:
        prompt = f"""
        You are an expert research analyst. Answer the following query based ONLY on the provided context.

        Query: {query}

        Context:
        {context}

        Detailed Answer:
        """
        response = client.chat([{"role": "user", "content": prompt}])
        return response if response else "Error generating response"
    else:
        return f"Context from {len(results)} passages:\n\n{context[:2000]}..."


# ============================================================================
# 6. MAIN PIPELINE
# ============================================================================

def run_pipeline(pdf_dir, query, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # Initialize
    ollama = OllamaClient()

    print(f"\n{'=' * 70}")
    print(f"🔍 AI RESEARCH ASSISTANT - DEEP ANALYSIS MODE")
    print(f"{'=' * 70}")
    print(f"📁 PDF Directory: {pdf_dir}")
    print(f"❓ Query: {query}")
    print(f"📊 Ollama Status: {'✅ Online' if ollama.is_available else '⚠️ Offline (local mode)'}")

    # Parse intent
    parser = QueryIntentParser(ollama)
    papers = parser.get_available_papers(pdf_dir)
    intent = parser.parse(query, papers)

    print(
        f"🧠 Query Type: {intent['query_type']} ({'Whole document' if intent['query_type'] == 'BROAD' else 'Specific search'})")
    print(f"📄 Target Documents: {intent['targets'] if intent['targets'] else 'All documents'}")

    # Select papers
    selected_papers = papers
    if intent['targets']:
        selected_papers = [p for p in papers if p['filename'] in intent['targets']]

    print(f"📚 Papers to analyze: {[p['filename'] for p in selected_papers]}")

    # Extract text
    all_text = {}
    for paper in tqdm(selected_papers, desc="Reading PDFs"):
        text = extract_text(paper['path'])
        if text:
            all_text[paper['filename']] = text

    if not all_text:
        print("❌ No text extracted from PDFs.")
        return

    print(f"✅ Extracted text from {len(all_text)} document(s)")

    # ============================================================================
    # ROUTE: BROAD vs SPECIFIC
    # ============================================================================

    final_report = ""

    if intent['query_type'] == 'BROAD':
        # ===== DEEP MAP-REDUCE ANALYSIS =====
        print(f"\n🚀 Starting DEEP ANALYSIS (Map-Reduce)...")
        print(f"   This will take 2-5 minutes but produce detailed results.")

        summarizer = MapReduceSummarizer(ollama)

        if len(all_text) == 1:
            # Single document: full Map-Reduce
            document_name = list(all_text.keys())[0]
            text = all_text[document_name]

            print(f"\n📄 Analyzing: {document_name}")
            final_report = summarizer.summarize_document(text, document_name, query)

        else:
            # Multiple documents: summarize each, then compare
            print(f"\n📊 Analyzing {len(all_text)} documents...")
            doc_summaries = {}

            for document_name, text in all_text.items():
                print(f"\n  → Processing {document_name}...")
                doc_summary = summarizer.summarize_document(text, document_name, query)
                doc_summaries[document_name] = doc_summary

            # Synthesis across documents
            combined = "\n\n---\n\n".join([
                f"## {name}\n{summary}"
                for name, summary in doc_summaries.items()
            ])

            prompt = f"""
            Compare and synthesize the following document analyses:

            {combined}

            Create a comprehensive cross-document summary that:
            1. Highlights key similarities and differences
            2. Identifies common themes
            3. Provides integrated insights

            Synthesis:
            """

            if ollama.is_available:
                final_report = ollama.chat([{"role": "user", "content": prompt}])
            else:
                final_report = combined

    else:
        # ===== SPECIFIC SEARCH (RAG) =====
        print(f"\n🎯 Starting SPECIFIC SEARCH (RAG)...")

        corpus = []
        for doc_name, text in all_text.items():
            chunks = chunk_text(text, chunk_size=1000)
            for chunk in chunks:
                corpus.append({"source": doc_name, "text": chunk})

        print(f"   Created corpus with {len(corpus)} passages")
        final_report = search_and_synthesize(corpus, query, ollama, top_k=15)

    # ============================================================================
    # OUTPUT
    # ============================================================================

    out_path = os.path.join(out_dir, "analysis_report.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Analysis Report\n\n")
        f.write(f"**Query:** {query}\n\n")
        f.write(
            f"**Analysis Type:** {'Deep Analysis (Map-Reduce)' if intent['query_type'] == 'BROAD' else 'Specific Search (RAG)'}\n\n")
        f.write(f"**Documents Analyzed:** {', '.join(all_text.keys())}\n\n")
        f.write(f"---\n\n")
        f.write(final_report)

    print(f"\n{'=' * 70}")
    print(f"✅ ANALYSIS COMPLETE")
    print(f"{'=' * 70}")
    print(f"📊 Report saved to: {out_path}\n")
    print(f"--- REPORT PREVIEW (First 800 chars) ---\n")
    print(final_report[:800] + "\n...\n")


# ============================================================================
# ENTRYPOINT
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Deep Document Analysis with Map-Reduce')
    parser.add_argument("--pdf_dir", required=True, help="Directory containing PDFs")
    parser.add_argument("--query", required=True, help="Analysis query")
    parser.add_argument("--out_dir", required=True, help="Output directory")
    parser.add_argument("--enable_extensions", default="True", help="Enable extensions")

    args = parser.parse_args()
    run_pipeline(args.pdf_dir, args.query, args.out_dir)
