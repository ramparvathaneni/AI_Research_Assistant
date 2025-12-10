#!/usr/bin/env python3
"""
IMPROVED SUMMARIZATION PIPELINE - FIXED
Fixes TypeError: 'NoneType' object is not subscriptable
"""

import os
import json
from typing import List, Dict, Optional
from datetime import datetime
import requests


# ============================================================================
# IMPROVED SUMMARIZATION PIPELINE
# ============================================================================

class ImprovedSummarizationPipeline:
    """
    Context-Aware Summarization with robust error handling.
    """

    def __init__(self, ollama_url: str = 'http://localhost:11434',
                 ollama_model: str = 'llama2', use_local: bool = True):
        """Initialize improved summarization pipeline."""
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        self.use_local = use_local
        self.ollama_available = self._check_ollama()

        # Fallback to transformers
        if not self.ollama_available:
            try:
                from transformers import pipeline
                self.summarizer = pipeline('summarization',
                                           model='facebook/bart-large-cnn',
                                           device=-1)  # CPU
            except Exception as e:
                print(f"[WARNING] Transformers also unavailable: {e}")
                self.summarizer = None

    def _check_ollama(self) -> bool:
        """Check if Ollama is available."""
        try:
            resp = requests.get(f"{self.ollama_url}/api/models", timeout=2)
            return resp.status_code == 200
        except Exception:
            return False

    def build_context_window(self, result: Dict) -> str:
        """
        Build comprehensive context window from search result.
        FIXED: Robust handling of None types for all fields.
        """
        # Safe extraction with defaults
        title = result.get('title') or 'Unknown Title'

        # Handle authors list or string
        authors_raw = result.get('authors')
        if isinstance(authors_raw, list):
            authors = ', '.join(str(a) for a in authors_raw[:3])
        elif isinstance(authors_raw, str):
            authors = authors_raw
        else:
            authors = 'Unknown Authors'

        year = result.get('year') or 'Unknown Year'
        paper_type = result.get('paper_type') or 'Research Paper'

        # FIXED: Ensure abstract is a string before slicing
        abstract_raw = result.get('abstract')
        if abstract_raw and isinstance(abstract_raw, str):
            abstract = abstract_raw[:500] + "..."
        else:
            abstract = '[No abstract available]'

        passage = result.get('passage') or ''
        citation_count = result.get('citation_count') or 0

        context = f"""
=== RESEARCH PAPER CONTEXT ===

Title: {title}
Authors: {authors}
Year: {year}
Type: {paper_type}
Citation Count: {citation_count}

ABSTRACT:
{abstract}

RELEVANT EXCERPT:
{passage}

===========================
"""
        return context.strip()

    def build_rag_prompt(self, query: str, context: str,
                         format_type: str = 'structured') -> str:
        """Build a proper RAG prompt with clear instructions."""
        if format_type == 'structured':
            prompt = f"""You are an expert research assistant. 

Given the following research paper context:

{context}

User Query: "{query}"

Please provide a structured summary that:
1. Answers the user's query directly
2. Highlights KEY FINDINGS relevant to the query
3. Notes METHODOLOGY and APPROACH
4. Explains SIGNIFICANCE and IMPACT
5. Identifies LIMITATIONS or GAPS

Format as bullet points. Be concise but informative.
Answer with 5-7 key points maximum."""
        else:
            prompt = f"""You are an expert research assistant writing a literature review.

Given this research paper:

{context}

User Query: "{query}"

Write a 2-3 paragraph summary that:
- Directly addresses the user's query
- Explains the paper's main contribution
- Discusses methodology and key findings
- Notes relevance to the query topic

Be specific and technical, not generic."""

        return prompt

    def summarize_with_ollama(self, prompt: str, temperature: float = 0.3,
                              max_tokens: int = 512) -> str:
        """Summarize using Ollama with proper parameters."""
        try:
            payload = {
                "model": self.ollama_model,
                "prompt": prompt,
                "temperature": temperature,
                "top_p": 0.9,
                "top_k": 40,
                "stream": False
            }

            resp = requests.post(
                f"{self.ollama_url}/api/generate",
                json=payload,
                timeout=120
            )
            resp.raise_for_status()

            data = resp.json()
            summary = data.get('response', '').strip()

            if summary:
                return summary
            else:
                return "[Ollama produced empty response]"

        except Exception as e:
            print(f"[ERROR] Ollama failed: {e}")
            return None

    def summarize_with_transformers(self, text: str,
                                    max_length: int = 200,
                                    min_length: int = 50) -> str:
        """Fallback summarization with transformers."""
        if not self.summarizer:
            return "[No summarizer available]"

        try:
            # Truncate if too long
            if len(text.split()) > 1024:
                text = ' '.join(text.split()[:1024])

            result = self.summarizer(text, max_length=max_length,
                                     min_length=min_length,
                                     do_sample=False)
            return result[0]['summary_text']
        except Exception as e:
            print(f"[ERROR] Transformers failed: {e}")
            return f"[Summarization failed: {e}]"

    def summarize(self, result: Dict, query: str,
                  format_type: str = 'structured') -> Dict:
        """Complete summarization pipeline."""
        # Build context
        context = self.build_context_window(result)

        # Build prompt
        prompt = self.build_rag_prompt(query, context, format_type)

        # Try Ollama first
        summary = None
        summary_type = None

        if self.ollama_available:
            try:
                # print(f"  [OLLAMA] Summarizing: {result.get('title', 'Unknown')}")
                summary = self.summarize_with_ollama(prompt, temperature=0.3)
                summary_type = 'ollama_rag'
            except Exception as e:
                print(f"[WARNING] Ollama summarization failed: {e}")

        # Fallback to transformers
        if not summary:
            # print(f"  [TRANSFORMERS] Fallback summarization")
            summary = self.summarize_with_transformers(context)
            summary_type = 'transformers_fallback'

        # Enrich result
        result['summary'] = summary
        result['summary_type'] = summary_type
        result['summary_method'] = f"RAG with {self.ollama_model if self.ollama_available else 'BART'}"
        result['context_used'] = {
            'title': result.get('title'),
            'authors': result.get('authors'),
            'abstract_included': bool(result.get('abstract')),
            'passage_length': len(result.get('passage', '').split())
        }

        return result


# ============================================================================
# IMPROVED QUERY SYNTHESIS (Cross-Document Reasoning)
# ============================================================================

class ImprovedQuerySynthesis:
    """Synthesize insights across multiple retrieved documents."""

    def __init__(self, ollama_url: str = 'http://localhost:11434',
                 ollama_model: str = 'llama2'):
        """Initialize synthesis engine."""
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        self.ollama_available = self._check_ollama()

    def _check_ollama(self) -> bool:
        """Check if Ollama is available."""
        try:
            resp = requests.get(f"{self.ollama_url}/api/models", timeout=2)
            return resp.status_code == 200
        except Exception:
            return False

    def synthesize_query_response(self, query: str, results: List[Dict],
                                  synthesis_type: str = 'thematic') -> Dict:
        """Synthesize results across multiple papers."""

        if not results:
            return {
                'query': query,
                'synthesis': 'No results found.',
                'synthesis_type': synthesis_type,
                'paper_count': 0
            }

        # Build aggregated context
        aggregated_context = self._build_aggregated_context(query, results)

        # Build synthesis prompt
        prompt = self._build_synthesis_prompt(query, results,
                                              synthesis_type,
                                              aggregated_context)

        # Generate synthesis
        synthesis = self._generate_synthesis(prompt)

        return {
            'query': query,
            'synthesis': synthesis,
            'synthesis_type': synthesis_type,
            'paper_count': len(results),
            'papers_used': [r.get('title', 'Unknown') for r in results[:5]],
            'method': 'Multi-Document RAG Synthesis',
            'timestamp': datetime.now().isoformat()
        }

    def _build_aggregated_context(self, query: str,
                                  results: List[Dict]) -> str:
        """Build aggregated context from multiple papers."""
        context = f"User Query: {query}\n\n"
        context += f"Relevant Research Papers Found: {len(results)}\n\n"

        for i, result in enumerate(results[:5], 1):  # Top 5 papers
            title = result.get('title') or 'Unknown'

            authors_raw = result.get('authors')
            if isinstance(authors_raw, list):
                authors = ', '.join(str(a) for a in authors_raw[:2])
            else:
                authors = str(authors_raw) if authors_raw else 'Unknown'

            year = result.get('year') or 'Unknown'

            # Use abstract or summary or passage
            content = result.get('abstract')
            if not content or not isinstance(content, str):
                content = result.get('passage', '')

            # Ensure content is string
            content = str(content)[:300]

            context += f"--- Paper {i} ---\n"
            context += f"Title: {title}\n"
            context += f"Authors: {authors}\n"
            context += f"Year: {year}\n"
            context += f"Key Points: {content}\n\n"

        return context.strip()

    def _build_synthesis_prompt(self, query: str, results: List[Dict],
                                synthesis_type: str, context: str) -> str:
        """Build synthesis prompt based on type."""

        base_prompt = f"""You are an expert research synthesizer.

Based on the following papers related to: "{query}"

{context}

Please provide a comprehensive synthesis that:"""

        if synthesis_type == 'thematic':
            prompt = base_prompt + """
1. Identifies KEY THEMES and CONCEPTS across papers
2. Groups papers by their common topics
3. Notes CONSENSUS vs DISAGREEMENT in the literature
4. Highlights RESEARCH DIRECTIONS and OPPORTUNITIES
5. Summarizes the overall state of the field

Format: Organized by theme, 300-400 words."""

        elif synthesis_type == 'narrative':
            prompt = base_prompt + """
1. Tells a COHERENT STORY about this research area
2. Explains the EVOLUTION of ideas from paper to paper
3. Identifies MAJOR CONTRIBUTIONS and BREAKTHROUGHS
4. Discusses OPEN QUESTIONS and FUTURE WORK
5. Provides actionable INSIGHTS for researchers

Format: Flowing narrative, 300-400 words."""

        else:  # structured
            prompt = base_prompt + """
1. PROBLEM DEFINITION: What are researchers trying to solve?
2. MAIN APPROACHES: What methods do papers use?
3. KEY FINDINGS: What have they discovered?
4. LIMITATIONS: What are the gaps or weaknesses?
5. FUTURE WORK: What needs to be done next?

Format: Structured sections, 300-400 words."""

        return prompt

    def _generate_synthesis(self, prompt: str) -> str:
        """Generate synthesis using Ollama or fallback."""
        if not self.ollama_available:
            return "[Ollama not available for synthesis - use local mode]"

        try:
            payload = {
                "model": self.ollama_model,
                "prompt": prompt,
                "temperature": 0.4,
                "top_p": 0.9,
                "stream": False
            }

            resp = requests.post(
                f"{self.ollama_url}/api/generate",
                json=payload,
                timeout=120
            )
            resp.raise_for_status()

            data = resp.json()
            return data.get('response', '').strip()

        except Exception as e:
            return f"[Synthesis failed: {e}]"
