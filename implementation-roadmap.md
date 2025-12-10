# AI Research Assistant - Sequential Implementation Roadmap

## Current State Analysis

### ✅ What You Have (MVP Core)
- **Ingestion**: PDF extraction + text chunking
- **Embeddings**: Sentence-Transformers + FAISS indexing
- **Retrieval**: Vector similarity search (top-k)
- **Summarization**: Ollama (preferred) + Transformers fallback
- **Analysis**: Basic trend detection via TF-IDF + K-means clustering
- **Output**: CSV results + JSON trends

### Current Limitations
1. **Single-query only** - No conversation/history
2. **No gap identification** - Only trends, no comparison to "what's missing"
3. **No future directions synthesis** - Just clustering, no reasoning
4. **No ranking/deduplication** - Could have redundant papers
5. **No metadata extraction** - No author/year/venue info
6. **Simple trend detection** - K-means is crude for research themes
7. **No report generation** - Just raw outputs, no formatted document
8. **Synchronous processing** - Slow for large paper sets
9. **No caching** - Recomputes embeddings every run

---

## Sequential Implementation Phases

### Phase 1: Enhanced Analysis Engine (Weeks 1-2)
**Goal**: Move from clustering to research insight generation

#### 1.1 Metadata Extraction
- Extract title, authors, year, abstract from PDFs
- Parse citations (reference extraction)
- Identify paper type (empirical, survey, position, etc.)

**New file**: `ai_research_assistant/metadata_extractor.py`
```python
- extract_paper_metadata(pdf_path) -> {title, authors, year, abstract, keywords}
- parse_references(text) -> List[reference_dict]
- identify_paper_type(text) -> str (empirical|survey|position|tutorial)
```

#### 1.2 Multi-Stage Analysis
- **Stage 1**: Retrieve & Summarize (current)
- **Stage 2**: Gap Analysis - Compare findings to identify what's NOT covered
- **Stage 3**: Future Directions - Synthesize open problems
- **Stage 4**: Novelty Ranking - Score papers by contribution freshness

**New file**: `ai_research_assistant/analysis_pipeline.py`
```python
class ResearchAnalyzer:
    def analyze_retrieved_papers(self, results: List[dict]) -> dict:
        return {
            'summaries': [...],
            'gaps': {...},
            'future_directions': [...],
            'novelty_scores': {...}
        }
```

#### 1.3 Improved Trend Detection
- Replace K-means with LLM-based theme extraction
- Use retrieved papers' context, not just TF-IDF
- Generate descriptive trend names (not just top terms)

```python
def detect_research_themes(passages, summaries) -> List[dict]:
    """Use LLM to extract meaningful themes from summaries"""
```

---

### Phase 2: Persistent Knowledge Base (Weeks 2-3)
**Goal**: Cache embeddings, enable incremental updates, multi-session queries

#### 2.1 Vector DB Integration
Replace FAISS in-memory with persistent storage

**New file**: `ai_research_assistant/vector_db.py`
```python
class VectorDBManager:
    def __init__(self, db_type='chroma'):  # chroma/weaviate/pinecone
        pass
    
    def add_papers(self, docs, embeddings, metadata)
    def search(self, query_embedding, top_k)
    def update_metadata(self, doc_id, new_metadata)
    def delete_paper(self, doc_id)
```

**Benefits**:
- Persistent embeddings (no recomputation)
- Easy paper addition/removal
- Multi-session queries
- Scale to 1000s of papers

#### 2.2 Incremental Indexing
```python
def add_papers_to_kb(pdf_paths: List[str], existing_index) -> updated_index
```

#### 2.3 Query History
```python
class QueryManager:
    def save_query(self, query, results, analysis)
    def load_query_history(self) -> List[dict]
    def compare_queries(self, query1_id, query2_id)
```

---

### Phase 3: Interactive Web Interface (Weeks 3-4)
**Goal**: User-friendly query + visualization

#### 3.1 Backend API (FastAPI)
```python
# ai_research_assistant/api.py
@app.post("/query")
async def search(query: str, top_k: int = 5):
    return {...results, gaps, trends, future_directions...}

@app.get("/papers/{paper_id}")
async def get_paper_details(paper_id: str):
    return {...metadata, citations, related_papers...}

@app.get("/history")
async def get_query_history():
    return [...]
```

#### 3.2 Frontend (React/Vue or HTML app)
- Query input with autocomplete
- Results table with expandable summaries
- Visualization of gaps/trends (sankey, network graph)
- Downloadable report generation

---

### Phase 4: Advanced Features (Weeks 4+)
**Goal**: Production-ready system

#### 4.1 Real-Time Paper Ingestion
```python
def fetch_from_arxiv(query, date_range) -> List[pdf_paths]
def fetch_from_semanticscholar(query) -> List[metadata]
def watch_folder_for_new_pdfs(folder)
```

#### 4.2 Citation Network Analysis
```python
def build_citation_graph(papers) -> nx.DiGraph
def identify_seminal_papers(graph) -> List[paper_ids]
def find_research_communities(graph) -> List[cluster]
```

#### 4.3 Research Roadmap Generation
```python
def generate_research_roadmap(analysis_results) -> dict:
    """Timeline of key developments + future milestones"""
```

#### 4.4 Semantic Scholar / Google Scholar Integration
- Auto-fetch cited papers
- Get author profiles
- Track paper citations over time

---

## Recommended Next Step: Phase 1.1 + 1.2

### Why start here?
1. ✅ Builds on your current MVP directly
2. ✅ No external API dependencies (local Ollama handles it)
3. ✅ Dramatically improves analysis quality
4. ✅ Sets foundation for phases 2-4
5. ✅ Aligns with your PM expertise (gap analysis, roadmapping)

### What I'll build:
1. **metadata_extractor.py** - Extract paper attributes
2. **analysis_pipeline.py** - Multi-stage insight generation
3. **Integration** - Update `run()` to use enhanced analysis

### Output format:
```json
{
  "query": "Steer-by-wire safety",
  "retrieved_papers": [...],
  "summary": {
    "key_findings": [...],
    "research_trends": [...],
    "research_gaps": [...],
    "future_directions": [...]
  },
  "papers_ranked": [
    {
      "title": "...",
      "summary": "...",
      "novelty_score": 0.8,
      "relevance": 0.95
    }
  ]
}
```

---

## Questions for You:

1. **Data source**: Do you have a set of PDFs ready, or should I include ArXiv/Google Scholar fetch?
2. **LLM preference**: Keeping Ollama for gap/future analysis, or open to other options?
3. **Report format**: Want Markdown, PDF, or HTML report generation?
4. **Scale**: Targeting 50 papers? 1000s?

**Ready to start Phase 1.1 (Metadata Extraction)?**
