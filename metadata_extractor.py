"""
AI Research Assistant - Metadata Extractor
Extracts: title, authors, year, abstract, keywords, citations count
Uses: regex patterns + heuristics (no external APIs for local-first approach)
"""

import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import json


@dataclass
class PaperMetadata:
    """Standard metadata structure for academic papers."""
    title: Optional[str] = None
    authors: List[str] = None  # First names or initials + last names
    year: Optional[int] = None
    abstract: Optional[str] = None
    keywords: List[str] = None
    paper_type: Optional[str] = None  # empirical, survey, position, tutorial, review
    venue: Optional[str] = None  # Conference, journal name
    citation_count: int = 0
    doi: Optional[str] = None
    
    def __post_init__(self):
        if self.authors is None:
            self.authors = []
        if self.keywords is None:
            self.keywords = []


class MetadataExtractor:
    """Extract structured metadata from academic paper text."""
    
    # Common paper type keywords
    PAPER_TYPE_PATTERNS = {
        'survey': r'\b(survey|review|overview|systematic review)\b',
        'empirical': r'\b(experimental|empirical study|case study|evaluation)\b',
        'position': r'\b(position paper|perspective|opinion|vision)\b',
        'tutorial': r'\b(tutorial|guide|how-to|introduction|primer)\b',
        'review': r'\b(literature review|narrative review)\b'
    }
    
    # Common academic venues
    VENUE_PATTERNS = {
        'arxiv': r'arxiv\.org',
        'ieee': r'(IEEE|IEEE Transactions)',
        'acm': r'(ACM|SIGKDD|SIGMOD)',
        'nlp': r'(ACL|EMNLP|NAACL)',
        'cv': r'(CVPR|ICCV|ECCV)',
        'ml': r'(NeurIPS|ICML|ICLR)',
        'nature': r'Nature',
        'science': r'Science',
    }
    
    @staticmethod
    def extract_title(text: str) -> Optional[str]:
        """Extract paper title (usually first line or in first 500 chars)."""
        lines = text.strip().split('\n')
        
        # Try first non-empty line
        for line in lines[:10]:
            line = line.strip()
            if len(line) > 10 and len(line) < 300 and not line.startswith('http'):
                # Filter out common headers
                if not any(x in line.lower() for x in ['abstract', 'introduction', 'copyright']):
                    return line
        
        return None
    
    @staticmethod
    def extract_year(text: str) -> Optional[int]:
        """Extract publication year (look for 4-digit years between 1900-2100)."""
        # Common patterns: "2024", "(2024)", "2024.", "Published 2024"
        matches = re.findall(r'\b(19\d{2}|20\d{2})\b', text[:3000])  # Search first 3000 chars
        
        if matches:
            # Return most recent year found (likely publication year, not cited year)
            years = [int(y) for y in matches if 1900 <= int(y) <= 2100]
            if years:
                return max(years)
        
        return None
    
    @staticmethod
    def extract_authors(text: str) -> List[str]:
        """Extract author names (pattern: "Firstname Lastname" or "F. Lastname")."""
        authors = []
        
        # Common author line patterns in academic papers
        # Look for: "By Authors: ...", "Author(s):", etc in first 1000 chars
        author_section = text[:1500]
        
        # Pattern 1: "Authors: Name1, Name2, Name3"
        match = re.search(r'(?:Authors?|By)[\s:]*([^.\n]+?)(?:\n|Abstract|Introduction)', author_section, re.IGNORECASE)
        if match:
            author_str = match.group(1)
            # Split by comma or "and"
            author_list = re.split(r',\s+|\s+and\s+', author_str)
            authors = [a.strip() for a in author_list if a.strip() and len(a.strip()) < 100]
        
        # Pattern 2: Look for initials + lastname patterns (e.g., "J. Smith", "John Smith")
        if not authors:
            # Match patterns like "F. Lastname" or "First Last"
            pattern = r'\b([A-Z]\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b'
            matches = re.findall(pattern, author_section)
            authors = list(set(matches))[:10]  # Deduplicate, limit to 10
        
        return authors[:5]  # Return first 5 unique authors
    
    @staticmethod
    def extract_abstract(text: str) -> Optional[str]:
        """Extract abstract section."""
        # Look for "Abstract" heading followed by text
        match = re.search(
            r'(?:^|\n)\s*(?:ABSTRACT|Abstract)\s*[\n\-:]*\s*(.+?)(?:\n\s*(?:1\.|Introduction|INTRODUCTION)|$)',
            text,
            re.IGNORECASE | re.DOTALL
        )
        
        if match:
            abstract = match.group(1).strip()
            # Clean up and limit length
            abstract = ' '.join(abstract.split())  # Remove extra whitespace
            return abstract[:1000] if len(abstract) > 1000 else abstract
        
        return None
    
    @staticmethod
    def extract_keywords(text: str) -> List[str]:
        """Extract keywords (from keywords section or TF-IDF of abstract)."""
        keywords = []
        
        # Pattern 1: Look for explicit "Keywords:" section
        match = re.search(
            r'(?:KEYWORDS|Keywords|Index Terms)[\s:]*(.+?)(?:\n|Abstract|Introduction)',
            text,
            re.IGNORECASE | re.DOTALL
        )
        
        if match:
            kw_str = match.group(1)
            # Split by comma, semicolon, or newline
            kw_list = re.split(r'[,;]\s*|\n', kw_str)
            keywords = [kw.strip().lower() for kw in kw_list if kw.strip() and len(kw.strip()) < 50]
        
        # Pattern 2: Extract from title + abstract (top 1-2 word phrases)
        if not keywords or len(keywords) < 3:
            title_abstract = text[:2000]
            # Extract 2-3 word phrases with capital letters
            phrases = re.findall(r'\b(?:[A-Z][a-z]+\s+){1,2}[A-Z][a-z]+\b', title_abstract)
            keywords.extend([p.lower() for p in phrases if p.lower() not in keywords])
        
        return list(set(keywords))[:10]  # Deduplicate, limit to 10
    
    @staticmethod
    def identify_paper_type(text: str) -> Optional[str]:
        """Identify paper type based on content keywords."""
        text_lower = text[:2000].lower()  # Check first 2000 chars
        
        scores = {}
        for ptype, pattern in MetadataExtractor.PAPER_TYPE_PATTERNS.items():
            matches = len(re.findall(pattern, text_lower, re.IGNORECASE))
            if matches > 0:
                scores[ptype] = matches
        
        if scores:
            return max(scores, key=scores.get)
        
        return None
    
    @staticmethod
    def extract_venue(text: str) -> Optional[str]:
        """Identify publication venue (conference, journal, etc.)."""
        text_snippet = text[:2000]  # Check first 2000 chars
        
        for venue, pattern in MetadataExtractor.VENUE_PATTERNS.items():
            if re.search(pattern, text_snippet, re.IGNORECASE):
                return venue
        
        return None
    
    @staticmethod
    def extract_doi(text: str) -> Optional[str]:
        """Extract DOI if present."""
        match = re.search(r'(?:DOI|doi)[\s:]*([a-zA-Z0-9./\-()]+)', text[:2000])
        if match:
            return match.group(1).strip()
        return None
    
    @staticmethod
    def count_citations_in_text(text: str) -> int:
        """Count approximate number of citations in reference section."""
        # Find references section
        match = re.search(
            r'(?:^|\n)\s*(?:REFERENCES|References|Bibliography)\s*[\n\-:]*(.+)$',
            text,
            re.IGNORECASE | re.DOTALL
        )
        
        if match:
            ref_section = match.group(1)
            # Count lines that look like citations (start with [1], [2] or similar)
            citations = len(re.findall(r'\n\s*\[?\d+\]?\s*\w+', ref_section))
            return citations
        
        return 0
    
    @classmethod
    def extract_all(cls, text: str) -> PaperMetadata:
        """Extract all metadata from paper text."""
        return PaperMetadata(
            title=cls.extract_title(text),
            authors=cls.extract_authors(text),
            year=cls.extract_year(text),
            abstract=cls.extract_abstract(text),
            keywords=cls.extract_keywords(text),
            paper_type=cls.identify_paper_type(text),
            venue=cls.extract_venue(text),
            citation_count=cls.count_citations_in_text(text),
            doi=cls.extract_doi(text)
        )


def batch_extract_metadata(docs: List[Dict]) -> List[Dict]:
    """
    Extract metadata for a list of ingested documents.
    
    Args:
        docs: List of dicts with 'id', 'path', 'title', 'text' (from ingest_pdfs)
    
    Returns:
        Updated docs with added 'metadata' field containing PaperMetadata
    """
    extractor = MetadataExtractor()
    
    for doc in docs:
        try:
            metadata = extractor.extract_all(doc['text'])
            doc['metadata'] = asdict(metadata)
        except Exception as e:
            print(f"Error extracting metadata from {doc.get('path', 'unknown')}: {e}")
            doc['metadata'] = asdict(PaperMetadata())
    
    return docs


# Example usage
if __name__ == '__main__':
    sample_text = """
    Deep Learning for Autonomous Driving: A Survey
    
    By John Smith, Jane Doe, and Robert Johnson
    
    Published in 2023
    
    Abstract
    This paper surveys recent advances in deep learning for autonomous driving systems.
    We review convolutional neural networks for perception, recurrent networks for prediction,
    and reinforcement learning for decision making. Our taxonomy covers over 150 papers
    published between 2015 and 2023, identifying key challenges and future directions.
    
    Keywords: autonomous driving, deep learning, perception, neural networks, safety
    
    ... (rest of paper)
    
    References
    [1] LeCun et al. (2015). Deep Learning. Nature, 521(7553), 436-444.
    [2] Krizhevsky et al. (2012). ImageNet Classification...
    [3] Goodfellow et al. (2016). Generative Adversarial Networks...
    """
    
    metadata = MetadataExtractor.extract_all(sample_text)
    print(json.dumps(asdict(metadata), indent=2))
