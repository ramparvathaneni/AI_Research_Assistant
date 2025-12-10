#!/usr/bin/env python3
"""
AI Research Assistant - Web UI Server with Conversation Context
Provides REST API for the deep analysis pipeline with chat memory
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
import json
from pathlib import Path
from typing import Dict, List
import threading
import uuid
from datetime import datetime
import re

# Import the analysis pipeline
import sys

sys.path.insert(0, os.path.dirname(__file__))

from implementation_v2 import (
    OllamaClient, QueryIntentParser, extract_text,
    chunk_text, MapReduceSummarizer, search_and_synthesize
)

app = Flask(__name__)
CORS(app)

# Configuration
PDF_DIR = os.getenv('PDF_DIR', './papers')
OUTPUT_DIR = os.getenv('OUTPUT_DIR', './outputs')
OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://localhost:11434')
OLLAMA_MODEL = os.getenv('OLLAMA_MODEL', 'llama3.2')

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Session storage (in-memory, for production use database)
SESSIONS = {}


class AnalysisSession:
    """Represents a user chat session with context awareness."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.created_at = datetime.now()
        self.messages = []  # Chat history
        self.current_analysis = None
        self.status = "idle"  # idle, processing, complete, error
        self.last_query = None
        self.last_analysis_result = None  # Store last full result

    def add_message(self, role: str, content: str):
        """Add message to chat history."""
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })

    def get_context(self) -> str:
        """Get conversation context for follow-up queries."""
        context_messages = []
        for msg in self.messages[-4:]:  # Last 4 messages (2 pairs)
            role = msg['role'].upper()
            content = msg['content'][:1000]  # Limit to 1000 chars per message
            context_messages.append(f"{role}: {content}")
        return "\n".join(context_messages)

    def to_dict(self) -> Dict:
        """Serialize session to dict."""
        return {
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "messages": self.messages,
            "status": self.status,
            "message_count": len(self.messages)
        }


# ============================================================================
# API ROUTES
# ============================================================================

@app.route('/')
def index():
    """Serve the main UI."""
    return render_template('index.html')


@app.route('/api/session/create', methods=['POST'])
def create_session():
    """Create a new chat session."""
    session_id = str(uuid.uuid4())[:8]
    session = AnalysisSession(session_id)
    SESSIONS[session_id] = session

    return jsonify({
        "success": True,
        "session_id": session_id,
        "message": f"Session created: {session_id}"
    })


@app.route('/api/session/<session_id>', methods=['GET'])
def get_session(session_id):
    """Get session details."""
    if session_id not in SESSIONS:
        return jsonify({"error": "Session not found"}), 404

    session = SESSIONS[session_id]
    return jsonify(session.to_dict())


@app.route('/api/query', methods=['POST'])
def submit_query():
    """Submit a query and get analysis with conversation context."""
    data = request.json
    session_id = data.get('session_id')
    query = data.get('query', '').strip()

    if not session_id or session_id not in SESSIONS:
        return jsonify({"error": "Invalid session"}), 400

    if not query:
        return jsonify({"error": "Query cannot be empty"}), 400

    session = SESSIONS[session_id]

    # Add user message to chat
    session.add_message("user", query)
    session.status = "processing"

    try:
        # Check if this is a follow-up query (continuation of previous analysis)
        is_followup = is_follow_up_query(query, session)

        if is_followup and session.last_analysis_result:
            # FOLLOW-UP MODE: Continue previous analysis
            print(f"\n💬 FOLLOW-UP Query Detected!")
            print(f"   Continuing from previous analysis...")

            analysis_result = handle_follow_up(
                query,
                session.last_analysis_result,
                session.get_context()
            )
        else:
            # NEW QUERY MODE: Full analysis
            print(f"\n🆕 NEW Query Detected!")
            print(f"   Running full analysis...")

            analysis_result = run_analysis(query)
            session.last_query = query
            session.last_analysis_result = analysis_result

        # Add assistant response to chat (FULL REPORT)
        session.add_message("assistant", analysis_result['full_report'])
        session.current_analysis = analysis_result
        session.status = "complete"

        return jsonify({
            "success": True,
            "session_id": session_id,
            "response": analysis_result['full_report'],
            "analysis_type": analysis_result.get('analysis_type', 'Continuation'),
            "documents": analysis_result.get('documents', []),
            "full_report": analysis_result['full_report'],
            "is_followup": is_followup
        })

    except Exception as e:
        error_msg = f"Error: {str(e)}"
        session.add_message("assistant", error_msg)
        session.status = "error"
        return jsonify({"error": str(e)}), 500


@app.route('/api/papers', methods=['GET'])
def list_papers():
    """List available PDF papers."""
    try:
        files = sorted([f for f in os.listdir(PDF_DIR) if f.endswith('.pdf')])
        return jsonify({
            "success": True,
            "papers": files,
            "count": len(files)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/status', methods=['GET'])
def check_status():
    """Check system status (Ollama, PDF dir, etc.)."""
    ollama = OllamaClient(OLLAMA_URL, OLLAMA_MODEL)

    return jsonify({
        "success": True,
        "ollama_online": ollama.is_available,
        "ollama_url": OLLAMA_URL,
        "ollama_model": OLLAMA_MODEL,
        "pdf_dir_exists": os.path.exists(PDF_DIR),
        "papers_count": len([f for f in os.listdir(PDF_DIR) if f.endswith('.pdf')]) if os.path.exists(PDF_DIR) else 0,
        "active_sessions": len(SESSIONS)
    })


@app.route('/api/chat-history/<session_id>', methods=['GET'])
def get_chat_history(session_id):
    """Get full chat history for session."""
    if session_id not in SESSIONS:
        return jsonify({"error": "Session not found"}), 404

    session = SESSIONS[session_id]
    return jsonify({
        "session_id": session_id,
        "messages": session.messages,
        "total": len(session.messages)
    })


@app.route('/api/clear-session/<session_id>', methods=['POST'])
def clear_session(session_id):
    """Clear a session."""
    if session_id not in SESSIONS:
        return jsonify({"error": "Session not found"}), 404

    del SESSIONS[session_id]
    return jsonify({"success": True, "message": f"Session {session_id} cleared"})


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def is_follow_up_query(query: str, session: AnalysisSession) -> bool:
    """Detect if query is a follow-up to the previous analysis."""
    if not session.last_analysis_result:
        return False

    query_lower = query.lower()

    # Keywords indicating continuation
    continuation_keywords = [
        'finish', 'complete', 'more', 'continue', 'next',
        'additional', 'also tell', 'explain', 'elaborate',
        'add', 'include', 'what else', 'anything else',
        'furthermore', 'moreover', 'besides', 'in addition',
        'expand', 'detail', 'deeper', 'further analysis',
        'more details', 'please provide', 'can you', 'could you'
    ]

    # Check if query contains continuation keywords
    for keyword in continuation_keywords:
        if keyword in query_lower:
            return True

    # If query is short and previous message was a long analysis, likely follow-up
    if len(query.split()) < 10 and session.messages:
        last_assistant_msg = None
        for msg in reversed(session.messages):
            if msg['role'] == 'assistant':
                last_assistant_msg = msg
                break

        if last_assistant_msg and len(last_assistant_msg['content']) > 500:
            return True

    return False


def handle_follow_up(query: str, previous_result: Dict, context: str) -> Dict:
    """Handle follow-up queries without re-analyzing from scratch."""
    ollama = OllamaClient(OLLAMA_URL, OLLAMA_MODEL)

    print(f"\n📝 Processing follow-up query...")

    # Use previous analysis as context
    previous_report = previous_result['full_report']
    documents = previous_result.get('documents', [])

    if ollama.is_available:
        # Craft prompt that references the previous analysis
        prompt = f"""
You previously provided this analysis:

{previous_report[:3000]}...

The user is now asking: "{query}"

Please:
1. Acknowledge the previous analysis
2. Continue from where it left off
3. Address the user's new request
4. Provide additional details if needed
5. Maintain consistency with the previous analysis

Follow-up Response:
"""

        # Use chat with conversation history
        continuation = ollama.chat([{"role": "user", "content": prompt}])

        return {
            "summary": continuation,
            "full_report": continuation,
            "analysis_type": "Continuation",
            "documents": documents,
            "is_continuation": True
        }
    else:
        return {
            "summary": "Unable to continue: Ollama is offline",
            "full_report": "Unable to continue: Ollama is offline",
            "analysis_type": "Error",
            "documents": documents,
            "is_continuation": False
        }


def run_analysis(query: str) -> Dict:
    """Run the full analysis pipeline."""
    ollama = OllamaClient(OLLAMA_URL, OLLAMA_MODEL)
    parser = QueryIntentParser(ollama)

    # Get papers
    papers = parser.get_available_papers(PDF_DIR)
    if not papers:
        raise ValueError(f"No PDF files found in {PDF_DIR}")

    # Parse intent
    intent = parser.parse(query, papers)

    # Select papers
    selected_papers = papers
    if intent['targets']:
        selected_papers = [p for p in papers if p['filename'] in intent['targets']]

    # Extract text
    all_text = {}
    for paper in selected_papers:
        text = extract_text(paper['path'])
        if text:
            all_text[paper['filename']] = text

    if not all_text:
        raise ValueError("No text extracted from PDFs")

    # Run appropriate analysis
    if intent['query_type'] == 'BROAD':
        # Map-Reduce summarization
        summarizer = MapReduceSummarizer(ollama)

        if len(all_text) == 1:
            document_name = list(all_text.keys())[0]
            text = all_text[document_name]
            full_report = summarizer.summarize_document(text, document_name, query)
        else:
            # Multiple documents
            doc_summaries = {}
            for document_name, text in all_text.items():
                doc_summary = summarizer.summarize_document(text, document_name, query)
                doc_summaries[document_name] = doc_summary

            combined = "\n\n---\n\n".join([
                f"## {name}\n{summary}"
                for name, summary in doc_summaries.items()
            ])

            prompt = f"""
            Compare and synthesize the following document analyses:
            {combined}

            Create a comprehensive cross-document summary.
            """

            if ollama.is_available:
                full_report = ollama.chat([{"role": "user", "content": prompt}])
            else:
                full_report = combined

        analysis_type = "Deep Analysis (Map-Reduce)"
    else:
        # RAG search
        corpus = []
        for doc_name, text in all_text.items():
            chunks = chunk_text(text, chunk_size=1000)
            for chunk in chunks:
                corpus.append({"source": doc_name, "text": chunk})

        full_report = search_and_synthesize(corpus, query, ollama, top_k=15)
        analysis_type = "Specific Search (RAG)"

    # NO TRUNCATION - Return full report
    return {
        "summary": full_report,
        "full_report": full_report,
        "analysis_type": analysis_type,
        "documents": list(all_text.keys()),
        "query_type": intent['query_type']
    }


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print(f"""
    ╔════════════════════════════════════════════════════════════╗
    ║     AI Research Assistant - Web UI Server                  ║
    ║                                                            ║
    ║  📚 PDF Directory: {PDF_DIR:<30}                           ║
    ║  🤖 Ollama: {OLLAMA_URL:<35}                               ║
    ║  🌐 Server: http://localhost:5000                          ║
    ║                                                            ║
    ║  Access the UI at: http://localhost:5000                   ║
    ║  💬 Conversation-aware follow-up queries enabled!          ║
    ║                                                            ║
    ╚════════════════════════════════════════════════════════════╝
    """)

    app.run(debug=True, host='0.0.0.0', port=5000)
