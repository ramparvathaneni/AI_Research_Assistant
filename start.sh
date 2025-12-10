#!/bin/bash
# Quick Start Script for AI Research Assistant

echo "🚀 AI Research Assistant - Quick Start"
echo "======================================"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 not found. Please install Python 3.8+"
    exit 1
fi

echo "✅ Python found: $(python3 --version)"
echo ""

# Create directories
echo "📁 Creating project structure..."
mkdir -p papers
mkdir -p outputs
mkdir -p templates

# Check if pip packages are installed
echo "📦 Checking dependencies..."
python3 -c "import flask" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "   Installing requirements..."
    pip install -r requirements.txt
else
    echo "   ✅ Dependencies already installed"
fi

echo ""

# Check Ollama
echo "🤖 Checking Ollama..."
if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "   ✅ Ollama is running"
else
    echo "   ⚠️  Ollama not detected"
    echo "   Please start Ollama in another terminal:"
    echo "   $ ollama serve"
    echo ""
fi

# Check if HTML file exists
if [ ! -f "templates/index.html" ]; then
    echo "   ⚠️  templates/index.html not found"
    echo "   Please make sure index.html is in templates/ folder"
fi

echo ""
echo "======================================"
echo "✨ Starting AI Research Assistant"
echo "======================================"
echo ""
echo "🌐 Server will start at: http://localhost:5000"
echo ""
echo "📚 PDF Directory: $(pwd)/papers"
echo "📤 Output Directory: $(pwd)/outputs"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Start server
python3 server.py
