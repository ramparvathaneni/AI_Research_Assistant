@echo off
REM Quick Start Script for Windows - AI Research Assistant

echo ========================================
echo 🚀 AI Research Assistant - Quick Start (Windows)
echo ========================================
echo.

REM Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python not found. Please install Python 3.8+
    pause
    exit /b 1
)

for /f "tokens=*" %%i in ('python --version') do set PYTHON_VERSION=%%i
echo ✅ Python found: %PYTHON_VERSION%
echo.

REM Create directories
echo 📁 Creating project structure...
if not exist "papers" mkdir papers
if not exist "outputs" mkdir outputs
if not exist "templates" mkdir templates

REM Check if requirements are installed
echo 📦 Checking dependencies...
python -c "import flask" >nul 2>&1
if %errorlevel% neq 0 (
    echo    Installing requirements...
    pip install -r requirements.txt
) else (
    echo    ✅ Dependencies already installed
)

echo.

REM Check Ollama
echo 🤖 Checking Ollama...
curl -s http://localhost:11434/api/tags >nul 2>&1
if %errorlevel% equ 0 (
    echo    ✅ Ollama is running
) else (
    echo    ⚠️  Ollama not detected
    echo    Please start Ollama in another terminal or command prompt:
    echo    $ ollama serve
    echo.
)

REM Check if HTML exists
if not exist "templates\index.html" (
    echo    ⚠️  templates\index.html not found
    echo    Please make sure index.html is in templates\ folder
)

echo.
echo ========================================
echo ✨ Starting AI Research Assistant
echo ========================================
echo.
echo 🌐 Server will start at: http://localhost:5000
echo.
echo 📚 PDF Directory: %cd%\papers
echo 📤 Output Directory: %cd%\outputs
echo.
echo Press Ctrl+C to stop the server
echo.

REM Start server
python server.py

pause
