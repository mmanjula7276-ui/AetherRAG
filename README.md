# AetherRAG • Web-Enhanced RAG Intelligence System

A modular, locally runnable Web-Enhanced Retrieval-Augmented Generation (RAG) assistant built with **Python**, **Streamlit**, **FAISS**, **Sentence Transformers**, **PyMuPDF**, **Tavily Search**, **BeautifulSoup/Playwright**, and **Ollama**.

## Features

- **PDF Document RAG**: Upload multi-page or scanned PDFs (PyMuPDF + Tesseract OCR fallback), chunk along paragraph/sentence boundaries, embed locally with `all-MiniLM-L6-v2`, and store persistently in FAISS + SQLite with filename and page-number citations.
- **Intelligent Query Routing**: Automatically routes queries between Document RAG, Live Web Search (Tavily), Direct Website Extraction, and Hybrid PDF + Web synthesis.
- **SSRF-Safe Website Extraction**: Extracts clean article text from pasted URLs with private/localhost IP blocking, redirect validation, `robots.txt` checks, and Playwright fallback for JS-rendered pages.
- **Independent Image Retrieval**: Finds, ranks, and verifies a single relevant attributed image per query without AI image generation or random stock fallbacks.
- **Local LLM Inference via Ollama**: Configurable model and base URL with streaming responses and conversation history persistence.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set your `TAVILY_API_KEY` and Ollama settings (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`).

Ensure Ollama is running locally with your chosen model pulled:

```powershell
ollama pull llama3.2
```

## Run

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
