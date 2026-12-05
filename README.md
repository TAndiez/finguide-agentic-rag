# FinGuide: Vietnamese Financial Agentic RAG Assistant

An end-to-end **Agentic RAG** assistant designed for Vietnamese financial document Q&A and financial calculations, built with **LangGraph**, **Hugging Face (`BAAI/bge-m3`)**, **FAISS**, and **Gemini 2.5 Flash**.

## Architecture
- **Ingestion & Chunking (`src/ingest.py`)**: Parses PDF documents, applies recursive text splitting, encodes chunks using multilingual `BAAI/bge-m3` embeddings, and stores vectors in a local **FAISS** index.
- **Agentic Workflow (`src/agent.py`)**: Stateful **LangGraph** agent with tool-calling capabilities (`search_financial_docs`, `calculate_compound_interest`) to ground responses in retrieved context and prevent hallucinations.
- **UI (`app.py`)**: Interactive chat interface built with **Streamlit**.

## Quickstart
1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt