# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Technician AI is a RAG (Retrieval-Augmented Generation) chatbot built for Hero Motocorp workshop technicians. It answers technical queries about Hero motorcycles using a Python FastAPI backend with a pre-built React frontend served as static files.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run the server (development with auto-reload)
uvicorn main:app --reload

# Run the server (production-style)
python main.py
```

There is no test suite, linter configuration, or build step. The React frontend in `frontend_dist/` is pre-built and served statically by FastAPI.

## Architecture

**Data flow:** User query → rephrase (GPT-4o-mini) → embed (text-embedding-3-large, 3072 dims) → Azure Cognitive Search (semantic + vector + reranker) → GPT-4o streaming response via SSE

### Backend Structure (`app/`)

- **`core/`** — Azure service clients and integrations:
  - `azure_clients.py` — Initializes Azure OpenAI client; maps vehicle models to their Azure Search index names via `get_search_client(vehicle)`
  - `azure_search.py` — Async semantic search combining text, vector, and semantic reranking (filters: reranker_score > 1.7)
  - `embeddings.py` — Generates 3072-dim vectors via `text-embedding-3-large`
  - `azure_cosmos.py` — Conversation history and message ratings storage (DB: "Technician AI")
  - `azure_blob.py` — Generates document URLs from Azure Blob Storage, maps vehicles to containers/prefixes

- **`services/`** — Business logic:
  - `bot_response.py` — Core RAG orchestration: query rephrasing, translation, context sufficiency checks, cross-reference resolution, LLM response streaming
  - `prompts.py` — All LLM prompt templates (rephrase, reply, translation, follow-up questions, cross-references)
  - `stream_handler.py` — SSE streaming with `data: ` prefix format
  - `backend_questions.py` — Predefined starter questions per vehicle model

- **`routes/`** — API endpoints:
  - `chat.py` — `POST /api/chat` (streaming), `GET /api/get_speech_token`
  - `backend.py` — RESTful API under `/api/v1/` (conversations CRUD, feedback, ratings, suggestions, supported models/languages)
  - `health.py` — `GET /health`
  - `frontend.py` — Serves `frontend_dist/index.html` at `/`

- **`models/`** — Pydantic request/response models with `sanitize_input()` for input filtering

### Key Design Decisions

- Each vehicle model (XTREME 125R, XOOM XTEC 125, XPULSE 210, XTREME 250) has its own Azure Search index and Blob Storage container/prefix
- Multi-language support (English, Hindi, Tamil, Telugu) via prompt-based translation using GPT-4o-mini
- Rate limiting is IP-based and in-memory (50 requests/60 seconds)
- Security middleware in `main.py` adds CSP (with nonce), HSTS, X-Frame-Options, and other headers
- CORS is configured to allow all origins
- Conversations are stored in Azure Cosmos DB; no local database

### Environment

All Azure credentials are loaded from `.env` via python-dotenv. Required services: Azure OpenAI, Azure Cognitive Search, Azure Cosmos DB, Azure Blob Storage, Azure Speech.
