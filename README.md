# Finnie — Multi-Agent Personal Finance App

Features:
- LangGraph orchestration with 4 agents (Chat, Portfolio, Trends, Data)
- RAG over local docs via Chroma (OpenAI or MiniLM embeddings)
- Real-time-ish quotes via yfinance
- Streamlit multi-tab UI (Chat, Portfolio Insights, Market Trends)

## Prerequisites
- Python 3.10+

## Setup (with Postgres)

```bash
cd /home/avi/workspace/agentic_ai/finnie
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -U pip
pip install -e backend/.[dev]
cp backend/.env.example backend/.env || true

# Start a local Postgres (Docker) and create DATABASE_URL
docker run -d --name finnie-pg -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=finnie -p 5432:5432 postgres:16
export DATABASE_URL="postgresql+asyncpg://postgres:postgres@localhost:5432/finnie"
```

Set your OpenAI key (optional, enables LLM + OpenAI embeddings):
```bash
export OPENAI_API_KEY=YOUR_KEY
```

## Run Backend (uses Postgres via DATABASE_URL)
```bash
uvicorn backend.app.main:app --reload --port 8000
```

## Run Streamlit UI
```bash
streamlit run streamlit_app/app.py --server.port 8501
```

## RAG
Ingest sample docs:
```bash
python -c "from backend.app.rag.index import ingest_folder; print('ingested', ingest_folder())"
```

Upload directly via API (text/markdown/PDF):
```bash
curl -X POST "http://localhost:8000/api/rag/upload" \
	-H "Accept: application/json" \
	-F "files=@backend/data/docs/sample.md"
```

Notes:
- Without OPENAI_API_KEY, RAG falls back to MiniLM (will download on first use). Chat/agents will require an API key to generate responses.
 - The backend auto-creates the `portfolio_positions` table on startup when `DATABASE_URL` is set to Postgres.
