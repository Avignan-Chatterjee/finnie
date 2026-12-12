# Finnie Backend

FastAPI backend with LangGraph multi-agent orchestration, RAG (Chroma/OpenAI), and realtime market data.

## Quickstart

1. Create env and start Postgres
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -U pip
pip install -e .[dev]
cp .env.example .env

# Start a local Postgres (Docker)
docker run -d --name finnie-pg -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=finnie -p 5432:5432 postgres:16
export DATABASE_URL="postgresql+asyncpg://postgres:postgres@localhost:5432/finnie"
```

2. Optional: Ingest sample docs for RAG
```bash
curl -X POST http://localhost:8000/api/rag/ingest
```

3. Run API (uses Postgres via DATABASE_URL)
```bash
uvicorn backend.app.main:app --reload --port 8000
```

### Endpoints
- GET /health
- POST /api/auth/register
- POST /api/auth/login
- POST /api/chat/stream  (SSE)
- POST /api/portfolio/analyze
- GET /api/portfolio (auth)
- POST /api/portfolio/upsert (auth)
- DELETE /api/portfolio/{symbol} (auth)
- GET /api/market/trends
- POST /api/rag/ingest
- POST /api/rag/ask
- POST /api/rag/upload

Use `/api/chat/stream` with `{ "use_rag": true }` to route through the RAG agent for document-grounded questions.

### RAG Upload
- Upload text/markdown/PDF files directly (ingests immediately):
```bash
curl -X POST "http://localhost:8000/api/rag/upload" \
	-H "Accept: application/json" \
	-F "files=@backend/data/docs/sample.md" \
	-F "files=@/path/to/another.txt" \
	-F "files=@/path/to/guide.pdf"
```
- Persist uploaded files to `backend/data/docs/uploads/` and index:
```bash
curl -X POST "http://localhost:8000/api/rag/upload?persist=true" \
	-H "Accept: application/json" \
	-F "files=@/path/to/notes.md" \
	-F "files=@/path/to/policy.pdf"
```

Notes:
- PDF extraction uses `pypdf` text extraction (not OCR). Scanned/image-only PDFs will yield little/no text. If you need OCR, I can add optional Tesseract support.
- For some PDFs (CFF Type1 fonts), install `fonttools` to improve text extraction and avoid parser errors:
	```bash
	./\.vend/bin/python -m pip install fonttools
	```

Set OPENAI_API_KEY to enable LLM and OpenAI embeddings; otherwise RAG falls back to a local MiniLM model on first use.

### Database
- Configure `DATABASE_URL` for Postgres (recommended):
	- Example: `postgresql+asyncpg://postgres:postgres@localhost:5432/finnie`
- On startup the backend auto-creates the `portfolio_positions` table when using Postgres.
- Upsert positions example:
```bash
curl -X POST http://localhost:8000/api/portfolio/upsert \
	-H 'Content-Type: application/json' \
	-d '{"positions":[{"symbol":"AAPL","qty":10,"cost_basis":165.2}]}'
```
Retrieve:
```bash
curl -H 'Authorization: Bearer <TOKEN>' http://localhost:8000/api/portfolio
```

### Running tests
```bash
pytest -q backend/tests
```

### Auth
- Register (returns JWT):
```bash
curl -s -X POST http://localhost:8000/api/auth/register \
	-H 'Content-Type: application/json' \
	-d '{"email":"you@example.com","password":"secret"}'
```
- Login (returns JWT):
```bash
curl -s -X POST http://localhost:8000/api/auth/login \
	-H 'Content-Type: application/json' \
	-d '{"email":"you@example.com","password":"secret"}'
```
- Use the token for portfolio routes:
```bash
curl -H 'Authorization: Bearer <TOKEN>' http://localhost:8000/api/portfolio
```
