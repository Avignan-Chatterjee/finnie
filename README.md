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

# Finnie — Architecture Guide

Finnie is a personal-finance application with a Streamlit UI and a FastAPI backend. It combines live market data, an authenticated portfolio store, LangGraph-based agent routing, OpenAI-generated analysis, and a local RAG knowledge base.

The architecture is split into three main execution paths:

1. **Interactive market/portfolio chat** — streamed through LangGraph and Server-Sent Events (SSE).
2. **Direct market, portfolio, trends, and RAG APIs** — synchronous FastAPI endpoints that call the appropriate agents or data services.
3. **Document retrieval** — document ingestion, chunking, embedding, vector search, and context-grounded answering.

> Finnie provides analysis and calculations, not financial advice.

## Table of Contents

- [High-Level Architecture](#high-level-architecture)
- [Runtime Components](#runtime-components)
- [LangGraph Agent Architecture](#langgraph-agent-architecture)
- [Request Flows](#request-flows)
- [Data and Persistence](#data-and-persistence)
- [Authentication and Authorization](#authentication-and-authorization)
- [RAG Architecture](#rag-architecture)
- [Market Data Architecture](#market-data-architecture)
- [API Surface](#api-surface)
- [Configuration](#configuration)
- [Project Layout](#project-layout)
- [Local Development](#local-development)
- [Testing](#testing)
- [Operational and Architectural Notes](#operational-and-architectural-notes)

## High-Level Architecture

```mermaid
flowchart LR
    U[User] --> S[Streamlit UI]

    subgraph Presentation[Presentation Layer]
        S
    end

    subgraph Backend[FastAPI Backend]
        API[API Routes / SSE]
        AUTH[JWT Authentication]
        GRAPH[LangGraph Workflow]
        AGENTS[Agent Modules]
        MARKET[Market Data Adapter]
        RAG[RAG Index and Query]
    end

    subgraph Stores[Data and External Services]
        DB[(SQLAlchemy Database)]
        CHROMA[(Chroma Vector Store)]
        YF[yfinance]
        OAI[OpenAI API]
        MINI[MiniLM Embeddings]
    end

    S -->|HTTP / SSE| API
    API --> AUTH
    API --> GRAPH
    API --> MARKET
    API --> RAG

    GRAPH --> AGENTS
    AGENTS --> OAI
    AGENTS --> MARKET
    AGENTS --> RAG

    MARKET --> YF
    RAG --> CHROMA
    RAG --> OAI
    RAG --> MINI
    AUTH --> DB
    API --> DB
```

### System boundaries

| Boundary | Responsibility |
|---|---|
| Streamlit UI | Authentication, chat/session state, editable portfolio, charts, and API calls |
| FastAPI | HTTP API validation, authentication dependencies, route orchestration, and SSE delivery |
| LangGraph | Shared request state and routing between data, portfolio, trends, RAG, and chat nodes |
| Agent modules | Prompt construction and calls to OpenAI for domain-specific analysis |
| SQLAlchemy | Persist users and per-user portfolio positions |
| Chroma | Persist embedded document chunks and metadata |
| yfinance | Fetch latest quotes and historical closing prices |
| OpenAI | Generate chat/analysis responses and, optionally, embeddings |
| Sentence Transformers | Provide local fallback embeddings when no OpenAI key is configured |

## Runtime Components

### 1. Streamlit presentation layer

The UI is implemented in `streamlit_app/app.py`. It provides:

- Login and registration forms
- Bearer-token authentication state
- A context-aware general chat tab
- Portfolio position editing and live calculations
- Portfolio chat and portfolio analysis
- Market ticker selection, period/interval controls, charts, and trend chat
- Logout and per-user Streamlit session reset

Streamlit calls FastAPI over HTTP with `httpx`. The backend base URL defaults to `http://localhost:8000` and can be changed with `FINNIE_BACKEND_URL`.

Each signed-in browser session keeps separate state for chat, portfolio, and trend threads. The backend receives a `thread_id` and prefixes it with the authenticated user ID before using it as a LangGraph thread key.

### 2. FastAPI application

The backend entry point is `backend/app/main.py`. It creates the FastAPI app, configures CORS, initializes database tables during startup, and exposes authentication, market, portfolio, RAG, chat, and health routes.

The API:

- Normalizes ticker symbols to uppercase
- Accepts optional conversation history for general chat
- Uses dependencies for protected portfolio and chat operations
- Streams LangGraph state changes over SSE for chat
- Returns JSON fallbacks when LangGraph or individual agents fail

### 3. Configuration layer

`backend/app/config.py` loads environment variables with `python-dotenv` and exposes one settings object for all modules.

Settings cover:

- OpenAI and model selection
- Allowed default tickers
- CORS origins
- RAG collection, persistence, chunking, and retrieval
- Database URL and SQL logging
- JWT secret, algorithm, and lifetime

### 4. Agent layer

Agent modules are thin domain-specific adapters around OpenAI or local services:

| Module | Responsibility |
|---|---|
| `chat_agent` | General conversational finance responses using optional hint/history context |
| `data_agent` | Convert ticker symbols into normalized live quote dictionaries |
| `trends_agent` | Summarize latest quote data and derive a concise trend response |
| `trend_chat` | Answer questions strictly from fetched historical close-price data |
| `portfolio_agent` | Analyze positions, P&L, allocation, and risk notes |
| `portfolio_chat` | Answer portfolio questions from supplied positions and live prices |
| `rag_agent` | Retrieve document chunks, generate a grounded answer, and return source metadata |

## LangGraph Agent Architecture

The workflow is compiled in `backend/app/agents/graph.py` with `StateGraph` and an in-memory `MemorySaver` checkpointer.

### Shared state

The graph uses a dictionary-like `State` containing fields such as:

- `user_input`
- `tickers`
- `portfolio`
- `latest_quotes`
- `trends`
- `portfolio_insights`
- `rag_context`
- `history_str`
- `use_rag`
- `rag_direct_answer`
- `rag_sources`
- `chat_reply`

State is accumulated as nodes execute. Individual nodes mutate the same state and expose their outputs for downstream nodes or SSE consumers.

### Graph structure

```mermaid
flowchart TD
    START((START)) --> R{Route entry}

    R -->|Tax/document keywords| RAG[RAG node]
    R -->|Portfolio present or portfolio keywords| LP[Load portfolio node]
    R -->|General request| DATA[Data node]

    RAG --> CHAT[Chat node]

    LP --> DATAP[Data node]
    DATAP --> PORT[Portfolio node]
    PORT --> CHAT

    DATA --> TRENDS[Trends node]
    TRENDS --> CHAT

    CHAT --> END((END))
```

### Agent chaining by route

The graph uses fixed chains rather than free-form agent conversations. Each node reads and updates the shared `State` dictionary, allowing downstream nodes to consume upstream results.

#### General market route

```mermaid
sequenceDiagram
    participant API as FastAPI
    participant G as LangGraph State
    participant D as Data Agent
    participant M as Market Adapter
    participant T as Trends Agent
    participant C as Chat Agent
    participant O as OpenAI

    API->>G: user_input, tickers, history, rag_context
    G->>D: tickers
    D->>M: Fetch live quotes
    M-->>D: {symbol: price/change/change_percent}
    D-->>G: latest_quotes
    G->>T: tickers + latest_quotes
    T->>O: Generate trend summary
    O-->>T: Concise trend analysis
    T-->>G: trends
    G->>C: user_input + context + history
    C->>O: Generate final chat response
    O-->>C: Answer
    C-->>G: chat_reply
    G-->>API: Streamed state values and final state
```

```text
START -> route_entry("general") -> data -> trends -> chat -> END
```

#### Portfolio route

```mermaid
sequenceDiagram
    participant API as FastAPI
    participant G as LangGraph State
    participant LP as Load Portfolio Node
    participant D as Data Agent
    participant P as Portfolio Agent
    participant C as Chat Agent
    participant DB as SQLAlchemy
    participant M as Market Adapter
    participant O as OpenAI

    API->>G: user_input + portfolio or portfolio keywords
    alt portfolio was supplied in state
        G->>LP: Normalize existing positions
    else portfolio must be loaded
        G->>LP: Request positions
        LP->>DB: list_positions(user_id)
        DB-->>LP: Per-user positions
    end
    LP-->>G: portfolio + ticker symbols
    G->>D: Portfolio ticker symbols
    D->>M: Fetch live quotes
    M-->>D: Latest quote data
    D-->>G: latest_quotes
    G->>P: positions + current prices + notes
    P->>O: P&L, allocation, and risk prompt
    O-->>P: Portfolio insights
    P-->>G: portfolio_insights
    G->>C: user_input + portfolio_insights
    C->>O: Generate final portfolio response
    O-->>C: Answer
    C-->>G: chat_reply
    G-->>API: Final state
```

```text
START -> route_entry("portfolio_path") -> load_portfolio -> data -> portfolio -> chat -> END
```

#### RAG/tax route

```mermaid
sequenceDiagram
    participant API as FastAPI
    participant G as LangGraph State
    participant R as RAG Node
    participant Q as RAG Retriever
    participant V as Chroma or Lexical Search
    participant C as Chat Agent
    participant O as OpenAI

    API->>G: user_input with tax/document intent
    G->>R: Question
    R->>Q: Retrieve(question, top_k)
    Q->>V: Semantic or lexical search
    V-->>Q: Matching chunks + source metadata
    Q-->>R: Context chunks
    R->>O: Generate context-only answer
    O-->>R: Grounded answer
    R-->>G: rag_direct_answer + rag_sources
    G->>C: Precomputed RAG answer
    C-->>G: chat_reply
    G-->>API: Final state with answer and sources
```

```text
START -> route_entry("rag") -> rag -> chat -> END
```

#### Shared-state handoff

```mermaid
flowchart LR
    I[Initial State] --> R{Entry Router}

    R -->|general| D[Data Node]
    R -->|portfolio| LP[Load Portfolio Node]
    R -->|tax or documents| RG[RAG Node]

    D -->|latest_quotes| T[Trends Node]
    LP -->|portfolio + tickers| D2[Data Node]
    D2 -->|latest_quotes| P[Portfolio Node]

    T -->|trends| C[Chat Node]
    P -->|portfolio_insights| C
    RG -->|rag_direct_answer + rag_sources| C

    C -->|chat_reply| F[Final State]
    F --> SSE[Streamed SSE Final Event]

    subgraph State[Accumulated LangGraph State]
        S1[user_input]
        S2[tickers]
        S3[latest_quotes]
        S4[trends / portfolio / rag context]
        S5[chat_reply]
    end

    D -. updates .-> State
    LP -. updates .-> State
    RG -. updates .-> State
    T -. updates .-> State
    P -. updates .-> State
    C -. updates .-> State
```

The entry router checks, in order:

1. Whether `portfolio` is already present in state
2. Whether the input contains tax or document-oriented keywords
3. Whether the input contains portfolio-oriented keywords
4. Otherwise, the general market-data path

For a general request, the graph fetches quotes and generates a trends summary before producing the chat response.

For a portfolio request, the graph attempts to load positions, fetches quotes, enriches positions with live prices, generates portfolio insights, and sends the result to the chat node.

For a tax/document request, the graph runs the RAG node and routes the grounded answer into chat.

### RAG and chat routing interaction

There are two related RAG behaviors:

- `use_rag=true` runs the RAG node, which retrieves document context and writes `rag_direct_answer`.
- The general streaming endpoint also performs a default RAG retrieval and places returned text into `rag_context`, even if the graph's RAG node is not selected.

The chat node prefers a precomputed `final_answer` or `rag_direct_answer` when present. Otherwise, it combines RAG context and recent conversation history as hints to `chat_agent`.

### Thread and state lifetime

LangGraph uses `MemorySaver` and a thread ID. For streaming chat, the backend creates:

```text
user-{user_id}:{request_thread_id_or_random_uuid}
```

This gives each authenticated user a separate key namespace and lets a supplied thread ID preserve a conversation's in-process state. The checkpointer is in-memory, so graph state is lost when the backend process restarts.

## Request Flows

### Authentication flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant API as FastAPI
    participant DB as SQLAlchemy

    User->>UI: Enter email/password
    UI->>API: POST /api/auth/register or /api/auth/login
    API->>DB: Create or retrieve user
    API->>API: Hash or verify bcrypt password
    API-->>UI: JWT access token
    UI->>UI: Store token and reset user session state
```

Protected portfolio routes use the HTTP bearer credentials to retrieve the user ID from the JWT and then apply that ID to database queries.

### Chat streaming flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant API as FastAPI
    participant LG as LangGraph
    participant Data as Data Agent
    participant RAG as RAG Agent
    participant LLM as OpenAI

    User->>UI: Send chat prompt
    UI->>API: POST /api/chat/stream (history, thread_id)
    API->>RAG: Retrieve RAG context
    RAG-->>API: Retrieved texts
    API->>LG: astream(initial_state)

    alt portfolio or tax route
        LG->>RAG: Grounded lookup when selected
        RAG->>LLM: Generate document-grounded answer
        LLM-->>RAG: Answer and sources
    else general route
        LG->>Data: Fetch quotes
        Data-->>LG: Latest quote state
        LG->>LLM: Generate trends/chat response
    end

    LG-->>API: Streamed state values
    API-->>UI: SSE data events
    UI-->>User: Render final chat reply
```

The SSE stream emits:

- `stage: start` immediately after stream setup
- Intermediate LangGraph state values as `data` events
- `stage: final` containing the final state and `chat_reply`

If LangGraph state retrieval fails, the endpoint contains a sequential fallback that calls data, trends, and chat agents in sequence.

### Portfolio flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant API as FastAPI
    participant DB as SQLAlchemy
    participant Market as yfinance Adapter
    participant LLM as OpenAI

    User->>UI: Edit positions
    UI->>API: POST /api/portfolio/upsert
    API->>DB: Insert or update by (user_id, symbol)

    UI->>API: GET /api/portfolio
    API->>DB: Fetch user's positions

    UI->>API: GET /api/market/quotes
    API->>Market: Fetch live quotes

    UI->>API: POST /api/portfolio/analyze or /chat
    API->>Market: Enrich missing prices
    API->>LLM: Generate P&L/allocation/risk analysis
```

The UI calculates live value, P&L, and P&L percentage in the browser. The LLM agents receive position and live-price context as text.

## Data and Persistence

### Relational database

SQLAlchemy models are in `backend/app/db.py`.

#### `users`

| Column | Description |
|---|---|
| `id` | Integer primary key |
| `email` | Unique, normalized email address |
| `password_hash` | bcrypt password hash |

#### `portfolio_positions`

| Column | Description |
|---|---|
| `id` | Integer primary key |
| `user_id` | Foreign key to `users.id`, cascade delete |
| `symbol` | Uppercase ticker string |
| `qty` | Position quantity |
| `cost_basis` | Per-share cost basis |
| `notes` | Optional position notes |

A unique constraint exists on `(user_id, symbol)`, so a user can hold the same ticker as another user while maintaining only one row per ticker in each user's portfolio.

Startup calls `Base.metadata.create_all` and includes lightweight PostgreSQL migration statements for older databases.

### Vector store

Chroma stores document chunks on disk by default at `backend/.chroma`. It records chunk text, source metadata, and chunk index in a persistent collection.

### UI state

Streamlit uses session state for authentication, chat histories and thread IDs, portfolio editor rows and live quote caches, and market trend data. UI state is not durable; the database is the system of record for portfolio positions.

## Authentication and Authorization

Passwords are hashed with Passlib's bcrypt context. JWTs use the configured secret and algorithm and contain the user ID in `sub` and an expiration in `exp`.

Protected routes use `get_current_user`, which decodes the bearer token, resolves the subject to a database user, and injects that user into the route.

Production deployments should replace the default JWT secret and restrict CORS origins.

## RAG Architecture

```mermaid
flowchart LR
    INPUT[MD, TXT, or PDF] --> TEXT[Text Extraction]
    TEXT --> CHUNK[Paragraph/Character Chunking]
    CHUNK --> EMB[Embedding Function]
    EMB --> CHROMA[(Chroma Collection)]

    QUESTION[Question] --> QEMB[Query Embedding]
    QEMB --> RETR[Top-K Retrieval]
    CHROMA --> RETR
    RETR --> CTX[Source-aware Context]
    CTX --> LLM[OpenAI Chat Completion]
    LLM --> ANSWER[Grounded Answer + Sources]
```

The ingestion module supports folder ingestion, direct multipart upload, optional persistence of uploaded files, paragraph-aware chunking, configurable overlap, and PDF text extraction through `pypdf`.

When `OPENAI_API_KEY` is configured, embeddings use `EMBEDDINGS_MODEL`. Without a key, RAG uses local `all-MiniLM-L6-v2` embeddings and lexical fallback retrieval. Scanned or image-only PDFs are not OCR'd.

## Market Data Architecture

Live quote requests use `yfinance.Ticker.fast_info`, fall back to recent close history, calculate change and percentage change, and gather symbols concurrently.

Historical requests use `asyncio.to_thread` around synchronous `yfinance` calls so the FastAPI event loop is not blocked. Trend chat summarizes start/end performance and evenly sampled close points before calling OpenAI.

## API Surface

| Method | Route | Authentication | Purpose |
|---|---|---|---|
| `GET` | `/health` | No | Health status |
| `POST` | `/api/auth/register` | No | Register and return JWT |
| `POST` | `/api/auth/login` | No | Authenticate and return JWT |
| `POST` | `/api/chat/stream` | Yes | Stream LangGraph chat state and final reply |
| `POST` | `/api/portfolio/analyze` | No | Analyze supplied positions |
| `GET` | `/api/portfolio` | Yes | List current user's positions |
| `POST` | `/api/portfolio/upsert` | Yes | Insert or update positions |
| `DELETE` | `/api/portfolio/{symbol}` | Yes | Delete a position |
| `POST` | `/api/portfolio/chat` | No | Chat from supplied positions and live prices |
| `GET` | `/api/market/quotes` | No | Fetch live quote data |
| `GET` | `/api/market/history` | No | Fetch historical closing prices |
| `GET` | `/api/market/trends` | No | Run the graph trend path |
| `POST` | `/api/trends/chat` | No | Ask against market history |
| `POST` | `/api/rag/ingest` | No | Ingest the docs folder |
| `POST` | `/api/rag/ask` | No | Retrieve and answer from RAG context |
| `POST` | `/api/rag/upload` | No | Upload and index documents |

Interactive API documentation is available at `/docs`.

## Configuration

Copy `backend/.env.example` to `backend/.env` and adjust values:

```dotenv
OPENAI_API_KEY=
LLM_MODEL=gpt-4o-mini
EMBEDDINGS_MODEL=text-embedding-3-small
CORS_ORIGIN=http://localhost:5173
ALLOWED_TICKERS=AAPL,MSFT,GOOGL,AMZN,TSLA
DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/finnie
RAG_PERSIST_DIR=./backend/.chroma
RAG_COLLECTION=finnie_docs
RAG_CHUNK_SIZE=1200
RAG_CHUNK_OVERLAP=200
RAG_TOP_K=4
RAG_BATCH_SIZE=256
JWT_SECRET=replace-this-in-production
JWT_ALGORITHM=HS256
JWT_EXPIRE_MINUTES=60
DATABASE_ECHO=false
FINNIE_BACKEND_URL=http://localhost:8000
```

| Variable | Default or role |
|---|---|
| `OPENAI_API_KEY` | Empty; enables OpenAI generation and embeddings |
| `LLM_MODEL` | `gpt-4o-mini` |
| `EMBEDDINGS_MODEL` | `text-embedding-3-small` |
| `ALLOWED_TICKERS` | Default ticker list |
| `CORS_ORIGIN` | Comma-separated origins |
| `DATABASE_URL` | PostgreSQL by default |
| `RAG_PERSIST_DIR` | `./backend/.chroma` |
| `RAG_COLLECTION` | `finnie_docs` |
| `RAG_CHUNK_SIZE` | `1200` characters |
| `RAG_CHUNK_OVERLAP` | `200` characters |
| `RAG_TOP_K` | `4` chunks |
| `RAG_BATCH_SIZE` | `256` chunks |
| `JWT_SECRET` | Default exists but must be replaced in production |
| `JWT_ALGORITHM` | `HS256` |
| `JWT_EXPIRE_MINUTES` | `60` |
| `FINNIE_BACKEND_URL` | Streamlit backend URL |

## Project Layout

```text
finnie/
├── README.md
├── backend/
│   ├── pyproject.toml
│   ├── README.md
│   ├── .env.example
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── auth.py
│   │   ├── db.py
│   │   ├── agents/
│   │   │   ├── graph.py
│   │   │   ├── chat_agent.py
│   │   │   ├── data_agent.py
│   │   │   ├── trends_agent.py
│   │   │   ├── trend_chat.py
│   │   │   ├── portfolio_agent.py
│   │   │   ├── portfolio_chat.py
│   │   │   └── rag_agent.py
│   │   ├── data/market.py
│   │   └── rag/index.py + query.py
│   ├── data/docs/
│   └── tests/
└── streamlit_app/
    ├── app.py
    └── README.md
```

## Local Development

### Prerequisites

- Python 3.10 or newer
- PostgreSQL for the recommended database setup
- An OpenAI API key for LLM and hosted embedding responses

### Install

```bash
cd /home/avi/workspace/agentic_ai/finnie
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e 'backend/[dev]'
cp backend/.env.example backend/.env
```

### PostgreSQL

```bash
docker run -d --name finnie-pg \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=finnie \
  -p 5432:5432 postgres:16

export DATABASE_URL='postgresql+asyncpg://postgres:postgres@localhost:5432/finnie'
export JWT_SECRET='a-long-random-secret'
```

### Run

Terminal 1:

```bash
uvicorn backend.app.main:app --reload --port 8000
```

Terminal 2:

```bash
streamlit run streamlit_app/app.py --server.port 8501
```

Open `http://localhost:8501` for Streamlit and `http://localhost:8000/docs` for the API.

### Ingest documents

```bash
curl -X POST http://localhost:8000/api/rag/ingest
curl -X POST 'http://localhost:8000/api/rag/upload?persist=true' \
  -F 'files=@backend/data/docs/sample.md'
```

## Testing

```bash
pytest -q backend/tests
```

The suite covers backend health, user registration/login, JWT-protected portfolio upsert and retrieval, and position deletion.

## Operational and Architectural Notes

### Strengths

- Clear separation between API, domain agents, external data, persistence, and presentation
- Explicit shared LangGraph state is observable through SSE
- Async database and market adapters avoid blocking where practical
- RAG supports hosted and local embedding choices
- Portfolio data is isolated by user ID
- Route-level fallbacks keep market and chat features resilient

### Current limitations

- LangGraph state is held in memory and is lost on backend restart
- Live market data has no cache or quota layer
- OpenAI generation is unavailable without a key
- RAG PDF ingestion is text extraction only and does not OCR scanned PDFs
- The default JWT secret and CORS settings are development-oriented
- Current portfolio graph loading may require an explicit user-aware implementation
- Market and portfolio calculations are informational, not investment advice

### Recommended production additions

- Use a durable LangGraph checkpointer and persistent session storage
- Add route authorization, server-side payload validation, and rate limiting
- Cache market data with provider-aware TTL and retry policies
- Add structured logging, tracing, metrics, and health monitoring
- Use Alembic migrations instead of startup-time schema changes
- Add OCR and support for additional document formats
- Add integration tests for LangGraph, RAG, SSE, and database isolation
