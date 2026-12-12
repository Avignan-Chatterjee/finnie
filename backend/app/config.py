import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    embeddings_model: str = os.getenv("EMBEDDINGS_MODEL", "text-embedding-3-small")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    allowed_tickers: str = os.getenv("ALLOWED_TICKERS", "AAPL,MSFT,GOOGL,AMZN,TSLA")
    cors_origin: str = os.getenv("CORS_ORIGIN", "http://localhost:5173")
    # RAG configuration
    rag_collection: str = os.getenv("RAG_COLLECTION", "finnie_docs")
    rag_persist_dir: str = os.getenv("RAG_PERSIST_DIR", "./backend/.chroma")
    rag_chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "1200"))
    rag_chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))
    rag_top_k: int = int(os.getenv("RAG_TOP_K", "4"))
    rag_batch_size: int = int(os.getenv("RAG_BATCH_SIZE", "256"))
    # Database configuration (Postgres preferred; SQLite fallback for dev/testing)
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+asyncpg://postgres:postgres@localhost:5432/finnie",
    )
    database_echo: bool = os.getenv("DATABASE_ECHO", "false").lower() == "true"
    # Auth/JWT
    jwt_secret: str = os.getenv("JWT_SECRET", "change-me-in-prod")
    jwt_algorithm: str = os.getenv("JWT_ALGORITHM", "HS256")
    jwt_expire_minutes: int = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))

settings = Settings()
