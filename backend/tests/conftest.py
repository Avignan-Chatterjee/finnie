import os
import uuid
import shutil
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def test_db_path():
    # Use a file-based SQLite DB so multiple connections see the same data
    path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "test.db"))
    # Clean up any previous run
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    return f"sqlite+aiosqlite:///{path}"


@pytest.fixture(scope="session")
def client(test_db_path: str):
    # Configure env BEFORE importing the app modules
    os.environ["DATABASE_URL"] = test_db_path
    os.environ["JWT_SECRET"] = "test-secret"
    # Avoid OpenAI credential errors; provide a dummy key (no calls are made in tests)
    os.environ["OPENAI_API_KEY"] = "test-key"

    # Import app after env is set so the engine binds to the test DB
    from backend.app.main import app
    with TestClient(app) as c:
        yield c
