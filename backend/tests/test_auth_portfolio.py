import uuid


def _auth_headers(token: str):
    return {"Authorization": f"Bearer {token}"}


def test_register_login_and_portfolio_crud(client):
    email = f"tester+{uuid.uuid4().hex[:8]}@example.com"
    password = "secret123"

    # Register
    r = client.post("/api/auth/register", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    data = r.json()
    token = data.get("access_token")
    assert token

    # Upsert positions (per user)
    positions = [
        {"symbol": "AAPL", "qty": 10, "cost_basis": 150.0},
        {"symbol": "MSFT", "qty": 5, "cost_basis": 300.0},
    ]
    r = client.post("/api/portfolio/upsert", json={"positions": positions}, headers=_auth_headers(token))
    assert r.status_code == 200, r.text
    assert r.json().get("updated") == 2

    # Retrieve
    r = client.get("/api/portfolio", headers=_auth_headers(token))
    assert r.status_code == 200, r.text
    items = r.json().get("positions") or []
    syms = {p.get("symbol") for p in items}
    assert {"AAPL", "MSFT"}.issubset(syms)

    # Delete one symbol
    r = client.delete("/api/portfolio/AAPL", headers=_auth_headers(token))
    assert r.status_code == 200, r.text
    r = client.get("/api/portfolio", headers=_auth_headers(token))
    items = r.json().get("positions") or []
    syms = {p.get("symbol") for p in items}
    assert "AAPL" not in syms
