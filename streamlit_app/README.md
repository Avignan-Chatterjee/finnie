# Finnie Streamlit UI

Simple multi-tab UI for Chat, Portfolio Insights, and Market Trends.

## Run

- Ensure the backend FastAPI server is running on http://localhost:8000
- Then run Streamlit:

```bash
streamlit run streamlit_app/app.py --server.port 8501
```

Optional env:
- `FINNIE_BACKEND_URL` (default http://localhost:8000)
- `ALLOWED_TICKERS` (comma-separated list)
