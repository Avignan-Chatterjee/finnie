import json
import os
from typing import List

import httpx
import pandas as pd
import altair as alt
import streamlit as st

BACKEND_URL = os.getenv("FINNIE_BACKEND_URL", "http://localhost:8000")
DEFAULT_TICKERS = [t.strip() for t in os.getenv("ALLOWED_TICKERS", "AAPL,MSFT,GOOGL,AMZN,TSLA").split(",") if t]

st.set_page_config(page_title="Personal Finance Assistant", layout="wide")
# Force white background via CSS as a runtime override (in addition to .streamlit/config.toml)
st.markdown(
    """
    <style>
    .stApp { background-color: #ffffff; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Personal Finance Assistant")

# --- Auth Gate: require login before showing the app ---
if "auth" not in st.session_state:
    st.session_state.auth = {"token": None, "email": None}

def _auth_headers():
    tok = st.session_state.auth.get("token")
    return {"Authorization": f"Bearer {tok}"} if tok else {}

# Reset user state helper
def _reset_user_state():
    """Clear every user-scoped chat, portfolio, and trends value."""
    import uuid as _uuid

    st.session_state.positions = []
    st.session_state._portfolio_live = {}
    st.session_state._portfolio_syms_key = None
    st.session_state.messages = []
    st.session_state.thread_id = _uuid.uuid4().hex
    st.session_state.portfolio_messages = []
    st.session_state.portfolio_thread_id = _uuid.uuid4().hex
    st.session_state.portfolio_insights = ""
    st.session_state.trends_chat_messages = []
    st.session_state.trends_thread_id = _uuid.uuid4().hex
    st.session_state.trend_df = None
    st.session_state.trend_analysis_text = ""
    st.session_state.trend_meta = {}
    st.session_state.trend_context_str = ""
    st.session_state.autoload_portfolio = True

if not st.session_state.auth.get("token"):
    left, right = st.columns([1,2])
    with left:
        st.markdown("### Welcome")
        st.markdown(
            "- Analyze your portfolio with live prices\n"
            "- Ask market trend questions\n"
            "- Upload docs and use RAG for answers\n"
            "- Fast, focused, and private to your account"
        )
    with right:
        tabs = st.tabs(["Sign In", "Register"])
        with tabs[0]:
            c1, _ = st.columns([1, 2])
            with c1:
                with st.form("login_form", clear_on_submit=False):
                    email = st.text_input("Email", key="login_email")
                    password = st.text_input("Password", type="password", key="login_password")
                    submitted = st.form_submit_button("Sign In")
                    if submitted:
                        try:
                            r = httpx.post(f"{BACKEND_URL}/api/auth/login", json={"email": email.strip().lower(), "password": password}, timeout=60)
                            if r.status_code == 200:
                                data = r.json()
                                st.session_state.auth = {"token": data.get("access_token"), "email": data.get("user", {}).get("email")}
                                # Reset per-user state and trigger autoload
                                _reset_user_state()
                                st.success("Signed in")
                                st.rerun()
                            else:
                                st.error(f"Login failed: {r.status_code} {r.text}")
                        except Exception as e:
                            st.error(f"Login error: {e}")
        with tabs[1]:
            c2, _ = st.columns([1, 2])
            with c2:
                with st.form("register_form", clear_on_submit=False):
                    email_r = st.text_input("Email", key="reg_email")
                    password_r = st.text_input("Password", type="password", key="reg_password")
                    submitted_r = st.form_submit_button("Create Account")
                    if submitted_r:
                        try:
                            r = httpx.post(f"{BACKEND_URL}/api/auth/register", json={"email": email_r.strip().lower(), "password": password_r}, timeout=60)
                            if r.status_code == 200:
                                data = r.json()
                                st.session_state.auth = {"token": data.get("access_token"), "email": data.get("user", {}).get("email")}
                                # Reset per-user state and trigger autoload
                                _reset_user_state()
                                st.success("Account created and signed in")
                                st.rerun()
                            else:
                                st.error(f"Register failed: {r.status_code} {r.text}")
                        except Exception as e:
                            st.error(f"Register error: {e}")
    st.stop()

# Top bar: show user + logout
with st.container():
    cols = st.columns([5,1])
    with cols[0]:
        st.caption(f"Signed in as {st.session_state.auth.get('email')}")
    with cols[1]:
        if st.button("Logout"):
            # Clear auth and user-scoped state
            st.session_state.auth = {"token": None, "email": None}
            _reset_user_state()
            st.rerun()

chat_tab, portfolio_tab, trends_tab = st.tabs(["💬 Chat", "📊 Portfolio Insights", "📈 Market Trends"])

async def stream_chat(message: str, tickers: List[str]):
    url = f"{BACKEND_URL}/api/chat/stream"
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream("POST", url, json={"message": message, "tickers": tickers}, headers=_auth_headers()) as resp:
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                payload = line[len("data: "):]
                yield payload

with chat_tab:
    st.subheader("Context-aware chat")
    # Initialize state
    if "messages" not in st.session_state:
        st.session_state.messages = []  # [{role: 'user'|'assistant', content: str}]
    if "thread_id" not in st.session_state:
        import uuid as _uuid
        st.session_state.thread_id = _uuid.uuid4().hex

    left_desc, right_chat = st.columns([1, 2], gap="large")

    with left_desc:
        st.markdown("### What this app can do")
        st.markdown(
            "- Portfolio analysis: P&L, allocation, simple rebalancing\n"
            "- Market trends: price history + concise analysis\n"
            "- RAG Q&A: answer from your uploaded docs (PDF/MD/TXT)\n"
            "- Context-aware chat: combines market data, portfolio, and docs"
        )
        st.caption("Tip: Upload documents via the RAG section or API, then ask document-grounded questions.")

    with right_chat:
        # Render chat history
        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"]) 

        prompt = st.chat_input("Ask about your portfolio or markets")
        if prompt:
            # Append user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Prepare history for backend
            history = [m for m in st.session_state.messages[-10:]]  # last 10 turns
            # Stream SSE and append assistant reply at the end
            with st.chat_message("assistant"):
                ph = st.empty()
                ph.markdown("_Thinking..._")
                import asyncio
                async def _runner():
                    final_reply = None
                    async with httpx.AsyncClient(timeout=None) as client:
                        url = f"{BACKEND_URL}/api/chat/stream"
                        payload = {"message": prompt, "history": history, "thread_id": st.session_state.thread_id}
                        async with client.stream("POST", url, json=payload, headers=_auth_headers()) as resp:
                            if resp.status_code != 200:
                                error_text = await resp.aread()
                                ph.markdown(f"Error: {resp.status_code} {error_text.decode('utf-8', errors='replace')}")
                                return
                            async for line in resp.aiter_lines():
                                if not line or not line.startswith("data: "):
                                    continue
                                body = line[len("data: "):]
                                try:
                                    data = json.loads(body)
                                except Exception:
                                    continue
                                if isinstance(data, dict) and data.get("stage") == "final":
                                    st.success("Done")
                                    st_state = data.get("state") or {}
                                    final_reply = st_state.get("chat_reply") or "(no reply)"
                    if final_reply:
                        ph.markdown(final_reply)
                        st.session_state.messages.append({"role": "assistant", "content": final_reply})
                    else:
                        ph.markdown("(No response)")
                asyncio.run(_runner())

with portfolio_tab:
    st.subheader("Analyze portfolio")
    st.caption("Left: ask questions about your portfolio. Right: edit positions and refresh live prices.")

    # Initialize positions in session
    if "positions" not in st.session_state:
        st.session_state.positions = [
            {"symbol": "AAPL", "qty": 10, "cost_basis": 150.0},
            {"symbol": "MSFT", "qty": 5, "cost_basis": 300.0},
        ]
    if "portfolio_messages" not in st.session_state:
        st.session_state.portfolio_messages = []  # chat history for portfolio tab
    if "portfolio_thread_id" not in st.session_state:
        import uuid as _uuid
        st.session_state.portfolio_thread_id = _uuid.uuid4().hex
    if "portfolio_insights" not in st.session_state:
        st.session_state.portfolio_insights = ""

    leftP, midP, rightP = st.columns([1, 1, 2], gap="large")

    with rightP:
        st.markdown("### Positions (live)")

        # Auto-load positions from DB once after login
        if st.session_state.get("autoload_portfolio"):
            try:
                r = httpx.get(f"{BACKEND_URL}/api/portfolio", headers=_auth_headers(), timeout=60)
                if r.status_code == 200:
                    st.session_state.positions = r.json().get("positions", [])
                st.session_state.autoload_portfolio = False
            except Exception:
                st.session_state.autoload_portfolio = False

        # Auto-fetch live prices on load or when symbols change
        syms = [p.get("symbol", "").upper() for p in st.session_state.positions if p.get("symbol")]
        syms_key = ",".join(sorted([s for s in syms if s]))
        if st.session_state.get("_portfolio_syms_key") != syms_key and syms_key:
            try:
                r = httpx.get(f"{BACKEND_URL}/api/market/quotes?tickers={syms_key}", timeout=60)
                if r.status_code == 200:
                    st.session_state._portfolio_live = r.json().get("latest", {})
                    st.session_state._portfolio_syms_key = syms_key
                else:
                    st.session_state._portfolio_live = {}
            except Exception:
                st.session_state._portfolio_live = {}

        # Build merged table including live price and computed fields
        live = st.session_state.get("_portfolio_live", {}) or {}
        merged_rows = []
        for p in st.session_state.positions:
            sym = (p.get("symbol") or "").upper()
            qty = float(p.get("qty", 0) or 0)
            cost = float(p.get("cost_basis", 0) or 0)
            price = float(live.get(sym, {}).get("price", 0.0) or 0.0)
            value = qty * price
            pnl = (price - cost) * qty
            pnl_pct = ((price - cost) / cost * 100.0) if cost else 0.0
            merged_rows.append({
                "symbol": sym,
                "qty": qty,
                "cost_basis": cost,
                "price": price,
                "value": value,
                "pnl": pnl,
                "pnl_pct": pnl_pct,
            })
        # Ensure table schema exists even when there are no positions
        schema_cols = ["symbol", "qty", "cost_basis", "price", "value", "pnl", "pnl_pct"]
        if merged_rows:
            df_pos = pd.DataFrame(merged_rows, columns=schema_cols)
        else:
            df_pos = pd.DataFrame(columns=schema_cols)

        # Single editor: allow editing of symbol/qty/cost_basis; others are read-only
        edited_df = st.data_editor(
            df_pos,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "symbol": st.column_config.TextColumn("Symbol"),
                "qty": st.column_config.NumberColumn("Qty", min_value=0),
                "cost_basis": st.column_config.NumberColumn("Cost Basis", min_value=0.0, step=0.01),
                "price": st.column_config.NumberColumn("Live Price", disabled=True),
                "value": st.column_config.NumberColumn("Value", disabled=True),
                "pnl": st.column_config.NumberColumn("P&L", disabled=True),
                "pnl_pct": st.column_config.NumberColumn("P&L %", disabled=True),
            },
            key="positions_live_editor",
        )

        # Persist only the editable fields back to session positions
        out_positions = []
        try:
            recs = edited_df.to_dict(orient="records")
        except Exception:
            recs = []
        for rec in recs:
            sym = str(rec.get("symbol") or "").upper().strip()
            if not sym:
                continue
            qty = rec.get("qty", 0) or 0
            cost = rec.get("cost_basis", 0) or 0
            out_positions.append({
                "symbol": sym,
                "qty": float(qty),
                "cost_basis": float(cost),
            })
        st.session_state.positions = out_positions

        action_cols = st.columns(4)
        with action_cols[0]:
            if st.button("Refresh Prices"):
                syms = [p.get("symbol", "").upper() for p in st.session_state.positions if p.get("symbol")]
                if syms:
                    qs = ",".join(syms)
                    url = f"{BACKEND_URL}/api/market/quotes?tickers={qs}"
                    with st.spinner("Fetching quotes..."):
                        r = httpx.get(url, timeout=60)
                        if r.status_code == 200:
                            latest = r.json().get("latest", {})
                            st.session_state._portfolio_live = latest
                            st.session_state._portfolio_syms_key = syms_key
                            st.success("Prices refreshed")
                        else:
                            st.error(f"Quotes error: {r.status_code} {r.text}")
        with action_cols[1]:
            if st.button("Analyze"):
                url = f"{BACKEND_URL}/api/portfolio/analyze"
                with st.spinner("Analyzing..."):
                    r = httpx.post(url, json={"positions": st.session_state.positions, "notes": ""}, timeout=90)
                    if r.status_code == 200:
                        data = r.json()
                        st.session_state.portfolio_insights = data.get("insights", "")
                    else:
                        st.error(f"Error: {r.status_code} {r.text}")
        with action_cols[2]:
            if st.button("Load Positions"):
                try:
                    r = httpx.get(f"{BACKEND_URL}/api/portfolio", headers=_auth_headers(), timeout=60)
                    if r.status_code == 200:
                        st.session_state.positions = r.json().get("positions", [])
                        st.success("Loaded positions from your account")
                    else:
                        st.error(f"Load failed: {r.status_code} {r.text}")
                except Exception as e:
                    st.error(f"Load error: {e}")
        with action_cols[3]:
            if st.button("Save Positions"):
                try:
                    payload = {"positions": st.session_state.positions}
                    r = httpx.post(f"{BACKEND_URL}/api/portfolio/upsert", json=payload, headers=_auth_headers(), timeout=60)
                    if r.status_code == 200:
                        st.success("Saved positions to your account")
                    else:
                        st.error(f"Save failed: {r.status_code} {r.text}")
                except Exception as e:
                    st.error(f"Save error: {e}")

        # Dedicated Analysis output section on the right
        st.markdown("### Analysis output")
        st.write(st.session_state.get("portfolio_insights", ""))

    # Donut chart in the middle section for allocation by value
    with midP:
        if 'df_pos' in locals() and not df_pos.empty:
            chart_df = df_pos.copy()
            chart_df["value"] = chart_df["qty"] * chart_df["price"]
            chart_df = chart_df.groupby("symbol", as_index=False)["value"].sum()
            total_val = chart_df["value"].sum()
            if total_val > 0:
                st.markdown("### Allocation")
                pie = alt.Chart(chart_df).mark_arc(innerRadius=60).encode(
                    theta=alt.Theta(field="value", type="quantitative"),
                    color=alt.Color(field="symbol", type="nominal"),
                    tooltip=["symbol", alt.Tooltip("value:Q", format=",")],
                ).properties(height=320)
                st.altair_chart(pie, use_container_width=True)
            else:
                st.info("No value to display.")
        else:
            st.info("Add positions to see allocation.")

    with leftP:
        st.markdown("### Chat about your portfolio")
        # Render chat history
        for m in st.session_state.portfolio_messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"]) 

        prompt_p = st.chat_input("Ask about allocation, risk, rebalancing...")
        if prompt_p:
            # Add user message
            st.session_state.portfolio_messages.append({"role": "user", "content": prompt_p})
            with st.chat_message("user"):
                st.markdown(prompt_p)

            # Call dedicated portfolio chat (server fetches live prices and enriches)
            payload = {"question": prompt_p, "positions": st.session_state.positions}
            with st.chat_message("assistant"):
                ph = st.empty()
                ph.markdown("_Thinking..._")
                try:
                    r = httpx.post(f"{BACKEND_URL}/api/portfolio/chat", json=payload, headers=_auth_headers(), timeout=120)
                    if r.status_code == 200:
                        ans = r.json().get("answer", "(no reply)")
                        ph.markdown(ans)
                        st.session_state.portfolio_messages.append({"role": "assistant", "content": ans})
                    else:
                        ph.markdown(f"Error: {r.status_code} {r.text}")
                except Exception as e:
                    ph.markdown(f"Error: {e}")

with trends_tab:
    st.subheader("Market trends")
    colA, colB, colC = st.columns([2,1,1])
    with colA:
        sel2 = st.multiselect("Tickers", options=DEFAULT_TICKERS, default=DEFAULT_TICKERS, key="tickers_trend")
    with colB:
        period = st.selectbox("Period", ["1mo","3mo","6mo","1y"], index=0, key="trends_period")
    with colC:
        interval = st.selectbox("Interval", ["1d","1wk"], index=0, key="trends_interval")

    # Fetch data when Refresh is clicked
    if st.button("Refresh", key="refresh_trends"):
        qs = ",".join(sel2)
        url_tr = f"{BACKEND_URL}/api/market/trends?tickers={qs}"
        url_hist = f"{BACKEND_URL}/api/market/history?tickers={qs}&period={period}&interval={interval}"
        with st.spinner("Fetching..."):
            r1 = httpx.get(url_tr, timeout=60)
            r2 = httpx.get(url_hist, timeout=60)

            analysis_text = ""
            df = None
            if r2.status_code == 200:
                hist = r2.json().get("series", {})
                rows = []
                for sym, series in hist.items():
                    for pt in series:
                        rows.append({
                            "date": pd.to_datetime(pt.get("date")),
                            "close": pt.get("close", 0.0),
                            "symbol": sym,
                        })
                if rows:
                    df = pd.DataFrame(rows).sort_values(by=["date","symbol"])
            else:
                st.error(f"History error: {r2.status_code} {r2.text}")

            if r1.status_code == 200:
                analysis_text = r1.json().get("trends", "")
            else:
                st.error(f"Trends error: {r1.status_code} {r1.text}")

            # Persist for chat context and rendering
            st.session_state["trend_df"] = df
            st.session_state["trend_analysis_text"] = analysis_text
            st.session_state["trend_meta"] = {"tickers": sel2, "period": period, "interval": interval}

            # Build a compact context summary for chat grounding
            ctx_lines = []
            if isinstance(df, pd.DataFrame) and not df.empty:
                for sym in df["symbol"].unique():
                    s_df = df[df["symbol"] == sym].sort_values("date")
                    start = float(s_df.iloc[0]["close"]) if not s_df.empty else 0.0
                    end = float(s_df.iloc[-1]["close"]) if not s_df.empty else 0.0
                    chg = ((end - start) / start * 100.0) if start else 0.0
                    ctx_lines.append(f"{sym}: {start:.2f} -> {end:.2f} ({chg:+.2f}%) over {period} @ {interval}")
            summary = "\n".join(ctx_lines) if ctx_lines else "(no price data)"
            ctx = f"Price summary\n{summary}"
            if analysis_text:
                ctx += f"\n\nInitial analysis\n{analysis_text}"
            st.session_state["trend_context_str"] = ctx

    # Two-column layout: left chat, right chart+analysis
    left, right = st.columns([1, 2], gap="large")

    with right:
        df = st.session_state.get("trend_df")
        analysis_text = st.session_state.get("trend_analysis_text", "")
        if isinstance(df, pd.DataFrame) and not df.empty:
            st.markdown("### Price history")
            chart = alt.Chart(df).mark_line().encode(
                x=alt.X('date:T', title='Date'),
                y=alt.Y('close:Q', title='Close'),
                color=alt.Color('symbol:N', title='Symbol')
            ).properties(height=320)
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("No historical data. Click Refresh to load.")
        st.markdown("### Trends (analysis)")
        st.write(analysis_text or "(No analysis loaded yet)")

    with left:
        st.markdown("### Ask about these trends")
        if "trends_chat_messages" not in st.session_state:
            st.session_state.trends_chat_messages = []  # [{role, content}]
        if "trends_thread_id" not in st.session_state:
            import uuid as _uuid
            st.session_state.trends_thread_id = _uuid.uuid4().hex

        # Render chat history
        for m in st.session_state.trends_chat_messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

        prompt2 = st.chat_input("Ask a question about the displayed trends")
        if prompt2:
            st.session_state.trends_chat_messages.append({"role": "user", "content": prompt2})
            with st.chat_message("user"):
                st.markdown(prompt2)

            # Prepare minimal history containing the trend context and last few turns
            context_str = st.session_state.get("trend_context_str", "")
            base_history = []
            if context_str:
                base_history.append({"role": "system", "content": context_str})
            turns = st.session_state.trends_chat_messages[-6:]
            history = base_history + turns

            with st.chat_message("assistant"):
                ph = st.empty()
                ph.markdown("_Thinking..._")
                url = f"{BACKEND_URL}/api/trends/chat"
                meta = st.session_state.get("trend_meta", {})
                payload = {
                    "question": prompt2,
                    "tickers": meta.get("tickers", sel2),
                    "period": meta.get("period", period),
                    "interval": meta.get("interval", interval),
                    "analysis": st.session_state.get("trend_analysis_text", ""),
                }
                try:
                    r = httpx.post(url, json=payload, headers=_auth_headers(), timeout=120)
                    if r.status_code == 200:
                        ans = r.json().get("answer", "(no reply)")
                        ph.markdown(ans)
                        st.session_state.trends_chat_messages.append({"role": "assistant", "content": ans})
                    else:
                        ph.markdown(f"Error: {r.status_code} {r.text}")
                except Exception as e:
                    ph.markdown(f"Error: {e}")

    # Clear selections and data when switching tabs
    if st.session_state.get("active_tab") != "trends":
        st.session_state["trend_df"] = None
        st.session_state["trend_analysis_text"] = ""
        st.session_state["trend_meta"] = {}
        st.session_state["trend_context_str"] = ""

    st.session_state["active_tab"] = "trends"
