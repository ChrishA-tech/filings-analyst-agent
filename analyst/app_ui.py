"""Streamlit demo for the filings analyst.

    pip install -r requirements-ui.txt
    ANALYST_BACKEND=ollama streamlit run analyst/app_ui.py      # or azure / databricks / fake

Two tabs:
  Ask         - the full agent (guard -> finance tool | retrieve -> research -> verify), with the answer, its
                citations, the verifier's per-claim verdicts, the node trace and the token/cost of the run.
  Financials  - deterministic ratios and trends straight from XBRL (no LLM): a cross-company comparison table
                and a single-metric trend chart.

Deploy a public demo on Hugging Face Spaces: create a Streamlit Space, add this repo, set the Space secrets
(AZURE_OPENAI_* or DATABRICKS_*), and add a startup step that runs `python -m analyst.sec` once to populate data/.
"""

from __future__ import annotations

import os

import streamlit as st

from . import config as C
from . import finance as F
from .agents import ask
from .pipeline import make

st.set_page_config(page_title="Filings Analyst", page_icon="📊", layout="wide")


@st.cache_resource(show_spinner="Building index and agent…")
def _agent(backend: str):
    return make(backend)


def _meta():
    p = C.DATA / "sec" / "meta.json"
    if p.exists():
        import json

        return json.loads(p.read_text())
    return {}


def _facts_by(meta):
    return {t: F.load_facts(t) for t in meta if F.load_facts(t)}


st.title("📊 Filings Analyst Agent")
st.caption("Cited, verified answers over SEC 10-K filings - with a deterministic XBRL finance tool for numbers.")

with st.sidebar:
    backend = st.selectbox(
        "Backend",
        ["ollama", "azure", "databricks", "fake"],
        index=["ollama", "azure", "databricks", "fake"].index(os.environ.get("ANALYST_BACKEND", "ollama")),
    )
    st.markdown("**Cost estimate (USD / 1k tokens)**")
    cin = st.number_input("input", value=0.0, step=0.01, format="%.4f")
    cout = st.number_input("output", value=0.0, step=0.01, format="%.4f")
    st.caption("Set your model's rates to see per-answer cost. Ollama is free (0).")

meta = _meta()
if not meta:
    st.warning(
        "No filings downloaded yet. Run `python -m analyst.sec` (optionally set ANALYST_YEARS) to populate `data/`."
    )
    st.stop()

tickers = list(meta)
names = {t: meta[t]["name"] for t in meta}
ask_tab, fin_tab = st.tabs(["Ask", "Financials"])

with ask_tab:
    c1, c2 = st.columns([4, 1])
    q = c1.text_input("Question", "Compare the net margin of the companies in the latest fiscal year.")
    tk = c2.selectbox("Scope to", ["(all)", *tickers])
    examples = (
        "How did NVIDIA's revenue change over the last few years? · "
        "Which company has the highest operating margin? · "
        "What risks does Apple describe about competition?"
    )
    st.caption("Try: " + examples)
    if st.button("Ask", type="primary") and q.strip():
        index, llm, app = _agent(backend)
        p0, c0 = llm.usage.prompt, llm.usage.completion
        with st.spinner("Thinking…"):
            out = ask(app, q, None if tk == "(all)" else tk)
        badge = {
            "answered": "✅ answered",
            "abstained": "🤷 abstained (insufficient evidence)",
            "blocked": "🛡️ blocked (prompt injection)",
        }.get(out["status"], out["status"])
        st.markdown(
            f"**{badge}**" + ("  ·  🧮 _answered by the XBRL finance tool_" if out.get("tool") == "finance" else "")
        )
        st.write(out["answer"])

        if out.get("citations"):
            st.markdown("**Citations**")
            for c in out["citations"]:
                bits = [
                    c.get("company"),
                    c.get("item"),
                    f"FY{c['fiscal_year']}" if c.get("fiscal_year") else None,
                    c.get("xbrl_tag"),
                ]
                st.markdown("- " + " · ".join(str(b) for b in bits if b))
        if out.get("verdicts"):
            with st.expander("Verifier verdicts (per claim)"):
                for v in out["verdicts"]:
                    mark = "✅" if v.get("supported") else "❌"
                    st.markdown(f"{mark} {v['text']}")
                    if v.get("evidence"):
                        st.caption(v["evidence"][:500])
        with st.expander("Trace & cost"):
            for n in out.get("trace", []):
                st.caption(f"{n['node']}: {n['ms']} ms")
            dp, dc = llm.usage.prompt - p0, llm.usage.completion - c0
            cost = dp / 1000 * cin + dc / 1000 * cout
            st.caption(f"tokens: {dp} in / {dc} out · est. cost ${cost:.4f}")

with fin_tab:
    facts_by = _facts_by(meta)
    if not facts_by:
        st.info("No XBRL facts found. Re-run `python -m analyst.sec`.")
        st.stop()
    st.subheader("Cross-company comparison")
    pick = st.multiselect("Companies", tickers, default=tickers[: min(5, len(tickers))], format_func=lambda t: names[t])
    if pick:
        cmp = F.compare({t: facts_by[t] for t in pick})
        cols = {t: f"{names[t]} (FY{cmp['fiscal_year_by'][t]})" for t in pick}
        rows = []
        for k in F.ALL_METRICS:
            rows.append({"Metric": k.replace("_", " "), **{cols[t]: F.fmt_usd(cmp["rows"][k][t]) for t in pick}})
        for k in F.RATIOS:
            rows.append({"Metric": F.RATIOS[k], **{cols[t]: F.fmt_ratio(k, cmp["rows"][k][t]) for t in pick}})
        st.table(rows)

    st.subheader("Trend")
    tcol, mcol = st.columns(2)
    t1 = tcol.selectbox("Company", tickers, format_func=lambda t: names[t])
    metric = mcol.selectbox("Metric", list(F.DURATION_TAGS) + list(F.RATIOS))
    series = F.trend(facts_by[t1], metric) if metric in F.DURATION_TAGS else None
    if series is None:  # ratio trend: compute per year
        m = F.metrics(facts_by[t1])
        series = {fy: {"value": F.ratios(m[fy]).get(metric)} for fy in sorted(m)}
    pts = {fy: v["value"] for fy, v in series.items() if v["value"] is not None}
    if len(pts) >= 2:
        st.line_chart(pts)
    else:
        st.caption(
            "Only one fiscal year of XBRL available for this metric - set ANALYST_YEARS and re-download for trends."
        )
