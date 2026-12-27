"""Deterministic financial analytics from XBRL company facts.

The 10-K body is prose; the numbers that matter live in XBRL (the same facts sec.py already downloads for
ground truth). This module turns those facts into canonical annual metrics, ratios, year-on-year trends and
cross-company comparisons -- computed, not generated -- so the agent can answer numeric, trend and comparison
questions with exact figures and a citation to the filing, instead of letting the LLM read a number off a table.

No third-party dependencies: it operates on the companyfacts JSON (facts["facts"]["us-gaap"][tag]["units"]["USD"]).
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

from . import config as C
from .sec import REVENUE_TAGS

# metric -> candidate us-gaap tags, first that resolves wins. Flow metrics (income statement, cash flow) are
# 12-month durations; stock metrics (balance sheet) are instant.
DURATION_TAGS: dict[str, tuple[str, ...]] = {
    "revenue": REVENUE_TAGS,
    "cost_of_revenue": ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"),
    "gross_profit": ("GrossProfit",),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "rnd_expense": ("ResearchAndDevelopmentExpense",),
    "cash_from_operations": (
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ),
    "capital_expenditure": ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"),
}
INSTANT_TAGS: dict[str, tuple[str, ...]] = {
    "total_assets": ("Assets",),
    "total_liabilities": ("Liabilities",),
    "stockholders_equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "cash_and_equivalents": ("CashAndCashEquivalentsAtCarryingValue",),
    "current_assets": ("AssetsCurrent",),
    "current_liabilities": ("LiabilitiesCurrent",),
}
ALL_METRICS = tuple(DURATION_TAGS) + tuple(INSTANT_TAGS)

# ratio -> human label; computed in ratios().
RATIOS = {
    "gross_margin": "Gross margin",
    "operating_margin": "Operating margin",
    "net_margin": "Net margin",
    "return_on_assets": "Return on assets (ROA)",
    "return_on_equity": "Return on equity (ROE)",
    "current_ratio": "Current ratio",
    "debt_to_equity": "Debt / equity",
    "free_cash_flow": "Free cash flow",
    "rnd_intensity": "R&D / revenue",
}


def _annual_series(facts: dict, tags: tuple[str, ...], instant: bool) -> dict[str, tuple[float, dict]]:
    """{fiscal_year_end (YYYY-MM-DD): (value, provenance)} for 10-K annual figures, from the first tag that resolves.

    A fiscal year's figure is reported in its own 10-K and again as a comparative in the next year's; we keep one
    value per period end, preferring the originally filed 10-K (fy matching the period's year).
    """
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    for tag in tags:
        units = us_gaap.get(tag, {}).get("units", {}).get("USD", [])
        chosen: dict[str, tuple[float, dict]] = {}
        for u in units:
            if u.get("form") not in ("10-K", "10-K/A"):
                continue
            end = u.get("end")
            if not end:
                continue
            if instant:
                if "start" in u:
                    continue
            else:
                if "start" not in u:
                    continue
                days = (date.fromisoformat(end) - date.fromisoformat(u["start"])).days
                if not (350 <= days <= 380):  # 12-month duration only (skip quarters, half-years)
                    continue
            prov = {"tag": tag, "end": end, "accn": u.get("accn"), "fy": u.get("fy"), "form": u.get("form")}
            prior = chosen.get(end)
            # prefer the original filing (fy == the period's calendar year) over a later comparative/restatement
            if prior is None or (str(u.get("fy")) == end[:4] and str(prior[1].get("fy")) != end[:4]):
                chosen[end] = (float(u["val"]), prov)
        if chosen:
            return chosen
    return {}


def metrics(facts: dict) -> dict[str, dict[str, Any]]:
    """{fiscal_year (YYYY): {metric: value}} across every annual period in the facts."""
    out: dict[str, dict[str, Any]] = {}
    prov: dict[str, dict[str, dict]] = {}
    for name, tags in {**DURATION_TAGS, **INSTANT_TAGS}.items():
        instant = name in INSTANT_TAGS
        for end, (val, p) in _annual_series(facts, tags, instant).items():
            fy = end[:4]
            out.setdefault(fy, {})[name] = val
            prov.setdefault(fy, {})[name] = p
    out = dict(sorted(out.items()))
    for fy in out:
        out[fy]["_period_end"] = _period_end(prov, fy)
        out[fy]["_provenance"] = prov[fy]
    return out


def _period_end(prov, fy) -> str | None:
    ends = {p["end"] for p in prov.get(fy, {}).values()}
    return sorted(ends)[-1] if ends else None


def _safe(n, d) -> float | None:
    if n is None or d in (None, 0):
        return None
    return n / d


def ratios(year: dict[str, Any]) -> dict[str, float | None]:
    """Ratios for one fiscal year's metric dict. Missing inputs -> None (never a fabricated number)."""
    g = year.get
    fcf = None
    operating, capex = g("cash_from_operations"), g("capital_expenditure")
    if operating is not None and capex is not None:
        fcf = operating - abs(capex)
    return {
        "gross_margin": _safe(g("gross_profit"), g("revenue")),
        "operating_margin": _safe(g("operating_income"), g("revenue")),
        "net_margin": _safe(g("net_income"), g("revenue")),
        "return_on_assets": _safe(g("net_income"), g("total_assets")),
        "return_on_equity": _safe(g("net_income"), g("stockholders_equity")),
        "current_ratio": _safe(g("current_assets"), g("current_liabilities")),
        "debt_to_equity": _safe(g("total_liabilities"), g("stockholders_equity")),
        "free_cash_flow": fcf,
        "rnd_intensity": _safe(g("rnd_expense"), g("revenue")),
    }


def yoy_growth(series: dict[str, float]) -> dict[str, float | None]:
    """{fy: growth vs previous available year} for a single metric's year->value series."""
    years = sorted(series)
    out: dict[str, float | None] = {}
    for i, fy in enumerate(years):
        prev = series.get(years[i - 1]) if i else None
        out[fy] = _safe(series[fy] - prev, abs(prev)) if (i and prev not in (None, 0)) else None
    return out


def trend(facts: dict, metric: str = "revenue") -> dict[str, dict[str, float | None]]:
    """For one metric: {fy: {"value":, "yoy":}} across all annual periods, oldest first."""
    m = metrics(facts)
    series = {fy: m[fy][metric] for fy in m if metric in m[fy]}
    growth = yoy_growth(series)
    return {fy: {"value": series[fy], "yoy": growth[fy]} for fy in sorted(series)}


def latest_year(facts: dict) -> str | None:
    m = metrics(facts)
    return sorted(m)[-1] if m else None


def compare(companies: dict[str, dict], fiscal_year: str | None = None) -> dict:
    """Cross-company table of metrics + ratios for one fiscal year (default: the latest each company has).

    companies: {ticker: facts}. Returns {"fiscal_year_by": {ticker: fy}, "rows": {metric: {ticker: val}}}.
    """
    rows: dict[str, dict[str, float | None]] = {}
    fy_by: dict[str, str | None] = {}
    for ticker, facts in companies.items():
        m = metrics(facts)
        fy = fiscal_year if (fiscal_year and fiscal_year in m) else (sorted(m)[-1] if m else None)
        fy_by[ticker] = fy
        year = m.get(fy, {}) if fy else {}
        r = ratios(year)
        for k in ALL_METRICS:
            rows.setdefault(k, {})[ticker] = year.get(k)
        for k in RATIOS:
            rows.setdefault(k, {})[ticker] = r.get(k)
    return {"fiscal_year_by": fy_by, "rows": rows}


# ----------------------------------------------------------------- formatting & provenance
def fmt_usd(v: float | None) -> str:
    if v is None:
        return "n/a"
    a = abs(v)
    for scale, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if a >= scale:
            return f"${v / scale:,.2f}{suf}"
    return f"${v:,.0f}"


def fmt_ratio(name: str, v: float | None) -> str:
    if v is None:
        return "n/a"
    if name == "free_cash_flow":
        return fmt_usd(v)
    if name in ("current_ratio", "debt_to_equity"):
        return f"{v:.2f}x"
    return f"{v * 100:.1f}%"  # margins and returns are percentages


def provenance(facts: dict, metric: str, fiscal_year: str) -> dict | None:
    """The XBRL tag, period end and accession that back a metric value -- the citation for a computed answer."""
    m = metrics(facts)
    return m.get(fiscal_year, {}).get("_provenance", {}).get(metric)


# ----------------------------------------------------------------- a deterministic tool for the agent
_METRIC_WORDS = {
    "revenue": "revenue",
    "sales": "revenue",
    "turnover": "revenue",
    "net income": "net_income",
    "profit": "net_income",
    "earnings": "net_income",
    "operating income": "operating_income",
    "operating profit": "operating_income",
    "gross profit": "gross_profit",
    "total assets": "total_assets",
    "assets": "total_assets",
    "total liabilities": "total_liabilities",
    "liabilities": "total_liabilities",
    "equity": "stockholders_equity",
    "stockholders equity": "stockholders_equity",
    "shareholders equity": "stockholders_equity",
    "cash": "cash_and_equivalents",
    "r&d": "rnd_expense",
    "research and development": "rnd_expense",
    "free cash flow": "free_cash_flow",
    "fcf": "free_cash_flow",
    "gross margin": "gross_margin",
    "operating margin": "operating_margin",
    "net margin": "net_margin",
    "profit margin": "net_margin",
    "margin": "net_margin",
    "roa": "return_on_assets",
    "return on assets": "return_on_assets",
    "roe": "return_on_equity",
    "return on equity": "return_on_equity",
    "current ratio": "current_ratio",
    "debt to equity": "debt_to_equity",
    "debt-to-equity": "debt_to_equity",
    "capital expenditure": "capital_expenditure",
    "capex": "capital_expenditure",
    "cash from operations": "cash_from_operations",
    "operating cash flow": "cash_from_operations",
}
_RATIO_SET = set(RATIOS)


def detect_metric(question: str) -> str | None:
    q = question.lower()
    # longest phrase first so "operating margin" wins over "margin"
    for phrase in sorted(_METRIC_WORDS, key=len, reverse=True):
        if phrase in q:
            return _METRIC_WORDS[phrase]
    return None


def value_for(facts: dict, metric: str, fiscal_year: str) -> float | None:
    m = metrics(facts)
    y = m.get(fiscal_year)
    if not y:
        return None
    if metric in _RATIO_SET:
        return ratios(y).get(metric)
    return y.get(metric)


def load_facts(ticker: str, sec_dir: Path | None = None) -> dict | None:
    p = (sec_dir or C.DATA / "sec") / f"{ticker}_facts.json"
    return json.loads(p.read_text()) if p.exists() else None


_COMPARE_WORDS = (
    "compare",
    " vs ",
    " vs.",
    "versus",
    "which company",
    "which has",
    "highest",
    "higher",
    "lowest",
    "lower",
    "most",
    "least",
    "rank",
    "biggest",
    "largest",
    "smallest",
    "between",
)
_TREND_WORDS = (
    "trend",
    "grow",
    "grew",
    "growth",
    "change",
    "increase",
    "decrease",
    "declined",
    "rose",
    "fell",
    "year over year",
    "year-over-year",
    "yoy",
    "over the",
    "since",
    "each year",
    "annually",
)
_FROM_TO = re.compile(r"from\s+(?:fy\s*)?(\d{4})\D+to\s+(?:fy\s*)?(\d{4})")


def _mentioned(question: str, names: dict[str, str]) -> list[str]:
    q = question.lower()
    out = []
    for t, name in names.items():
        if re.search(rf"\b{re.escape(t.lower())}\b", q) or name.lower() in q or name.lower().split()[0] in q:
            out.append(t)
    return out


def make_tool(facts_by: dict[str, dict], names: dict[str, str]):
    """Build a deterministic finance tool for the agent.

    Returns a callable(question) -> {"status","answer","citations"} for comparison and trend questions it can
    answer from XBRL, or None for anything else (single lookups and qualitative questions stay on the RAG path).
    Numbers are computed, never generated, and every answer cites the filing (XBRL tag + fiscal period).
    """
    metrics_cache = {t: metrics(f) for t, f in facts_by.items()}

    def _cite(ticker: str, metric: str, fy: str) -> dict:
        p = (
            metrics_cache[ticker]
            .get(fy, {})
            .get("_provenance", {})
            .get(metric if metric in ALL_METRICS else "revenue", {})
        )
        return {
            "company": names.get(ticker, ticker),
            "item": "Financial statements (XBRL)",
            "fiscal_year": fy,
            "metric": metric,
            "xbrl_tag": p.get("tag"),
            "accession": p.get("accn"),
        }

    def _val(ticker: str, metric: str, fy: str):
        y = metrics_cache[ticker].get(fy)
        if not y:
            return None
        return ratios(y).get(metric) if metric in RATIOS else y.get(metric)

    def tool(question: str) -> dict | None:
        metric = detect_metric(question)
        if not metric:
            return None
        q = question.lower()
        mentioned = _mentioned(question, names)
        is_trend = bool(_FROM_TO.search(q)) or any(w in q for w in _TREND_WORDS)
        is_compare = len(mentioned) >= 2 or any(w in q for w in _COMPARE_WORDS)
        label = RATIOS.get(metric, metric.replace("_", " "))

        if is_trend and not is_compare:
            ticker = mentioned[0] if mentioned else (next(iter(facts_by)) if len(facts_by) == 1 else None)
            if ticker is None:
                return None
            series = {fy: _val(ticker, metric, fy) for fy in metrics_cache[ticker]}
            series = {fy: v for fy, v in series.items() if v is not None}
            if len(series) < 2:
                return {"status": "abstained", "answer": ABSTAIN_FIN, "citations": []}
            m = _FROM_TO.search(q)
            years = sorted(series)
            if m and m.group(1) in series and m.group(2) in series:
                years = [m.group(1), m.group(2)]
            a, b = years[0], years[-1]
            va, vb = series[a], series[b]
            change = _safe(vb - va, abs(va))
            fa, fb = (fmt_ratio(metric, va), fmt_ratio(metric, vb)) if metric in RATIOS else (fmt_usd(va), fmt_usd(vb))
            arrow = "rose" if vb > va else ("fell" if vb < va else "was unchanged")
            pct = f" ({change * 100:+.1f}%)" if change is not None and metric not in RATIOS else ""
            ans = f"{names.get(ticker, ticker)}'s {label} {arrow} from {fa} in FY{a} to {fb} in FY{b}{pct}."
            if len(years) > 2 or (not m and len(series) > 2):
                path = " -> ".join(
                    f"FY{fy} {fmt_ratio(metric, series[fy]) if metric in RATIOS else fmt_usd(series[fy])}"
                    for fy in sorted(series)
                )
                ans += f" Full series: {path}."
            return {
                "status": "answered",
                "answer": ans,
                "citations": [_cite(ticker, metric, a), _cite(ticker, metric, b)],
            }

        if is_compare:
            tickers = mentioned if len(mentioned) >= 2 else list(facts_by)
            rows = []
            for t in tickers:
                if not metrics_cache[t]:
                    continue
                fy = max(metrics_cache[t])
                v = _val(t, metric, fy)
                if v is not None:
                    rows.append((t, fy, v))
            if len(rows) < 2:
                return {"status": "abstained", "answer": ABSTAIN_FIN, "citations": []}
            higher_is_better = metric not in ("debt_to_equity",)
            rows.sort(key=lambda r: r[2], reverse=higher_is_better)
            parts = [
                f"{names.get(t, t)} {fmt_ratio(metric, v) if metric in RATIOS else fmt_usd(v)} (FY{fy})"
                for t, fy, v in rows
            ]
            lead = rows[0]
            ans = (
                f"On {label}, {names.get(lead[0], lead[0])} leads at "
                f"{fmt_ratio(metric, lead[2]) if metric in RATIOS else fmt_usd(lead[2])}. "
                f"Ranked: {', '.join(parts)}."
            )
            return {"status": "answered", "answer": ans, "citations": [_cite(t, metric, fy) for t, fy, _ in rows]}

        return None

    return tool


ABSTAIN_FIN = "INSUFFICIENT_EVIDENCE"


if __name__ == "__main__":  # pragma: no cover
    sec = C.DATA / "sec"
    if not (sec / "meta.json").exists():
        raise SystemExit("No filings downloaded yet: run `python -m analyst.sec` first.")
    meta = json.loads((sec / "meta.json").read_text())
    facts_by = {t: load_facts(t) for t in meta}
    cmp = compare({t: f for t, f in facts_by.items() if f})
    tickers = list(cmp["fiscal_year_by"])
    print("Fiscal year:", cmp["fiscal_year_by"])
    print("\n" + "metric".ljust(24) + "".join(t.ljust(14) for t in tickers))
    for k in ALL_METRICS:
        print(k.ljust(24) + "".join(fmt_usd(cmp["rows"][k][t]).ljust(14) for t in tickers))
    for k in RATIOS:
        print(k.ljust(24) + "".join(fmt_ratio(k, cmp["rows"][k][t]).ljust(14) for t in tickers))
