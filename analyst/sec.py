"""Download the latest 10-K of each company from SEC EDGAR, and XBRL facts used as evaluation ground truth."""

from __future__ import annotations

import json
import time
import urllib.request
from datetime import date
from pathlib import Path

from . import config as C


def _get(url: str, retries: int = 3) -> bytes:
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": C.SEC_USER_AGENT, "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))
    raise RuntimeError("unreachable")


def recent_10ks(cik: int, n: int = 1) -> list:
    """The n most recent 10-K filings for a company, newest first."""
    sub = json.loads(_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    r = sub["filings"]["recent"]
    out = []
    for i, form in enumerate(r["form"]):
        if form == "10-K":
            out.append(
                {
                    "accession": r["accessionNumber"][i],
                    "primary": r["primaryDocument"][i],
                    "report_date": r["reportDate"][i],
                    "filing_date": r["filingDate"][i],
                }
            )
            if len(out) >= n:
                break
    if not out:
        raise ValueError(f"No 10-K found for CIK {cik}")
    return out


def latest_10k(cik: int) -> dict:
    return recent_10ks(cik, 1)[0]


def download(out: Path | None = None, years: int | None = None) -> dict[str, dict]:
    """Download the last `years` 10-Ks per company (default C.YEARS). The latest is always written as
    {ticker}_10k.html (legacy name); earlier years as {ticker}_{fiscal_year}_10k.html. One companyfacts file
    per company holds every year's XBRL. meta[ticker]['filings'] lists all downloaded years, newest first."""
    out = out or C.DATA / "sec"
    years = years or C.YEARS
    out.mkdir(parents=True, exist_ok=True)
    meta = {}
    for ticker, (name, cik) in C.COMPANIES.items():
        fils = recent_10ks(cik, years)
        for j, f in enumerate(fils):
            acc = f["accession"].replace("-", "")
            html = _get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{f['primary']}")
            (out / f"{ticker}_{f['report_date'][:4]}_10k.html").write_bytes(html)
            if j == 0:
                (out / f"{ticker}_10k.html").write_bytes(html)  # latest, legacy name
            time.sleep(0.5)  # stay well under SEC's 10 requests/second limit
        facts = _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
        (out / f"{ticker}_facts.json").write_bytes(facts)
        meta[ticker] = {"name": name, "cik": cik, **fils[0], "filings": fils}
        time.sleep(0.5)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


REVENUE_TAGS = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "RevenuesNetOfInterestExpense",
)


def fy_fact(facts: dict, tags, accession: str, report_date: str, instant: bool = False) -> float | None:
    """Value reported in THIS 10-K for the fiscal year ending report_date (12-month duration, or instant)."""
    end = date.fromisoformat(report_date)
    for tag in tags:
        units = facts.get("facts", {}).get("us-gaap", {}).get(tag, {}).get("units", {}).get("USD", [])
        for u in units:
            if u.get("accn") != accession or u.get("end") != report_date:
                continue
            if instant and "start" not in u:
                return float(u["val"])
            if not instant and "start" in u and 350 <= (end - date.fromisoformat(u["start"])).days <= 380:
                return float(u["val"])
    return None


if __name__ == "__main__":
    for t, m in download().items():
        print(t, m["report_date"], m["accession"])
