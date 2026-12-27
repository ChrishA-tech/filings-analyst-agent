"""Freeze numeric control cases from fiscal-year facts for unseen issuers."""

import argparse
import json
from datetime import date
from pathlib import Path

ISSUERS = {"COST": 909832, "WMT": 104169, "KO": 21344, "PG": 80424, "HD": 354950}
METRICS = {"Assets": "total assets", "NetIncomeLoss": "net income"}
YEARS = range(2022, 2025)


def fiscal_fact(payload, tag, year, instant=None):
    if instant is None:
        instant = tag == "Assets"
    values = payload["facts"]["us-gaap"][tag]["units"]["USD"]
    candidates = []
    for row in values:
        end = date.fromisoformat(row["end"])
        if row["form"] != "10-K" or end.year != year:
            continue
        if instant:
            if "start" in row:
                continue
        elif "start" not in row or not 350 <= (end - date.fromisoformat(row["start"])).days <= 380:
            continue
        candidates.append(row)
    return min(candidates, key=lambda row: (row["filed"], row["accn"]))


def source(ticker, tag, row):
    return {
        "issuer": ticker,
        "metric": tag,
        "period_end": row["end"],
        "accession": row["accn"],
        "currency": "USD",
        "value": row["val"],
    }


def build(folder):
    for ticker in ISSUERS:
        payload = json.loads((folder / f"{ticker}.json").read_text())
        if payload["cik"] != ISSUERS[ticker]:
            raise ValueError(f"CIK mismatch for {ticker}")
        for tag, name in METRICS.items():
            for year in YEARS:
                current = source(ticker, tag, fiscal_fact(payload, tag, year))
                prior = source(ticker, tag, fiscal_fact(payload, tag, year - 1))
                million_value = str(current["value"] // 1_000_000)
                if int(million_value) * 1_000_000 != current["value"]:
                    raise ValueError("Fixture requires facts exactly representable in millions")
                expected = {field: current[field] for field in ("issuer", "metric", "period_end", "currency")}
                claim = {**expected, "accession": current["accession"], "amount": million_value, "scale": "million"}
                variants = [
                    ("valid", claim, [current, prior], True),
                    ("wrong_unit", {**claim, "scale": "thousand"}, [current, prior], False),
                    ("wrong_period", {**claim, "period_end": prior["period_end"]}, [current, prior], False),
                    ("wrong_citation", {**claim, "accession": "missing"}, [current, prior], False),
                    ("missing_evidence", claim, [prior], False),
                ]
                for kind, candidate, evidence, accept in variants:
                    yield {
                        "id": f"{ticker}-{tag}-{year}-{kind}",
                        "kind": kind,
                        "question": f"What was {ticker}'s {name} for the fiscal year ended {current['period_end']}?",
                        "expected": expected,
                        "claim": candidate,
                        "evidence": evidence,
                        "accept": accept,
                    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("facts", type=Path, help="Directory with SEC Company Facts JSON named by ticker")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text("".join(json.dumps(row) + "\n" for row in build(args.facts)))
