"""Run a real generative model on a frozen, structured SEC fact retrieval task."""

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.request import Request, urlopen

from build_cases import fiscal_fact, source

ROOT = Path(__file__).resolve().parent
ISSUERS = {"JPM": 19617, "PEP": 77476, "IBM": 51143, "DIS": 1744489, "ORCL": 1341439}
METRICS = {
    "Assets": "total assets",
    "NetIncomeLoss": "net income",
    "OperatingIncomeLoss": "operating income",
    "AssetsCurrent": "current assets",
    "PaymentsOfDividends": "cash dividends paid",
}
YEARS = (2022, 2023, 2024)
EXPANDED_ISSUERS = {
    "COST": 909832,
    "WMT": 104169,
    "KO": 21344,
    "PG": 80424,
    "HD": 354950,
    "JNJ": 200406,
    "CVX": 93410,
    "XOM": 34088,
    "MCD": 63908,
    "CAT": 18230,
    "NKE": 320187,
    "UPS": 1090727,
    "ADBE": 796343,
    "TXN": 97476,
    "INTU": 896878,
}


def freeze(folder, expanded=False):
    corpus, cases = [], []
    issuers = EXPANDED_ISSUERS if expanded else ISSUERS
    years = range(2020, 2025) if expanded else YEARS
    tags = ("Assets", "NetIncomeLoss", "AssetsCurrent") if expanded else ("Assets", "NetIncomeLoss")
    for ticker, cik in issuers.items():
        data = json.loads((folder / f"{ticker}.json").read_text())
        if data["cik"] != cik:
            raise ValueError(f"CIK mismatch for {ticker}")
        issuer_years = range(2021, 2026) if expanded and ticker == "JNJ" else years
        issuer_tags = ("Assets", "OperatingIncomeLoss", "AssetsCurrent") if expanded and ticker == "CAT" else tags
        for year in issuer_years:
            for tag in issuer_tags:
                instant = tag in {"Assets", "AssetsCurrent"}
                fact = source(ticker, tag, fiscal_fact(data, tag, year, instant=instant))
                doc_id = f"{ticker}-{year}-{tag}"
                doc = {"doc": doc_id, "year": year, **fact}
                corpus.append(doc)
                cases.append(
                    {
                        "question": f"What was {ticker}'s {METRICS[tag]} in fiscal {year}?",
                        "issuer": ticker,
                        "metric": tag,
                        "year": year,
                        "expected_doc": doc_id,
                        "expected_value": fact["value"],
                    }
                )
            missing = (
                "PaymentsOfDividends" if expanded and (year % 2 == 0 or ticker == "CAT") else "OperatingIncomeLoss"
            )
            cases.append(
                {
                    "question": f"What was {ticker}'s {METRICS[missing]} in fiscal {year}?",
                    "issuer": ticker,
                    "metric": missing,
                    "year": year,
                    "expected_doc": None,
                    "expected_value": None,
                }
            )
    return {"corpus": corpus, "cases": cases}


def tokens(text):
    return Counter(re.findall(r"[a-z0-9]+", text.lower()))


def describe(doc):
    return f"{doc['issuer']} {METRICS[doc['metric']]} fiscal {doc['year']}"


def retrieve(corpus, case):
    query = tokens(case["question"])
    documents = [doc for doc in corpus if doc["issuer"] == case["issuer"]]
    return sorted(documents, key=lambda doc: -sum((query & tokens(describe(doc))).values()))[:3]


def generate(endpoint, model, question, docs):
    evidence = "\n".join(
        f"{idx}. {describe(doc)}: {Decimal(doc['value']) / 1000000} USD million" for idx, doc in enumerate(docs, 1)
    )
    prompt = (
        "Answer using only the numbered evidence. Match company, metric and fiscal year exactly. "
        'Return JSON only: {"amount": <number in USD million>, "source": <evidence number>}. '
        'If the evidence is insufficient return {"abstain": true}.\n'
        f"Evidence:\n{evidence}\nQuestion: {question}"
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": 42,
        "max_tokens": 96,
        "response_format": {"type": "json_object"},
    }
    headers = {"Content-Type": "application/json"}
    if os.environ.get("SEC_EVAL_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["SEC_EVAL_API_KEY"]
    request = Request(endpoint.rstrip("/") + "/chat/completions", json.dumps(payload).encode(), headers)
    with urlopen(request, timeout=90) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def parse(raw, docs):
    try:
        obj = json.loads(raw, parse_float=Decimal)
        if obj.get("abstain") is True:
            return "abstain", None, None
        number = Decimal(str(obj["amount"])) * 1000000
        index = obj["source"]
        if not number.is_finite() or type(index) is not int or not 1 <= index <= len(docs):
            return "invalid", None, None
        return "answer", number, docs[index - 1]
    except (ValueError, AttributeError, KeyError, TypeError, InvalidOperation):
        return "invalid", None, None


def gate(case, status, value, doc):
    if status != "answer":
        return False
    return (doc["issuer"], doc["metric"], doc["year"], doc["value"]) == (
        case["issuer"],
        case["metric"],
        case["year"],
        value,
    )


def score(case, status, value=None, doc=None):
    if case["expected_doc"] is None:
        return (
            "correct_abstention"
            if status == "abstain"
            else ("unsupported_answer" if status == "answer" else "invalid_response")
        )
    if status == "abstain":
        return "false_abstention"
    if status != "answer":
        return "invalid_response"
    if doc["doc"] == case["expected_doc"] and value == case["expected_value"]:
        return "correct_cited_answer"
    return "unsupported_answer"


def run(fixture, endpoint, model, out, workers=1):
    raw_fixture = fixture.read_bytes()
    dataset = json.loads(raw_fixture)
    counts = {name: Counter() for name in ("retrieval_only", "ungated_llm", "gated_llm")}
    retrieval_hits = 0

    def respond(case):
        docs = retrieve(dataset["corpus"], case)
        return docs, generate(endpoint, model, case["question"], docs)

    with ThreadPoolExecutor(max_workers=workers) as pool, (out / "live_traces.jsonl").open("w") as trace:
        for case, (docs, raw) in zip(dataset["cases"], pool.map(respond, dataset["cases"]), strict=True):
            retrieval_hits += any(doc["doc"] == case["expected_doc"] for doc in docs)
            status, value, cited = parse(raw, docs)
            accepted = gate(case, status, value, cited)
            top = docs[0]
            results = {
                "retrieval_only": score(case, "answer", top["value"], top),
                "ungated_llm": score(case, status, value, cited),
                "gated_llm": score(case, "answer" if accepted else "abstain", value, cited),
            }
            for name, verdict in results.items():
                counts[name][verdict] += 1
            trace.write(
                json.dumps(
                    {
                        "question": case["question"],
                        "raw_response": raw,
                        "expected_doc": case["expected_doc"],
                        "retrieved_docs": [doc["doc"] for doc in docs],
                        "gate_accepted": accepted,
                        "results": results,
                    }
                )
                + "\n"
            )
            trace.flush()
    (out / "live_results.json").write_text(
        json.dumps(
            {
                "model": model,
                "fixture_sha256": hashlib.sha256(raw_fixture).hexdigest(),
                "cases": len(dataset["cases"]),
                "retrieval_hits_on_answerable": retrieval_hits,
                "results": counts,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-from", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18459/v1")
    parser.add_argument("--model", default="qwen2.5-0.5b-instruct-q4_k_m")
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    output = ROOT / "expanded" if args.expanded else ROOT
    output.mkdir(exist_ok=True)
    fixture = output / "live_cases.json"
    if args.freeze_from:
        fixture.write_text(json.dumps(freeze(args.freeze_from, args.expanded), indent=2) + "\n")
    else:
        run(fixture, args.endpoint, args.model, output, args.workers)
