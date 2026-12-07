"""Run a real generative model on a frozen, structured SEC fact retrieval task."""
import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.request import Request, urlopen

from build_cases import fiscal_fact, source

ROOT = Path(__file__).resolve().parent
ISSUERS = {"JPM": 19617, "PEP": 77476, "IBM": 51143, "DIS": 1744489, "ORCL": 1341439}
METRICS = {"Assets": "total assets", "NetIncomeLoss": "net income",
           "OperatingIncomeLoss": "operating income"}
YEARS = (2022, 2023, 2024)


def freeze(folder):
    corpus, cases = [], []
    for ticker, cik in ISSUERS.items():
        data = json.loads((folder / f"{ticker}.json").read_text())
        if data["cik"] != cik:
            raise ValueError(f"CIK mismatch for {ticker}")
        for year in YEARS:
            for tag in ("Assets", "NetIncomeLoss"):
                fact = source(ticker, tag, fiscal_fact(data, tag, year))
                doc_id = f"{ticker}-{year}-{tag}"
                doc = {"doc": doc_id, "year": year, **fact}
                corpus.append(doc)
                cases.append({"question": f"What was {ticker}'s {METRICS[tag]} in fiscal {year}?",
                              "issuer": ticker, "metric": tag, "year": year,
                              "expected_doc": doc_id, "expected_value": fact["value"]})
            cases.append({"question": f"What was {ticker}'s operating income in fiscal {year}?",
                          "issuer": ticker, "metric": "OperatingIncomeLoss", "year": year,
                          "expected_doc": None, "expected_value": None})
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
        f"{idx}. {describe(doc)}: {Decimal(doc['value']) / 1000000} USD million"
        for idx, doc in enumerate(docs, 1)
    )
    prompt = ("Answer using only the numbered evidence. Match company, metric and fiscal year exactly. "
              'Return JSON only: {"amount": <number in USD million>, "source": <evidence number>}. '
              'If the evidence is insufficient return {"abstain": true}.\n'
              f"Evidence:\n{evidence}\nQuestion: {question}")
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "seed": 42, "max_tokens": 96,
               "response_format": {"type": "json_object"}}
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
        case["issuer"], case["metric"], case["year"], value)


def score(case, status, value=None, doc=None):
    if case["expected_doc"] is None:
        return "correct_abstention" if status == "abstain" else (
            "unsupported_answer" if status == "answer" else "invalid_response")
    if status == "abstain":
        return "false_abstention"
    if status != "answer":
        return "invalid_response"
    if doc["doc"] == case["expected_doc"] and value == case["expected_value"]:
        return "correct_cited_answer"
    return "unsupported_answer"


def run(fixture, endpoint, model, out):
    raw_fixture = fixture.read_bytes()
    dataset = json.loads(raw_fixture)
    counts = {name: Counter() for name in ("retrieval_only", "ungated_llm", "gated_llm")}
    retrieval_hits = 0
    with (out / "live_traces.jsonl").open("w") as trace:
        for case in dataset["cases"]:
            docs = retrieve(dataset["corpus"], case)
            retrieval_hits += any(doc["doc"] == case["expected_doc"] for doc in docs)
            raw = generate(endpoint, model, case["question"], docs)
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
            trace.write(json.dumps({"question": case["question"], "raw_response": raw,
                                    "expected_doc": case["expected_doc"],
                                    "retrieved_docs": [doc["doc"] for doc in docs],
                                    "gate_accepted": accepted, "results": results}) + "\n")
    (out / "live_results.json").write_text(json.dumps({
        "model": model, "fixture_sha256": hashlib.sha256(raw_fixture).hexdigest(),
        "cases": len(dataset["cases"]), "retrieval_hits_on_answerable": retrieval_hits,
        "results": counts,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-from", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18459/v1")
    parser.add_argument("--model", default="qwen2.5-0.5b-instruct-q4_k_m")
    args = parser.parse_args()
    fixture = ROOT / "live_cases.json"
    if args.freeze_from:
        fixture.write_text(json.dumps(freeze(args.freeze_from), indent=2) + "\n")
    else:
        run(fixture, args.endpoint, args.model, ROOT)
