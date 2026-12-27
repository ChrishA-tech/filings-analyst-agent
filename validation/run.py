"""Replay structured SEC numeric claims through three verification controls."""

import hashlib
import json
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEYS = ("issuer", "metric", "period_end", "currency")
SCALES = {"unit": 1, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}


def amount(claim):
    try:
        value = Decimal(claim["amount"]) * SCALES[claim["scale"]]
    except (InvalidOperation, KeyError, TypeError):
        return None
    return value if value.is_finite() else None


def amount_only(case):
    value = amount(case["claim"])
    return any(value == fact["value"] for fact in case["evidence"])


def structured_gate(case):
    claim = case["claim"]
    expected = case["expected"]
    if any(claim.get(key) != expected[key] for key in KEYS):
        return False
    accession = claim.get("accession")
    value = amount(claim)
    if not accession or value is None:
        return False
    matches = {
        fact["value"]
        for fact in case["evidence"]
        if fact["accession"] == accession and all(fact[key] == expected[key] for key in KEYS)
    }
    return matches == {value}


def evaluate(cases):
    policies = {"pass_through": lambda _: True, "amount_only": amount_only, "structured_gate": structured_gate}
    results = defaultdict(
        lambda: defaultdict(lambda: {"accepted_valid": 0, "false_accept": 0, "false_reject": 0, "rejected_invalid": 0})
    )
    for case in cases:
        for policy, check in policies.items():
            accepted = check(case)
            if case["accept"]:
                key = "accepted_valid" if accepted else "false_reject"
            else:
                key = "false_accept" if accepted else "rejected_invalid"
            results[policy]["all"][key] += 1
            results[policy][case["kind"]][key] += 1
    return results


def replay_saved_traces(results):
    def read(path):
        return {row["id"]: row for row in map(json.loads, path.read_text().splitlines())}

    verified = read(results / "eval_ollama_verifier.jsonl")
    baseline = read(results / "eval_ollama_no_verifier.jsonl")
    if verified.keys() != baseline.keys():
        raise ValueError("Unpaired saved evaluations")
    slices = defaultdict(
        lambda: {
            "count": 0,
            "verified_correct": 0,
            "baseline_correct": 0,
            "verification_helped": 0,
            "verification_hurt": 0,
        }
    )
    for key, a in verified.items():
        b = baseline[key]
        if a["category"] != b["category"]:
            raise ValueError(f"Mismatched categories for {key}")
        for group in ("all", a["category"]):
            metrics = slices[group]
            metrics["count"] += 1
            metrics["verified_correct"] += int(a["correct"])
            metrics["baseline_correct"] += int(b["correct"])
            metrics["verification_helped"] += int(a["correct"] and not b["correct"])
            metrics["verification_hurt"] += int(b["correct"] and not a["correct"])
    return slices


if __name__ == "__main__":
    raw = (ROOT / "cases.jsonl").read_bytes()
    cases = list(map(json.loads, raw.splitlines()))
    if len({row["id"] for row in cases}) != len(cases):
        raise ValueError("Duplicate case identifier")
    payload = {
        "fixture_sha256": hashlib.sha256(raw).hexdigest(),
        "cases": len(cases),
        "controlled_numeric_replay": evaluate(cases),
        "saved_ollama_trace_replay": replay_saved_traces(ROOT.parent / "results"),
    }
    (ROOT / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
