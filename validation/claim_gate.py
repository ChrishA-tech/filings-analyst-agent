"""Can a checker tell a true figure from a wrong one? Compare the rule gate, a model, and both together.

Each true claim is built from an XBRL value tagged in the filing. Three wrong versions are made from it: one
digit altered, last year's figure, and another line's figure. Every claim is judged against the same passages.

    python validation/claim_gate.py --out results/claims.json                 rules only, no model needed
    python validation/claim_gate.py --model qwen2.5:3b --agent --out results/claims.json

--agent also answers each question end to end with no check, the model check, and the rules-then-model check. The
three share every reply to an identical prompt, so they start from the same draft.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyst import config as C
from analyst import numeric_gate as gate
from analyst.agents import VERIFIER, _sources, ask, build, parse_json
from analyst.evals import NUMERIC, NUMERIC_NEW, build_cases, evidence_hit, numeric_correct
from analyst.retrieval import bm25_index, load_rows, to_documents
from analyst.sec import fy_fact

KINDS = ("true", "one digit altered", "last year's figure", "another line's figure")


def _previous(facts: dict, tags, accession: str, report_date: str, instant: bool) -> float | None:
    """The comparative figure for the year before, as tagged in the same filing."""
    end = date.fromisoformat(report_date)
    for tag in tags:
        for u in facts.get("facts", {}).get("us-gaap", {}).get(tag, {}).get("units", {}).get("USD", []):
            gap = (end - date.fromisoformat(u["end"])).days
            days = (date.fromisoformat(u["end"]) - date.fromisoformat(u["start"])).days if "start" in u else None
            right_length = days is None if instant else days is not None and 350 <= days <= 380
            if u.get("accn") == accession and 350 <= gap <= 380 and right_length:
                return float(u["val"])
    return None


def _altered(value: float) -> float:
    """Change the second digit, which keeps the size plausible."""
    millions = str(abs(round(value / 1e6)))
    digit = str((int(millions[1]) + 3) % 10) if len(millions) > 1 else ""
    return float(millions[0] + digit + millions[2:]) * 1e6 * (1 if value >= 0 else -1)


def _sentence(name: str, label: str, when: str, value: float) -> str:
    return f"{name}'s {label} {when} was ${round(value / 1e6):,} million."


def build_claims(sec_dir: Path, chunks: Path) -> list[dict]:
    meta = json.loads((sec_dir / "meta.json").read_text())
    docs = to_documents(load_rows(chunks))
    claims = []
    for ticker, m in meta.items():
        facts = json.loads((sec_dir / f"{ticker}_facts.json").read_text())
        search = bm25_index([d for d in docs if d.metadata["ticker"] == ticker], C.TOP_K)
        values = {}
        for label, tags, instant in (*NUMERIC, *NUMERIC_NEW):
            values[label] = (
                fy_fact(facts, tags, m["accession"], m["report_date"], instant),
                _previous(facts, tags, m["accession"], m["report_date"], instant),
                instant,
            )
        names = [n for n, v in values.items() if v[0] is not None and v[0] > 0]
        for i, label in enumerate(names):
            value, previous, instant = values[label]
            when = f"as of {m['report_date']}" if instant else f"for the fiscal year ended {m['report_date']}"
            found = search.invoke(f"What was {m['name']}'s {label} {when}?")[: C.TOP_K]
            if not evidence_hit({"truth": value}, found):
                continue  # without the figure in the passages, rejecting the true claim would be right
            other = values[names[(i + 1) % len(names)]][0]
            options = zip(KINDS, (value, _altered(value), previous, other), strict=True)
            for kind, amount in options:
                if amount is None or (kind != "true" and round(amount / 1e6) == round(value / 1e6)):
                    continue
                claims.append(
                    {"ticker": ticker, "line": label, "kind": kind, "docs": found,
                     "text": _sentence(m["name"], label, when, amount)}
                )  # fmt: skip
    return claims


def model_verdict(llm, claim: dict) -> bool:
    """The agent's own verifier prompt, unchanged."""
    user = f"SOURCES:\n{_sources(claim['docs'])}\n\nCLAIM: {claim['text']}"
    reply = llm.chat([{"role": "system", "content": VERIFIER}, {"role": "user", "content": user}], max_tokens=150)
    return bool(parse_json(reply).get("supported"))


def run(claims: list[dict], llm=None) -> dict:
    rows = []
    for c in claims:
        v = gate.check(c["text"], [d.page_content for d in c["docs"]])
        row = {k: c[k] for k in ("ticker", "line", "kind", "text")} | {"gate": v.status, "reason": v.reason}
        if llm:
            start = time.perf_counter()
            row["model"] = model_verdict(llm, c)
            row["model_seconds"] = round(time.perf_counter() - start, 1)
        rows.append(row)
    return {"claims": len(rows), "summary": summarise(rows), "rows": rows}


def summarise(rows: list[dict]) -> dict:
    """Accepted counts for each kind of claim. Only true claims should be accepted."""
    checkers = {"rules alone": lambda r: r["gate"] == gate.SUPPORTED}
    if rows and "model" in rows[0]:
        checkers["model alone"] = lambda r: r["model"]
        checkers["rules, then model"] = lambda r: (
            r["model"] if r["gate"] == gate.UNKNOWN else r["gate"] == gate.SUPPORTED
        )
    by_kind = {k: [r for r in rows if r["kind"] == k] for k in KINDS}
    return {
        "tried": {k: len(v) for k, v in by_kind.items()},
        "accepted": {n: {k: sum(map(f, v)) for k, v in by_kind.items()} for n, f in checkers.items()},
        "left to the model": sum(r["gate"] == gate.UNKNOWN for r in rows),
    }


class Remembering:
    """Reuse the reply when a prompt has been sent before."""

    def __init__(self, llm):
        self.llm, self.replies = llm, {}

    def chat(self, messages, temperature=0.0, max_tokens=700):
        key = json.dumps([messages, temperature, max_tokens])
        if key not in self.replies:
            self.replies[key] = self.llm.chat(messages, temperature=temperature, max_tokens=max_tokens)
        return self.replies[key]


class Counting:
    def __init__(self, llm):
        self.llm, self.calls = llm, 0

    def chat(self, *args, **kwargs):
        self.calls += 1
        return self.llm.chat(*args, **kwargs)


VARIANTS = {
    "no check": {"verify": False},
    "model check": {"verify": True, "rules": False},
    "rules, then model": {"verify": True, "rules": True},
}


def run_agent(index, llm, cases: list[dict]) -> dict:
    shared = Remembering(llm)
    out = []
    for name, options in VARIANTS.items():
        counted = Counting(shared)
        app = build(index, counted, **options)
        for case in cases:
            before = counted.calls
            answer = ask(app, case["question"], case["ticker"])
            out.append(
                {"variant": name, "id": case["id"], "truth": case["truth"], "status": answer["status"],
                 "answer": answer["answer"][:400], "correct": answer["status"] == "answered"
                 and numeric_correct(answer["answer"], case["truth"], tol=0.001),
                 "evidence": evidence_hit(case, answer["docs"] or []), "calls": counted.calls - before,
                 "verdicts": [{k: v.get(k) for k in ("text", "supported", "checked_by", "reason")}
                              for v in answer["verdicts"] or []]}
            )  # fmt: skip
    summary = {}
    for name in VARIANTS:
        rows = [r for r in out if r["variant"] == name]
        summary[name] = {
            "questions": len(rows),
            "right": sum(r["correct"] for r in rows),
            "wrong": sum(r["status"] == "answered" and not r["correct"] for r in rows),
            "no answer": sum(r["status"] != "answered" for r in rows),
            "model calls": sum(r["calls"] for r in rows),
        }
    return {"summary": summary, "rows": out}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--model")
    parser.add_argument("--agent", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    llm = None
    if args.model:
        from analyst.llm import OpenAICompat

        llm = OpenAICompat("ollama", chat_model=args.model)
    report = {"model": args.model, **run(build_claims(C.DATA / "sec", C.DATA / "chunks.jsonl"), llm)}
    if args.agent:
        from analyst.pipeline import make

        index, agent_llm, _ = make("ollama", chat_model=args.model)
        report["agent"] = run_agent(index, agent_llm, [c for c in build_cases() if c["category"].startswith("numeric")])
    print("REPORT " + json.dumps(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
