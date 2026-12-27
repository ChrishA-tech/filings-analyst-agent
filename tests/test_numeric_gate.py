import pytest

from analyst import numeric_gate as gate
from analyst.agents import ask, build
from analyst.llm import HashEmbeddings, Usage
from analyst.retrieval import HybridIndex, to_documents

INCOME = """Consolidated statements of income (In millions)
Year ended June 30, | 2025 | 2024 | 2023
Total revenue | $281,724 | $245,122 | $211,915
Operating income | 128,528 | 109,433 | 88,523
Net income | $101,832 | $88,136 | $72,361"""
ASCENDING = "(in millions)\nYear Ended December 31, | 2024 | 2025\nNet income | $59,248 | $77,670"
NO_YEARS = "(in millions)\nNet income | $101,832 | $88,136"
STACKED = "(In millions)\nYear Ended June 30,\n2025\n2024\nNet income\n$101,832\n$88,136"


@pytest.mark.parametrize(
    ("claim", "passage", "expected"),
    [
        ("Net income for fiscal 2025 was $101,832 million.", INCOME, gate.SUPPORTED),
        ("Net income for fiscal 2025 was $101.8 billion.", INCOME, gate.SUPPORTED),
        ("Net income for fiscal 2024 was $88,136 million.", INCOME, gate.SUPPORTED),
        ("Net income for fiscal 2025 was $88,136 million.", INCOME, gate.UNSUPPORTED),  # last year's figure
        ("Net income for fiscal 2025 was $128,528 million.", INCOME, gate.UNSUPPORTED),  # another line
        ("Net income for fiscal 2025 was $141,832 million.", INCOME, gate.UNSUPPORTED),  # altered digit
        ("Net income for fiscal 2025 was $102.8 billion.", INCOME, gate.UNSUPPORTED),
        ("Net income in 2025 was $77,670 million.", ASCENDING, gate.SUPPORTED),  # newest year printed last
        ("Net income in 2025 was $59,248 million.", ASCENDING, gate.UNSUPPORTED),
        ("Net income in 2025 was $101,832 million.", NO_YEARS, gate.UNKNOWN),  # never guess the year
        ("Net income in 2025 was $101,832 million.", STACKED, gate.SUPPORTED),
        ("Net income in 2025 was $88,136 million.", STACKED, gate.UNSUPPORTED),
        ("Demand grew in 2025.", INCOME, gate.UNKNOWN),
        ("Net income rose from $88,136 million to $101,832 million.", INCOME, gate.UNKNOWN),
        ("Net income rose from $88,136 million to $999,999 million.", INCOME, gate.UNSUPPORTED),
    ],
)
def test_verdicts(claim, passage, expected):
    assert gate.check(claim, ["Unrelated text.", passage]).status == expected


def test_reports_the_passage_that_settles_it():
    assert gate.check("Net income for fiscal 2025 was $101,832 million.", ["Other text.", INCOME]).sources == [2]


def test_money_skips_years_dates_and_references():
    text = "As of June 30, 2025, Item 8 and Note 12 of the 10-K show $1.5 billion and 2,300 stores."
    assert [a.value for a in gate.money(text)] == [1.5e9, 2300.0]


def test_negative_amounts_are_not_confused_with_positive_ones():
    loss = "(in millions)\nYear ended December 31, | 2025 | 2024\nNet loss/income | $(500) | $700"
    assert gate.check("Net income in 2025 was $500 million.", [loss]).status != gate.SUPPORTED


class Scripted:
    """Always drafts the same claim, and approves everything when asked to verify."""

    def __init__(self, claim):
        self.claim, self.verifier_calls, self.usage = claim, 0, Usage()

    def chat(self, messages, temperature=0.0, max_tokens=700):
        import json

        if "VERIFIER" in messages[0]["content"]:
            self.verifier_calls += 1
            return json.dumps({"supported": True, "sources": [1]})
        return json.dumps({"answer": self.claim, "claims": [{"text": self.claim, "sources": [1]}]})


def _agent(claim, **options):
    meta = {"ticker": "AAA", "company": "Acme", "item": "8", "fiscal_year": "2025"}
    index = HybridIndex(
        to_documents([{"id": "x", "text": INCOME, "meta": meta}]), HashEmbeddings(), collection="gate-test"
    )
    llm = Scripted(claim)
    return ask(build(index, llm, **options), "What was Acme's net income for fiscal 2025?", "AAA"), llm


def test_agent_rejects_last_years_figure_that_a_lenient_model_accepts():
    wrong = "Net income for fiscal 2025 was $88,136 million."
    without, _ = _agent(wrong, rules=False)
    with_rules, llm = _agent(wrong)
    assert without["status"] == "answered"
    assert with_rules["status"] == "abstained"
    assert llm.verifier_calls == 0


def test_agent_accepts_a_right_figure_without_a_model_call():
    out, llm = _agent("Net income for fiscal 2025 was $101,832 million.")
    assert out["status"] == "answered"
    assert out["verdicts"][0]["checked_by"] == "rules"
    assert llm.verifier_calls == 0


def test_comparison_script_runs_offline(corpus, monkeypatch):
    from analyst.evals import build_cases
    from analyst.llm import FakeChat
    from analyst.pipeline import make
    from validation import claim_gate

    sec, chunks = corpus
    claims = claim_gate.build_claims(sec, chunks)
    assert {c["kind"] for c in claims} == {"true", "one digit altered", "another line's figure"}
    report = claim_gate.run(claims, FakeChat())
    accepted = report["summary"]["accepted"]["rules, then model"]
    assert accepted["one digit altered"] == 0

    index, llm, _ = make("fake", chunks=chunks)
    cases = [c for c in build_cases(sec) if c["category"].startswith("numeric")]
    agent = claim_gate.run_agent(index, llm, cases)
    assert {v["questions"] for v in agent["summary"].values()} == {len(cases)}
