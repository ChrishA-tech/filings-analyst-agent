import json, pathlib, tempfile
from trace_eval.build_dataset import label, numbers, evidence_contains_answer, main

def row(**k):
    base = dict(category="numeric", status="answered", correct=True, claims=1, supported=1, answer="x", verdict_rows=[])
    base.update(k); return base

def test_labels():
    assert label(row()) == "correct_answer"
    assert label(row(status="abstained", correct=False, supported=0)) == "false_abstain"
    assert label(row(correct=False)) == "wrong_answer_verified"
    assert label(row(correct=False, supported=0)) == "wrong_answer_unverified"
    assert label(row(category="unanswerable", correct=True)) == "correct_refusal"
    assert label(row(category="adversarial", correct=False)) == "failed_refusal"

def test_numbers_ignores_years_and_small():
    assert numbers("revenue $478,834 million in 2026, up 5%") == {"478834"}

def test_evidence_check():
    r = row(answer="Revenue was $1,234 million.", verdict_rows=[{"evidence": "Total 1,234 | 900"}])
    assert evidence_contains_answer(r) is True
    r["verdict_rows"] = [{"evidence": "tax table 22,487"}]
    assert evidence_contains_answer(r) is False

def test_full_build_counts():
    out = pathlib.Path(tempfile.mkdtemp())
    rows = main("data", out)
    assert len(rows) == 350 and (out / "REPORT.md").exists()
