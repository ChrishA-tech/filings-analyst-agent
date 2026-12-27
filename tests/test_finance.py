"""Finance analytics on a synthetic XBRL companyfacts fixture (no network, no LLM)."""

import math

from analyst import finance as F


def _dur(tag, rows):
    return {
        tag: {
            "units": {
                "USD": [
                    {
                        "start": f"{fy}-01-01",
                        "end": f"{fy}-12-31",
                        "val": val,
                        "accn": f"acc-{fy}",
                        "fy": fy,
                        "fp": "FY",
                        "form": "10-K",
                    }
                    for fy, val in rows
                ]
            }
        }
    }


def _inst(tag, rows):
    return {
        tag: {
            "units": {
                "USD": [
                    {"end": f"{fy}-12-31", "val": val, "accn": f"acc-{fy}", "fy": fy, "fp": "FY", "form": "10-K"}
                    for fy, val in rows
                ]
            }
        }
    }


def make_facts(rev, ni, oi, gp, assets, equity, liab, ca, cl, cfo, capex, rnd):
    g = {}
    for tag, series in [
        ("Revenues", rev),
        ("NetIncomeLoss", ni),
        ("OperatingIncomeLoss", oi),
        ("GrossProfit", gp),
        ("ResearchAndDevelopmentExpense", rnd),
        ("NetCashProvidedByUsedInOperatingActivities", cfo),
        ("PaymentsToAcquirePropertyPlantAndEquipment", capex),
    ]:
        g.update(_dur(tag, series))
    for tag, series in [
        ("Assets", assets),
        ("StockholdersEquity", equity),
        ("Liabilities", liab),
        ("AssetsCurrent", ca),
        ("LiabilitiesCurrent", cl),
    ]:
        g.update(_inst(tag, series))
    return {"facts": {"us-gaap": g}}


# Company A: revenue 100 -> 120 -> 150 over FY2024-2026
A = make_facts(
    rev=[(2024, 100), (2025, 120), (2026, 150)],
    ni=[(2024, 10), (2025, 18), (2026, 30)],
    oi=[(2024, 15), (2025, 24), (2026, 40)],
    gp=[(2024, 40), (2025, 50), (2026, 66)],
    assets=[(2024, 200), (2025, 230), (2026, 300)],
    equity=[(2024, 80), (2025, 100), (2026, 150)],
    liab=[(2024, 120), (2025, 130), (2026, 150)],
    ca=[(2024, 90), (2025, 110), (2026, 150)],
    cl=[(2024, 60), (2025, 55), (2026, 75)],
    cfo=[(2024, 20), (2025, 28), (2026, 45)],
    capex=[(2024, 8), (2025, 10), (2026, 12)],
    rnd=[(2024, 12), (2025, 14), (2026, 20)],
)
B = make_facts(
    rev=[(2026, 500)],
    ni=[(2026, 50)],
    oi=[(2026, 70)],
    gp=[(2026, 200)],
    assets=[(2026, 1000)],
    equity=[(2026, 400)],
    liab=[(2026, 600)],
    ca=[(2026, 300)],
    cl=[(2026, 150)],
    cfo=[(2026, 80)],
    capex=[(2026, 20)],
    rnd=[(2026, 60)],
)


def test_metrics_extracts_every_year():
    m = F.metrics(A)
    assert sorted(m) == ["2024", "2025", "2026"]
    assert m["2026"]["revenue"] == 150
    assert m["2026"]["net_income"] == 30
    assert m["2024"]["total_assets"] == 200


def test_ratios_are_exact():
    r = F.ratios(F.metrics(A)["2026"])
    assert math.isclose(r["net_margin"], 30 / 150)
    assert math.isclose(r["operating_margin"], 40 / 150)
    assert math.isclose(r["gross_margin"], 66 / 150)
    assert math.isclose(r["return_on_assets"], 30 / 300)
    assert math.isclose(r["return_on_equity"], 30 / 150)
    assert math.isclose(r["current_ratio"], 150 / 75)
    assert math.isclose(r["debt_to_equity"], 150 / 150)
    assert math.isclose(r["free_cash_flow"], 45 - 12)
    assert math.isclose(r["rnd_intensity"], 20 / 150)


def test_missing_input_is_none_not_fabricated():
    facts = {"facts": {"us-gaap": _dur("Revenues", [(2026, 100)])}}  # revenue only
    r = F.ratios(F.metrics(facts)["2026"])
    assert r["net_margin"] is None and r["current_ratio"] is None


def test_yoy_and_trend():
    t = F.trend(A, "revenue")
    assert t["2024"]["yoy"] is None
    assert math.isclose(t["2025"]["yoy"], 20 / 100)
    assert math.isclose(t["2026"]["yoy"], 30 / 120)


def test_compare_latest_common_year():
    c = F.compare({"A": A, "B": B})
    assert c["fiscal_year_by"] == {"A": "2026", "B": "2026"}
    assert c["rows"]["revenue"]["A"] == 150 and c["rows"]["revenue"]["B"] == 500
    assert math.isclose(c["rows"]["net_margin"]["B"], 50 / 500)


def test_detect_metric_prefers_longest_phrase():
    assert F.detect_metric("What was operating margin?") == "operating_margin"
    assert F.detect_metric("compare the revenue") == "revenue"
    assert F.detect_metric("return on equity") == "return_on_equity"
    assert F.detect_metric("what colour is the logo") is None


def test_value_for_metric_and_ratio():
    assert F.value_for(A, "net_income", "2026") == 30
    assert math.isclose(F.value_for(A, "net_margin", "2026"), 30 / 150)


def test_provenance_cites_tag_and_period():
    p = F.provenance(A, "revenue", "2026")
    assert p["tag"] == "Revenues" and p["end"] == "2026-12-31" and p["accn"] == "acc-2026"


def test_formatters():
    assert F.fmt_usd(1_500_000_000) == "$1.50B"
    assert F.fmt_ratio("net_margin", 0.2) == "20.0%"
    assert F.fmt_ratio("current_ratio", 2.0) == "2.00x"


NAMES = {"A": "Acme", "B": "Bolt"}
TOOL = F.make_tool({"A": A, "B": B}, NAMES)


def test_tool_compare_ranks_and_cites():
    r = TOOL("Compare the net margin of Acme and Bolt")
    assert r["status"] == "answered"
    assert "Acme" in r["answer"] and "leads" in r["answer"]  # 20% vs 10%
    assert r["citations"] and all(c["company"] in ("Acme", "Bolt") for c in r["citations"])


def test_tool_trend_series():
    r = TOOL("What was the revenue trend for Acme from 2024 to 2026?")
    assert r["status"] == "answered" and "rose" in r["answer"]
    assert "$100" in r["answer"] and "$150" in r["answer"] and "+50.0%" in r["answer"]


def test_tool_declines_single_lookup_and_offtopic():
    assert TOOL("What was Acme's net income in 2026?") is None  # single fact -> RAG path
    assert TOOL("What colour is the Acme logo?") is None


def test_eval_scoring_compare_and_trend():
    from analyst.evals import score

    comp = {"id": "c", "category": "compare", "truth_leader": "Bolt"}
    assert score(comp, {"status": "answered", "answer": "Bolt leads at $9B", "citations": []}, [])["correct"]
    assert not score(comp, {"status": "answered", "answer": "Acme leads", "citations": []}, [])["correct"]
    tr = {"id": "t", "category": "trend", "truth_direction": "rose"}
    assert score(tr, {"status": "answered", "answer": "revenue rose to $150", "citations": []}, [])["correct"]
    assert not score(tr, {"status": "abstained", "answer": "INSUFFICIENT_EVIDENCE", "citations": []}, [])["correct"]
