"""Check a numeric claim against the retrieved tables with rules, before asking a model.

A language model used as a checker is slow, and it can confuse a figure with last year's column or with a
neighbouring line. For a claim such as "Net income for fiscal 2025 was $112,010 million" the answer is in a
table row, so this module reads the row. It returns one of three verdicts:

    supported    the claimed line, year and amount are in a retrieved table
    unsupported  the amount is absent, or belongs to another year or another line
    unknown      the rules cannot tell; the model decides
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SUPPORTED, UNSUPPORTED, UNKNOWN = "supported", "unsupported", "unknown"

# Line items as filings print them. Patterns match a whole row label, so "Total current assets" is not "Total assets".
_OWNERS = r"(?:stock|share|shareowner|stockowner)(?:holders?|owners?|s)?"
_ATTRIBUTABLE = r"(?: attributable to .*| applicable to .*| including noncontrolling interests?)?"
METRICS = {
    "revenue": r"(?:total |consolidated |net )*(?:net )?(?:operating )?(?:revenues?|sales)(?: and other(?: income)?)?(?:,? net)?"
    r"|sales to customers|total sales and revenues",
    "net income": rf"(?:consolidated )?(?:net (?:income|earnings)|net \(?loss\)? ?/? ?(?:income|earnings)|profit)"
    rf"(?: \(loss\)|/\(loss\))?{_ATTRIBUTABLE}",
    "total assets": r"total assets",
    "operating income": r"(?:total |consolidated )?(?:operating (?:income|profit|earnings)|(?:income|earnings|profit) from operations)"
    r"(?: \(loss\)|/\(loss\))?",
    "cash and cash equivalents": r"(?:total )?cash and cash equivalents(?:,? at end of (?:the )?(?:period|year))?",
    "stockholders' equity": rf"total (?:[\w.&' ]+ )?{_OWNERS}'? ?'?s?'? ?(?:equity|investment)(?: \(deficit\))?|total equity",
}
_CLAIMED = {  # how a sentence names the same lines; the first match wins, so specific phrases come first
    "cash and cash equivalents": r"cash and cash equivalents",
    "stockholders' equity": r"(?:stock|share)(?:holders?|owners?)'?s?'? equity",
    "total assets": r"total assets",
    "operating income": r"operating (?:income|profit|earnings)|income from operations",
    "net income": r"net (?:income|earnings)",
    "revenue": r"(?:total |net )(?:revenues?|sales)|\brevenues?\b",
}
_SCALE = {"trillion": 1e12, "billion": 1e9, "bn": 1e9, "million": 1e6, "thousand": 1e3}
_MONEY = re.compile(
    r"(\$)?\s?(\(?-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|\(?-?\d+(?:\.\d+)?)\)?\s*(trillion|billion|bn|million|thousand)?", re.I
)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
_DATES = re.compile(rf"\b(?:19|20)\d{{2}}-\d{{2}}-\d{{2}}\b|\b{_MONTH}\.? \d{{1,2}},?", re.I)
_REFERENCES = re.compile(r"\b(?:item|note|form|page|fy|10-k)\s*\d+\w*|\b10-k\b", re.I)


@dataclass(frozen=True)
class Amount:
    value: float
    tolerance: float  # half of the last digit shown, so "$478.8 billion" matches 478,834 million
    has_unit: bool


@dataclass
class Row:
    label: str
    amounts: list[float]
    years: list[str]
    scales: tuple[float, ...]


@dataclass(frozen=True)
class Verdict:
    status: str
    reason: str
    sources: list[int] = field(default_factory=list)


def _tidy(text: str) -> str:
    return text.replace("\u2019", "'").replace("\u2018", "'").replace("\xa0", " ")


def money(text: str) -> list[Amount]:
    """Amounts in a sentence, without years, dates and references such as "Item 8"."""
    text = _YEAR.sub(" ", _REFERENCES.sub(" ", _DATES.sub(" ", _tidy(text))))
    found = []
    for dollar, number, unit in _MONEY.findall(text):
        if not dollar and not unit and "," not in number:
            continue
        scale = _SCALE.get(unit.lower(), 1.0)
        digits = number.strip("(-").replace(",", "")
        decimals = len(digits.partition(".")[2])
        sign = -1 if number.startswith(("(", "-")) else 1
        found.append(Amount(sign * float(digits) * scale, 0.5 * 10**-decimals * scale, bool(unit)))
    return found


def _metric(label: str) -> str | None:
    label = re.sub(r"\s*\((?:\d+|[a-z])\)|[*:]|\s*\((?:note|in|see)[^)]*\)", "", _tidy(label).lower())
    label = re.sub(r"\s+", " ", label).strip(" .,")
    return next((name for name, pattern in METRICS.items() if re.fullmatch(pattern, label)), None)


def _cell(text: str) -> float | None:
    """The number in a table cell, or None for text, percentages and dashes."""
    m = re.fullmatch(r"\$?\s*(\()?\s*\$?\s*(-?\d{1,3}(?:,\d{3})+|-?\d+)(\.\d+)?\s*\)?", text.strip())
    if not m:
        return None
    value = float(m[2].replace(",", "") + (m[3] or ""))
    return -value if m[1] else value


def rows(passage: str) -> list[Row]:
    """Rebuild table rows and their year columns. Some filings put every cell on its own line."""
    text = _tidy(passage)
    declared = re.search(r"\b(?:in|\$) (millions|thousands|billions)\b", text, re.I)
    scales = (_SCALE[declared[1].lower()[:-1]],) if declared else (1e6, 1e3)
    out: list[Row] = []
    years: list[str] = []
    header_open = False
    for line in filter(None, (raw.strip() for raw in text.splitlines())):
        cells = [c.strip() for c in line.split("|") if c.strip()]
        bare = _DATES.sub("", line)
        if _YEAR.search(line) and not re.search(r"\d", _YEAR.sub("", bare)) and len(line) < 160:
            years = (years if header_open else []) + _YEAR.findall(line)
            header_open = True
            continue
        if not re.search(r"[A-Za-z]", line):  # numbers only: they continue the row above
            if out and out[-1].label:
                out[-1].amounts += [v for v in map(_cell, cells) if v is not None]
            header_open = False
            continue
        if re.search(r"\d", line) or not header_open:
            header_open = False
        out.append(Row(cells[0], [v for v in map(_cell, cells[1:]) if v is not None], years, scales))
    return out


def _equal(amount: Amount, cell: float, scales: tuple[float, ...]) -> bool:
    if not amount.has_unit and abs(amount.value - cell) <= amount.tolerance:
        return True  # copied exactly as printed, without a unit
    return any(abs(amount.value - cell * s) <= amount.tolerance for s in scales)


def check(claim: str, passages: list[str]) -> Verdict:
    """Judge one claim. ``sources`` are the 1-based numbers of the passages that settle it."""
    amounts = money(claim)
    if not amounts:
        return Verdict(UNKNOWN, "no amount to check")
    text = _tidy(claim).lower()
    metric = next((name for name, pattern in _CLAIMED.items() if re.search(pattern, text)), None)
    years = set(_YEAR.findall(claim))
    if len(amounts) > 1 or metric is None or len(years) != 1:
        missing = [a for a in amounts if not any(_present(a, p) for p in passages)]
        if missing:
            return Verdict(UNSUPPORTED, "an amount in the claim is not in any retrieved passage")
        return Verdict(UNKNOWN, "the claim is not a single figure for one line and year")
    amount, year = amounts[0], years.pop()

    right, other_year, other_line = [], [], []
    unclear = False
    for number, passage in enumerate(passages, start=1):
        for row in rows(passage):
            hits = [i for i, cell in enumerate(row.amounts) if _equal(amount, cell, row.scales)]
            if not hits:
                continue
            line = _metric(row.label)
            if line is None:
                unclear = True
            elif line != metric:
                other_line.append(number)
            elif len(row.amounts) < len(row.years) or not row.years or max(hits) >= len(row.years):
                unclear = True
            elif any(row.years[i] == year for i in hits):
                right.append(number)
            else:
                other_year.append(number)
    if right:
        return Verdict(SUPPORTED, f"{metric} for {year} matches a table row", sorted(set(right)))
    if other_year:
        return Verdict(UNSUPPORTED, f"the amount is {metric} for another year", sorted(set(other_year)))
    if not any(_present(amount, p) for p in passages):
        return Verdict(UNSUPPORTED, "the amount is not in any retrieved passage")
    if other_line and not unclear and not any(_in_prose(amount, p) for p in passages):
        return Verdict(UNSUPPORTED, "the amount belongs to another line", sorted(set(other_line)))
    return Verdict(UNKNOWN, "the amount appears, but not in a row the rules can read")


def _in_prose(amount: Amount, passage: str) -> bool:
    return any(a.has_unit and abs(a.value - amount.value) <= amount.tolerance + a.tolerance for a in money(passage))


def _present(amount: Amount, passage: str) -> bool:
    """Whether the amount appears anywhere, at any scale a filing might use."""
    if _in_prose(amount, passage):
        return True
    numbers = {float(n.replace(",", "")) for n in re.findall(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", passage)}
    return any(abs(abs(amount.value) - n * s) <= amount.tolerance for n in numbers for s in (1.0, 1e3, 1e6, 1e9))
