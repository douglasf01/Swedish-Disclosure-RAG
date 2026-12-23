"""Rule checks for the required facts of a question, so that most answers need no judge model.

A required fact is a dict:

    {"fact": "720 MSEK", "check": "number", "value": 720000000}
    {"fact": "27 augusti 2026", "check": "date", "value": "2026-08-27"}
    {"fact": "Per-Arne Blomquist", "check": "text", "any": ["Blomquist"]}

    number   some figure in the text equals `value` after rounding to the coarser precision
             of the two, and is at most 2.5 % from it, after scaling words such as "MSEK",
             "miljoner", "miljarder" and "billion". Without `value` it is read from `fact`
    date     the day and month of `value` appear in the text, in ISO form or with the month
             written out in Swedish or English. A year in the same phrase must match
    text     `fact`, or one of the strings in `any`, appears in the text, ignoring case,
             spacing and accents
    judge    a fact no string can show, such as a yes or no, or a reason. Left to the judge

The same checks also verify, before a question is saved, that its facts are in the source.
"""

from __future__ import annotations

import math
import re
import unicodedata

MONTHS = {
    "januari": 1, "january": 1, "jan": 1,
    "februari": 2, "february": 2, "feb": 2,
    "mars": 3, "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "maj": 5, "may": 5,
    "juni": 6, "june": 6, "jun": 6,
    "juli": 7, "july": 7, "jul": 7,
    "augusti": 8, "august": 8, "aug": 8,
    "september": 9, "sept": 9, "sep": 9,
    "oktober": 10, "october": 10, "okt": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}  # fmt: skip

SCALES = [
    (r"miljarder|miljard|mdkr|mdrkr|mdr|mdsek|bsek|billions?|bn", 1e9),
    (r"miljoner|miljon|mkr|mnkr|msek|meur|musd|mnok|mdkk|millions?|mln|mn", 1e6),
    (r"tusen|tkr|ksek|tsek|teur|tusd|thousand|k", 1e3),
]

# A figure: digits with spaces, non-breaking spaces or dots/commas as thousand separators,
# and an optional decimal part. "3 533 750 000", "287 999,61", "3.5", "1,205".
FIGURE = re.compile(r"(?<![\w.,])(-?\d{1,3}(?:[ \u00a0\u202f]\d{3})+|-?\d+)(?:[.,](\d+))?")


def fold(text: str) -> str:
    """Lower case, accents removed and spacing collapsed: 'Mörndal' and 'morndal' compare equal."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(text.replace("\u00a0", " ").replace("\u202f", " ").split())


def plain_figures(text: str) -> str:
    """Write figures one way: "−3,7" as "-3,7", and "3,533,750,000" or "1.234.567,8" with spaces.

    A comma or point between groups of three digits is a thousand separator when it appears
    twice, or when the other sign follows as the decimal sign. A single "1,205" stays as it
    is, since it may be either.
    """
    text = re.sub(r"[\u2013\u2212](?=\s?\d)", "-", text)

    def spaced(m: re.Match) -> str:
        figure, sep, other = m.group(0), m.group(1), "." if m.group(1) == "," else ","
        if figure.count(sep) >= 2 or other in figure:
            return figure.replace(sep, " ")
        return figure

    text = re.sub(r"(?<![\d.,])\d{1,3}(?:(,)\d{3})+(?:\.\d+)?(?![\d,])", spaced, text)
    return re.sub(r"(?<![\d.,])\d{1,3}(?:(\.)\d{3})+(?:,\d+)?(?![\d.])", spaced, text)


def figures(text: str) -> list[tuple[float, float]]:
    """Every figure in `text` as (value, step), also scaled by a unit word that follows it.

    The step is the precision the figure is written with: 1 for "36", 0.1 for "36,2",
    1000 for "288 000" and 0.1e9 for "3,5 miljarder". Two figures agree when they round to
    each other at the coarser of their steps.
    """
    text = plain_figures(text)
    out = []
    for m in FIGURE.finditer(text):
        whole = re.sub(r"[ \u00a0\u202f]", "", m.group(1))
        frac = m.group(2)
        readings = []
        if frac and len(frac) == 3 and not re.search(r"[ \u00a0\u202f]", m.group(1)):
            # "1,205" may be a thousand separator rather than a decimal sign. Keep both.
            readings.append((float(whole + frac), 1.0))
        if frac:
            readings.append((float(f"{whole}.{frac}"), 10.0 ** -len(frac)))
        else:
            zeros = len(whole) - len(whole.rstrip("0")) if whole.strip("-0") else 0
            readings.append((float(whole), 10.0**zeros))
        # The unit may follow a comparison figure in brackets: "49,6 (50,8) MSEK".
        after = re.sub(r"^\s*\([^)]{0,24}\)", "", fold(text[m.end() : m.end() + 40]))[:16]
        scale = 1.0
        for pattern, size in SCALES:
            if re.match(rf"\s*(?:sek |kr |eur |usd )?(?:{pattern})\b", after):
                scale = size
                break
        attached = text[m.end() : m.end() + 3].lower()
        if re.match(r"[mb]n?\b", attached):  # "SEK 300m" and "1,5bn", written onto the figure
            scale = 1e9 if attached[0] == "b" else 1e6
        for value, step in readings:
            out.append((value, step))
            if scale != 1.0:
                out.append((value * scale, step * scale))
    return out


def agree(a: tuple[float, float], b: tuple[float, float], relative: float = 0.025) -> bool:
    """Equal after rounding, or cutting off, to the coarser precision, and never 2.5 % apart.

    Cutting off covers an exact reference such as 398 877,558 shares written as 398 877.
    """
    (x, sx), (y, sy) = a, b
    if x == y:
        return True
    step = max(sx, sy)
    close = abs(x - y) <= step / 2 + 1e-9
    if step and not close and sx != sy:
        fine, coarse = (x, y) if sx < sy else (y, x)
        cut = math.trunc(fine / step + math.copysign(1e-9, fine)) * step
        close = abs(cut - coarse) <= 1e-6 * step
    return close and abs(x - y) <= relative * max(abs(x), abs(y))


def number_found(text: str, value: float, step: float = 0.0) -> bool:
    """Whether some figure in `text` agrees with `value`, sign aside.

    Costs and other negative items are written both ways: "-281 mkr" and "281 mkr".
    """
    exact = (abs(value), 0.0)  # also as an exact figure, which may be cut off
    return any(
        agree((abs(x), sx), (abs(value), step)) or agree((abs(x), sx), exact)
        for x, sx in figures(text)
    )


def dates(text: str) -> list[tuple[int | None, int, int]]:
    """(year or None, month, day) for every date written in `text`."""
    folded = fold(text)
    out = []
    for y, m, d in re.findall(r"\b(\d{4})-(\d{2})-(\d{2})\b", folded):
        out.append((int(y), int(m), int(d)))
    names = "|".join(sorted(MONTHS, key=len, reverse=True))
    for d, name, y in re.findall(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\.? ({names})\.?,? ?(\d{{4}})?", folded
    ):
        out.append((int(y) if y else None, MONTHS[name], int(d)))
    for name, d, y in re.findall(
        rf"\b({names})\.? (\d{{1,2}})(?:st|nd|rd|th)?,? ?(\d{{4}})?", folded
    ):
        out.append((int(y) if y else None, MONTHS[name], int(d)))
    return out


def date_found(text: str, iso: str) -> bool:
    y, m, d = (int(p) for p in iso.split("-"))
    return any(month == m and day == d and year in (None, y) for year, month, day in dates(text))


def text_found(text: str, fact: dict) -> bool:
    folded = fold(text)
    options = [fact["fact"], *fact.get("any", [])]
    return any(fold(o) in folded for o in options)


def found(text: str, fact: dict) -> bool | None:
    """Whether `text` states the required `fact`. None when only the judge can tell."""
    check = fact.get("check", "text")
    if check == "judge":
        return None
    if check == "number":
        written = figures(fact["fact"])
        value = fact.get("value")
        if value is None:
            if not written:
                raise ValueError(f"no figure in {fact['fact']!r}")
            value, step = max(written)
        else:
            # The precision of the figure as the fact writes it, if it writes the same one.
            same = [st for v, st in written if agree((v, st), (float(value), 0.0))]
            step = max(same, default=0.0)
        return number_found(text, float(value), step)
    if check == "date":
        return date_found(text, fact["value"])
    if check == "text":
        return text_found(text, fact)
    raise ValueError(f"unknown check {check!r}")


def check_all(text: str, required: list[dict]) -> list[bool | None]:
    return [found(text, f) for f in required]
