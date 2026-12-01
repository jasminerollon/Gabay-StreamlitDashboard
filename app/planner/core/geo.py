"""Match area rows (region/province names or codes) to PH boundary features.

Boundaries: app/assets/geo/ph_*.geojson, built by scripts/build_ph_boundaries.py from
PSGC 4Q 2023 (17 regions, pre-Negros Island Region, as used for REG in FLEMMS 2024).
Each feature carries `psgc`, `reg_code`, `name` and, for provinces, `prv_code`.
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

ATTRIBUTION = ("Boundaries: PSA / NAMRIA via OCHA HDX (CC BY-IGO 3.0), PSGC 4Q 2023, "
               "processed by faeldon/philippines-json-maps (MIT).")

# --------------------------------------------------------------------------- regions
_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv-a": 4, "iva": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8,
          "ix": 9, "x": 10, "xi": 11, "xii": 12, "xiii": 16}
_REGION_WORDS = [   # checked in order: specific phrases first
    (("national capital", "ncr", "metro manila"), 13),
    (("cordillera", "car"), 14),
    (("bangsamoro", "barmm", "armm", "muslim mindanao"), 19),
    (("mimaropa", "iv-b", "ivb", "southwestern tagalog"), 17),
    (("calabarzon", "iv-a", "iva"), 4),
    (("caraga", "xiii"), 16),
    (("ilocos",), 1), (("cagayan valley",), 2), (("central luzon",), 3), (("bicol",), 5),
    (("western visayas",), 6), (("central visayas",), 7), (("eastern visayas",), 8),
    (("zamboanga peninsula",), 9), (("northern mindanao",), 10), (("davao",), 11),
    (("soccsksargen", "central mindanao"), 12),
]
# Survey REG codes that differ from PSGC region codes
_REG_CODE_ALIASES = {15: 19}   # ARMM (15) -> BARMM (19)


def _norm(text: object) -> str:
    s = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(not a province\)|province of|^ncr,\s*", " ", s)
    s = re.sub(r"[^a-z0-9\- ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _as_int(value: object) -> int | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return int(f) if f == int(f) else None


def region_code(value: object) -> int | None:
    """'IX - Zamboanga Peninsula', 'Region IX', 'NCR', 9, '13' ... -> PSGC region code."""
    n = _as_int(value)
    if n is not None:
        if n >= 100_000_000:                    # full PSGC code
            n //= 100_000_000
        return _REG_CODE_ALIASES.get(n, n)
    s = _norm(value)
    for words, code in _REGION_WORDS:
        for w in words:
            if re.search(rf"(^|[^a-z]){re.escape(w)}($|[^a-z])", s):
                return code
    m = re.match(r"^(?:region\s+)?([ivx]+(?:-?a)?)\b", s)
    return _ROMAN.get(m.group(1)) if m else None


# --------------------------------------------------------------------------- provinces
_PROVINCE_ALIASES = {   # survey / common names -> boundary prv_code
    "manila": 39, "city of manila": 39, "first district": 39, "ncr first district": 39,
    "second district": 74, "third district": 75, "fourth district": 76,
    "north cotabato": 47, "cotabato": 47, "compostela valley": 82, "davao de oro": 82,
    "western samar": 60, "samar": 60, "maguindanao": 38, "mountain": 44, "mt province": 44,
    "city of isabela": 901, "isabela city": 901,
}


def province_index(geojson: dict) -> dict[str, int]:
    """normalized name -> prv_code, from the boundary file."""
    idx = {}
    for f in geojson["features"]:
        p = f["properties"]
        idx[_norm(p["name"])] = p["prv_code"]
        idx[_norm(re.sub(r",.*$", "", p["name"]))] = p["prv_code"]     # 'NCR, City of Manila, ...'
    return idx


def province_code(value: object, index: dict[str, int]) -> int | None:
    n = _as_int(value)
    if n is not None:
        return int(str(n).zfill(10)[2:5]) if n >= 100_000_000 else n   # full PSGC or PRV code
    s = _norm(value)
    if s in _PROVINCE_ALIASES:
        return _PROVINCE_ALIASES[s]
    if s in index:
        return index[s]
    s2 = re.sub(r"\b(province|prov)\b", "", s).strip()
    return _PROVINCE_ALIASES.get(s2, index.get(s2))


# --------------------------------------------------------------------------- public API
def match_features(areas: pd.Series, codes: pd.Series | None, geojson: dict,
                   level: str) -> pd.Series:
    """Return the boundary `psgc` id for each area row (NaN when no match).

    Codes are tried first (exact, unambiguous), then names.
    """
    is_prov = level == "province"
    key = "prv_code" if is_prov else "reg_code"
    by_code = {f["properties"][key]: f["properties"]["psgc"] for f in geojson["features"]}
    index = province_index(geojson) if is_prov else {}

    def one(name, code):
        for v in (code, name):
            if v is None or (isinstance(v, float) and pd.isna(v)):
                continue
            c = province_code(v, index) if is_prov else region_code(v)
            if c in by_code:
                return by_code[c]
        return None

    codes = codes if codes is not None else pd.Series([None] * len(areas), index=areas.index)
    return pd.Series([one(a, c) for a, c in zip(areas, codes)], index=areas.index, dtype="float")
