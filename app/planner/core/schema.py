"""Feature-schema parsing and grouping for the input forms.

The schema is written by ``src/export/export_app_artifacts.py``. Several shapes are
accepted (list of names, list of dicts, dict keyed by name) so the app does not break
if the export format is tweaked.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

NUMERIC_KINDS = {"numeric", "number", "float", "int", "integer", "continuous"}

# Order matters: the first group whose keywords match wins.
GROUP_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Digital access", ("internet", "dskill", "digital", "smartphone", "tablet", "computer", "pc",
                        "stream", "subscri", "mobile_sub", "wifi")),
    ("Core profile", ("age", "sex", "educ", "reg", "urb", "prv", "province")),
    ("Employment & 4Ps", ("work", "class", "employ", "occup", "4ps", "fps", "pantawid")),
    ("Housing & utilities", ("roof", "wall", "floor", "build", "tenure", "water", "toilet", "electric")),
]
DEFAULT_GROUP = "Household assets"
GROUP_ORDER = ["Core profile", "Employment & 4Ps", "Housing & utilities", DEFAULT_GROUP, "Digital access"]


@dataclass(frozen=True)
class Feature:
    name: str
    label: str
    options: dict[Any, str] | None = field(default=None, hash=False, compare=False)

    @property
    def is_categorical(self) -> bool:
        return bool(self.options)

    def display(self, value: Any) -> str:
        if pd.isna(value):
            return "unknown"
        if self.options:
            return str(self.options.get(value, value))
        return f"{value:g}" if isinstance(value, float) else str(value)


def coerce_code(k: Any) -> Any:
    """'3' -> 3, '1.5' -> 1.5, other strings unchanged."""
    if isinstance(k, str):
        for cast in (int, float):
            try:
                return cast(k)
            except ValueError:
                continue
    return k


def normalize_schema(raw: Any) -> list[Feature]:
    items = raw
    if isinstance(raw, dict):
        for key in ("features", "columns", "variables", "fields"):
            if key in raw:
                items = raw[key]
                break
    if isinstance(items, dict):
        items = [{"name": k, **(v if isinstance(v, dict) else {"options": v})} for k, v in items.items()]

    feats: list[Feature] = []
    for it in items or []:
        it = {"name": it} if isinstance(it, str) else dict(it)
        name = it.get("name") or it.get("column") or it.get("feature")
        if not name:
            continue
        opts = next((it[k] for k in ("options", "categories", "values", "levels", "choices") if it.get(k)), None)
        kind = str(it.get("type") or it.get("kind") or "").lower()
        optmap = None
        if isinstance(opts, dict):
            optmap = {coerce_code(k): str(v) for k, v in opts.items()}
        elif isinstance(opts, list) and opts:
            if isinstance(opts[0], dict):
                optmap = {coerce_code(o.get("value", o.get("code"))): str(o.get("label", o.get("value")))
                          for o in opts}
            else:
                optmap = {coerce_code(o): str(o) for o in opts}
        if kind in NUMERIC_KINDS:
            optmap = None
        label = it.get("label") or it.get("description") or name
        feats.append(Feature(name=name, label=str(label), options=optmap))
    return feats


def infer_schema(sample: pd.DataFrame, max_levels: int = 12) -> list[Feature]:
    """Fallback when feature_schema.json is missing: infer from the sample file."""
    feats = []
    for c in sample.columns:
        if c.lower() == "fllevel":
            continue
        uniq = sample[c].dropna().unique()
        opts = {coerce_code(v): str(v) for v in sorted(uniq, key=str)} if len(uniq) <= max_levels else None
        feats.append(Feature(name=c, label=c, options=opts))
    return feats


def group_features(feats: list[Feature]) -> dict[str, list[Feature]]:
    groups: dict[str, list[Feature]] = {g: [] for g in GROUP_ORDER}
    for f in feats:
        n = f.name.lower()
        target = next((g for g, keys in GROUP_RULES
                       if any(n.startswith(k) if g == "Core profile" else k in n for k in keys)), DEFAULT_GROUP)
        groups[target].append(f)
    return {g: fs for g, fs in groups.items() if fs}


def validate_frame(df: pd.DataFrame, feats: list[Feature]) -> tuple[list[str], dict[str, int]]:
    """Return (missing required columns, {column: count of codes not in the schema})."""
    missing = [f.name for f in feats if f.name not in df.columns]
    unknown: dict[str, int] = {}
    for f in feats:
        if f.is_categorical and f.name in df.columns:
            col = df[f.name].map(coerce_code)
            bad = col.notna() & ~col.isin(list(f.options.keys())) & (col != -1)
            if bad.any():
                unknown[f.name] = int(bad.sum())
    return missing, unknown
