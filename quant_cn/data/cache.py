from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import ROOT

CACHE_DIR = ROOT / "cache"


def cache_path(kind: str, symbol: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe = symbol.replace("/", "_")
    return CACHE_DIR / f"{kind}_{safe}.csv"


def read_cache(kind: str, symbol: str) -> pd.DataFrame | None:
    path = cache_path(kind, symbol)
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        return df
    except Exception:
        return None


def write_cache(kind: str, symbol: str, df: pd.DataFrame) -> None:
    path = cache_path(kind, symbol)
    df.to_csv(path, index=False)
