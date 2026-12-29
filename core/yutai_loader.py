import re
from pathlib import Path
import pandas as pd

JP_TICKER_RE = re.compile(r"^([0-9][0-9A-Z]{3})(?:\.T)?$", re.IGNORECASE)


def normalize_jp_ticker(code) -> str | None:
    if pd.isna(code):
        return None
    s = str(code).strip().upper()
    if s.endswith(".T"):
        s = s[:-2]
    m = JP_TICKER_RE.match(s)
    return f"{m.group(1)}.T" if m else None


def load_yutai_candidates(xlsx_path: str | Path = "優待管理.xlsx") -> dict:
    path = Path(xlsx_path)
    if not path.exists():
        return {"tickers": [], "watch_targets": {}, "record_months": {}}

    xls = pd.ExcelFile(path)
    sheets = set(xls.sheet_names)

    tickers: list[str] = []
    watch_targets: dict[str, float] = {}
    record_months: dict[str, list[str]] = {}

    if "watch" in sheets:
        w_df = pd.read_excel(path, sheet_name="watch")
        for _, row in w_df.iterrows():
            t = normalize_jp_ticker(row.get("銘柄コード"))
            if not t:
                continue
            if t not in tickers:
                tickers.append(t)
            target = pd.to_numeric(row.get("目標価格"), errors="coerce")
            if pd.notna(target) and target > 0:
                watch_targets[t] = float(target)

    if "holdings" in sheets:
        h_df = pd.read_excel(path, sheet_name="holdings")
        for _, row in h_df.iterrows():
            t = normalize_jp_ticker(row.get("銘柄コード"))
            if t and t not in tickers:
                tickers.append(t)

    if "yutai" in sheets:
        y_df = pd.read_excel(path, sheet_name="yutai")
        for _, row in y_df.iterrows():
            t = normalize_jp_ticker(row.get("銘柄コード"))
            month = row.get("権利確定月")
            if t and pd.notna(month):
                m_str = str(month).strip()
                months = record_months.setdefault(t, [])
                if m_str and m_str not in months:
                    months.append(m_str)

    return {
        "tickers": tickers,
        "watch_targets": watch_targets,
        "record_months": record_months,
    }
