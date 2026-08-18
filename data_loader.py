"""Small data-loading boundary for FocusG live and demo modes."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yfinance as yf


PROJECT_ROOT = Path(__file__).resolve().parent
DEMO_FILE = PROJECT_ROOT / "data" / "demo_aapl.json"


class YahooDataError(RuntimeError):
    """Yahoo could not provide the fundamental statements FocusG requires."""


def _statement_from_json(values: dict, periods: list[str]) -> pd.DataFrame:
    columns = pd.to_datetime(periods)
    frame = pd.DataFrame.from_dict(values, orient="index", columns=columns)
    return frame.astype("float64")


def load_demo_data(path: str | Path = DEMO_FILE) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)

    periods = payload["fiscal_periods"]
    history = pd.DataFrame(payload["price_history"])
    history["Date"] = pd.to_datetime(history["Date"])
    history = history.set_index("Date").sort_index()

    return {
        "ticker": payload["ticker"],
        "company_name": payload["company_name"],
        "income_statement": _statement_from_json(payload["income_statement"], periods),
        "balance_sheet": _statement_from_json(payload["balance_sheet"], periods),
        "cash_flow": _statement_from_json(payload["cash_flow"], periods),
        "info": payload["market_info"],
        "price_history": history,
        "warnings": (),
        "is_demo": True,
        "as_of": payload["as_of"],
    }


def load_live_data(ticker: str, cache_dir: str | Path) -> dict:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(cache_path))
    company = yf.Ticker(ticker)

    try:
        balance = company.get_balance_sheet(freq="yearly").iloc[:, :4]
        income = company.get_income_stmt(freq="yearly").iloc[:, :4]
        cash = company.get_cash_flow(freq="yearly").iloc[:, :4]
    except Exception as exc:
        raise YahooDataError(
            "Yahoo Finance is temporarily unavailable or rate-limiting financial data. "
            "Please try again later or use Demo Data."
        ) from exc

    missing = [
        label
        for label, frame in (
            ("balance sheet", balance),
            ("income statement", income),
            ("cash-flow statement", cash),
        )
        if frame.empty
    ]
    if missing:
        raise YahooDataError(
            "Yahoo Finance returned no " + ", ".join(missing) + ". "
            "It may be rate-limiting financial data. Please try again later or use Demo Data."
        )

    warnings: list[str] = []
    try:
        info = company.info or {}
    except Exception as exc:
        info = {}
        warnings.append(f"Yahoo company metadata unavailable: {exc}")
    try:
        history = company.history(period="2y")
    except Exception as exc:
        history = pd.DataFrame()
        warnings.append(f"Yahoo price history unavailable: {exc}")

    return {
        "ticker": ticker.upper(),
        "company_name": info.get("longName", ticker.upper()),
        "income_statement": income,
        "balance_sheet": balance,
        "cash_flow": cash,
        "info": info,
        "price_history": history,
        "warnings": tuple(warnings),
        "is_demo": False,
        "as_of": None,
    }
