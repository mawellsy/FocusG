# FocusG

FocusG is an earlier portfolio prototype for stock analysis and investment
research. It combines financial and market data with deterministic Python
calculations, valuation, scoring rules, and an optional Gemini explanation.

FocusG is a research demonstration, not a production trading system or a
source of investment advice.

## What it includes

- Financial-strength, growth, liquidity, profitability, and valuation metrics
- Piotroski F-Score and Altman Z-Score
- ROIC and related return metrics
- RSI and price momentum
- Bear, base, and bull free-cash-flow valuation
- Sector-aware deterministic scoring and red flags
- Single-stock and watchlist interfaces
- Optional Gemini explanation of the already-calculated results

Python performs the calculations, scoring, valuation, and classification.
Gemini is explanation-only and does not choose the score.

## Data modes

### Live Data

Live Data uses `yfinance` for financial statements, company metadata, current
market data, and price history. Yahoo may occasionally rate-limit or omit this
data. FocusG displays a friendly message in that situation instead of exposing
an application traceback, and it does not invent missing values.

### Demo Data

Demo Data uses the local fixture in `data/demo_aapl.json`. It is a cached AAPL
example dated 2024-11-29 and is always labeled as demo data in the interface.
It requires no Yahoo connection and runs through the same calculation,
scoring, valuation, and explanation paths where practical.

## Running locally

Python 3.10 or newer is recommended. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed by Streamlit, normally `http://localhost:8501`.

## Gemini setup

Copy the example secrets file:

```powershell
Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
```

Then replace the placeholder in `.streamlit/secrets.toml` with your Gemini API
key. The real secrets file is excluded from Git.

## Tests

The offline tests validate the demo fixture and deterministic scoring without
calling Yahoo or Gemini:

```powershell
python -m unittest discover -v
```

FocusG informed later investment-research work, but this repository remains a
compact portfolio prototype by design.
