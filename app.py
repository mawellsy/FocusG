import streamlit as st
import pandas as pd
import numpy as np
import time
from pathlib import Path
from google import genai
from engine import calculate_beast_scores
from concurrent.futures import ThreadPoolExecutor, as_completed
from data_loader import YahooDataError, load_demo_data, load_live_data

# Keep yfinance's SQLite caches in the project instead of relying on a
# user-profile cache directory, which may not be writable in every runtime.
YFINANCE_CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "yfinance"

# --- CONFIG & UI HELPERS ---
st.set_page_config(layout="wide")
st.title("My Custom Stock Screener")
data_source = st.radio("Data Source:", ["Live Data", "Demo Data"], horizontal=True)

if data_source == "Demo Data":
    mode = "Single Stock"
    ticker_symbol = st.text_input("Demo Ticker:", "AAPL", disabled=True)
    analyze_requested = st.button("Load Demo Analysis", type="primary")
    st.caption("Demo Data uses a local cached AAPL dataset dated 2024-11-29. It is not live data.")
else:
    mode = st.radio("Choose Mode:", ["Single Stock", "Watchlist Scanner"])

if data_source == "Live Data" and mode == "Single Stock":
    ticker_symbol = st.text_input("Enter Ticker Symbol:", "AAPL")
    analyze_requested = st.button("Analyze Stock", type="primary")
elif data_source == "Live Data":
    tickers_text = st.text_area("Enter tickers separated by commas:", "AMD,NVDA,PLTR,TSLA,SOFI,CRWD,NET")
    ticker_list = [t.strip().upper() for t in tickers_text.split(",") if t.strip()]

def draw_column_headers():
    st.markdown("""
        <div style="display: flex; justify-content: space-between; font-size: 12px; color: gray; margin-bottom: 8px;">
            <span>Name</span>
            <span>Current</span>
        </div>
    """, unsafe_allow_html=True)

def get_status(value, green_thresh, red_thresh, higher_is_better=True, max_scale=100):
    if pd.isna(value): return "neutral", 0
    if higher_is_better:
        status = "good" if value >= green_thresh else ("bad" if value <= red_thresh else "warning")
    else:
        status = "good" if value <= green_thresh else ("bad" if value >= red_thresh else "warning")
    fill_pct = min(max((abs(value) / max_scale) * 100, 5), 100)
    return status, fill_pct

def draw_metric_row(label, value, status="neutral", fill_pct=0):
    display_val = value if isinstance(value, str) else (f"{value:.2f}" if not pd.isna(value) else "N/A")
    color_map = {"good": "#52c41a", "warning": "#faad14", "bad": "#f5222d", "neutral": "#e8e8e8"}
    bar_color = color_map.get(status, "#e8e8e8")
    
    bar_html = f'<div style="width: 50px; height: 6px; background-color: #e8e8e8; border-radius: 3px; overflow: hidden; margin-right: 12px; display: inline-block;"><div style="width: {fill_pct}%; height: 100%; background-color: {bar_color};"></div></div>'
    row_html = f'<div style="display: flex; justify-content: space-between; align-items: center; font-size: 15px; margin-bottom: 4px;"><div style="display: flex; align-items: center;">{bar_html}<span>{label}</span></div><span><b>{display_val}</b></span></div>'
    st.markdown(row_html, unsafe_allow_html=True)

def draw_bubble_title(title):
    st.markdown(f"<h3 style='margin-top: -15px; margin-bottom: 10px;'>{title}</h3>", unsafe_allow_html=True)

def scan_one_ticker(ticker):
    try:
        metrics_packet, sector, _ = analyze_ticker(ticker)
        res = calculate_beast_scores(metrics_packet, sector)

        return {
            "Ticker": ticker,
            "Label": res["label"],
            "Final": res["final"],
            "Growth": res["growth"],
            "Quality": res["quality"],
            "Valuation": res["valuation"],
            "Risk": res["risk"],
            "Confidence": res["confidence_label"],

            "Growth-Adjusted P/S": res.get("growth_adjusted_ps"),

            "DCF Bear": res.get("dcf_bear"),
            "DCF Bear Growth %": res.get("dcf_bear_growth"),
            "DCF Base": res.get("dcf_base"),
            "DCF Base Growth %": res.get("dcf_base_growth"),
            "DCF Bull": res.get("dcf_bull"),
            "DCF Bull Growth %": res.get("dcf_bull_growth"),
            "Margin of Safety": res.get("margin_of_safety_base"),

            "Red Flags": ", ".join(res["red_flags"]) if res["red_flags"] else "None"
        }
        
    except Exception as e:
        return {
            "Ticker": ticker,
            "Label": "Error",
            "Final": None,
            "Growth": None,
            "Quality": None,
            "Valuation": None,
            "Risk": None,
            "Confidence": "N/A",

            "Growth-Adjusted P/S": None,

            "DCF Bear": None,
            "DCF Bear Growth %": None,
            "DCF Base": None,
            "DCF Base Growth %": None,
            "DCF Bull": None,
            "DCF Bull Growth %": None,
            "Margin of Safety": None,

            "Red Flags": str(e)
        }

# --- MATH & DATA EXTRACTORS ---
def get_val(df, label, index=0):
    try: return df.loc[label].iloc[index]
    except (KeyError, IndexError): return float('nan')

def calc_cagr(df, label, periods=3):
    try:
        current, past = get_val(df, label, 0), get_val(df, label, periods)
        if pd.isna(current) or pd.isna(past) or past <= 0: return float('nan')
        return ((current / past) ** (1 / periods) - 1) * 100
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        return float('nan')

def calculate_strict_f_score(income, balance, cash, sector="Unknown"):
    points, possible = 0, 0
    def check(condition):
        nonlocal points, possible

        # Skip checks where the condition cannot be evaluated
        try:
            if pd.isna(condition):
                return
        except (TypeError, ValueError):
            return

        possible += 1

        if bool(condition):
            points += 1

    ni_now, ni_prev = get_val(income, "Net Income", 0), get_val(income, "Net Income", 1)
    ocf_now = get_val(cash, "Operating Cash Flow", 0)
    assets_now, assets_prev, assets_prev2 = get_val(balance, "Total Assets", 0), get_val(balance, "Total Assets", 1), get_val(balance, "Total Assets", 2)

    check(ni_now > 0)
    check(ocf_now > 0)
    if assets_prev > 0 and assets_prev2 > 0 and not pd.isna(ni_now) and not pd.isna(ni_prev):
        check((ni_now / assets_prev) > (ni_prev / assets_prev2))
    if not pd.isna(ocf_now) and not pd.isna(ni_now):
        check(ocf_now > ni_now)

    ltd_now, ltd_prev = get_val(balance, "Long Term Debt", 0), get_val(balance, "Long Term Debt", 1)
    if pd.isna(ltd_now): ltd_now = get_val(balance, "Total Debt", 0)
    if pd.isna(ltd_prev): ltd_prev = get_val(balance, "Total Debt", 1)

    if not pd.isna(ltd_now) and not pd.isna(ltd_prev) and assets_now > 0 and assets_prev > 0 and assets_prev2 > 0:
        avg_assets_now, avg_assets_prev = (assets_now + assets_prev) / 2, (assets_prev + assets_prev2) / 2
        check((ltd_now / avg_assets_now) < (ltd_prev / avg_assets_prev))

    if sector != 'Financial Services':
        ca_now, ca_prev = get_val(balance, "Current Assets", 0), get_val(balance, "Current Assets", 1)
        cl_now, cl_prev = get_val(balance, "Current Liabilities", 0), get_val(balance, "Current Liabilities", 1)
        if cl_now > 0 and cl_prev > 0 and not pd.isna(ca_now) and not pd.isna(ca_prev):
            check((ca_now / cl_now) > (ca_prev / cl_prev))

    sh_now, sh_prev = get_val(balance, "Ordinary Shares Number", 0), get_val(balance, "Ordinary Shares Number", 1)
    if pd.isna(sh_now): sh_now, sh_prev = get_val(balance, "Share Issued", 0), get_val(balance, "Share Issued", 1)
    if not pd.isna(sh_now) and not pd.isna(sh_prev): check(sh_now <= sh_prev)

    rev_now, rev_prev = get_val(income, "Total Revenue", 0), get_val(income, "Total Revenue", 1)
    if sector != 'Financial Services':
        gp_now, gp_prev = get_val(income, "Gross Profit", 0), get_val(income, "Gross Profit", 1)
        if rev_now > 0 and rev_prev > 0 and not pd.isna(gp_now) and not pd.isna(gp_prev):
            check((gp_now / rev_now) > (gp_prev / rev_prev))

    if rev_now > 0 and rev_prev > 0 and assets_prev > 0 and assets_prev2 > 0:
        check((rev_now / assets_prev) > (rev_prev / assets_prev2))

    return points, possible

def calculate_rsi(data, window=14):
    try:
        delta = data['Close'].diff()
        gain, loss = delta.where(delta > 0, 0), -delta.where(delta < 0, 0)
        avg_gain, avg_loss = gain.rolling(window=window).mean(), loss.rolling(window=window).mean()
        for i in range(window, len(data)):
            avg_gain.iloc[i] = (avg_gain.iloc[i-1] * (window - 1) + gain.iloc[i]) / window
            avg_loss.iloc[i] = (avg_loss.iloc[i-1] * (window - 1) + loss.iloc[i]) / window
        return 100 - (100 / (1 + (avg_gain / avg_loss))).iloc[-1]
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
        return float('nan')

def calculate_momentum_pct(data, start_months, end_months=1):
    try:
        latest_date = data.index[-1]
        start_date, end_date = latest_date - pd.DateOffset(months=start_months), latest_date - pd.DateOffset(months=end_months)
        return ((data['Close'].asof(end_date) / data['Close'].asof(start_date)) - 1) * 100
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
        return float('nan')

# --- CORE ENGINE ---
@st.cache_data(ttl=900, show_spinner=False)
def analyze_ticker(ticker_symbol, selected_source="Live Data"):
    if selected_source == "Demo Data":
        loaded = load_demo_data()
    else:
        loaded = load_live_data(ticker_symbol, YFINANCE_CACHE_DIR)

    balance_sheet = loaded["balance_sheet"].iloc[:, :4].copy()
    income_stmt = loaded["income_statement"].iloc[:, :4].copy()
    cash_flow = loaded["cash_flow"].iloc[:, :4].copy()
    info = loaded["info"]
    price_history = loaded["price_history"]
    sector = info.get('sector', 'Unknown')

    # Basic Financials
    rev = get_val(income_stmt, "Total Revenue")
    gp = get_val(income_stmt, "Gross Profit")
    ni = get_val(income_stmt, "Net Income")
    ca = get_val(balance_sheet, "Current Assets")
    cl = get_val(balance_sheet, "Current Liabilities")
    se = get_val(balance_sheet, "Stockholders Equity")
    total_assets = get_val(balance_sheet, "Total Assets")
    ebit = get_val(income_stmt, "EBIT")
    ocf = get_val(cash_flow, "Operating Cash Flow")
    fcf = get_val(cash_flow, "Free Cash Flow")

    # Financial Strength Variables
    cash_and_equiv = get_val(balance_sheet, "Cash Cash Equivalents And Short Term Investments")
    if pd.isna(cash_and_equiv): cash_and_equiv = get_val(balance_sheet, "Cash And Cash Equivalents")
    total_debt = get_val(balance_sheet, "Total Debt")
    retained_earnings = get_val(balance_sheet, "Retained Earnings")
    market_cap = info.get('marketCap', float('nan'))
    total_liab = get_val(balance_sheet, "Total Liabilities Net Minority Interest")
    if pd.isna(total_liab): total_liab = get_val(balance_sheet, "Total Liabilities")

    cash_to_debt = cash_and_equiv / total_debt if total_debt > 0 else float('nan')
    debt_to_equity = total_debt / se if se != 0 else float('nan')
    equity_to_asset = se / total_assets if total_assets != 0 else float('nan')
    ebit_for_coverage = info.get('operatingIncome', ebit)
    
    int_exp_for_coverage = info.get('interestExpense')
    if pd.isna(int_exp_for_coverage) or int_exp_for_coverage == 0:
        int_exp_for_coverage = abs(get_val(income_stmt, "Interest Expense"))
    int_coverage = ebit_for_coverage / int_exp_for_coverage if int_exp_for_coverage > 0 else float('nan')

    try:
        x1, x2, x3 = (ca-cl)/total_assets, retained_earnings/total_assets, ebit/total_assets
        x4, x5 = market_cap/total_liab, rev/total_assets
        altman_z = (1.2*x1) + (1.4*x2) + (3.3*x3) + (0.6*x4) + (1.0*x5)
    except (TypeError, ValueError, ZeroDivisionError):
        altman_z = float('nan')

    f_pts, f_tot = calculate_strict_f_score(income_stmt, balance_sheet, cash_flow, sector)
    f_display = f"{round((f_pts/f_tot)*9)} / 9 *" if f_tot > 0 and f_tot != 9 else (f"{f_pts} / 9" if f_tot > 0 else "N/A")

    # Growth Variables
    shares = get_val(balance_sheet, "Ordinary Shares Number")
    if pd.isna(shares): shares = get_val(balance_sheet, "Share Issued")

    equity_for_bvps = get_val(balance_sheet, "Stockholders Equity")

    if pd.isna(equity_for_bvps):
        equity_for_bvps = get_val(balance_sheet, "Common Stock Equity")

    if pd.isna(equity_for_bvps):
        equity_for_bvps = get_val(balance_sheet, "Total Equity Gross Minority Interest")

    if not balance_sheet.empty and len(balance_sheet.columns) > 0:
        if not pd.isna(shares) and shares > 0 and not pd.isna(equity_for_bvps):
            balance_sheet.loc["BVPS"] = equity_for_bvps / shares
        else:
            balance_sheet.loc["BVPS"] = [float("nan")] * len(balance_sheet.columns)
    else:
        raise ValueError("Balance sheet is empty, cannot calculate BVPS")
    
    # Margins and Returns
    op_margin = (ebit_for_coverage / rev) * 100 if rev > 0 else float('nan')
    ebitda = info.get('ebitda', get_val(income_stmt, "EBITDA"))
    ebitda_margin = (ebitda / rev) * 100 if rev > 0 and not pd.isna(ebitda) else float('nan')
    
    se_prev = get_val(balance_sheet, "Stockholders Equity", 1)
    avg_se = (se + se_prev) / 2
    roe_custom = (ni / avg_se) * 100 if not pd.isna(avg_se) and avg_se != 0 else float('nan')
    roa = (ni / total_assets) * 100 if total_assets > 0 else float('nan')

    capital_employed = total_assets - cl
    roce = (ebit_for_coverage / capital_employed) * 100 if capital_employed > 0 else float('nan')
    
    tax_prov = get_val(income_stmt, "Tax Provision")
    pretax = get_val(income_stmt, "Pretax Income")
    tax_rate = tax_prov / pretax if pretax > 0 and not pd.isna(tax_prov) else 0.21 
    nopat = ebit_for_coverage * (1 - tax_rate)
    invested_capital = total_debt + se
    roic = (nopat / invested_capital) * 100 if invested_capital > 0 else float('nan')

    # Valuation Variables
    current_price = info.get('currentPrice', info.get('regularMarketPrice', float('nan')))
    if pd.isna(current_price) and not price_history.empty and "Close" in price_history:
        current_price = price_history["Close"].iloc[-1]
    if pd.isna(market_cap) and not pd.isna(current_price) and not pd.isna(shares):
        market_cap = current_price * shares
    eps_ttm = info.get('trailingEps', get_val(income_stmt, "Diluted EPS"))
    
    tangible_book = get_val(balance_sheet, "Tangible Book Value")
    if pd.isna(tangible_book): tangible_book = get_val(balance_sheet, "Net Tangible Assets")
    if pd.isna(tangible_book): tangible_book = get_val(balance_sheet, "Stockholders Equity")

    tangible_bvps = tangible_book / shares if not pd.isna(shares) and shares > 0 else tangible_book
    graham_number = np.sqrt(22.5 * eps_ttm * tangible_bvps) if not pd.isna(eps_ttm) and not pd.isna(tangible_bvps) and eps_ttm > 0 and tangible_bvps > 0 else float('nan')

    enterprise_value = info.get('enterpriseValue', float('nan'))
    fcf_yield = (fcf / market_cap) * 100 if market_cap > 0 else float('nan')
    earnings_yield = (ebit_for_coverage / enterprise_value) * 100 if not pd.isna(enterprise_value) and enterprise_value > 0 else float('nan')
    price_to_graham = current_price / graham_number if not pd.isna(graham_number) and graham_number > 0 else float('nan')

    inventory = get_val(balance_sheet, "Inventory")
    cogs = get_val(income_stmt, "Cost Of Revenue")
    
    metrics_packet = {
        'rev_growth': calc_cagr(income_stmt, "Total Revenue"),
        'ebitda_growth': calc_cagr(income_stmt, "EBITDA"),
        'eps_growth': calc_cagr(income_stmt, "Diluted EPS"),
        'fcf_growth': calc_cagr(cash_flow, "Free Cash Flow"),
        'book_growth': calc_cagr(balance_sheet, "BVPS"),
        'gross_margin': (gp / rev) * 100 if rev > 0 else float('nan'),
        'op_margin': op_margin,
        'fcf_margin': (fcf / rev) * 100 if rev > 0 else float('nan'),
        'roic': roic,
        'f_score': f_pts,
        'debt_eq': debt_to_equity,
        'altman_z': altman_z,
        'peg': info.get('pegRatio', float('nan')),
        'forward_pe': info.get('forwardPE', float('nan')),
        'ps_ratio': info.get('priceToSalesTrailing12Months', float('nan')),
        'p_fcf': market_cap / fcf if fcf > 0 else float('nan'),
        'fcf_yield': fcf_yield,
        'price_to_graham': price_to_graham,
        'share_growth': calc_cagr(balance_sheet, "Ordinary Shares Number" if "Ordinary Shares Number" in balance_sheet.index else "Share Issued"),
        'mom_12_1': calculate_momentum_pct(price_history, 12),
        'current_price': current_price,
        'market_cap': market_cap,
        'fcf': fcf
    }

    # Extend metrics_packet for UI rendering to avoid passing a massive data dictionary
    ui_data = {
        **metrics_packet,
        "cash_to_debt": cash_to_debt, "equity_to_asset": equity_to_asset, "int_coverage": int_coverage,
        "f_display": f_display, "f_pts": f_pts,
        "rsi_5": calculate_rsi(price_history, 5), "rsi_9": calculate_rsi(price_history, 9), "rsi_14": calculate_rsi(price_history, 14),
        "mom_3_1": calculate_momentum_pct(price_history, 3), "mom_6_1": calculate_momentum_pct(price_history, 6),
        "ca": ca, "cl": cl, 
        "quick_ratio": (ca - inventory) / cl if cl > 0 and not pd.isna(inventory) else (ca/cl if cl > 0 else float('nan')),
        "cash_ratio": cash_and_equiv / cl if cl > 0 else float('nan'),
        "days_inv": (((inventory + get_val(balance_sheet, "Inventory", 1))/2) / (cogs/365)) if cogs > 0 else float('nan'),
        "dso": (((get_val(balance_sheet, "Accounts Receivable", 0) + get_val(balance_sheet, "Accounts Receivable", 1))/2) / (rev/365)) if rev > 0 else float('nan'),
        "days_pay": (((get_val(balance_sheet, "Accounts Payable", 0) + get_val(balance_sheet, "Accounts Payable", 1))/2) / (cogs/365)) if cogs > 0 else float('nan'),
        "div_yield": (info.get('trailingAnnualDividendYield', info.get('dividendYield', float('nan'))) * 100) if not pd.isna(info.get('dividendYield')) else float('nan'),
        "payout_ratio": (info.get('payoutRatio', float('nan')) * 100) if not pd.isna(info.get('payoutRatio')) else float('nan'),
        "ebitda_margin": ebitda_margin, "roe_custom": roe_custom, "roa": roa, "roce": roce,
        "pe_ratio": info.get('trailingPE', float('nan')), "pb_ratio": info.get('priceToBook', float('nan')),
        "ev_to_ebitda": info.get('enterpriseToEbitda', float('nan')), "earnings_yield": earnings_yield,
        "rev": rev, "gp": gp, "ni": ni, "ocf": ocf,
        "company_name": loaded["company_name"],
        "data_source": "Demo / cached" if loaded["is_demo"] else "Yahoo Finance / live",
        "data_as_of": loaded["as_of"],
        "market_warnings": loaded["warnings"],
    }

    return metrics_packet, sector, ui_data

# --- APP ROUTING ---
if mode == "Watchlist Scanner":
    st.markdown("## 🔎 Watchlist Scanner")

    if st.button("Run Watchlist Scan"):
        start_time = time.time()
        scanner_results = []

        progress_bar = st.progress(0)
        status_text = st.empty()

        total = len(ticker_list)
        max_workers = 8

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(scan_one_ticker, ticker): ticker
                for ticker in ticker_list
            }

            for i, future in enumerate(as_completed(futures)):
                result = future.result()
                scanner_results.append(result)

                status_text.write(f"Finished {result['Ticker']}... ({i + 1}/{total})")
                progress_bar.progress((i + 1) / total)

        df_results = pd.DataFrame(scanner_results)
        df_results = df_results.sort_values(by="Final", ascending=False, na_position="last")

        st.dataframe(df_results, use_container_width=True)

        elapsed_time = time.time() - start_time
        st.success(f"Scan complete in {elapsed_time:.2f} seconds.")

    st.stop()
# --- SINGLE STOCK MODE LAYOUT ---
if analyze_requested:
    st.session_state["analyzed_ticker"] = ticker_symbol.strip().upper()
    st.session_state["analyzed_source"] = data_source

if "analyzed_ticker" not in st.session_state or st.session_state.get("analyzed_source") != data_source:
    st.info("Enter a ticker symbol and select **Analyze Stock**.")
    st.stop()

ticker_symbol = st.session_state["analyzed_ticker"]

try:
    with st.spinner(f"Loading financial data for {ticker_symbol}..."):
        metrics_packet, sector, data = analyze_ticker(ticker_symbol, data_source)
except YahooDataError as exc:
    st.error(str(exc))
    st.info("Select **Demo Data** above to explore FocusG without a network connection.")
    st.stop()
except Exception as exc:
    st.error(f"Calculation failed for {ticker_symbol}: {exc}")
    st.caption(
        "The provider returned data, but FocusG could not complete the deterministic calculations."
    )
    st.stop()

results = calculate_beast_scores(metrics_packet, sector)

if data_source == "Demo Data":
    st.info(
        f"Demo / cached analysis for {data['company_name']} — data as of "
        f"{data['data_as_of']}. These values are not live."
    )
if data["market_warnings"]:
    st.warning(
        "Some Yahoo market data is unavailable. Related metrics may show N/A. "
        "Please try again later or use Demo Data."
    )
    with st.expander("Yahoo diagnostic details", expanded=False):
        for warning in data["market_warnings"]:
            st.write(warning)

main_left, gap, main_right = st.columns([10, 1, 10])

with main_left:
    with st.container(border=True):
        draw_bubble_title("1. Financial Strength")
        draw_column_headers()
        
        cd_stat, cd_fill = get_status(data["cash_to_debt"], 0.5, 0.2, True, max_scale=1.0)
        draw_metric_row("Cash-to-Debt", data["cash_to_debt"], cd_stat, cd_fill)
        
        ea_stat, ea_fill = get_status(data["equity_to_asset"], 0.5, 0.2, True, max_scale=1.0)
        draw_metric_row("Equity-to-Asset", data["equity_to_asset"], ea_stat, ea_fill)
        
        de_stat, de_fill = get_status(data["debt_eq"], 0.5, 1.5, False, max_scale=2.0)
        draw_metric_row("Debt-to-Equity", data["debt_eq"], de_stat, de_fill)
        
        ic_stat, ic_fill = get_status(data["int_coverage"], 10, 3, True, max_scale=20)
        draw_metric_row("Interest Coverage", data["int_coverage"], ic_stat, ic_fill)
        
        z_stat, z_fill = get_status(data["altman_z"], 2.99, 1.81, True, max_scale=5)
        draw_metric_row("Altman Z-Score", data["altman_z"], z_stat, z_fill)
        
        f_stat = "good" if data["f_pts"] >= 7 else ("bad" if data["f_pts"] <= 4 else "warning")
        draw_metric_row("Piotroski F-Score", data["f_display"], f_stat, (data["f_pts"] / 9) * 100 if data["f_pts"] > 0 else 0)

    with st.container(border=True):
        draw_bubble_title("2. Growth Rank")
        draw_column_headers()
        for label, key in [("3-Year Revenue Growth %", "rev_growth"), ("3-Year EBITDA Growth %", "ebitda_growth"), 
                           ("3-Year EPS Growth %", "eps_growth"), ("3-Year FCF Growth %", "fcf_growth"), ("3-Year Book Growth %", "book_growth")]:
            stat, fill = get_status(data[key], 5, 0, True, max_scale=20)
            draw_metric_row(label, data[key], stat, fill)

    with st.container(border=True):
        draw_bubble_title("3. Momentum Rank")
        draw_column_headers()
        for label, key in [("5-Day RSI", "rsi_5"), ("9-Day RSI", "rsi_9"), ("14-Day RSI", "rsi_14")]:
            stat, fill = get_status(data[key], 40, 70, False, max_scale=100)
            draw_metric_row(label, data[key], stat, fill)
            
        for label, key in [("3-1 Month Momentum %", "mom_3_1"), ("6-1 Month Momentum %", "mom_6_1"), ("12-1 Month Momentum %", "mom_12_1")]:
            stat, fill = get_status(data[key], 5, 0, True, max_scale=20)
            draw_metric_row(label, data[key], stat, fill)

    with st.container(border=True):
        draw_bubble_title("4. Liquidity Ratio")
        draw_column_headers()
        cr = data["ca"] / data["cl"] if data["cl"] > 0 else float('nan')
        cr_stat, cr_fill = get_status(cr, 1.5, 1.0, True, max_scale=3)
        draw_metric_row("Current Ratio", cr, cr_stat, cr_fill)
        
        qr_stat, qr_fill = get_status(data["quick_ratio"], 1.0, 0.5, True, max_scale=2)
        draw_metric_row("Quick Ratio", data["quick_ratio"], qr_stat, qr_fill)
        
        cash_stat, cash_fill = get_status(data["cash_ratio"], 0.5, 0.2, True, max_scale=1)
        draw_metric_row("Cash Ratio", data["cash_ratio"], cash_stat, cash_fill)
        
        draw_metric_row("Days Inventory", data["days_inv"])
        draw_metric_row("Days Sales Outstanding", data["dso"])
        draw_metric_row("Days Payable", data["days_pay"])

with main_right:
    with st.container(border=True):
        draw_bubble_title("5. Dividend & Buy Back")
        draw_column_headers()
        dy_stat, dy_fill = get_status(data["div_yield"], 2.5, 1.0, True, max_scale=5)
        draw_metric_row("Dividend Yield %", data["div_yield"], dy_stat, dy_fill)
        
        pr_stat, pr_fill = get_status(data["payout_ratio"], 50, 80, False, max_scale=100)
        draw_metric_row("Payout Ratio %", data["payout_ratio"], pr_stat, pr_fill)
        
        sg_stat, sg_fill = get_status(data["share_growth"], 0, 3, False, max_scale=10)
        draw_metric_row("3-Year Share Growth %", data["share_growth"], sg_stat, sg_fill)

    with st.container(border=True):
        draw_bubble_title("6. Profitability Rank")
        draw_column_headers()
        gm = (data["gp"]/data["rev"])*100 if data["rev"] > 0 else float('nan')
        gm_stat, gm_fill = get_status(gm, 40, 20, True, max_scale=100)
        draw_metric_row("Gross Margin %", gm, gm_stat, gm_fill)
        
        op_stat, op_fill = get_status(data["op_margin"], 15, 5, True, max_scale=50)
        draw_metric_row("Operating Margin %", data["op_margin"], op_stat, op_fill)
        
        nm = (data["ni"]/data["rev"])*100 if data["rev"] > 0 else float('nan')
        nm_stat, nm_fill = get_status(nm, 10, 0, True, max_scale=50)
        draw_metric_row("Net Margin %", nm, nm_stat, nm_fill)
        
        eb_stat, eb_fill = get_status(data["ebitda_margin"], 15, 5, True, max_scale=50)
        draw_metric_row("EBITDA Margin %", data["ebitda_margin"], eb_stat, eb_fill)
        
        ocf_m = (data["ocf"]/data["rev"])*100 if data["rev"] > 0 else float('nan')
        ocf_stat, ocf_fill = get_status(ocf_m, 15, 5, True, max_scale=50)
        draw_metric_row("OCF Margin %", ocf_m, ocf_stat, ocf_fill)
        
        fcfm_stat, fcfm_fill = get_status(data["fcf_margin"], 10, 0, True, max_scale=50)
        draw_metric_row("FCF Margin %", data["fcf_margin"], fcfm_stat, fcfm_fill)
        
        for label, key, g, r, scale in [("ROE %", "roe_custom", 15, 5, 50), ("ROA %", "roa", 5, 1, 20), ("ROIC %", "roic", 10, 5, 30), ("ROCE %", "roce", 10, 5, 30)]:
            stat, fill = get_status(data[key], g, r, True, max_scale=scale)
            draw_metric_row(label, data[key], stat, fill)

    with st.container(border=True):
        draw_bubble_title("7. Valuation Rank")
        draw_column_headers()
        draw_metric_row("Current Price", data["current_price"])
        
        for label, key, g, r, scale in [("PE Ratio", "pe_ratio", 15, 25, 50), ("Forward PE", "forward_pe", 15, 25, 50),
                                        ("PEG Ratio", "peg", 1.0, 2.0, 3), ("PS Ratio", "ps_ratio", 2.0, 5.0, 10),
                                        ("PB Ratio", "pb_ratio", 1.5, 3.0, 10), ("Price-to-FCF", "p_fcf", 15, 30, 50),
                                        ("EV-to-EBITDA", "ev_to_ebitda", 10, 15, 30)]:
            stat, fill = get_status(data[key], g, r, False, max_scale=scale)
            draw_metric_row(label, data[key], stat, fill)
            
        fy_stat, fy_fill = get_status(data["fcf_yield"], 5, 2, True, max_scale=10)
        draw_metric_row("FCF Yield %", data["fcf_yield"], fy_stat, fy_fill)
        
        ey_stat, ey_fill = get_status(data["earnings_yield"], 5, 2, True, max_scale=10)
        draw_metric_row("Earnings Yield (Greenblatt) %", data["earnings_yield"], ey_stat, ey_fill)
        
        g_stat, g_fill = get_status(data["price_to_graham"], 1.2, 2.5, False, max_scale=5)
        draw_metric_row("Price-to-Graham-Number", data["price_to_graham"], g_stat, g_fill)

# --- AI CO-PILOT SECTION ---
st.markdown("---")
draw_bubble_title("🤖 AI High-Growth Beast Co-Pilot")

if st.button("Generate Beast Analysis"):
    with st.spinner("Processing Python math and AI synthesis..."):
        analysis_stage = "deterministic scoring"
        try:
            st.markdown("## 🧠 Python Engine Score")
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("Final", f"{results['final']}/10")
            col2.metric("Growth", f"{results['growth']}/10")
            col3.metric("Quality", f"{results['quality']}/10")
            col4.metric("Valuation", f"{results['valuation']}/10")
            col5.metric("Risk", f"{results['risk']}/10")

            st.markdown(f"### Label: {results['label']}")
            st.markdown(f"**Confidence:** {results['confidence_label']} ({results['confidence_pct']}%)")

            with st.expander("📊 Valuation Extras", expanded=False):
                st.write(f"Growth-Adjusted P/S: {results['growth_adjusted_ps']}")
                st.write(f"DCF Bear Case: {results['dcf_bear']} using {results['dcf_bear_growth']}% growth")
                st.write(f"DCF Base Case: {results['dcf_base']} using {results['dcf_base_growth']}% growth")
                st.write(f"DCF Bull Case: {results['dcf_bull']} using {results['dcf_bull_growth']}% growth")
                st.write(f"Base Case Margin of Safety: {results['margin_of_safety_base']}%")
            
            analysis_stage = "Gemini explanation"
            client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
            prompt = f"""
                You are a professional equity analyst. The Python engine has already calculated the score for {ticker_symbol}.
                Results: {results}
                Raw Data: {metrics_packet}
                Do NOT repeat the full score table. Do NOT repeat all DCF numbers unless needed. Explain the result clearly and briefly.
                Format your response exactly like this:
                ## Why It Got This Rating
                [2-3 sentences explaining the main reason for the score.]
                ## Valuation Verdict
                [Explain whether the stock looks cheap, fair, expensive, or overvalued based on PEG, FCF yield, growth-adjusted P/S, and DCF margin of safety.]
                ## Main Red Flags
                [Bullet points. If there are no major red flags, say "No major red flags, but valuation may still be a concern."]
                ## What Would Make This a True Gem
                [1-2 sentences explaining what needs to improve.]
            """
            response = client.models.generate_content(model='gemini-2.5-pro', contents=prompt, config={'temperature': 0.0})

            st.markdown("### 🚩 Red Flags")
            if results["red_flags"]:
                for flag in results["red_flags"]: st.write(f"❌ {flag}")
                st.write(f"Red Flag Penalty: -{results['red_flag_penalty']}")
            else:
                st.write("✅ No major red flags detected")
           
            with st.expander("💎 Gem Checklist", expanded=False):
                for item, passed in results["gem_checklist"].items():
                    st.write(f"{'✅' if passed else '❌'} {item}")

            with st.expander("🤖 AI Analyst Summary", expanded=True):
                st.markdown(response.text)
        except Exception as e:
            if analysis_stage == "Gemini explanation":
                st.error(
                    f"Gemini explanation is unavailable: {e}. "
                    "The deterministic FocusG results above remain valid."
                )
            else:
                st.error(f"Deterministic scoring failed: {e}")
