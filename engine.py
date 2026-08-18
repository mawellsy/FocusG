import pandas as pd
import numpy as np

def estimate_fair_value_from_fcf(fcf, market_cap, current_price, growth_rate, discount_rate=0.10, terminal_growth=0.03, years=10):
    """Simple FCF-based fair value estimate. Growth_rate should be a decimal (e.g., 0.15 = 15%)."""
    if pd.isna(fcf) or pd.isna(market_cap) or pd.isna(current_price) or fcf <= 0 or market_cap <= 0 or current_price <= 0:
        return np.nan

    shares_outstanding = market_cap / current_price
    total_value = 0
    future_fcf = fcf

    for year in range(1, years + 1):
        future_fcf *= (1 + growth_rate)
        total_value += future_fcf / ((1 + discount_rate) ** year)

    terminal_value = future_fcf * (1 + terminal_growth) / (discount_rate - terminal_growth)
    terminal_present_value = terminal_value / ((1 + discount_rate) ** years)

    return (total_value + terminal_present_value) / shares_outstanding

def choose_dynamic_dcf_growth(rev_growth, fcf_growth, sector):
    """
    Chooses realistic DCF growth assumptions.
    Input growth numbers are percentages, e.g. 15 means 15%.
    Output numbers are decimals, e.g. 0.15 means 15%.
    """

    sector = str(sector)

    # Sector caps stop unrealistic 10-year projections
    if sector in ["Technology", "Communication Services"]:
        max_base_growth = 0.20
    elif sector in ["Healthcare", "Consumer Cyclical"]:
        max_base_growth = 0.18
    elif sector in ["Industrials", "Consumer Defensive"]:
        max_base_growth = 0.12
    elif sector in ["Basic Materials", "Energy"]:
        max_base_growth = 0.08
    elif sector == "Financial Services":
        max_base_growth = 0.08
    else:
        max_base_growth = 0.15

    valid_growth_rates = []

    if not pd.isna(rev_growth):
        valid_growth_rates.append(rev_growth / 100)

    if not pd.isna(fcf_growth):
        valid_growth_rates.append(fcf_growth / 100)

    # If both are missing, use conservative defaults
    if len(valid_growth_rates) == 0:
        base_growth = 0.08
    else:
        base_growth = sum(valid_growth_rates) / len(valid_growth_rates)

    # Do not allow negative long-term DCF growth in the base case
    base_growth = max(base_growth, 0.03)

    # Cap based on sector
    base_growth = min(base_growth, max_base_growth)

    bear_growth = max(base_growth * 0.50, 0.02)
    bull_growth = min(base_growth + 0.05, max_base_growth + 0.05, 0.25)

    return bear_growth, base_growth, bull_growth

def calculate_beast_scores(metrics, sector):
    def clean(key, default=np.nan):
        val = metrics.get(key, default)
        return default if pd.isna(val) or val is None else val

    # Fetch Metrics
    rev_growth = clean('rev_growth')
    ebitda_growth = clean('ebitda_growth')
    eps_growth = clean('eps_growth')
    fcf_growth = clean('fcf_growth')
    gross_margin = clean('gross_margin')
    op_margin = clean('op_margin')
    fcf_margin = clean('fcf_margin')
    roic = clean('roic')
    f_score = clean('f_score', 5)
    debt_eq = clean('debt_eq')
    altman_z = clean('altman_z')
    peg = clean('peg')
    forward_pe = clean('forward_pe')
    ps_ratio = clean('ps_ratio')
    p_fcf = clean('p_fcf')
    fcf_yield = clean('fcf_yield')
    price_to_graham = clean('price_to_graham')
    share_growth = clean('share_growth')
    current_price = clean('current_price')
    market_cap = clean('market_cap')
    fcf = clean('fcf')

    # --- CONFIDENCE SCORE ---
    required_keys = [
        'rev_growth', 'ebitda_growth', 'eps_growth', 'fcf_growth',
        'gross_margin', 'op_margin', 'fcf_margin', 'roic', 'f_score',
        'debt_eq', 'altman_z', 'peg', 'forward_pe', 'ps_ratio', 'p_fcf',
        'fcf_yield', 'share_growth'
    ]

    available_count = sum(1 for key in required_keys if not pd.isna(metrics.get(key, np.nan)))
    confidence_pct = round((available_count / len(required_keys)) * 100, 1)

    if confidence_pct >= 80:
        confidence_label = "High"
    elif confidence_pct >= 55:
        confidence_label = "Medium"
    else:
        confidence_label = "Low"

    # --- SECTOR-SPECIFIC THRESHOLDS ---
    sector_thresholds = {
        "Technology": (50, 15, 10, 25),
        "Communication Services": (45, 15, 8, 20),
        "Consumer Cyclical": (35, 10, 3, 8),
        "Consumer Defensive": (30, 10, 3, 6),
        "Industrials": (30, 10, 3, 7),
        "Energy": (30, 10, 2, 5),
        "Financial Services": (np.nan, np.nan, 3, 6)
    }
    
    # Defaults: gross_margin_good, op_margin_good, ps_fair, ps_expensive
    default_thresholds = (40, 15, 5, 12)
    gross_margin_good, op_margin_good, ps_fair, ps_expensive = sector_thresholds.get(str(sector), default_thresholds)

    # --- SCORING LOGIC ---
    # Growth Score
    score_growth = 5
    if rev_growth > 30: score_growth += 2
    elif rev_growth > 20: score_growth += 1
    elif rev_growth < 0: score_growth -= 2
    if fcf_growth > 20: score_growth += 1
    if eps_growth > 20: score_growth += 1
    if ebitda_growth > 20: score_growth += 1
    score_growth = max(1, min(10, score_growth))

    # Quality Score
    score_quality = 5
    if roic > 15: score_quality += 2
    if not pd.isna(gross_margin_good) and gross_margin > gross_margin_good: score_quality += 1
    if not pd.isna(op_margin_good) and op_margin > op_margin_good: score_quality += 1
    if fcf_margin > 10: score_quality += 1
    if f_score >= 7: score_quality += 1
    if debt_eq > 1.5: score_quality -= 2
    if altman_z < 2.99: score_quality -= 2
    score_quality = max(1, min(10, score_quality))

    # Valuation Score
    score_valuation = 5
    if 0 < peg < 1: score_valuation += 2
    elif peg > 2: score_valuation -= 2
    if fcf_yield > 5: score_valuation += 1
    elif fcf_yield < 2: score_valuation -= 2
    if 0 < p_fcf < 25: score_valuation += 1
    elif p_fcf > 50: score_valuation -= 1

    # Growth-Adjusted Valuation
    growth_adjusted_ps = ps_ratio / rev_growth if (rev_growth > 0 and ps_ratio > 0) else np.nan
    if not pd.isna(growth_adjusted_ps):
        if rev_growth > 25 and gross_margin > gross_margin_good and growth_adjusted_ps < 0.40:
            score_valuation += 2
        elif growth_adjusted_ps > 0.80:
            score_valuation -= 2

    # Sector Valuation adjustment
    if rev_growth > 25 and gross_margin > gross_margin_good:
        if ps_ratio < ps_fair: score_valuation += 1
        elif ps_ratio > ps_expensive: score_valuation -= 2

    is_growth_sector = sector in ['Technology', 'Communication Services'] or 'Semiconductor' in str(sector)
    if not is_growth_sector and price_to_graham > 3:
        score_valuation -= 2

    score_valuation = max(1, min(10, score_valuation))

    # Risk Score
    score_risk = 10

    if debt_eq > 1.5:
        score_risk -= 2

    if fcf_yield < 0:
        score_risk -= 2

    if share_growth > 5:
        score_risk -= 2
        score_quality -= 1
        score_valuation -= 1

    if op_margin < 0:
        score_risk -= 1

    if altman_z < 2:
        score_risk -= 2

    score_quality = max(1, min(10, score_quality))
    score_valuation = max(1, min(10, score_valuation))
    score_risk = max(1, min(10, score_risk))

    final_score = (score_growth * 0.25) + (score_quality * 0.25) + (score_valuation * 0.30) + (score_risk * 0.20)

    bear_growth, base_growth, bull_growth = choose_dynamic_dcf_growth(
        rev_growth=rev_growth,
        fcf_growth=fcf_growth,
        sector=sector
    )

    dcf_bear = estimate_fair_value_from_fcf(
        fcf=fcf,
        market_cap=market_cap,
        current_price=current_price,
        growth_rate=bear_growth
    )

    dcf_base = estimate_fair_value_from_fcf(
        fcf=fcf,
        market_cap=market_cap,
        current_price=current_price,
        growth_rate=base_growth
    )

    dcf_bull = estimate_fair_value_from_fcf(
        fcf=fcf,
        market_cap=market_cap,
        current_price=current_price,
        growth_rate=bull_growth
    )

    margin_of_safety_base = ((dcf_base / current_price) - 1) * 100 if not pd.isna(dcf_base) and current_price > 0 else np.nan

    # --- LABELS & RED FLAGS ---

    cyclical_sectors = ["Basic Materials", "Energy"]
    is_cyclical = str(sector) in cyclical_sectors

    red_flags = []

    if debt_eq > 1.5:
        red_flags.append("High debt-to-equity")

    if fcf_yield < 0:
        red_flags.append("Negative free cash flow yield")

    if share_growth > 5:
        red_flags.append("High share dilution")

    if op_margin < 0:
        red_flags.append("Negative operating margin")

    if altman_z < 2:
        red_flags.append("Weak Altman Z-Score")

    if confidence_label == "Low":
        red_flags.append("Low data confidence")

    if ps_ratio > ps_expensive and rev_growth < 20:
        red_flags.append("Expensive P/S without strong growth")

    if not pd.isna(margin_of_safety_base) and margin_of_safety_base > 200:
        red_flags.append("DCF margin of safety is extremely high; check data reliability")

    if not pd.isna(margin_of_safety_base) and margin_of_safety_base < -30:
        red_flags.append("DCF suggests price is far above base fair value")

    # --- RED FLAG SCORE PENALTIES ---
    red_flag_penalty = 0

    if "High share dilution" in red_flags:
        red_flag_penalty += 0.75

    if "Negative operating margin" in red_flags:
        red_flag_penalty += 1.00

    if "High debt-to-equity" in red_flags:
        red_flag_penalty += 0.75

    if "Negative free cash flow yield" in red_flags:
        red_flag_penalty += 1.00

    if "Weak Altman Z-Score" in red_flags:
        red_flag_penalty += 0.75

    if "Low data confidence" in red_flags:
        red_flag_penalty += 1.00

    final_score = max(1, final_score - red_flag_penalty)

    # --- CYCLICAL / COMMODITY CAP ---
    if is_cyclical and final_score >= 8.0:
        final_score = min(final_score, 8.2)
        red_flags.append("Cyclical/commodity business; score capped because results may depend on commodity prices")

    blocking_red_flags = [
        "High share dilution",
        "Negative operating margin",
        "High debt-to-equity",
        "Negative free cash flow yield",
        "Weak Altman Z-Score",
        "Low data confidence",
        "DCF margin of safety is extremely high; check data reliability"
    ]

    has_blocking_red_flag = any(flag in red_flags for flag in blocking_red_flags)

    # --- FINAL LABEL ---
    if (
        confidence_label != "Low"
        and not has_blocking_red_flag
        and not is_cyclical
        and score_growth >= 8
        and score_quality >= 7
        and score_valuation >= 6.5
        and score_risk >= 6
        and final_score >= 8.0
    ):
        label = "💎 Absolute Gem / Potential Steal"

    elif final_score >= 7.5 and is_cyclical:
        label = "⛏️ Cyclical / Commodity Watchlist"

    elif final_score >= 7.5 and op_margin < 0:
        label = "🧪 Speculative Growth Watchlist"

    elif final_score >= 7.5:
        label = "📋 High-Quality Watchlist"

    elif final_score >= 6.5:
        label = "⏳ Good Company, Need Better Price"

    elif final_score >= 5.0:
        label = "⚖️ Average / Unclear"

    else:
        label = "🛑 Stay Away"

    gem_checklist = {
        "Growth >= 8": score_growth >= 8,
        "Quality >= 7": score_quality >= 7,
        "Valuation >= 6.5": score_valuation >= 6.5,
        "Risk >= 6": score_risk >= 6,
        "Final Score >= 8": final_score >= 8.0,
        "Confidence Not Low": confidence_label != "Low"
    }

    return {
        "growth": round(score_growth, 2),
        "quality": round(score_quality, 2),
        "valuation": round(score_valuation, 2),
        "risk": round(score_risk, 2),
        "final": round(final_score, 2),
        "label": label,
        "confidence_pct": confidence_pct,
        "confidence_label": confidence_label,
        "growth_adjusted_ps": round(growth_adjusted_ps, 3) if not pd.isna(growth_adjusted_ps) else None,
        "dcf_bear": round(dcf_bear, 2) if not pd.isna(dcf_bear) else None,
        "dcf_base": round(dcf_base, 2) if not pd.isna(dcf_base) else None,
        "dcf_bull": round(dcf_bull, 2) if not pd.isna(dcf_bull) else None,
        "dcf_bear_growth": round(bear_growth * 100, 2),
        "dcf_base_growth": round(base_growth * 100, 2),
        "dcf_bull_growth": round(bull_growth * 100, 2),
        "margin_of_safety_base": round(margin_of_safety_base, 2) if not pd.isna(margin_of_safety_base) else None,
        "gem_checklist": gem_checklist,
        "red_flags": red_flags,
        "red_flag_penalty": round(red_flag_penalty, 2),
    }
