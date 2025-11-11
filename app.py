# app.py
import streamlit as st
import pandas as pd
import json
import requests
import matplotlib.pyplot as plt
from datetime import datetime
import streamlit as st
api_key = st.secrets["OPENAI_API_KEY"]


# -------------------------
# Load investment data
# -------------------------
with open("data/investments.json", "r", encoding="utf-8") as f:
    INVESTMENT_DATA = json.load(f)

# -------------------------
# Helper functions
# -------------------------
def explain_investment_type(option):
    # Option may be either a dict (investment entry) or a name string
    name = option["name"].lower() if isinstance(option, dict) else str(option).lower()
    if "stocks" in name or "stock" in name:
        return "High liquidity with strong long-term return potential through equity markets."
    elif "crypto" in name:
        return "Extremely volatile but offers massive upside. Requires caution and market awareness."
    elif "forex" in name:
        return "24x5 global market exposure. Returns vary with global economic and political events."
    elif "derivative" in name or "derivatives" in name:
        return "Highly speculative instruments requiring deep market knowledge. Very high risk."
    elif "startup" in name:
        return "Potential for massive gains, but highly illiquid and risky due to startup failure rate."
    elif "thematic" in name:
        return "Sector-focused funds that benefit from long-term trends in specific industries."
    elif "mutual" in name and "balanced" not in name:
        return "Diversified investment across asset classes managed by professionals."
    elif "sip" in name:
        return "Disciplined, regular investing to benefit from rupee cost averaging."
    elif "nps" in name:
        return "Government-backed retirement plan with tax benefits and market-linked returns."
    elif "gold" in name:
        return "Safe haven during inflation or crisis; also diversifies your portfolio."
    elif "ppf" in name:
        return "Safe, government-backed scheme ideal for long-term savings with tax benefits."
    elif "fd" in name:
        return "Low-risk investment with fixed returns over a chosen term."
    elif "epf" in name:
        return "Employee savings with employer contribution. Locked until retirement."
    elif "nsc" in name:
        return "Government savings bond suitable for conservative investors with 5-year lock-in."
    elif "pomis" in name:
        return "Monthly income scheme by Post Office, best for retirees or stable income seekers."
    elif "rd" in name:
        return "Small monthly savings with fixed return, good for disciplined savers."
    elif "reit" in name:
        return "Real estate exposure without owning property. Regular dividend potential."
    elif "balanced" in name:
        return "Mix of debt and equity for balanced risk and return."
    return "A stable investment option based on your profile."

def general_reason_text(age, risk):
    reasons = []
    r = risk.lower()
    if r == 'low':
        reasons.append("You prefer safer investments with stable returns.")
    elif r == 'moderate':
        reasons.append("You're open to moderate risk for better returns.")
    elif r == 'high':
        reasons.append("You're comfortable taking high risk for potentially high returns.")

    if age < 30:
        reasons.append("As a young investor, you have time to recover from market fluctuations.")
    elif 30 <= age <= 50:
        reasons.append("You're in your prime earning years, so a balanced portfolio is ideal.")
    elif age > 50:
        reasons.append("At your age, capital preservation is important, so safer options are prioritized.")

    return " ".join(reasons)

from pypfopt.efficient_frontier import EfficientFrontier
from pypfopt.risk_models import CovarianceShrinkage
from pypfopt.expected_returns import mean_historical_return
import numpy as np
import re

def parse_return_value(ret_str):
    """Convert return strings like '7.1%' or '10-12%' to a decimal average."""
    try:
        nums = [float(x) for x in re.findall(r"[\d.]+", ret_str)]
        if not nums:
            return 0.05
        if len(nums) == 2:
            return np.mean(nums) / 100
        return nums[0] / 100
    except:
        return 0.05


def suggest_portfolio_allocation(risk_level, duration, goal):
    """
    Optimized + categorized allocation using PyPortfolioOpt.
    Output always grouped as: Debt/FD, Balanced Funds, Equity, Gold/Other.
    """
    # Get relevant investments
    investments = INVESTMENT_DATA.get(risk_level.lower(), [])
    if not investments:
        return {"Debt/FD": 60, "Balanced Funds": 25, "Equity": 10, "Gold/Other": 5}

    # Extract names & expected returns
    names = [inv["name"] for inv in investments]
    returns = [parse_return_value(inv.get("return", "6%")) for inv in investments]

    # Create simulated price data
    np.random.seed(42)
    price_data = pd.DataFrame({
        name: 100 * (1 + np.random.normal(r, 0.02, 60)).cumprod() for name, r in zip(names, returns)
    })

    mu = mean_historical_return(price_data)
    S = CovarianceShrinkage(price_data).ledoit_wolf()
    ef = EfficientFrontier(mu, S)

    # Risk-based optimization
    try:
        if risk_level == "low":
            ef.efficient_risk(target_volatility=0.05)
        elif risk_level == "moderate":
            ef.efficient_risk(target_volatility=0.10)
        else:
            ef.efficient_return(target_return=max(mu.mean(), 0.15))
    except Exception:
        ef.max_sharpe()

    weights = ef.clean_weights()

    # Map optimized assets into categories
    grouped = {"Debt/FD": 0, "Balanced Funds": 0, "Equity": 0, "Gold/Other": 0}
    for name, w in weights.items():
        lname = name.lower()
        if any(k in lname for k in ["fd", "ppf", "epf", "nsc", "pomis", "rd", "nps"]):
            grouped["Debt/FD"] += w
        elif "balanced" in lname or "hybrid" in lname:
            grouped["Balanced Funds"] += w
        elif any(k in lname for k in ["stock", "equity", "sip", "mutual", "reits", "thematic"]):
            grouped["Equity"] += w
        elif any(k in lname for k in ["gold", "etf", "reit"]):
            grouped["Gold/Other"] += w

    # Normalize to sum to 100%
    total = sum(grouped.values())
    if total > 0:
        grouped = {k: round(v * 100 / total, 1) for k, v in grouped.items()}
    else:
        grouped = {"Debt/FD": 60, "Balanced Funds": 25, "Equity": 10, "Gold/Other": 5}

    # 🔧 Ensure total = 100 exactly
    diff = 100 - sum(grouped.values())
    if abs(diff) >= 0.1:
        grouped["Debt/FD"] += round(diff, 1)

    return grouped



import streamlit as st
import requests

def ai_generated_insight(name, age, goal, risk_level, duration, amount):
    """
    Generates an AI-based financial insight using Perplexity AI.
    Falls back to rule-based advice if Perplexity API fails.
    """

    prompt = f"""
    You are a professional financial advisor.
    Provide a short personalized investment insight for this user:

    Name: {name}
    Age: {age}
    Investment Amount: ₹{amount:,.2f}
    Risk Level: {risk_level}
    Goal: {goal}
    Duration: {duration} years

    Respond in 3–5 sentences with practical and human-like advice.
    """

    pplx_key = st.secrets.get("PERPLEXITY_API_KEY")
    if pplx_key:
        try:
            url = "https://api.perplexity.ai/chat/completions"
            headers = {
                "Authorization": f"Bearer {pplx_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": "sonar",  # ✅ working free model
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
                "max_tokens": 180,
            }

            resp = requests.post(url, json=payload, headers=headers, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            ai_text = data["choices"][0]["message"]["content"].strip()
            return "💡 AI Insight:\n" + ai_text

        except Exception as e:
            st.warning("⚙️ Perplexity failed — using offline rule-based insight.")
            st.caption(f"Reason: {e}")

    # 🧩 Rule-Based Fallback
    base = f"{name}, at age {age} with a {risk_level} risk profile and goal '{goal}' over {duration} years"
    if risk_level.lower() == "high":
        return base + (
            ", focusing on higher equity exposure could boost long-term returns. "
            "Diversify across 4–6 core stocks or ETFs and keep 15% in safer instruments."
        )
    elif risk_level.lower() == "moderate":
        return base + (
            ", a balanced mix of equity and debt will smooth returns while offering growth potential. "
            "Use SIPs for disciplined investing and rebalance your portfolio annually."
        )
    else:
        return base + (
            ", prioritize capital preservation — PPF, EPF, and short-term FDs are ideal. "
            "Maintain an emergency fund equal to 3–6 months of expenses."
        )


def compute_allocation_amounts(allocation, amount):
    # allocation: dict of percentages, amount: numeric
    return {k: round((pct / 100.0) * amount, 2) for k, pct in allocation.items()}

def filter_investments_by_profile(risk_level, age):
    entries = INVESTMENT_DATA.get(risk_level.lower(), [])
    filtered = [inv for inv in entries if inv.get("min_age", 0) <= age <= inv.get("max_age", 200)]
    return filtered

# Historical price fetcher (Alpha Vantage)
def get_historical_prices_alpha(symbol, api_key, days=120):
    """
    Returns DataFrame with 'date' (datetime) and 'close' (float).
    If failure, returns None.
    """
    if not api_key:
        return None
    url = "https://www.alphavantage.co/query"
    params = {
        "function": "TIME_SERIES_DAILY",
        "symbol": symbol,
        "outputsize": "compact",
        "apikey": api_key
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
        print("🔍 API raw response:", data)

        # Look for appropriate key
        ts = data.get("Time Series (Daily)") or data.get("Time Series (Daily)") 
        if not ts:
            return None
        rows = []
        for date_str, values in ts.items():
            rows.append({"date": pd.to_datetime(date_str), "close": float(values["4. close"])})
        df = pd.DataFrame(rows).sort_values("date")
        # last `days` rows
        if len(df) > days:
            df = df.tail(days)
        return df
    except Exception:
        return None

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Smart-Advisor", layout="wide")
st.title("🤖 SMART ADVISOR FOR PERSONAL FINANCE ")

with st.sidebar:
    st.header("Profile Input")
    name = st.text_input("👤 Your Name", value="")
    age = st.number_input("🎂 Your Age", min_value=1, step=1)
    amount = st.number_input("💰 Investment Amount (₹)", min_value=0.0, step=100.0)
    risk_level = st.selectbox("📊 Select Risk Level", ["low", "moderate", "high"])
    goal = st.selectbox(
        "🎯 Investment Goal",
        ["Wealth Growth", "Retirement", "Child Education", "Emergency Fund", "Tax Saving"]
    )
    duration = st.slider("⏰ Investment Duration (years)", 1, 40, 5)
    st.markdown("---")
    st.markdown("🔑 External API (optional)")
    av_api = "GFWNXESQTTQ9JEBZ"
    st.caption("Alpha Vantage key set directly in code for internal use.")


col1, col2 = st.columns([2, 1])

with col1:
    st.header("📝 Recommendations")
    if st.button("🔍 Suggest Investments"):
        if age < 18:
            st.warning("You must be at least 18 years old to invest.")
        elif risk_level.lower() not in INVESTMENT_DATA:
            st.error("Invalid risk level selected.")
        else:
            filtered = filter_investments_by_profile(risk_level.lower(), age)
            if filtered:
                st.success(f"Hi {name}, based on your profile, here's what we suggest:")
                st.markdown(f"> 💬 **{general_reason_text(age, risk_level.lower())}**")
                cards = []
                for inv in filtered:
                    inv_exp = explain_investment_type(inv)
                    pros = inv.get("pros", [])
                    cons = inv.get("cons", [])
                    # Expanders for details
                    with st.expander(f"📌 {inv['name']}"):
                        st.markdown(f"- 📈 **Return:** {inv.get('return','N/A')}")
                        st.markdown(f"- ⏳ **Lock-in:** {inv.get('lock_in','N/A')}")
                        st.markdown(f"- 💡 **Why this?** {inv_exp}")
                        st.markdown(f"- ✅ **Pros:** {'; '.join(pros) if pros else 'N/A'}")
                        st.markdown(f"- ❌ **Cons:** {'; '.join(cons) if cons else 'N/A'}")
                        link = inv.get("link")
                        if link:
                            st.markdown(f"- 🔗 [Learn More]({link})")
                    cards.append({
                        "name": inv["name"],
                        "return": inv.get("return", "N/A"),
                        "lock_in": inv.get("lock_in", "N/A"),
                        "explanation": inv_exp,
                        "pros": "; ".join(pros) if pros else "N/A",
                        "cons": "; ".join(cons) if cons else "N/A"
                    })

                # Comparison table
                st.markdown("### 📊 Investment Comparison Table")
                df = pd.DataFrame(cards).set_index("name")
                st.dataframe(df)

                # Portfolio allocation suggestion
                st.markdown("---")
                st.markdown("### 💼 Suggested Portfolio Allocation")
                allocation = suggest_portfolio_allocation(risk_level, duration, goal)
                alloc_df = pd.DataFrame(list(allocation.items()), columns=["Asset Type", "Allocation (%)"]).set_index("Asset Type")
                st.dataframe(alloc_df)
                alloc_amounts = compute_allocation_amounts(allocation, amount)
                st.markdown("#### Allocation in ₹")
                st.table(pd.DataFrame(list(alloc_amounts.items()), columns=["Asset Type", "Amount (₹)"]).set_index("Asset Type"))

                # AI-style insight
                st.markdown("---")
                st.markdown("### 🤖 AI Insight")
                st.info(ai_generated_insight(name, age, goal, risk_level, duration, amount))

            else:
                st.warning("No suitable investments found for your age and risk profile.")

with col2:
    st.header("📘 Summary & Quick Actions")
    st.markdown("#### Snapshot")
    st.write(f"**Name:** {name}")
    st.write(f"**Age:** {age}")
    st.write(f"**Investment Amount:** ₹{amount:,.2f}")
    st.write(f"**Risk Level:** {risk_level.capitalize()}")
    st.write(f"**Goal:** {goal}")
    st.write(f"**Duration:** {duration} years")
    st.markdown("---")
    st.markdown("### Quick Pick — Explore a Ticker")
    # Provide a list of tickers gathered from investments (if any)
    all_tickers = []
    mapping = {}  # ticker -> friendly name
    for tier in INVESTMENT_DATA.values():
        for it in tier:
            for t in it.get("tickers", []) or []:
                all_tickers.append(t)
                mapping[t] = it.get("name", t)
    if all_tickers:
        selected_ticker = st.selectbox("Select ticker to view historical trend", [""] + sorted(list(set(all_tickers))))
    else:
        selected_ticker = st.text_input("Enter ticker (e.g., AAPL, VOO)")

    if st.button("📈 Show Historical Trend", key="hist_btn"):
        symbol = selected_ticker.strip()
        if not symbol:
            st.warning("Please select or enter a ticker symbol.")
        else:
            st.info(f"Fetching historical data for {symbol}...")
            df_hist = get_historical_prices_alpha(symbol, av_api, days=180)
            if df_hist is None or df_hist.empty:
                st.error("Unable to fetch historical data. Check API key, symbol, or API limits.")
            else:
                st.subheader(f"Historical Close — {symbol} (last {len(df_hist)} days)")
                fig, ax = plt.subplots(figsize=(6, 3))
                ax.plot(df_hist["date"], df_hist["close"])
                ax.set_xlabel("Date")
                ax.set_ylabel("Adjusted Close")
                ax.grid(True)
                st.pyplot(fig)

# Bottom: Full report export (simple)
st.markdown("---")
st.header("📘 Investment Summary Report")

def build_summary_text(name, age, amount, risk_level, goal, duration, allocation):
    lines = [
        f"Name: {name}",
        f"Age: {age}",
        f"Investment Amount: ₹{amount:,.2f}",
        f"Risk Level: {risk_level}",
        f"Goal: {goal}",
        f"Duration: {duration} years",
        "",
        "Suggested Allocation:",
    ]
    for k, v in allocation.items():
        lines.append(f"- {k}: {v}%")
    lines.append("")
    lines.append("Recommendation Rationale:")
    lines.append(general_reason_text(age, risk_level))
    return "\n".join(lines)


from fpdf import FPDF
from datetime import datetime

if st.button("📊 Download PDF Report"):
    if "summary_text" not in st.session_state:
        # Build the text again if user didn't click "Generate Summary"
        allocation = suggest_portfolio_allocation(risk_level, duration, goal)
        summary_text = build_summary_text(name, age, amount, risk_level, goal, duration, allocation)
    else:
        summary_text = st.session_state["summary_text"]

    # --- Start PDF Build ---
    pdf = FPDF()
    pdf.add_page()
    
    # Header
    pdf.set_font("Arial", "B", 16)
    pdf.cell(200, 10, txt="Smart Advisor for Personal Finance", ln=True, align="C")
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 8, txt=f"Report generated on {datetime.now().strftime('%d-%m-%Y %H:%M')}", ln=True, align="C")
    pdf.line(10, 30, 200, 30)
    pdf.ln(12)

    # --- User Profile ---
    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 10, "User Profile", ln=True)
    pdf.set_font("Arial", size=12)
    pdf.multi_cell(0, 8, f"Name: {name}\nAge: {age}\nInvestment Amount: Rs. {amount:,.2f}\nRisk Level: {risk_level.capitalize()}\nGoal: {goal}\nDuration: {duration} years")
    pdf.ln(6)

    # --- Portfolio Allocation ---
    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 10, "Suggested Portfolio Allocation", ln=True)
    pdf.set_font("Arial", size=12)
    allocation = suggest_portfolio_allocation(risk_level, duration, goal)
    for k, v in allocation.items():
        pdf.cell(0, 8, f"- {k}: {v}%", ln=True)
    pdf.ln(6)

    # --- AI Insight ---
    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 10, "AI Financial Insight", ln=True)
    pdf.set_font("Arial", size=12)
    insight = ai_generated_insight(name, age, goal, risk_level, duration, amount)
    safe_insight = insight.encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 8, safe_insight)
    pdf.ln(6)

    # --- General Reason ---
    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 10, "Recommendation Rationale", ln=True)
    pdf.set_font("Arial", size=12)
    reason = general_reason_text(age, risk_level)
    safe_reason = reason.encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 8, safe_reason)

    # --- Footer ---
    pdf.ln(10)
    pdf.set_font("Arial", "I", 10)
    pdf.cell(0, 10, txt="Generated by AI Robo-Advisor | © 2025 Smart Advisor Project", align="C")

    # Save and offer download
    pdf_file = "SmartAdvisor_Report.pdf"
    pdf.output(pdf_file)
    with open(pdf_file, "rb") as f:
        st.download_button("⬇️ Download Full Report (PDF)", f, file_name=pdf_file)
        

st.sidebar.write("OpenAI Key loaded:", bool(st.secrets.get("OPENAI_API_KEY")))
st.sidebar.write("Perplexity Key loaded:", bool(st.secrets.get("PERPLEXITY_API_KEY")))



# End of app
