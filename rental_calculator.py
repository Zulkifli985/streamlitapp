"""
Rental Real Estate Calculator
MAXD 5213 Special Topics in Applied Data Science - Lab Exercise (Streamlit III)

An interactive Streamlit dashboard that estimates the monthly mortgage and the
annual profit of a rental property.

Inputs (sidebar sliders):
    1. House Price         - value of the real estate
    2. Monthly Rent        - rent charged each month
    3. Down Payment        - amount paid upfront to the bank
    4. Loan Term in Years  - number of years the loan is financed
    5. Annual Interest     - annual interest rate (%) charged by the bank
    6. Monthly Taxes       - landlord taxes paid to the local authorities

Outputs (main panel):
    1. House Price
    2. Down Payment (and its percentage of the House Price)
    3. Principle               = House Price - Down Payment
    4. Monthly Mortgage        (see calculate_monthly_mortgage)
    5. Monthly Rent-to-Value   = (Monthly Rent / House Price) x 100%
    6. Annual Gross Rental     = Monthly Rent x 12
    7. Annual Profit           = Annual Gross Rental
                                 - (Monthly Mortgage + Monthly Taxes) x 12

Run locally:
    streamlit run streamlit_app.py
"""

import streamlit as st

MONTHS_PER_YEAR = 12


def calculate_monthly_mortgage(principle: float, annual_interest_pct: float, loan_term_years: int) -> float:
    """Return the monthly mortgage payment for a fixed-rate loan.

    Steps (source: https://finance.zacks.com/manually-calculate-mortgage-1820.html):
        1. Monthly rate = annual interest rate / 12
        2. Add 1 to the monthly rate
        3. Number of payments = loan term in years x 12
        4. Raise (1 + monthly rate) to the power of -(number of payments)
        5. Subtract that result from 1
        6. Divide the monthly rate by the result of step 5
        7. Multiply by the amount borrowed (principle)

    Example: 265,000 over 15 years at 4.32% -> 2,002.93 per month.
    """
    monthly_rate = (annual_interest_pct / 100) / MONTHS_PER_YEAR
    num_payments = loan_term_years * MONTHS_PER_YEAR

    # With 0% interest the formula divides by zero; the loan is simply split evenly.
    if monthly_rate == 0:
        return principle / num_payments

    discount = 1 - (1 + monthly_rate) ** (-num_payments)
    return (monthly_rate / discount) * principle


# ---------------------------------------------------------------------------
# Inputs (Table 1) - sidebar sliders, ranges and defaults follow Figure 1
# ---------------------------------------------------------------------------
house_price = st.sidebar.slider("House Price", min_value=200_000, max_value=2_000_000, value=500_000, step=10_000)
monthly_rent = st.sidebar.slider("Monthly Rent", min_value=1_000, max_value=10_000, value=3_000, step=100)
down_payment = st.sidebar.slider("Down Payment", min_value=40_000, max_value=400_000, value=100_000, step=5_000)
loan_term_years = st.sidebar.slider("Loan Term in Years", min_value=1, max_value=30, value=30)
annual_interest = st.sidebar.slider("Annual Interest", min_value=0.00, max_value=10.00, value=5.00, step=0.05)
monthly_taxes = st.sidebar.slider("Monthly Taxes", min_value=0, max_value=1_000, value=250, step=10)

# ---------------------------------------------------------------------------
# Calculations (Table 2)
# ---------------------------------------------------------------------------
down_payment_pct = down_payment / house_price * 100
principle = house_price - down_payment
principle_pct = principle / house_price * 100
monthly_mortgage = calculate_monthly_mortgage(principle, annual_interest, loan_term_years)
rent_to_value_pct = monthly_rent / house_price * 100
annual_gross_rental = monthly_rent * MONTHS_PER_YEAR
annual_profit = annual_gross_rental - (monthly_mortgage + monthly_taxes) * MONTHS_PER_YEAR

# ---------------------------------------------------------------------------
# Outputs - layout follows Figure 1
# ---------------------------------------------------------------------------
st.title("Rental Real Estate Calculator")

st.write(f"House Price: ${house_price:,.0f}")
st.write(f"Down Payment ({down_payment_pct:.0f}%): ${down_payment:,.0f}")
st.write(f"Principle: ${principle:,.0f} ({principle_pct:.1f}%)")
st.write(f"Monthly Mortgage: ${monthly_mortgage:,.0f}")
st.write(f"Monthly Rent-To-Value: {rent_to_value_pct:.2f}%")
st.write(f"Annual Gross Rental: ${annual_gross_rental:,.0f}")
st.write(f"Annual Profit: ${annual_profit:,.0f}")
