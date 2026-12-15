"""
US Population Dashboard
MAXD 5213 Special Topics in Applied Data Science - Streamlit lab

Interactive dashboard of US state populations (2010-2019), based on the
Streamlit blog tutorial "Building a dashboard in Python using Streamlit":
    https://discuss.streamlit.io/t/building-a-dashboard-in-python-using-streamlit/60621
    https://www.youtube.com/watch?v=asFqpMDSPdM

Stack:
    - pandas  : data wrangling (load, filter by year, year-over-year differences)
    - Altair  : heatmap of population by state and year
    - Plotly  : choropleth map of the US
    - Streamlit: frontend (sidebar filters, metrics, layout)

Key questions answered:
    1. How do total populations compare among states?        -> choropleth map, top states table
    2. How do state populations evolve over time?             -> heatmap
    3. Which states gained/lost more than 50,000 people?      -> gains/losses metrics, migration donuts

Data: US Census Bureau, reshaped to one row per (state, year) in
data/us-population-2010-2019-reshaped.csv
"""

from pathlib import Path

import altair as alt
import pandas as pd
import plotly.express as px
import streamlit as st

DATA_FILE = Path(__file__).parent.parent / "data" / "us-population-2010-2019-reshaped.csv"
MIGRATION_THRESHOLD = 50_000

# Each theme is (Plotly continuous colour scale, Altair/Vega colour scheme, donut colours).
COLOR_THEMES = {
    "blues": ("blues", "blues", "#29b5e8"),
    "greens": ("greens", "greens", "#27AE60"),
    "reds": ("reds", "reds", "#E74C3C"),
    "viridis": ("viridis", "viridis", "#7B68EE"),
    "plasma": ("plasma", "plasma", "#F39C12"),
}

st.set_page_config(page_title="US population dashboard", page_icon="🏂", layout="wide")


# ---------------------------------------------------------------------------
# Data loading and wrangling (pandas)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    """Load the reshaped census data (columns: states, states_code, id, year, population)."""
    return pd.read_csv(path, index_col=0)


def calculate_population_difference(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Return each state's population in `year` and its change from the previous year.

    For the first year in the data there is no previous year, so the difference is 0.
    """
    current = df[df["year"] == year].set_index("states")
    previous = df[df["year"] == year - 1].set_index("states")["population"]
    current["population_difference"] = (current["population"] - previous).fillna(0)
    return current.reset_index().sort_values("population_difference", ascending=False)


def format_number(num: float) -> str:
    """Abbreviate a population number, e.g. 39512223 -> '39.5 M', 85000 -> '85 K'."""
    if abs(num) >= 1_000_000:
        return f"{num / 1_000_000:.1f} M"
    return f"{num / 1_000:.0f} K"


# ---------------------------------------------------------------------------
# Charts (Altair + Plotly)
# ---------------------------------------------------------------------------
def make_heatmap(df: pd.DataFrame, scheme: str) -> alt.Chart:
    """Heatmap of population: years on the y-axis, states on the x-axis."""
    return (
        alt.Chart(df)
        .mark_rect()
        .encode(
            y=alt.Y("year:O", title="Year"),
            x=alt.X("states:O", title=None, axis=alt.Axis(labelAngle=-90)),
            color=alt.Color("max(population):Q", legend=None, scale=alt.Scale(scheme=scheme)),
            stroke=alt.value("black"),
            strokeWidth=alt.value(0.25),
            tooltip=[
                alt.Tooltip("states:N", title="State"),
                alt.Tooltip("year:O", title="Year"),
                alt.Tooltip("population:Q", title="Population", format=","),
            ],
        )
        .properties(height=300)
    )


def make_choropleth(df: pd.DataFrame, color_scale: str):
    """US map with each state coloured by its population in the selected year."""
    fig = px.choropleth(
        df,
        locations="states_code",
        locationmode="USA-states",
        color="population",
        color_continuous_scale=color_scale,
        range_color=(0, df["population"].max()),
        scope="usa",
        hover_name="states",
        labels={"population": "Population"},
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=350,
        paper_bgcolor="rgba(0,0,0,0)",
        geo_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def make_donut(percent: int, label: str, color: str) -> alt.LayerChart:
    """Donut chart showing `percent` of states, with the value written in the centre."""
    source = pd.DataFrame({"part": ["", label], "value": [100 - percent, percent]})
    base = alt.Chart(source).encode(
        theta=alt.Theta("value:Q"),
        color=alt.Color(
            "part:N",
            scale=alt.Scale(domain=[label, ""], range=[color, "#e0e0e0"]),
            legend=None,
        ),
    )
    ring = base.mark_arc(innerRadius=45, cornerRadius=20)
    text = (
        alt.Chart(pd.DataFrame({"text": [f"{percent} %"]}))
        .mark_text(align="center", fontSize=24, fontWeight=700, color=color)
        .encode(text="text:N")
    )
    return (ring + text).properties(width=130, height=130)


# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
df = load_data(DATA_FILE)

with st.sidebar:
    st.title("🏂 US population dashboard")
    years = sorted(df["year"].unique(), reverse=True)
    selected_year = st.selectbox("Select a year", years)
    selected_theme = st.selectbox("Select a color theme", list(COLOR_THEMES))

plotly_scale, altair_scheme, accent_color = COLOR_THEMES[selected_theme]
df_year = df[df["year"] == selected_year].sort_values("population", ascending=False)
df_diff = calculate_population_difference(df, selected_year)
has_previous_year = selected_year > df["year"].min()

# ---------------------------------------------------------------------------
# Dashboard layout: 3 columns (gains/losses | map + heatmap | top states)
# ---------------------------------------------------------------------------
col_left, col_mid, col_right = st.columns((1.5, 4.5, 2), gap="medium")

with col_left:
    st.subheader("Gains/losses")

    if has_previous_year:
        top, bottom = df_diff.iloc[0], df_diff.iloc[-1]
        st.metric(
            top["states"],
            format_number(top["population"]),
            delta=format_number(top["population_difference"]),
        )
        st.metric(
            bottom["states"],
            format_number(bottom["population"]),
            delta=format_number(bottom["population_difference"]),
        )
    else:
        st.metric("No previous year", "-", delta="-")
        st.metric("No previous year", "-", delta="-")

    st.subheader("States migration")
    st.caption(f"Share of states with more than {MIGRATION_THRESHOLD:,} people moving in/out")

    if has_previous_year:
        num_states = len(df_diff)
        inbound_pct = round(len(df_diff[df_diff["population_difference"] > MIGRATION_THRESHOLD]) / num_states * 100)
        outbound_pct = round(len(df_diff[df_diff["population_difference"] < -MIGRATION_THRESHOLD]) / num_states * 100)
    else:
        inbound_pct = outbound_pct = 0

    st.write("Inbound")
    st.altair_chart(make_donut(inbound_pct, "Inbound", "#27AE60"), width="content")
    st.write("Outbound")
    st.altair_chart(make_donut(outbound_pct, "Outbound", "#E74C3C"), width="content")

with col_mid:
    st.subheader(f"Total population, {selected_year}")
    st.plotly_chart(make_choropleth(df_year, plotly_scale))
    st.altair_chart(make_heatmap(df, altair_scheme))

with col_right:
    st.subheader("Top states")
    st.dataframe(
        df_year[["states", "population"]],
        hide_index=True,
        column_config={
            "states": st.column_config.TextColumn("States"),
            "population": st.column_config.ProgressColumn(
                "Population",
                format="compact",
                min_value=0,
                max_value=int(df_year["population"].max()),
            ),
        },
    )

    with st.expander("About", expanded=True):
        st.write(
            """
            - Data: [U.S. Census Bureau](https://www.census.gov/data/datasets/time-series/demo/popest/2010s-state-total.html).
            - **Gains/losses**: states with the largest population increase and decrease for the selected year.
            - **States migration**: percentage of states with annual inbound/outbound migration above 50,000.
            """
        )
