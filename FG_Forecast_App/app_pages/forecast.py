import altair as alt
import pandas as pd
import streamlit as st

from app_data import metrics, predictions

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
LABELS = ["PASS", "FAIL"]

pred = predictions()
thr = metrics()["threshold"]

st.caption(
    f"30% hold-out test set ({len(pred):,} DNs) scored by the deep neural network. "
    f"A DN is forecast as FAIL when its predicted probability ≥ {thr:.2f}."
)

with st.container(horizontal=True, vertical_alignment="bottom"):
    loc = st.segmented_control(
        "ShipTo IFX location", ["All", "DCA", "DCE"], default="All", required=True, key="loc"
    )
    d_min, d_max = pred["ImportTime"].min().date(), pred["ImportTime"].max().date()
    rng = st.slider("Import date", d_min, d_max, (d_min, d_max), format="DD MMM YY", key="dates")

view = pred[(pred["ImportTime"].dt.date >= rng[0]) & (pred["ImportTime"].dt.date <= rng[1])]
if loc != "All":
    view = view[view["ShipTo_IFX_Location"] == loc]

if view.empty:
    st.warning("No delivery notes match the selected filters.")
    st.stop()

act, prd = view["Actual_Result"], view["Predicted_Result"]
tp_pass = int(((act == "PASS") & (prd == "PASS")).sum())
accuracy = (act == prd).mean()
precision_pass = tp_pass / max(int((prd == "PASS").sum()), 1)
recall_pass = tp_pass / max(int((act == "PASS").sum()), 1)
tp_fail = int(((act == "FAIL") & (prd == "FAIL")).sum())
recall_fail = tp_fail / max(int((act == "FAIL").sum()), 1)

with st.container(horizontal=True):
    st.metric("Accuracy", f"{accuracy:.2%}", border=True)
    st.metric("Precision (PASS)", f"{precision_pass:.2%}", border=True)
    st.metric("Recall (PASS)", f"{recall_pass:.2%}", border=True)
    st.metric("Recall (FAIL)", f"{recall_fail:.2%}", border=True)
    st.metric("DNs in view", f"{len(view):,}", border=True)

left, right = st.columns([1, 1.4])
with left, st.container(border=True):
    st.markdown("**Confusion matrix (count DN)**")
    cm = pd.crosstab(act, prd).reindex(index=LABELS, columns=LABELS, fill_value=0)
    cm_long = cm.reset_index().melt(id_vars="Actual_Result", var_name="Predicted", value_name="Count DN")
    base = alt.Chart(cm_long).encode(
        x=alt.X("Predicted:N", sort=LABELS, title="Prediction (Result)", axis=alt.Axis(orient="top", labelAngle=0)),
        y=alt.Y("Actual_Result:N", sort=LABELS, title="Actual (Result)"),
    )
    heat = base.mark_rect().encode(
        color=alt.Color("Count DN:Q", scale=alt.Scale(type="log", scheme="teals"), legend=None)
    )
    text = base.mark_text(fontSize=18, fontWeight="bold").encode(
        text=alt.Text("Count DN:Q", format=","),
        color=alt.condition(alt.datum["Count DN"] > cm.to_numpy().max() / 10, alt.value("white"), alt.value("black")),
    )
    st.altair_chart((heat + text).properties(height=260), alt="Confusion matrix of actual versus predicted result")
    totals = cm.copy()
    totals["Grand total"] = totals.sum(axis=1)
    totals.loc["Grand total"] = totals.sum()
    st.dataframe(totals, alt="Confusion matrix with grand totals")


def weekday_chart(frame: pd.DataFrame, col: str, colors: list[str], title: str) -> alt.LayerChart:
    agg = frame.groupby(["Weekday", col]).size().reset_index(name="Count DN")
    agg["order"] = agg[col].map({"PASS": 0, "FAIL": 1})
    bars = (
        alt.Chart(agg)
        .mark_bar()
        .encode(
            x=alt.X("Weekday:N", sort=WEEKDAYS, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Count DN:Q", stack="zero"),
            color=alt.Color(f"{col}:N", scale=alt.Scale(domain=["FAIL", "PASS"], range=colors), title=title),
            order=alt.Order("order:Q"),
            tooltip=["Weekday", col, alt.Tooltip("Count DN:Q", format=",")],
        )
    )
    labels = (
        alt.Chart(agg)
        .mark_text(dy=12, color="white", fontWeight="bold")
        .encode(
            x=alt.X("Weekday:N", sort=WEEKDAYS),
            y=alt.Y("Count DN:Q", stack="zero"),
            detail=f"{col}:N",
            order=alt.Order("order:Q"),
            text=alt.Text("Count DN:Q", format=","),
        )
    )
    return (bars + labels).properties(height=250)


with right:
    with st.container(border=True):
        st.markdown("**Daily DN forecast** (predicted result by import weekday)")
        st.altair_chart(
            weekday_chart(view, "Predicted_Result", ["#e15759", "#59a14f"], "Prediction"),
            alt="Stacked bar of predicted PASS and FAIL DNs by weekday",
        )
    with st.container(border=True):
        st.markdown("**Daily DN actual** (actual result by import weekday)")
        st.altair_chart(
            weekday_chart(view, "Actual_Result", ["#f28e2b", "#76b7b2"], "Actual"),
            alt="Stacked bar of actual PASS and FAIL DNs by weekday",
        )

with st.container(border=True):
    st.markdown("**Daily volume forecast over time** – forecast FAIL vs actual FAIL per day")
    daily = (
        view.assign(Date=view["ImportTime"].dt.floor("D"))
        .groupby("Date")
        .agg(
            Total=("DeliveryNo", "size"),
            Actual_FAIL=("Actual_Result", lambda s: (s == "FAIL").sum()),
            Forecast_FAIL=("Predicted_Result", lambda s: (s == "FAIL").sum()),
            Expected_FAIL=("Prob_FAIL", "sum"),
        )
        .reset_index()
    )
    long = daily.melt("Date", ["Actual_FAIL", "Forecast_FAIL", "Expected_FAIL"], var_name="Series", value_name="DNs")
    st.altair_chart(
        alt.Chart(long)
        .mark_line(point=True)
        .encode(x=alt.X("Date:T", title=None), y="DNs:Q", color="Series:N", tooltip=["Date:T", "Series", "DNs"]),
        alt="Daily actual, forecast and expected FAIL DNs",
    )
    st.caption("Expected_FAIL is the sum of predicted FAIL probabilities – a soft volume forecast of breaches.")

with st.expander("Highest-risk DNs in view"):
    st.dataframe(
        view.sort_values("Prob_FAIL", ascending=False).head(200),
        hide_index=True,
        column_config={"Prob_FAIL": st.column_config.ProgressColumn("P(FAIL)", min_value=0.0, max_value=1.0, format="%.3f")},
        alt="Top 200 DNs by predicted FAIL probability",
    )
