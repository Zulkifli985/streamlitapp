import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_data import metrics, raw_data

df = raw_data()
m = metrics()
split = m["split"]

st.markdown(
    "**Business question:** at the moment a finished-goods Delivery Note (DN) is imported, "
    "can we forecast whether it will be closed (Close Loading List, CLL) within 24 hours "
    "(`PASS`) or breach the target (`FAIL`), so that the warehouse can plan its logistics volume?"
)

with st.container(horizontal=True):
    st.metric("Delivery notes", f"{len(df):,}", border=True)
    st.metric("Locations", df["ShipTo_IFX_Location"].nunique(), border=True)
    st.metric("FAIL rate", f"{(df['Result'] == 'FAIL').mean():.3%}", border=True)
    st.metric(
        "Period",
        f"{df['ImportTime'].min():%d %b %Y} – {df['ImportTime'].max():%d %b %Y}",
        border=True,
    )

st.subheader("Train / test split (70% / 30%, stratified)", anchor=False)
split_df = pd.DataFrame(
    {
        "Set": ["Training (70%)", "Test (30%)"],
        "DNs": [split["train"], split["test"]],
        "FAIL": [split["train_fail"], split["test_fail"]],
    }
)
split_df["PASS"] = split_df["DNs"] - split_df["FAIL"]
split_df["Share"] = split_df["DNs"] / split["total"]
c1, c2 = st.columns([1, 1])
with c1:
    st.dataframe(
        split_df,
        hide_index=True,
        column_config={"Share": st.column_config.NumberColumn(format="percent")},
        alt="Train and test split sizes",
    )
    st.caption(
        f"15% of the training set ({split['val']:,} DNs) is held out internally for early stopping "
        "and decision-threshold tuning. The 30% test set is only used for final evaluation."
    )
with c2:
    st.altair_chart(
        alt.Chart(split_df)
        .mark_arc(innerRadius=60)
        .encode(theta="DNs:Q", color=alt.Color("Set:N", title=None), tooltip=["Set", "DNs", "FAIL"]),
        alt="Donut chart of the 70/30 split",
    )

st.subheader("Exploratory analysis", anchor=False)
c1, c2 = st.columns(2)
with c1, st.container(border=True):
    st.markdown("**Total process time distribution (hours)**")
    binned = (
        df.assign(Hours=np.floor(df["Total Process Time"].clip(upper=27)))
        .groupby(["Hours", "ShipTo_IFX_Location"])
        .size()
        .reset_index(name="DNs")
    )
    hist = (
        alt.Chart(binned)
        .mark_bar(opacity=0.8)
        .encode(
            alt.X("Hours:Q", title="Hours from import to CLL", bin=alt.Bin(step=1)),
            alt.Y("DNs:Q", title="Count DN"),
            alt.Color("ShipTo_IFX_Location:N", title="Location"),
            tooltip=["Hours", "ShipTo_IFX_Location", "DNs"],
        )
    )
    rule = alt.Chart(pd.DataFrame({"x": [24]})).mark_rule(color="red", strokeDash=[4, 4]).encode(x="x:Q")
    st.altair_chart(hist + rule, alt="Histogram of total process time with 24 hour FAIL line")
    st.caption("Red dashed line: 24 h target. DNs at or above it are labelled FAIL.")
with c2, st.container(border=True):
    st.markdown("**Daily DN volume by location**")
    daily = (
        df.assign(Date=df["ImportTime"].dt.floor("D"))
        .groupby(["Date", "ShipTo_IFX_Location"])
        .size()
        .reset_index(name="DNs")
    )
    st.altair_chart(
        alt.Chart(daily)
        .mark_line()
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("DNs:Q", title="DNs imported per day"),
            color=alt.Color("ShipTo_IFX_Location:N", title="Location"),
        ),
        alt="Daily DN import volume by location",
    )

with st.container(border=True):
    st.markdown("**FAIL DNs by import date** – breaches cluster on a few disrupted days")
    fails = df[df["Result"] == "FAIL"].assign(Date=lambda d: d["ImportTime"].dt.floor("D"))
    st.altair_chart(
        alt.Chart(fails)
        .mark_bar()
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("count():Q", title="FAIL DNs"),
            color=alt.Color("ShipTo_IFX_Location:N", title="Location"),
        ),
        alt="FAIL DNs per import date",
    )

with st.expander("Raw data sample"):
    st.dataframe(df.head(500), hide_index=True, alt="Raw delivery note sample")
