from datetime import datetime

import pandas as pd
import streamlit as st

from app_data import metrics, model_bundle, score
from fg_model import single_row_features

thr = metrics()["threshold"]
model_bundle()

st.caption("Enter the details of a new delivery note and the current warehouse workload at import time.")

with st.form("predict"):
    c1, c2, c3 = st.columns(3)
    with c1:
        location = st.segmented_control("ShipTo IFX location", ["DCA", "DCE"], default="DCA", required=True)
        quantity = st.number_input("Quantity", min_value=0.0, value=25000.0, step=1000.0)
        date = st.date_input("Import date", value=datetime(2025, 10, 1))
        time = st.time_input("Import time", value=datetime(2025, 10, 1, 9, 0).time())
    with c2:
        backlog = st.number_input("Open DNs at location", min_value=0, value=105, help="DNs imported but not yet closed (CLL).")
        imp_1h = st.number_input("DNs imported in last 1 h", min_value=0, value=18)
        imp_6h = st.number_input("DNs imported in last 6 h", min_value=0, value=104)
        imp_24h = st.number_input("DNs imported in last 24 h", min_value=0, value=440)
        qty_24h = st.number_input("Quantity imported in last 24 h", min_value=0.0, value=2.5e7, step=1e6)
    with c3:
        aged = st.number_input("DNs still open after 12 h", min_value=0, value=0, key="aged")
        closed_1h = st.number_input("Loading lists closed in last 1 h", min_value=0, value=18)
        closed_6h = st.number_input("Loading lists closed in last 6 h", min_value=0, value=100)
        hrs = st.number_input("Hours since last closure", min_value=0.0, max_value=48.0, value=0.1, step=0.5, key="hrs")
    submitted = st.form_submit_button("Predict", icon=":material/online_prediction:", type="primary", key="predict_btn")

if submitted:
    feats = single_row_features(
        location, quantity, pd.Timestamp.combine(date, time), backlog, imp_1h, imp_6h, imp_24h,
        qty_24h, aged, closed_1h, closed_6h, hrs,
    )
    p = float(score(feats)[0])
    result = "FAIL" if p >= thr else "PASS"
    with st.container(horizontal=True):
        st.metric("Predicted result", result, border=True)
        st.metric("P(FAIL)", f"{p:.2%}", border=True)
        st.metric("Decision threshold", f"{thr:.2%}", border=True)
    if result == "FAIL":
        st.error("High risk this DN will not be closed within 24 hours. Prioritise loading.", title="Breach risk")
    else:
        st.success("This DN is expected to be closed within 24 hours.", title="On track")
