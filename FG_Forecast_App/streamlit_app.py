import streamlit as st

st.set_page_config(page_title="FG DN forecast", page_icon=":material/local_shipping:", layout="wide")

page = st.navigation(
    [
        st.Page(
            "app_pages/overview.py",
            title="Overview",
            icon=":material/home:",
            help="Business problem, dataset summary and the 70/30 train-test split.",
        ),
        st.Page(
            "app_pages/forecast.py",
            title="Forecast dashboard",
            icon=":material/dashboard:",
            help="Confusion matrix, accuracy/precision/recall and daily DN forecast vs actual on the 30% test set.",
        ),
        st.Page(
            "app_pages/model.py",
            title="Model performance",
            icon=":material/insights:",
            help="Deep learning model architecture, ROC and PR curves, training history and feature importance.",
        ),
        st.Page(
            "app_pages/predict.py",
            title="Predict a DN",
            icon=":material/online_prediction:",
            help="Score a new delivery note in real time and see its probability of breaching 24 hours.",
        ),
    ],
    position="top",
)

st.title("Real-time logistics finished goods DN forecast", anchor=False)
page.run()
