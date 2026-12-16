import altair as alt
import pandas as pd
import streamlit as st

from app_data import metrics

m = metrics()
dnn, lr, base = m["dnn"], m["logistic_regression"], m["baseline_all_pass"]

st.subheader("Deep neural network (multilayer perceptron, PyTorch)", anchor=False)
st.code(m["architecture"], language=None)
st.caption(
    "Loss: weighted binary cross-entropy (pos_weight = "
    f"{m['pos_weight']:.1f} for FAIL) · Optimiser: AdamW (lr 1e-3, weight decay 1e-4) · "
    "Batch 2,048 · Early stopping on validation PR-AUC · Decision threshold tuned for best FAIL F1 "
    f"on validation = {m['threshold']:.3f}"
)

with st.container(horizontal=True):
    st.metric("ROC-AUC", f"{dnn['roc_auc']:.3f}", border=True)
    st.metric("PR-AUC", f"{dnn['pr_auc']:.3f}", border=True)
    st.metric("Accuracy", f"{dnn['accuracy']:.2%}", border=True)
    st.metric("Precision (FAIL)", f"{dnn['precision_fail']:.2%}", border=True)
    st.metric("Recall (FAIL)", f"{dnn['recall_fail']:.2%}", border=True)

st.markdown("**Comparison on the 30% test set**")
rows = []
for name, blk in [
    ("Deep neural network (tuned threshold)", dnn),
    ("Deep neural network (threshold 0.5)", m["dnn_threshold_0_5"]),
    ("Logistic regression (balanced)", lr),
    ("Naive baseline (always PASS)", base),
]:
    rows.append(
        {
            "Model": name,
            "Accuracy": blk["accuracy"],
            "Precision FAIL": blk["precision_fail"],
            "Recall FAIL": blk["recall_fail"],
            "F1 FAIL": blk["f1_fail"],
            "ROC-AUC": blk["roc_auc"],
            "PR-AUC": blk["pr_auc"],
            "False alarms": blk["confusion"]["fp"],
        }
    )
pct = st.column_config.NumberColumn(format="%.3f")
st.dataframe(
    pd.DataFrame(rows),
    hide_index=True,
    column_config={c: pct for c in ["Accuracy", "Precision FAIL", "Recall FAIL", "F1 FAIL", "ROC-AUC", "PR-AUC"]},
    alt="Model comparison table",
)

c1, c2 = st.columns(2)
with c1, st.container(border=True):
    st.markdown("**ROC curve**")
    roc = pd.DataFrame(m["roc"])
    diag = pd.DataFrame({"fpr": [0, 1], "tpr": [0, 1]})
    st.altair_chart(
        alt.Chart(roc).mark_line(color="#4e79a7").encode(
            x=alt.X("fpr:Q", title="False positive rate"), y=alt.Y("tpr:Q", title="True positive rate")
        )
        + alt.Chart(diag).mark_line(strokeDash=[4, 4], color="grey").encode(x="fpr", y="tpr"),
        alt="ROC curve of the deep neural network",
    )
with c2, st.container(border=True):
    st.markdown("**Precision–recall curve (FAIL class)**")
    st.altair_chart(
        alt.Chart(pd.DataFrame(m["pr"])).mark_line(color="#e15759").encode(
            x=alt.X("recall:Q", title="Recall"), y=alt.Y("precision:Q", title="Precision")
        ),
        alt="Precision recall curve",
    )

c1, c2 = st.columns(2)
with c1, st.container(border=True):
    st.markdown("**Training history**")
    hist = pd.DataFrame(m["history"]).melt("epoch", ["train_loss", "val_loss"], var_name="Loss", value_name="value")
    st.altair_chart(
        alt.Chart(hist).mark_line(point=True).encode(x="epoch:Q", y=alt.Y("value:Q", title="BCE loss"), color="Loss:N"),
        alt="Training and validation loss by epoch",
    )
with c2, st.container(border=True):
    st.markdown("**Permutation feature importance** (drop in test PR-AUC)")
    imp = pd.DataFrame(m["importance"])
    st.altair_chart(
        alt.Chart(imp).mark_bar(color="#59a14f").encode(
            x=alt.X("importance:Q", title="Importance"), y=alt.Y("feature:N", sort="-x", title=None)
        ),
        alt="Permutation feature importance",
    )

st.info(
    f"Only {m['split']['test_fail']} of {m['split']['test']:,} test DNs are FAIL "
    f"({m['split']['test_fail'] / m['split']['test']:.2%}). Accuracy is therefore dominated by PASS; "
    "ROC-AUC, PR-AUC and FAIL recall are the honest measures of breach-detection ability.",
    title="Reading the metrics",
)
