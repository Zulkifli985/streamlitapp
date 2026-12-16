# Real-time logistics finished goods DN forecast

MAXD 5213 Special Topics in Applied Data Science – Individual Project (Zulkifli bin Md Nasir, M152510004).

A deep learning (PyTorch multilayer perceptron) model predicts whether a finished-goods Delivery
Note (DN) will be closed within 24 hours (`Result = PASS`) or breach the target (`FAIL`), using only
information available at the moment the DN is imported (location, quantity, time and live warehouse
workload). Data is split 70% training / 30% test (stratified). Results are served in a Streamlit app.

## Project structure
```
streamlit_app.py      entry point (st.navigation)
app_pages/            Overview · Forecast dashboard · Model performance · Predict a DN
app_data.py           cached loaders for data, metrics, predictions and model
fg_model.py           feature engineering + DNN definition (shared)
train_model.py        trains the DNN (70/30 split) and writes model/ and tableau/ outputs
make_figures.py       static PNG figures for the presentation
data/                 FG Raw_Cleaned.csv
model/                dnn_model.pt, metrics.json, predictions.csv
tableau/              fg_dn_predictions.csv + TABLEAU_GUIDE.md
```

## Run locally
```bash
pip install -r requirements.txt
python train_model.py        # optional – model outputs are already committed
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud
Push this folder to GitHub, then **Create app** → choose the repo/branch and set the main file path
to `streamlit_app.py` (or `<folder>/streamlit_app.py` if this folder is inside a larger repo).
`requirements.txt` installs the CPU-only PyTorch wheel to keep the deployment small.
