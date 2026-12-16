"""Cached loaders shared by the Streamlit pages."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st
import torch

from fg_model import FEATURES, MODEL_DIR, DNNet, load_raw, predict_proba


@st.cache_data(show_spinner="Loading delivery notes...")
def raw_data() -> pd.DataFrame:
    return load_raw()


@st.cache_data
def metrics() -> dict:
    return json.loads((MODEL_DIR / "metrics.json").read_text())


@st.cache_data(show_spinner="Loading test-set predictions...")
def predictions() -> pd.DataFrame:
    return pd.read_csv(MODEL_DIR / "predictions.csv", parse_dates=["ImportTime"])


@st.cache_resource
def model_bundle() -> tuple[DNNet, np.ndarray, np.ndarray, float]:
    ckpt = torch.load(MODEL_DIR / "dnn_model.pt", map_location="cpu", weights_only=False)
    model = DNNet(len(FEATURES))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, np.array(ckpt["scaler_mean"]), np.array(ckpt["scaler_scale"]), float(ckpt["threshold"])


def score(features: pd.DataFrame) -> np.ndarray:
    model, mean, scale, _ = model_bundle()
    x = ((features[FEATURES].to_numpy() - mean) / scale).astype(np.float32)
    return predict_proba(model, x)
