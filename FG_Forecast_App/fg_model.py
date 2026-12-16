"""Shared data preparation and deep learning model for the FG DN forecast project.

Only information that is known when a Delivery Note (DN) is imported is used as
model input. ``Total Process Time`` and ``Close Loading List_CLL`` describe the
outcome itself (Result = FAIL when process time >= 24 h), so they are excluded
from the features to avoid target leakage.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "FG Raw_Cleaned.csv"
MODEL_DIR = ROOT / "model"
TABLEAU_DIR = ROOT / "tableau"

SEED = 42
TEST_SIZE = 0.30
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

FEATURES = [
    "loc_DCE",
    "log_qty",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "month_sin",
    "month_cos",
    "log_backlog",
    "log_imp_1h",
    "log_imp_6h",
    "log_imp_24h",
    "log_qty_24h",
    "log_aged_open_12h",
    "log_closed_1h",
    "log_closed_6h",
    "log_hrs_since_close",
]

FEATURE_LABELS = {
    "loc_DCE": "Ship-to location is DCE",
    "log_qty": "DN quantity (log)",
    "hour_sin": "Import hour (sin)",
    "hour_cos": "Import hour (cos)",
    "dow_sin": "Import weekday (sin)",
    "dow_cos": "Import weekday (cos)",
    "is_weekend": "Weekend import",
    "month_sin": "Import month (sin)",
    "month_cos": "Import month (cos)",
    "log_backlog": "Open DNs at location (log)",
    "log_imp_1h": "DNs imported last 1 h (log)",
    "log_imp_6h": "DNs imported last 6 h (log)",
    "log_imp_24h": "DNs imported last 24 h (log)",
    "log_qty_24h": "Quantity imported last 24 h (log)",
    "log_aged_open_12h": "DNs still open > 12 h (log)",
    "log_closed_1h": "Loading lists closed last 1 h (log)",
    "log_closed_6h": "Loading lists closed last 6 h (log)",
    "log_hrs_since_close": "Hours since last closure (log)",
}


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["ImportTime"] = pd.to_datetime(df["ImportTime"], dayfirst=True)
    df["CLL_Time"] = pd.to_datetime(df["Close Loading List_CLL"], dayfirst=True)
    df["Result"] = df["Result"].str.strip().str.upper()
    return df.sort_values("ImportTime").reset_index(drop=True)


def _workload_features(g: pd.DataFrame) -> pd.DataFrame:
    """Real-time workload signals for one location, computed at each import time."""
    imp = g["ImportTime"].to_numpy()
    cll_sorted = np.sort(g["CLL_Time"].to_numpy())
    cll_by_imp = g["CLL_Time"].to_numpy()
    qty_cum = np.concatenate([[0.0], np.cumsum(g["Quantity"].to_numpy())])
    t = imp

    out = pd.DataFrame(index=g.index)
    before_t = np.searchsorted(imp, t, "left")
    out["backlog"] = before_t - np.searchsorted(cll_sorted, t, "right")
    for h in (1, 6, 24):
        start = np.searchsorted(imp, t - np.timedelta64(h, "h"), "left")
        out[f"imp_{h}h"] = before_t - start
        if h == 24:
            out["qty_24h"] = qty_cum[before_t] - qty_cum[start]

    # DNs imported 12-30 h ago that are still not closed at time t (a "stuck" signal).
    lo = np.searchsorted(imp, t - np.timedelta64(30, "h"), "left")
    hi = np.searchsorted(imp, t - np.timedelta64(12, "h"), "left")
    aged = np.zeros(len(t), dtype=np.int64)
    for i in range(len(t)):
        if hi[i] > lo[i]:
            aged[i] = int((cll_by_imp[lo[i] : hi[i]] > t[i]).sum())
    out["aged_open_12h"] = aged

    # Throughput: loading lists closed recently and hours since the last closure (stall signal).
    closed_by_t = np.searchsorted(cll_sorted, t, "right")
    for h in (1, 6):
        out[f"closed_{h}h"] = closed_by_t - np.searchsorted(cll_sorted, t - np.timedelta64(h, "h"), "right")
    last = cll_sorted[np.clip(closed_by_t - 1, 0, None)]
    gap = (t - last) / np.timedelta64(1, "h")
    out["hrs_since_close"] = np.where(closed_by_t > 0, gap, 24.0).clip(0, 48)
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    parts = [_workload_features(g) for _, g in df.groupby("ShipTo_IFX_Location", sort=False)]
    df = df.join(pd.concat(parts))

    it = df["ImportTime"]
    hour = it.dt.hour + it.dt.minute / 60
    dow = it.dt.dayofweek
    month = it.dt.month
    df["Weekday"] = dow.map(dict(enumerate(WEEKDAYS)))
    df["WeekdayNum"] = dow + 1
    df["loc_DCE"] = (df["ShipTo_IFX_Location"] == "DCE").astype(float)
    df["log_qty"] = np.log1p(df["Quantity"].clip(lower=0))
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["dow_sin"], df["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    df["is_weekend"] = (dow >= 5).astype(float)
    df["month_sin"], df["month_cos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
    for c in (
        "backlog", "imp_1h", "imp_6h", "imp_24h", "qty_24h", "aged_open_12h",
        "closed_1h", "closed_6h", "hrs_since_close",
    ):
        df[f"log_{c}"] = np.log1p(df[c].clip(lower=0))
    df["y"] = (df["Result"] == "FAIL").astype(int)
    return df


def single_row_features(
    location: str,
    quantity: float,
    import_time: pd.Timestamp,
    backlog: int,
    imp_1h: int,
    imp_6h: int,
    imp_24h: int,
    qty_24h: float,
    aged_open_12h: int,
    closed_1h: int,
    closed_6h: int,
    hrs_since_close: float,
) -> pd.DataFrame:
    hour = import_time.hour + import_time.minute / 60
    dow = import_time.dayofweek
    month = import_time.month
    row = {
        "loc_DCE": float(location == "DCE"),
        "log_qty": np.log1p(quantity),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * dow / 7),
        "dow_cos": np.cos(2 * np.pi * dow / 7),
        "is_weekend": float(dow >= 5),
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        "log_backlog": np.log1p(backlog),
        "log_imp_1h": np.log1p(imp_1h),
        "log_imp_6h": np.log1p(imp_6h),
        "log_imp_24h": np.log1p(imp_24h),
        "log_qty_24h": np.log1p(qty_24h),
        "log_aged_open_12h": np.log1p(aged_open_12h),
        "log_closed_1h": np.log1p(closed_1h),
        "log_closed_6h": np.log1p(closed_6h),
        "log_hrs_since_close": np.log1p(min(max(hrs_since_close, 0.0), 48.0)),
    }
    return pd.DataFrame([row])[FEATURES]


class DNNet(nn.Module):
    """Feed-forward deep neural network (multilayer perceptron) for tabular data."""

    def __init__(self, n_features: int, hidden: tuple[int, ...] = (128, 64, 32), dropout: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def predict_proba(model: DNNet, x: np.ndarray, batch: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(torch.sigmoid(model(torch.tensor(x[i : i + batch], dtype=torch.float32))).numpy())
    return np.concatenate(out) if out else np.array([])
