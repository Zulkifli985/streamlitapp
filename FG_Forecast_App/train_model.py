"""Train the deep learning DN Result classifier (70% train / 30% test).

Run:  python train_model.py
Outputs:
  model/dnn_model.pt          PyTorch weights + scaler + decision threshold
  model/metrics.json          test metrics, curves, training history, importance
  model/predictions.csv       test-set predictions used by the Streamlit app
  tableau/fg_dn_predictions.csv  test-set predictions for the Tableau dashboard
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

from fg_model import (
    FEATURE_LABELS,
    FEATURES,
    MODEL_DIR,
    SEED,
    TABLEAU_DIR,
    TEST_SIZE,
    DNNet,
    build_features,
    load_raw,
    predict_proba,
)

EPOCHS = 60
BATCH = 2048
LR = 1e-3
PATIENCE = 10


def metric_block(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = (p >= thr).astype(int)
    # Positive class for the business = FAIL (1); PASS-oriented scores are reported too.
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision_fail": precision_score(y, pred, zero_division=0),
        "recall_fail": recall_score(y, pred, zero_division=0),
        "f1_fail": f1_score(y, pred, zero_division=0),
        "precision_pass": tn / (tn + fn) if (tn + fn) else 0.0,
        "recall_pass": tn / (tn + fp) if (tn + fp) else 0.0,
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main() -> None:
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    df = build_features(load_raw())
    print(f"Features built for {len(df):,} DNs in {time.time() - t0:.1f}s")

    idx_train, idx_test = train_test_split(
        df.index, test_size=TEST_SIZE, stratify=df["y"], random_state=SEED
    )
    # Validation subset (from the 70 % training data only) for early stopping and threshold tuning.
    idx_fit, idx_val = train_test_split(
        idx_train, test_size=0.15, stratify=df.loc[idx_train, "y"], random_state=SEED
    )

    scaler = StandardScaler().fit(df.loc[idx_fit, FEATURES])
    X = scaler.transform(df[FEATURES]).astype(np.float32)
    y = df["y"].to_numpy().astype(np.float32)

    x_fit, y_fit = torch.tensor(X[idx_fit]), torch.tensor(y[idx_fit])
    n_pos = float(y_fit.sum())
    pos_weight = torch.tensor((len(y_fit) - n_pos) / n_pos) ** 0.5

    model = DNNet(len(FEATURES))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    history, best_ap, best_state, wait = [], -1.0, None, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(x_fit))
        total = 0.0
        for i in range(0, len(perm), BATCH):
            b = perm[i : i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(x_fit[b]), y_fit[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        p_val = predict_proba(model, X[idx_val])
        with torch.no_grad():
            val_loss = loss_fn(
                torch.logit(torch.tensor(p_val).clamp(1e-7, 1 - 1e-7)), torch.tensor(y[idx_val])
            ).item()
        ap = average_precision_score(y[idx_val], p_val)
        history.append(
            {"epoch": epoch, "train_loss": total / len(perm), "val_loss": val_loss, "val_pr_auc": ap}
        )
        print(f"epoch {epoch:02d} train_loss={total / len(perm):.4f} val_loss={val_loss:.4f} val_PR-AUC={ap:.4f}")
        if ap > best_ap:
            best_ap, best_state, wait = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print("Early stopping")
                break
    assert best_state is not None
    model.load_state_dict(best_state)

    # Decision threshold that maximises F1 for FAIL on the validation subset.
    p_val = predict_proba(model, X[idx_val])
    prec, rec, thr = precision_recall_curve(y[idx_val], p_val)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    threshold = float(thr[int(np.argmax(f1))])

    p_test = predict_proba(model, X[idx_test])
    y_test = y[idx_test].astype(int)
    dnn = metric_block(y_test, p_test, threshold)
    dnn_05 = metric_block(y_test, p_test, 0.5)

    # Baselines for comparison.
    baseline_all_pass = metric_block(y_test, np.zeros(len(y_test)), 0.5)
    logreg = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[idx_train], y[idx_train])
    p_lr = logreg.predict_proba(X[idx_test])[:, 1]
    lr_block = metric_block(y_test, p_lr, 0.5)

    # Permutation importance (drop in test PR-AUC).
    rng = np.random.default_rng(SEED)
    Xt = X[idx_test].copy()
    base_ap = dnn["pr_auc"]
    importance = []
    for j, f in enumerate(FEATURES):
        drops = []
        for _ in range(3):
            Xp = Xt.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base_ap - average_precision_score(y_test, predict_proba(model, Xp)))
        importance.append({"feature": FEATURE_LABELS[f], "importance": float(np.mean(drops))})
    importance.sort(key=lambda r: r["importance"], reverse=True)

    fpr, tpr, _ = roc_curve(y_test, p_test)
    pr_p, pr_r, _ = precision_recall_curve(y_test, p_test)
    sel = np.unique(np.linspace(0, len(fpr) - 1, min(400, len(fpr))).astype(int))
    sel_pr = np.unique(np.linspace(0, len(pr_p) - 1, min(400, len(pr_p))).astype(int))

    split = {
        "total": len(df),
        "train": len(idx_train),
        "test": len(idx_test),
        "train_fail": int(df.loc[idx_train, "y"].sum()),
        "test_fail": int(df.loc[idx_test, "y"].sum()),
        "fit": len(idx_fit),
        "val": len(idx_val),
    }
    metrics = {
        "threshold": threshold,
        "pos_weight": float(pos_weight),
        "split": split,
        "dnn": dnn,
        "dnn_threshold_0_5": dnn_05,
        "baseline_all_pass": baseline_all_pass,
        "logistic_regression": lr_block,
        "history": history,
        "importance": importance,
        "roc": {"fpr": fpr[sel].tolist(), "tpr": tpr[sel].tolist()},
        "pr": {"precision": pr_p[sel_pr].tolist(), "recall": pr_r[sel_pr].tolist()},
        "architecture": f"{len(FEATURES)} -> Dense128-BN-ReLU-Drop0.2 -> Dense64-BN-ReLU-Drop0.2 -> Dense32-BN-ReLU-Drop0.2 -> 1 (sigmoid)",
        "data_range": [str(df["ImportTime"].min()), str(df["ImportTime"].max())],
    }

    MODEL_DIR.mkdir(exist_ok=True)
    TABLEAU_DIR.mkdir(exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "features": FEATURES,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "threshold": threshold,
        },
        MODEL_DIR / "dnn_model.pt",
    )
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    test = df.loc[idx_test].copy()
    test["Prob_FAIL"] = p_test
    test["Predicted_Result"] = np.where(p_test >= threshold, "FAIL", "PASS")
    out = test[
        [
            "DeliveryNo",
            "ShipTo_IFX_Location",
            "Quantity",
            "ImportTime",
            "Weekday",
            "WeekdayNum",
            "backlog",
            "aged_open_12h",
            "Result",
            "Predicted_Result",
            "Prob_FAIL",
        ]
    ].rename(columns={"Result": "Actual_Result"})
    out = out.sort_values("ImportTime")
    out.to_csv(MODEL_DIR / "predictions.csv", index=False)
    out.assign(ImportTime=out["ImportTime"].dt.strftime("%Y-%m-%d %H:%M:%S")).to_csv(
        TABLEAU_DIR / "fg_dn_predictions.csv", index=False
    )

    print(json.dumps({k: metrics[k] for k in ("threshold", "split")}, indent=2))
    print("DNN (tuned threshold):", json.dumps(dnn, indent=2, default=float))
    print("LogReg:", json.dumps(lr_block, indent=2, default=float))
    print("Top features:", importance[:5])
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
