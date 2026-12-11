"""Benchmark SVM against modern tree-ensemble models on several diabetes datasets.

Usage:  python benchmark.py
Outputs: benchmark_results.csv, benchmark_<dataset>_roc.png, benchmark_<dataset>_importance.png
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
SEED = 42
SVM_MAX_TRAIN = 10000  # SVM training time grows roughly with n^2, so cap it

try:
    from xgboost import XGBClassifier
except Exception:  # not installed or no wheel for this Python version
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None

# --------------------------------------------------------------- datasets
# Every dataset is described by a small config, so any new CSV can be added.
DATASETS = {
    "Pima Indians (768 rows)": {
        "file": "diabetes.csv",
        "target": "Outcome",
        "zero_as_missing": ["Glucose", "BloodPressure", "SkinThickness",
                            "Insulin", "BMI"],
    },
    "Diabetes Prediction (100k rows)": {
        "file": "diabetes_prediction_dataset.csv",
        "target": "diabetes",
        "zero_as_missing": [],
    },
}


def load_dataset(cfg):
    df = pd.read_csv(cfg["file"]).drop_duplicates()
    for col in cfg["zero_as_missing"]:
        df[col] = df[col].replace(0, np.nan)
    y = df[cfg["target"]].astype(int)
    X = df.drop(columns=[cfg["target"]])
    return X, y


def build_preprocessor(X):
    """Numeric columns: median + scaling. Text columns: most frequent + one-hot."""
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    parts = [("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                               ("sc", StandardScaler())]), num)]
    if cat:
        parts.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat))
    return ColumnTransformer(parts)


def model_zoo(pos_weight):
    """name -> (estimator, search space). pos_weight = negatives / positives."""
    zoo = {
        "SVM (RBF)": (
            SVC(kernel="rbf", class_weight="balanced", probability=True,
                random_state=SEED),
            {"clf__C": [0.1, 1, 10, 100], "clf__gamma": [0.001, 0.01, 0.1, "scale"]}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                   random_state=SEED, n_jobs=-1),
            {"clf__max_depth": [4, 8, 12, None], "clf__min_samples_leaf": [1, 3, 5, 10],
             "clf__max_features": ["sqrt", 0.5]}),
    }
    boost_space = {"clf__n_estimators": [150, 300, 500],
                   "clf__learning_rate": [0.03, 0.05, 0.1],
                   "clf__max_depth": [3, 4, 6]}
    if XGBClassifier is not None:
        zoo["XGBoost"] = (
            XGBClassifier(scale_pos_weight=pos_weight, eval_metric="logloss",
                          subsample=0.9, colsample_bytree=0.9,
                          random_state=SEED, n_jobs=-1, verbosity=0),
            dict(boost_space))
    if LGBMClassifier is not None:
        zoo["LightGBM"] = (
            LGBMClassifier(scale_pos_weight=pos_weight, subsample=0.9,
                           subsample_freq=1, colsample_bytree=0.9,
                           random_state=SEED, n_jobs=-1, verbose=-1),
            {"clf__n_estimators": [150, 300, 500],
             "clf__learning_rate": [0.03, 0.05, 0.1],
             "clf__num_leaves": [15, 31, 63]})
    if XGBClassifier is None and LGBMClassifier is None:
        zoo["Gradient Boosting (sklearn)"] = (
            HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
            {"clf__learning_rate": [0.03, 0.05, 0.1], "clf__max_depth": [3, 4, 6]})
    return zoo


def run_dataset(name, cfg):
    print(f"\n=== {name} ===")
    X, y = load_dataset(cfg)
    print(f"rows={len(X)}  features={X.shape[1]}  positive rate={y.mean():.3f}")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    big = len(X_tr) > 20000
    n_iter, folds = (6, 3) if big else (15, 5)
    pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()
    rows, curves, fitted = [], {}, {}
    for model_name, (est, space) in model_zoo(pos_weight).items():
        Xs, ys = X_tr, y_tr
        note = ""
        if model_name.startswith("SVM") and len(X_tr) > SVM_MAX_TRAIN:
            Xs, _, ys, _ = train_test_split(X_tr, y_tr, train_size=SVM_MAX_TRAIN,
                                            random_state=SEED, stratify=y_tr)
            note = f"trained on {SVM_MAX_TRAIN} rows only"
        pipe = Pipeline([("pre", build_preprocessor(X)), ("clf", est)])
        search = RandomizedSearchCV(
            pipe, space, n_iter=min(n_iter, int(np.prod([len(v) for v in space.values()]))),
            scoring="f1", cv=StratifiedKFold(folds, shuffle=True, random_state=SEED),
            random_state=SEED, n_jobs=1)
        t0 = time.time()
        search.fit(Xs, ys)
        secs = time.time() - t0
        best = search.best_estimator_
        pred = best.predict(X_te)
        proba = best.predict_proba(X_te)[:, 1]
        rows.append({
            "dataset": name, "model": model_name,
            "accuracy": accuracy_score(y_te, pred),
            "precision": precision_score(y_te, pred, zero_division=0),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, proba),
            "cv_f1": search.best_score_,
            "train_seconds": round(secs, 1),
            "best_params": str({k.replace("clf__", ""): v
                                for k, v in search.best_params_.items()}),
            "note": note})
        fpr, tpr, _ = roc_curve(y_te, proba)
        curves[model_name] = (fpr, tpr, rows[-1]["roc_auc"])
        fitted[model_name] = best
        r = rows[-1]
        print(f"{model_name:<14} acc={r['accuracy']:.3f} prec={r['precision']:.3f} "
              f"rec={r['recall']:.3f} f1={r['f1']:.3f} auc={r['roc_auc']:.3f} "
              f"({secs:.0f}s) {note}")
    slug = "".join(ch if ch.isalnum() else "_" for ch in name.split(" (")[0]).lower()
    plot_roc(name, curves, f"benchmark_{slug}_roc.png")
    plot_importance(name, fitted, X, f"benchmark_{slug}_importance.png")
    return rows


def plot_roc(name, curves, path):
    colors = ["#3A66D4", "#E8613B", "#2B2147", "#2E9A6F", "#9A6FD0"]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for (m, (fpr, tpr, auc)), c in zip(curves.items(), colors):
        ax.plot(fpr, tpr, lw=2, color=c, label=f"{m} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#999")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curves: {name}", fontsize=10); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_importance(name, fitted, X, path):
    """Feature importance of the best available tree model."""
    for m in ["XGBoost", "LightGBM", "Random Forest", "Gradient Boosting (sklearn)"]:
        if m in fitted and hasattr(fitted[m].named_steps["clf"], "feature_importances_"):
            pipe = fitted[m]
            names = pipe.named_steps["pre"].get_feature_names_out()
            imp = pipe.named_steps["clf"].feature_importances_
            order = np.argsort(imp)[-10:]
            fig, ax = plt.subplots(figsize=(5.2, 3.8))
            ax.barh([n.split("__")[-1] for n in names[order]], imp[order], color="#E8613B")
            ax.set_title(f"{m} feature importance: {name}", fontsize=10)
            fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
            return


if __name__ == "__main__":
    results = []
    for ds_name, ds_cfg in DATASETS.items():
        if not os.path.exists(ds_cfg["file"]):
            print(f"\nSkipping '{ds_name}': {ds_cfg['file']} not found in this folder.")
            continue
        results += run_dataset(ds_name, ds_cfg)
    if results:
        out = pd.DataFrame(results)
        out.to_csv("benchmark_results.csv", index=False)
        print("\nSaved benchmark_results.csv")
        print(out[["dataset", "model", "accuracy", "recall", "f1", "roc_auc"]]
              .round(3).to_string(index=False))
