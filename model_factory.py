"""Shared model-building code used by the Streamlit app and export_models.py."""
import ast
import os

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from benchmark import (DATASETS, load_dataset,
                       build_preprocessor as build_generic_preprocessor)
from preprocess import load_data, get_splits, build_preprocessor

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None

PIMA = "Pima Indians (768 rows)"
KAGGLE = "Diabetes Prediction (100k rows)"
MODEL_DIR = "models"


def available_models():
    names = ["SVM (RBF)", "Random Forest"]
    if XGBClassifier is not None:
        names.append("XGBoost")
    if LGBMClassifier is not None:
        names.append("LightGBM")
    return names


def split(ds):
    if ds == PIMA:
        return get_splits(load_data("diabetes.csv"))
    X, y = load_dataset(DATASETS[ds])
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def tuned_params(name, ds):
    """Best parameters found by benchmark.py for this dataset, if present."""
    try:
        table = pd.read_csv("benchmark_results.csv")
        row = table[(table["model"] == name) & (table["dataset"] == ds)].iloc[0]
        return ast.literal_eval(row["best_params"])
    except Exception:
        return {}


def build_model(ds, name, quick=False, shrink_rf=False):
    """Train one model on one dataset's training split and return it.

    quick=True is the emergency path used by the app when no saved model is
    available: it trains on a 20,000-row sample with fewer trees so that a
    free cloud server never has to wait for minutes.
    """
    X_train, _, y_train, _ = split(ds)
    if quick and len(X_train) > 20000:
        X_train, _, y_train, _ = train_test_split(
            X_train, y_train, train_size=20000, random_state=42,
            stratify=y_train)
    pre = (build_preprocessor() if ds == PIMA
           else build_generic_preprocessor(X_train))
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    params = dict(tuned_params(name, ds))
    if quick or shrink_rf:
        params["n_estimators"] = min(params.get("n_estimators", 300),
                                     100 if shrink_rf else 150)
    if shrink_rf and name == "Random Forest":
        params["max_depth"] = 14
        params["min_samples_leaf"] = max(params.get("min_samples_leaf", 1), 5)
    if name == "SVM (RBF)":
        params.pop("n_estimators", None)
        if ds == PIMA:
            params = {"C": 100, "gamma": 0.001}  # final tuned Pima model
        if len(X_train) > 10000:
            X_train, _, y_train, _ = train_test_split(
                X_train, y_train, train_size=10000, random_state=42,
                stratify=y_train)
        clf = SVC(kernel="rbf", class_weight="balanced", probability=True,
                  random_state=42, **params)
    elif name == "Random Forest":
        params.setdefault("n_estimators", 300)
        clf = RandomForestClassifier(
            class_weight="balanced_subsample", random_state=42, n_jobs=-1,
            **params)
    elif name == "XGBoost":
        clf = XGBClassifier(scale_pos_weight=pos_weight, eval_metric="logloss",
                            subsample=0.9, colsample_bytree=0.9,
                            random_state=42, n_jobs=-1, verbosity=0, **params)
    else:
        clf = LGBMClassifier(scale_pos_weight=pos_weight, subsample=0.9,
                             subsample_freq=1, colsample_bytree=0.9,
                             random_state=42, n_jobs=-1, verbose=-1, **params)
    model = Pipeline([("pre", pre), ("clf", clf)])
    model.fit(X_train, y_train)
    model.quick_trained = quick
    return model


def model_path(ds, name):
    slug = lambda t: "".join(c if c.isalnum() else "_" for c in t.split(" (")[0]).lower()
    return os.path.join(MODEL_DIR, f"{slug(ds)}__{slug(name)}.joblib")
