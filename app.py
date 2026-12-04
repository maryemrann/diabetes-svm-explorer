import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from preprocess import load_data, get_splits, build_preprocessor

st.set_page_config(page_title="Diabetes Prediction - SVM Kernel Explorer",
                   layout="wide")

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness",
                   "Insulin", "BMI"]


@st.cache_resource
def load_model():
    X_train, X_test, y_train, y_test = get_data()
    model = Pipeline([
        ("pre", build_preprocessor()),
        ("svm", SVC(kernel="rbf", C=100, gamma=0.001,
                    class_weight="balanced", probability=True,
                    random_state=42)),
    ])
    model.fit(X_train, y_train)
    return model


@st.cache_data
def get_data():
    df = load_data("diabetes.csv")
    return get_splits(df)


@st.cache_data
def compare_kernels():
    X_train, X_test, y_train, y_test = get_data()
    rows = []
    for k in ["linear", "rbf", "poly"]:
        m = Pipeline([
            ("pre", build_preprocessor()),
            ("svm", SVC(kernel=k, C=1.0, gamma="scale")),
        ])
        m.fit(X_train, y_train)
        p = m.predict(X_test)
        rows.append({
            "Kernel": k.upper(),
            "Accuracy": accuracy_score(y_test, p),
            "Precision": precision_score(y_test, p),
            "Recall": recall_score(y_test, p),
            "F1-score": f1_score(y_test, p),
        })
    return pd.DataFrame(rows).round(3)


st.title("Diabetes Prediction with SVM Kernel Explorer")
st.caption("Pima Indians Diabetes Dataset | Support Vector Machine | "
           "Educational tool, not a medical diagnosis.")

tab1, tab2, tab3, tab4 = st.tabs([
    "Prediction", "Kernel Explorer", "Model Evaluation", "Tuning Results"
])

# ---------------------------------------------------------------- Tab 1
with tab1:
    st.subheader("Patient information")
    st.caption("Enter 0 for Glucose, Blood Pressure, Skin Thickness, Insulin "
               "or BMI if the value is unknown. It will be treated as missing.")

    c1, c2 = st.columns(2)
    with c1:
        preg = st.number_input("Pregnancies", 0, 20, 1, step=1)
        glucose = st.number_input("Glucose (mg/dL)", 0.0, 300.0, 120.0)
        bp = st.number_input("Blood Pressure (mm Hg)", 0.0, 200.0, 70.0)
        skin = st.number_input("Skin Thickness (mm)", 0.0, 100.0, 20.0)
    with c2:
        insulin = st.number_input("Insulin (mu U/ml)", 0.0, 900.0, 80.0)
        bmi = st.number_input("BMI", 0.0, 70.0, 28.0)
        dpf = st.number_input("Diabetes Pedigree Function", 0.0, 2.5, 0.4,
                              step=0.01, format="%.3f")
        age = st.number_input("Age (years)", 1, 120, 33, step=1)

    if st.button("Predict", type="primary"):
        model = load_model()
        values = [preg, glucose, bp, skin, insulin, bmi, dpf, age]
        row = pd.DataFrame([values], columns=FEATURES).astype(float)
        row[ZERO_AS_MISSING] = row[ZERO_AS_MISSING].replace(0, np.nan)

        pred = int(model.predict(row)[0])
        proba = float(model.predict_proba(row)[0, 1])

        if pred == 1:
            st.error("Predicted class: Diabetes Positive")
        else:
            st.success("Predicted class: Diabetes Negative")
        st.metric("Estimated probability of Diabetes Positive",
                  f"{proba * 100:.1f}%")
        st.progress(min(max(proba, 0.0), 1.0))
        st.caption("The probability is an estimate produced by the model "
                   "(Platt scaling) and is not a medically validated risk "
                   "score. It may not always agree exactly with the predicted "
                   "class.")

# ---------------------------------------------------------------- Tab 2
with tab2:
    st.subheader("SVM Kernel Explorer")
    X_train, X_test, y_train, y_test = get_data()

    left, right = st.columns([1, 2])
    with left:
        kernel = st.selectbox("Kernel", ["linear", "rbf", "poly"], index=1)
        C = st.select_slider("C (regularization)",
                             options=[0.01, 0.1, 1, 10, 100, 1000], value=1)
        gamma = st.select_slider("Gamma", options=[0.001, 0.01, 0.1, 1, 10],
                                 value=0.1, disabled=(kernel == "linear"))
        degree = st.slider("Polynomial degree", 2, 5, 3,
                           disabled=(kernel != "poly"))
        balanced = st.checkbox("class_weight = balanced", value=True)
        f1_name = st.selectbox("Feature 1 (x-axis)", FEATURES, index=1)
        f2_options = [f for f in FEATURES if f != f1_name]
        f2_default = f2_options.index("BMI") if "BMI" in f2_options else 0
        f2_name = st.selectbox("Feature 2 (y-axis)", f2_options,
                               index=f2_default)

    cols = [f1_name, f2_name]
    pre = build_preprocessor()
    Xs = pre.fit_transform(X_train[cols])
    Xt = pre.transform(X_test[cols])
    y = y_train.values

    clf = SVC(kernel=kernel, C=C, gamma=gamma, degree=degree,
              class_weight="balanced" if balanced else None)
    clf.fit(Xs, y)

    x_min, x_max = Xs[:, 0].min() - 0.5, Xs[:, 0].max() + 0.5
    y_min, y_max = Xs[:, 1].min() - 0.5, Xs[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250),
                         np.linspace(y_min, y_max, 250))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    with right:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.contourf(xx, yy, Z, alpha=0.25, cmap="coolwarm")
        ax.scatter(Xs[y == 0, 0], Xs[y == 0, 1], c="#3b4cc0", edgecolor="k",
                   s=18, label="Negative")
        ax.scatter(Xs[y == 1, 0], Xs[y == 1, 1], c="#b40426", edgecolor="k",
                   s=18, label="Positive")
        ax.set_xlabel(f1_name + " (scaled)")
        ax.set_ylabel(f2_name + " (scaled)")
        ax.set_title(f"{kernel.upper()} kernel, C={C}"
                     + ("" if kernel == "linear" else f", gamma={gamma}")
                     + (f", degree={degree}" if kernel == "poly" else ""))
        ax.legend(loc="upper left")
        st.pyplot(fig)
        plt.close(fig)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Train accuracy", f"{clf.score(Xs, y):.3f}")
    m2.metric("Test accuracy", f"{clf.score(Xt, y_test):.3f}")
    m3.metric("Test recall",
              f"{recall_score(y_test, clf.predict(Xt)):.3f}")
    m4.metric("Support vectors", int(len(clf.support_)))
    st.caption("Only two features are used here so the boundary can be drawn "
               "in 2D. A large gap between train and test accuracy indicates "
               "overfitting.")

# ---------------------------------------------------------------- Tab 3
with tab3:
    st.subheader("Kernel comparison (default settings: C=1, gamma=scale)")
    st.dataframe(compare_kernels(), hide_index=True)

    st.subheader("Final model on the held-out test set")
    X_train, X_test, y_train, y_test = get_data()
    model = load_model()
    pred = model.predict(X_test)

    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{accuracy_score(y_test, pred):.3f}")
    b.metric("Precision", f"{precision_score(y_test, pred):.3f}")
    c.metric("Recall", f"{recall_score(y_test, pred):.3f}")
    d.metric("F1-score", f"{f1_score(y_test, pred):.3f}")

    cm = confusion_matrix(y_test, pred)
    st.write("Confusion matrix")
    st.dataframe(pd.DataFrame(
        cm,
        index=["Actual Negative", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Positive"]))

# ---------------------------------------------------------------- Tab 4
with tab4:
    st.subheader("GridSearchCV results (5-fold cross-validation)")
    try:
        table = pd.read_csv("gridsearch_results.csv")
        best = table.iloc[0]
        st.success(
            f"Best configuration: kernel={best['kernel']}, C={best['C']}, "
            f"gamma={best['gamma']}, class_weight={best['class_weight']} "
            f"| CV F1={best['cv_f1']:.3f}, CV recall={best['cv_recall']:.3f}, "
            f"CV accuracy={best['cv_accuracy']:.3f}")

        choice = st.selectbox("Filter by kernel",
                              ["all", "linear", "rbf", "poly"])
        shown = table if choice == "all" else table[table["kernel"] == choice]
        st.dataframe(shown.round(3), hide_index=True)
    except FileNotFoundError:
        st.warning("gridsearch_results.csv not found. Run grid_search.py first.")
