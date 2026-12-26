import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import streamlit as st
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from preprocess import load_data, get_splits, build_preprocessor
import os
import joblib
import model_factory as mf
from benchmark import (DATASETS as BENCH_DATASETS, load_dataset,
                       build_preprocessor as build_generic_preprocessor)

st.set_page_config(page_title="Diabetes Risk Explorer", layout="wide")

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]

ACCENT = "#E8613B"
INK = "#2B2147"
BLUE = "#3A66D4"
ORANGE = "#E8613B"
RISK_CMAP = LinearSegmentedColormap.from_list(
    "risk", ["#DCE8FF", "#FFF3EA", "#FFD9C9"])
CLASS_CMAP = LinearSegmentedColormap.from_list("cls", ["#DCE8FF", "#FFD9C9"])

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;800&display=swap');
html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp button, .stApp input, .stApp textarea, .stApp [data-testid="stMarkdownContainer"] { font-family: 'Nunito', sans-serif; }
.stApp { background: #FBF6EE; color: #2B2147; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1280px; }
h1, h2, h3, h4 { color: #2B2147; font-weight: 800; }
.stApp p.hero-title { font-size: 2.3rem; font-weight: 800; margin: 0; line-height: 1.15; }
.brand { display: flex; align-items: center; gap: 16px; margin: 4px 0 6px 0; }
.stApp div.brand-logo { width: 56px; height: 56px; border-radius: 16px; background: #E8613B;
  color: #FFFFFF !important; font-weight: 800; font-size: 30px; display: flex;
  align-items: center; justify-content: center; flex: none; }
.stApp span.chip { display: inline-block; background: #FCE9DF; color: #B9421F !important;
  border-radius: 999px; padding: 3px 12px; font-weight: 800; font-size: .8rem; margin: 2px 6px 0 0; }
.stApp p.hero-sub { font-size: 1.05rem; color: #5E5478; margin: 4px 0 18px 0; }
button[data-baseweb="tab"] { font-weight: 700; font-size: 1rem; }
.st-key-controls, .st-key-sidecard, .st-key-mapcard {
  background: #FFFFFF; border: 2px solid #F6DCCB; border-radius: 28px; padding: 18px 22px;
}
.st-key-explore { background: #FFFFFF; border: 2px solid #F6DCCB; border-radius: 28px; padding: 18px 22px; }
.risk-card { border-radius: 28px; padding: 22px 28px; display: flex; align-items: center; gap: 26px; margin-bottom: 16px; }
.ring { width: 140px; height: 140px; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
.ring-inner { width: 106px; height: 106px; border-radius: 50%; background: #FFFFFF; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.pct { font-size: 2rem; font-weight: 800; line-height: 1; }
.pct-label { font-size: 0.75rem; color: #5E5478; font-weight: 600; }
.pill { display: inline-block; color: #FFFFFF; font-weight: 800; font-size: 0.9rem; padding: 5px 14px; border-radius: 999px; }
.risk-msg { font-size: 1.05rem; font-weight: 600; line-height: 1.45; margin: 8px 0 4px 0; }
.risk-note { font-size: 0.82rem; color: #5E5478; }
.row { display: flex; justify-content: space-between; font-weight: 600; padding: 4px 0; }
.row b { color: #B9421F; font-weight: 800; }
.stat { margin-bottom: 12px; }
.stat-label { font-size: 0.82rem; color: #5E5478; }
.stat-val { font-size: 1.6rem; font-weight: 800; line-height: 1.1; }
.foot { font-size: 0.82rem; color: #5E5478; margin-top: 26px; }
.callout { background: #FCE9DF; border-radius: 18px; padding: 14px 18px; font-weight: 600; margin: 6px 0 16px 0; color: #2B2147; }
.tbl-wrap { max-height: 460px; overflow: auto; border: 2px solid #F6DCCB; border-radius: 18px; background: #FFFFFF; margin-bottom: 14px; }
.tbl { border-collapse: collapse; width: 100%; font-size: 0.92rem; color: #2B2147; background: #FFFFFF; }
.tbl th { background: #FCE9DF; text-align: left; padding: 9px 14px; position: sticky; top: 0; font-weight: 800; }
.tbl td { padding: 8px 14px; border-top: 1px solid #F6DCCB; }
/* Keep the light look even when the viewer's device is in dark mode */
:root { color-scheme: light; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background-color: #FBF6EE !important; }
[data-testid="stWidgetLabel"] p, [data-testid="stCheckbox"] p, [data-testid="stExpander"] summary p,
[data-testid="stMetric"] *, [data-testid="stMarkdownContainer"] p { color: #2B2147; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: #5E5478 !important; }
.pill { color: #FFFFFF !important; }
button[data-baseweb="tab"] p { color: #2B2147 !important; }
button[data-baseweb="tab"][aria-selected="true"] p { color: #E8613B !important; }
[data-baseweb="tab-highlight"] { background-color: #E8613B !important; }
[data-baseweb="tab-border"] { background-color: #F6DCCB !important; }
[data-baseweb="select"] > div { background-color: #FCE9DF !important; border-color: #F6DCCB !important; }
[data-baseweb="select"] * { color: #2B2147 !important; }
[data-baseweb="select"] svg { fill: #2B2147 !important; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] [data-baseweb="menu"] { background-color: #FFFFFF !important; }
[data-baseweb="popover"] li, [data-baseweb="popover"] li * { color: #2B2147 !important; background-color: #FFFFFF; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li:hover * { background-color: #FCE9DF !important; }
[data-baseweb="input"], [data-testid="stNumberInput"] input, [data-testid="stNumberInput"] button { background-color: #FCE9DF !important; color: #2B2147 !important; }
[data-testid="stExpander"] details { background-color: #FFFFFF !important; border-color: #F6DCCB !important; }
[data-testid="stExpander"] summary { color: #2B2147 !important; }
[data-testid="stExpander"] summary svg { fill: #2B2147 !important; color: #2B2147 !important; }
[data-testid="stSliderThumbValue"] p { color: #E8613B !important; }
[data-testid="stSliderTickBar"] p { color: #5E5478 !important; }
[data-testid="stSlider"] [class*="e13xtgje3"] { background-color: #E8613B !important; }
[data-testid="stTab"] p { color: #2B2147 !important; }
[data-testid="stTab"][aria-selected="true"] p { color: #E8613B !important; }
[data-testid="stSelectbox"] [role="group"], [data-testid="stNumberInput"] [role="group"],
[data-testid="stNumberInputContainer"] { background-color: #FCE9DF !important; border-color: #F6DCCB !important; }
[data-testid="stSelectbox"] input, [data-testid="stSelectbox"] button,
[data-testid="stNumberInput"] input, [data-testid="stNumberInput"] button { color: #2B2147 !important; -webkit-text-fill-color: #2B2147; }
[data-testid="stSelectbox"] svg, [data-testid="stNumberInput"] svg { fill: #2B2147 !important; color: #2B2147 !important; }
[role="listbox"] { background-color: #FFFFFF !important; }
[role="option"] { color: #2B2147 !important; background-color: #FFFFFF !important; }
[role="option"][data-hovered="true"], [role="option"][data-focused="true"], [role="option"]:hover { background-color: #FCE9DF !important; }
.tbl, .tbl th, .tbl td { border-left: none !important; border-right: none !important; }
.tbl th { border-top: none !important; border-bottom: 1px solid #F6DCCB !important; }
.tbl td { border-bottom: none !important; border-top: 1px solid #F6DCCB !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# If the device is in dark mode and the theme file was not applied, the slider
# track would keep Streamlit's default dark-theme red. Keep it in the accent color.
try:
    if st.context.theme.type == "dark":
        st.markdown('<style>[data-testid="stSlider"] [class*="e13xtgje5"] '
                    '{ filter: hue-rotate(0deg); }</style>',
                    unsafe_allow_html=True)
except Exception:
    pass


def html_table(df, index=False):
    """Render a table as plain HTML so it keeps the light look in any theme."""
    body = df.to_html(index=index, na_rep="-", border=0, classes="tbl",
                      float_format=lambda v: f"{v:g}")
    return '<div class="tbl-wrap">' + body.replace("\n", "") + "</div>"


def callout(text):
    st.markdown(f'<div class="callout">{text}</div>', unsafe_allow_html=True)



# ----------------------------------------------------------------- data/model
@st.cache_data
def get_data():
    df = load_data("diabetes.csv")
    return get_splits(df)


@st.cache_resource
def load_model():
    """Train the final model (RBF, C=100, gamma=0.001, balanced) on startup."""
    X_train, X_test, y_train, y_test = get_data()
    model = Pipeline([
        ("pre", build_preprocessor()),
        ("svm", SVC(kernel="rbf", C=100, gamma=0.001,
                    class_weight="balanced", probability=True,
                    random_state=42)),
    ])
    model.fit(X_train, y_train)
    return model


PIMA = "Pima Indians (768 rows)"
KAGGLE = "Diabetes Prediction (100k rows)"


def available_datasets():
    names = [PIMA]
    if os.path.exists(BENCH_DATASETS[KAGGLE]["file"]):
        names.append(KAGGLE)
    return names


def available_models():
    names = ["SVM (RBF)", "Random Forest"]
    if XGBClassifier is not None:
        names.append("XGBoost")
    if LGBMClassifier is not None:
        names.append("LightGBM")
    return names


@st.cache_data
def ds_split(ds):
    if ds == PIMA:
        return get_data()
    return mf.split(ds)


@st.cache_resource
def load_named_model(ds, name):
    """Load a saved model if models/ has one, otherwise train it now."""
    if ds == PIMA and name == "SVM (RBF)":
        return load_model()
    path = mf.model_path(ds, name)
    if os.path.exists(path):
        try:
            return joblib.load(path)
        except Exception:
            pass  # saved with another library version: train instead
    return mf.build_model(ds, name, quick=True)


@st.cache_data
def named_metrics(ds, name):
    _, X_test, _, y_test = ds_split(ds)
    pred = load_named_model(ds, name).predict(X_test)
    return {"Accuracy": accuracy_score(y_test, pred),
            "Recall": recall_score(y_test, pred)}


@st.cache_data
def final_metrics():
    _, X_test, _, y_test = get_data()
    pred = load_model().predict(X_test)
    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "cm": confusion_matrix(y_test, pred),
    }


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


def probability(model, row):
    return float(model.predict_proba(row)[0, 1])


MAPS = {
    PIMA: {"x": "Glucose", "y": "BMI", "xr": (40, 250), "yr": (15, 60),
           "xl": "Glucose (mg/dL)", "yl": "BMI",
           "whatif": [("Glucose -20", {"Glucose": -20}),
                      ("BMI -5", {"BMI": -5}),
                      ("Both", {"Glucose": -20, "BMI": -5})]},
    KAGGLE: {"x": "blood_glucose_level", "y": "HbA1c_level",
             "xr": (70, 300), "yr": (3.5, 9.0),
             "xl": "Blood glucose (mg/dL)", "yl": "HbA1c (%)",
             "whatif": [("Glucose -30", {"blood_glucose_level": -30}),
                        ("HbA1c -1", {"HbA1c_level": -1.0}),
                        ("Both", {"blood_glucose_level": -30,
                                  "HbA1c_level": -1.0})]},
}


def risk_map(model, row, cfg, X_train, y_train):
    gx = np.linspace(*cfg["xr"], 70)
    by = np.linspace(*cfg["yr"], 50)
    GX, BY = np.meshgrid(gx, by)
    grid = pd.concat([row] * GX.size, ignore_index=True)
    grid[cfg["x"]] = GX.ravel()
    grid[cfg["y"]] = BY.ravel()
    P = model.predict_proba(grid)[:, 1].reshape(GX.shape)

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.imshow(P, origin="lower", extent=[*cfg["xr"], *cfg["yr"]],
              aspect="auto", cmap=RISK_CMAP, vmin=0, vmax=1)
    if P.min() < 0.5 < P.max():
        ax.contour(GX, BY, P, levels=[0.5], colors=INK, linestyles="--",
                   linewidths=1.8)
    pts = X_train.assign(_y=y_train.values)
    if len(pts) > 700:
        pts = pts.sample(700, random_state=1)
    neg = pts["_y"].values == 0
    ax.scatter(pts[cfg["x"]][neg], pts[cfg["y"]][neg], s=16, c=BLUE,
               edgecolor="white", linewidths=0.6, label="Negative patients")
    ax.scatter(pts[cfg["x"]][~neg], pts[cfg["y"]][~neg], s=16, c=ORANGE,
               edgecolor="white", linewidths=0.6, label="Positive patients")
    ax.scatter([row[cfg["x"]].iloc[0]], [row[cfg["y"]].iloc[0]], marker="*",
               s=520, c="#2B2147", edgecolor="white", linewidths=1.6,
               zorder=5, label="This patient")
    ax.set_xlim(*cfg["xr"])
    ax.set_ylim(*cfg["yr"])
    ax.set_xlabel(cfg["xl"])
    ax.set_ylabel(cfg["yl"])
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper left", frameon=True, fontsize=8)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------- header
st.markdown(
    '<div class="brand"><div class="brand-logo">D</div><div>'
    '<p class="hero-title">Diabetes Prediction Lab</p>'
    '<p class="hero-sub">Compare SVM, Random Forest, XGBoost and LightGBM on '
    'real patient data and watch the risk change live as you move the '
    'sliders. Educational tool, not a medical diagnosis.</p></div></div>'
    '<div style="margin-bottom:14px"><span class="chip">SVM</span>'
    '<span class="chip">Random Forest</span><span class="chip">XGBoost</span>'
    '<span class="chip">LightGBM</span><span class="chip">2 datasets</span>'
    '</div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Predict", "Explore kernels", "Results", "Tuning", "Model comparison"])

# ---------------------------------------------------------------- Tab 1: Predict
with tab1:
    sel_a, sel_b = st.columns(2)
    ds = sel_a.selectbox("Dataset", available_datasets(), key="predict_ds")
    choice = sel_b.selectbox("Model used for the prediction",
                             available_models(), key="predict_model")
    X_train, X_test, y_train, y_test = ds_split(ds)
    cfg = MAPS[ds]
    with st.spinner("Training the selected model (first time only)..."):
        model = load_named_model(ds, choice)
    with st.expander("How is this prediction made?"):
        extra = ("" if ds == PIMA else
                 " On this large dataset the SVM is trained on a 10,000 "
                 "patient sample because SVM training time grows very fast "
                 "with data size.")
        st.markdown(
            f"The selected model (**{choice}**) was trained on "
            f"{len(X_train):,} patients from the **{ds}** dataset. It reads "
            "the patient values you set with the sliders and returns the "
            "chance that the patient has diabetes. Change the dataset or the "
            "model to see how different algorithms judge the same patient."
            + extra + " This is an educational estimate, not a diagnosis.")
    if getattr(model, "quick_trained", False):
        st.caption("A saved model was not available, so this model was "
                   "trained quickly on a 20,000-patient sample. Results can "
                   "differ slightly from the benchmark.")
    left, mid, right = st.columns([1.05, 2.3, 1.0], gap="medium")

    with left:
        with st.container(key="controls"):
            st.subheader("Your patient")
            if ds == PIMA:
                glucose = st.slider("Glucose (mg/dL)", 40, 250, 120)
                bmi = st.slider("BMI", 15.0, 60.0, 28.0, 0.5)
                age = st.slider("Age (years)", 18, 90, 33)
                bp = st.slider("Blood pressure (mm Hg)", 40, 140, 70)
                ped = st.slider("Family history score", 0.0, 2.5, 0.4, 0.05)
                with st.expander("More inputs"):
                    preg = st.number_input("Pregnancies", 0, 20, 1)
                    skin = st.slider("Skin thickness (mm)", 5, 100, 29)
                    skin_unknown = st.checkbox("Skin thickness unknown")
                    insulin = st.slider("Insulin (mu U/ml)", 10, 900, 125)
                    insulin_unknown = st.checkbox("Insulin unknown")
                row = pd.DataFrame([{
                    "Pregnancies": preg, "Glucose": glucose,
                    "BloodPressure": bp,
                    "SkinThickness": np.nan if skin_unknown else skin,
                    "Insulin": np.nan if insulin_unknown else insulin,
                    "BMI": bmi, "DiabetesPedigreeFunction": ped, "Age": age,
                }], columns=FEATURES).astype(float)
            else:
                glu = st.slider("Blood glucose (mg/dL)", 70, 300, 140)
                hba1c = st.slider("HbA1c (%)", 3.5, 9.0, 5.7, 0.1)
                bmi_k = st.slider("BMI", 10.0, 60.0, 27.0, 0.5)
                age_k = st.slider("Age (years)", 1, 90, 40)
                with st.expander("More inputs"):
                    gender = st.selectbox(
                        "Gender", sorted(X_train["gender"].unique()))
                    smoking = st.selectbox(
                        "Smoking history",
                        sorted(X_train["smoking_history"].unique()))
                    hyper = st.checkbox("Hypertension")
                    heart = st.checkbox("Heart disease")
                row = pd.DataFrame([{
                    "gender": gender, "age": float(age_k),
                    "hypertension": int(hyper), "heart_disease": int(heart),
                    "smoking_history": smoking, "bmi": float(bmi_k),
                    "HbA1c_level": float(hba1c),
                    "blood_glucose_level": float(glu),
                }])[X_train.columns]

    p = probability(model, row)
    positive = int(model.predict(row)[0]) == 1
    color = ORANGE if positive else "#2F8F6B"
    bg = "#FFE9DC" if positive else "#E3F4EC"
    label = "Diabetes Positive" if positive else "Diabetes Negative"
    msg = ("The model leans positive. Move the sliders down and watch the "
           "star slide toward the blue side." if positive else
           "The model leans negative. Push the sliders up and watch the "
           "star move toward the orange side.")

    with mid:
        st.markdown(
            f'<div class="risk-card" style="background:{bg}">'
            f'<div class="ring" style="background: conic-gradient({color} '
            f'{p * 360:.0f}deg, #FFFFFF 0deg)"><div class="ring-inner">'
            f'<span class="pct">{p * 100:.0f}%</span>'
            f'<span class="pct-label">risk</span></div></div>'
            f'<div><span class="pill" style="background:{color}">{label}'
            f'</span><p class="risk-msg">{msg}</p>'
            f'<span class="risk-note">Estimated probability from the '
            f'selected model. Not a medically validated risk score, and it '
            f'may not always agree exactly with the predicted class.</span>'
            f'</div></div>', unsafe_allow_html=True)

        with st.container(key="mapcard"):
            st.subheader("Where the star lands")
            fig = risk_map(model, row, cfg, X_train, y_train)
            st.pyplot(fig)
            plt.close(fig)
            st.caption(f"{cfg['xl']} across, {cfg['yl']} up. The dashed line "
                       "is the 50% risk line. Only two features are drawn; "
                       "the other features stay at this patient's values.")

    with right:
        def variant(changes):
            r = row.copy()
            for col, delta in changes.items():
                lo, hi = (cfg["xr"] if col == cfg["x"] else cfg["yr"])
                r[col] = min(hi, max(lo, r[col].iloc[0] + delta))
            return probability(model, r)

        probs = [(name, variant(ch)) for name, ch in cfg["whatif"]]
        fm = named_metrics(ds, choice)
        model_label = ("RBF, C 100, balanced"
                       if (choice == "SVM (RBF)" and ds == PIMA) else choice)
        rows_html = "".join(
            f'<div class="row"><span>{n}</span><b>{v * 100:.0f}%</b></div>'
            for n, v in probs)
        with st.container(key="sidecard"):
            st.subheader("What if...")
            st.markdown(
                rows_html +
                f'<hr style="border:none;border-top:2px solid #F6DCCB;'
                f'margin:14px 0">'
                f'<h4 style="margin:0 0 10px 0">Report card</h4>'
                f'<div class="stat"><div class="stat-label">Catches '
                f'diabetics (recall)</div><div class="stat-val">'
                f'{fm["Recall"] * 100:.0f}%</div></div>'
                f'<div class="stat"><div class="stat-label">Overall '
                f'accuracy</div><div class="stat-val">'
                f'{fm["Accuracy"] * 100:.0f}%</div></div>'
                f'<div class="stat"><div class="stat-label">Model</div>'
                f'<div style="font-weight:800">{model_label}</div></div>',
                unsafe_allow_html=True)

# ------------------------------------------------------- Tab 2: Explore kernels
with tab2:
    X_train, X_test, y_train, y_test = get_data()
    c_left, c_right = st.columns([1, 2.2], gap="medium")
    with c_left:
        with st.container(key="explore"):
            kernel = st.selectbox("Kernel", ["linear", "rbf", "poly"], index=1)
            C = st.select_slider("C (regularization)",
                                 options=[0.01, 0.1, 1, 10, 100, 1000], value=1)
            gamma = st.select_slider("Gamma",
                                     options=[0.001, 0.01, 0.1, 1, 10],
                                     value=0.1, disabled=(kernel == "linear"))
            degree = st.slider("Polynomial degree", 2, 5, 3,
                               disabled=(kernel != "poly"))
            balanced = st.checkbox("class_weight = balanced", value=True)
            f1_name = st.selectbox("Feature 1 (x-axis)", FEATURES, index=1)
            f2_options = [f for f in FEATURES if f != f1_name]
            f2_name = st.selectbox("Feature 2 (y-axis)", f2_options,
                                   index=f2_options.index("BMI"))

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

    with c_right:
        fig, ax = plt.subplots(figsize=(7.4, 4.6))
        ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5], cmap=CLASS_CMAP)
        ax.scatter(Xs[y == 0, 0], Xs[y == 0, 1], c=BLUE, edgecolor="white",
                   linewidths=0.6, s=18, label="Negative")
        ax.scatter(Xs[y == 1, 0], Xs[y == 1, 1], c=ORANGE, edgecolor="white",
                   linewidths=0.6, s=18, label="Positive")
        ax.set_xlabel(f1_name + " (scaled)")
        ax.set_ylabel(f2_name + " (scaled)")
        ax.set_title(f"{kernel.upper()} kernel, C={C}"
                     + ("" if kernel == "linear" else f", gamma={gamma}")
                     + (f", degree={degree}" if kernel == "poly" else ""))
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Train accuracy", f"{clf.score(Xs, y):.3f}")
        m2.metric("Test accuracy", f"{clf.score(Xt, y_test):.3f}")
        m3.metric("Test recall",
                  f"{recall_score(y_test, clf.predict(Xt)):.3f}")
        m4.metric("Support vectors", int(len(clf.support_)))
        st.caption("Only two features are used so the boundary can be drawn "
                   "in 2D. A large gap between train and test accuracy "
                   "indicates overfitting.")

# ------------------------------------------------------------- Tab 3: Results
@st.cache_data
def full_metrics(ds, name):
    _, X_test, _, y_test = ds_split(ds)
    pred = load_named_model(ds, name).predict(X_test)
    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "cm": confusion_matrix(y_test, pred),
        "n": len(y_test),
    }


def bench_table(ds):
    try:
        bench = pd.read_csv("benchmark_results.csv")
        return bench[bench["dataset"] == ds]
    except Exception:
        return None


with tab3:
    st.subheader("Results on the held-out test set")
    r_ds = st.selectbox("Dataset", available_datasets(), key="res_ds")
    r_models = available_models()

    part = bench_table(r_ds)
    if part is not None and len(part):
        st.markdown("**All models side by side** (from benchmark.py)")
        cols = ["model", "accuracy", "precision", "recall", "f1", "roc_auc"]
        st.markdown(html_table(part[cols].round(3)), unsafe_allow_html=True)
        best_f1 = part.loc[part["f1"].idxmax()]
        best_rc = part.loc[part["recall"].idxmax()]
        callout(f"Best F1: {best_f1['model']} ({best_f1['f1']:.3f}). "
                f"Best recall: {best_rc['model']} ({best_rc['recall']:.3f}). "
                "Recall matters most in screening because a missed "
                "diabetic patient is the costlier mistake.")

    r_model = st.selectbox("Model for details", r_models, key="res_model")
    fm = full_metrics(r_ds, r_model)
    st.markdown(f"**{r_model} on {r_ds.split(' (')[0]}** "
                f"({fm['n']:,} test patients)")
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{fm['Accuracy']:.3f}")
    b.metric("Precision", f"{fm['Precision']:.3f}")
    c.metric("Recall", f"{fm['Recall']:.3f}")
    d.metric("F1-score", f"{fm['F1']:.3f}")
    st.write("Confusion matrix")
    st.markdown(html_table(pd.DataFrame(
        fm["cm"],
        index=["Actual Negative", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Positive"]), index=True),
        unsafe_allow_html=True)
    tn, fp, fn, tp = fm["cm"].ravel()
    st.caption(f"Reading it: {tp} diabetic patients were caught (TP), "
               f"{fn} were missed (FN), {fp} healthy patients got a false "
               f"alarm (FP) and {tn} healthy patients were cleared (TN).")
    if getattr(load_named_model(r_ds, r_model), "quick_trained", False):
        st.caption("This model was trained quickly on a sample because no "
                   "saved model was found, so numbers can differ slightly "
                   "from the benchmark table.")

    if r_ds == PIMA:
        with st.expander("SVM kernel comparison on Pima "
                         "(default settings: C=1, gamma=scale)"):
            st.markdown(html_table(compare_kernels()), unsafe_allow_html=True)
            st.caption("Default linear, RBF and polynomial kernels. The "
                       "SVM above uses the tuned setup (RBF, C=100, "
                       "gamma=0.001, balanced).")

# ------------------------------------------------------------- Tab 4: Tuning
def readable_params(txt):
    try:
        d = ast.literal_eval(str(txt))
        return ", ".join(f"{k.split('__')[-1]}={v}" for k, v in d.items())
    except Exception:
        return str(txt)


with tab4:
    st.subheader("Hyper-parameter tuning")
    t_ds = st.selectbox("Dataset", available_datasets(), key="tune_ds")
    part = bench_table(t_ds)
    if part is not None and len(part):
        n_cv = 5 if t_ds == PIMA else 3
        st.markdown(
            f"Every model was tuned with **RandomizedSearchCV** "
            f"({n_cv}-fold cross-validation, scoring = F1). The table shows "
            "the winning settings per model.")
        tbl = pd.DataFrame({
            "Model": part["model"],
            "CV F1": part["cv_f1"].round(3),
            "Best settings": part["best_params"].map(readable_params),
            "Train time (s)": part["train_seconds"].round(0),
        })
        st.markdown(html_table(tbl), unsafe_allow_html=True)
        top = part.loc[part["cv_f1"].idxmax()]
        callout(f"Highest cross-validated F1: {top['model']} "
                f"({top['cv_f1']:.3f}). CV F1 comes from the training data "
                "only; the test-set scores are on the Results tab.")
        st.markdown(
            "- **C / gamma (SVM):** strictness and reach of the boundary.\n"
            "- **n_estimators:** number of trees.\n"
            "- **max_depth / num_leaves:** how complex each tree can get.\n"
            "- **learning_rate (boosting):** how much each new tree corrects.\n"
            "- **min_samples_leaf / subsample / colsample:** regularisation "
            "that stops trees memorising the data.")
        if t_ds == KAGGLE:
            st.caption("SVM was tuned on a 10,000-row sample because its "
                       "training time grows very quickly with data size.")
    else:
        callout("benchmark_results.csv not found. Run benchmark.py first.")

    if t_ds == PIMA:
        with st.expander("Detailed SVM GridSearchCV table (Pima, "
                         "5-fold CV)"):
            try:
                table = pd.read_csv("gridsearch_results.csv")
                best = table.iloc[0]
                callout(
                    f"Best configuration: kernel={best['kernel']}, "
                    f"C={best['C']}, gamma={best['gamma']}, "
                    f"class_weight={best['class_weight']} | CV F1="
                    f"{best['cv_f1']:.3f}, CV recall={best['cv_recall']:.3f}, "
                    f"CV accuracy={best['cv_accuracy']:.3f}")
                choice = st.selectbox("Filter by kernel",
                                      ["all", "linear", "rbf", "poly"])
                shown = (table if choice == "all"
                         else table[table["kernel"] == choice])
                st.markdown(html_table(shown.round(3)),
                            unsafe_allow_html=True)
            except FileNotFoundError:
                callout("gridsearch_results.csv not found. "
                        "Run grid_search.py first.")

# ------------------------------------------------------- Tab 5: Model comparison
with tab5:
    st.subheader("SVM vs modern models on several datasets")
    try:
        bench = pd.read_csv("benchmark_results.csv")
        callout("Each model was tuned with RandomizedSearchCV (F1 score) and "
                "evaluated once on a held-out 20% test set. SVM is the "
                "baseline; Random Forest, XGBoost and LightGBM are the "
                "newer tree-based models.")
        sets = list(bench["dataset"].unique())
        pick = st.selectbox("Dataset", sets)
        part = bench[bench["dataset"] == pick]
        metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        show = part[["model"] + metric_cols + ["train_seconds"]].round(3)
        st.markdown(html_table(show), unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(8, 3.4))
        width = 0.8 / len(part)
        palette = [BLUE, ORANGE, INK, "#2E9A6F", "#9A6FD0"]
        for i, (_, row) in enumerate(part.iterrows()):
            ax.bar(np.arange(len(metric_cols)) + i * width,
                   [row[m] for m in metric_cols], width,
                   label=row["model"], color=palette[i % len(palette)])
        ax.set_xticks(np.arange(len(metric_cols)) + width * (len(part) - 1) / 2)
        ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "ROC AUC"])
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8, ncol=len(part))
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)

        slug = "".join(ch if ch.isalnum() else "_"
                       for ch in pick.split(" (")[0]).lower()
        left, right = st.columns(2)
        for col, kind in ((left, "roc"), (right, "importance")):
            path = f"benchmark_{slug}_{kind}.png"
            try:
                col.image(path)
            except Exception:
                pass
        st.caption("Accuracy alone can mislead on imbalanced data, so "
                   "recall, F1 and ROC AUC are shown next to it. SVM training "
                   "time grows quickly with data size, so on large datasets "
                   "it is trained on a sample.")
    except FileNotFoundError:
        callout("benchmark_results.csv not found. Run benchmark.py first.")

st.markdown('<p class="foot">Datasets: Pima Indians Diabetes and Diabetes Prediction (Kaggle). '
            'For learning only; it does not replace professional '
            'medical advice.<br><strong>Developed by Maheer Khan and Maryam Imran</strong></p>', unsafe_allow_html=True)
