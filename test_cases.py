"""Run fixed test patients through the real app for every dataset and model.

Usage:  python test_cases.py            (everything)
        python test_cases.py kaggle     (only the Kaggle dataset)
        python test_cases.py pima       (only Pima)
It drives app.py headlessly (no browser), reads the risk percentage the app
shows, and prints PASS / CHECK next to each expectation.
"""
import re
from streamlit.testing.v1 import AppTest

PIMA = "Pima Indians (768 rows)"
KAGGLE = "Diabetes Prediction (100k rows)"
MODELS = ["SVM (RBF)", "Random Forest", "XGBoost", "LightGBM"]

# (name, dataset, inputs, expectation) expectation: "low", "high" or None
CASES = [
    ("Pima P1 healthy young", PIMA,
     {"Glucose (mg/dL)": 85, "BMI": 22.0, "Age (years)": 25,
      "Blood pressure (mm Hg)": 68, "Family history score": 0.2,
      "Pregnancies": 0}, "low"),
    ("Pima P2 clearly high risk", PIMA,
     {"Glucose (mg/dL)": 190, "BMI": 40.0, "Age (years)": 55,
      "Blood pressure (mm Hg)": 85, "Family history score": 1.2,
      "Pregnancies": 5}, "high"),
    ("Pima P3 borderline", PIMA,
     {"Glucose (mg/dL)": 130, "BMI": 32.0, "Age (years)": 40,
      "Blood pressure (mm Hg)": 76, "Family history score": 0.5,
      "Pregnancies": 2}, None),
    ("Kaggle K1 healthy young", KAGGLE,
     {"Blood glucose (mg/dL)": 90, "HbA1c (%)": 5.0, "BMI": 22.0,
      "Age (years)": 25}, "low"),
    ("Kaggle K2 clearly diabetic", KAGGLE,
     {"Blood glucose (mg/dL)": 250, "HbA1c (%)": 8.0, "BMI": 35.0,
      "Age (years)": 60, "Hypertension": True, "Heart disease": True}, "high"),
    ("Kaggle K3 high HbA1c only", KAGGLE,
     {"Blood glucose (mg/dL)": 120, "HbA1c (%)": 7.5, "BMI": 28.0,
      "Age (years)": 50}, "high"),
    ("Kaggle K4 HbA1c just below 6.5", KAGGLE,
     {"Blood glucose (mg/dL)": 130, "HbA1c (%)": 6.0, "BMI": 28.0,
      "Age (years)": 45}, "low"),
    ("Kaggle K5 high glucose, normal HbA1c", KAGGLE,
     {"Blood glucose (mg/dL)": 260, "HbA1c (%)": 5.0, "BMI": 27.0,
      "Age (years)": 45}, None),
    ("Kaggle K6 HbA1c 6.5 (edge)", KAGGLE,
     {"Blood glucose (mg/dL)": 150, "HbA1c (%)": 6.5, "BMI": 30.0,
      "Age (years)": 40}, None),
    ("Kaggle K7 HbA1c 6.7 (edge)", KAGGLE,
     {"Blood glucose (mg/dL)": 150, "HbA1c (%)": 6.7, "BMI": 30.0,
      "Age (years)": 40}, None),
]


DEFAULTS = {
    PIMA: {"Glucose (mg/dL)": 120, "BMI": 28.0, "Age (years)": 33,
           "Blood pressure (mm Hg)": 70, "Family history score": 0.4,
           "Pregnancies": 1},
    KAGGLE: {"Blood glucose (mg/dL)": 140, "HbA1c (%)": 5.7, "BMI": 27.0,
             "Age (years)": 40, "Hypertension": False,
             "Heart disease": False},
}


def widget(at, kind, label):
    for w in getattr(at, kind):
        if w.label == label:
            return w
    raise KeyError(f"{kind} '{label}' not found")


def risk_of(at):
    html = " ".join(m.value for m in at.markdown)
    pct = int(re.search(r'class="pct">(\d+)%', html).group(1))
    label = re.search(r'(Diabetes (?:Positive|Negative))', html).group(1)
    return pct, label


def set_inputs(at, values):
    for label, value in values.items():
        for kind in ("slider", "number_input", "checkbox"):
            try:
                widget(at, kind, label).set_value(value)
                break
            except KeyError:
                continue


if __name__ == "__main__":
    import sys
    only = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    pick = {"": [PIMA, KAGGLE], "all": [PIMA, KAGGLE],
            "pima": [PIMA], "kaggle": [KAGGLE]}
    if only not in pick:
        sys.exit("Use: python test_cases.py [pima|kaggle]")
    datasets = pick[only]
    results = {}  # (case name, model) -> (pct, label)
    for ds in datasets:
        cases = [c for c in CASES if c[1] == ds]
        for model in MODELS:
            print(f"Running {model} on {ds} ...", flush=True)
            try:
                at = AppTest.from_file("app.py", default_timeout=900).run()
                at.selectbox(key="predict_ds").select(ds).run()
                at.selectbox(key="predict_model").select(model).run()
                assert not at.exception, at.exception
                for name, _, inputs, _ in cases:
                    set_inputs(at, {**DEFAULTS[ds], **inputs})
                    at.run()
                    assert not at.exception, at.exception
                    results[(name, model)] = risk_of(at)
            except Exception as e:  # model library missing, etc.
                print(f"  skipped ({type(e).__name__}: {e})")
    bad = 0
    for name, ds, _, expect in CASES:
        if ds not in datasets:
            continue
        print(f"\n{name}  [{ds}]")
        for model in MODELS:
            if (name, model) not in results:
                continue
            pct, label = results[(name, model)]
            ok = (pct < 30 if expect == "low" else
                  pct > 60 if expect == "high" else True)
            bad += not ok
            print(f"  {model:<14} {pct:>3}%  {label:<18} "
                  f"{'PASS ' if ok else 'CHECK'}"
                  + ("" if expect else "  (no fixed expectation)"))
    print(f"\nDone. {bad} result(s) marked CHECK.")
