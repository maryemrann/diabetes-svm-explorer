"""Train every model once and save it, so the app loads instantly.

Usage:  python export_models.py
Saved files go to the models/ folder. Commit that folder (see .gitignore note).
"""
import os

import joblib

import model_factory as mf

MAX_MB = 80  # GitHub refuses files over 100 MB

os.makedirs(mf.MODEL_DIR, exist_ok=True)
for ds in (mf.PIMA, mf.KAGGLE):
    if ds == mf.KAGGLE and not os.path.exists(mf.DATASETS[ds]["file"]):
        print(f"Skipping {ds}: dataset file not found")
        continue
    for name in mf.available_models():
        print(f"Training {name} on {ds} ...", flush=True)
        model = mf.build_model(ds, name)
        path = mf.model_path(ds, name)
        joblib.dump(model, path, compress=3)
        mb = os.path.getsize(path) / 1e6
        if mb > MAX_MB and name == "Random Forest":
            print(f"  {mb:.0f} MB is too big for GitHub; retraining a smaller "
                  f"forest (100 trees, max depth 14) ...")
            model = mf.build_model(ds, name, shrink_rf=True)
            joblib.dump(model, path, compress=3)
            mb = os.path.getsize(path) / 1e6
        if mb > MAX_MB:
            os.remove(path)
            print(f"  {mb:.0f} MB is still too big, removed. The app will "
                  f"train a smaller version of this model on demand.")
        else:
            print(f"  saved {path} ({mb:.1f} MB)")
import importlib.metadata as md
pins = [f"{p}=={md.version(p)}" for p in
        ("scikit-learn", "xgboost", "lightgbm") if p]
with open("model_versions.txt", "w") as f:
    f.write("\n".join(pins) + "\n")
print("\nLibrary versions used to train (put these in requirements.txt):")
print("\n".join(pins))
print("Done.")
