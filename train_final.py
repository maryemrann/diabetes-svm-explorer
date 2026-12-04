import joblib
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
from preprocess import load_data, get_splits, build_preprocessor

df = load_data("diabetes.csv")
X_train, X_test, y_train, y_test = get_splits(df)

# Best configuration selected by 5-fold cross-validation
model = Pipeline([
    ("pre", build_preprocessor()),
    ("svm", SVC(kernel="rbf", C=100, gamma=0.001,
                class_weight="balanced", probability=True,
                random_state=42)),
])
model.fit(X_train, y_train)

pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]

print("Test set evaluation of the final model:")
print(classification_report(y_test, pred,
      target_names=["Negative", "Positive"]))
print("Confusion matrix [[TN FP] [FN TP]]:")
print(confusion_matrix(y_test, pred))
print("\nSample predicted probabilities (first 5 test patients):")
print(proba[:5].round(3))

joblib.dump({"model": model, "features": list(X_train.columns)},
            "diabetes_svm_model.joblib")
print("\nSaved: diabetes_svm_model.joblib")
