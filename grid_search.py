import pandas as pd
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from preprocess import load_data, get_splits, build_preprocessor

df = load_data("diabetes.csv")
X_train, X_test, y_train, y_test = get_splits(df)

pipe = Pipeline([
    ("pre", build_preprocessor()),
    ("svm", SVC()),
])

param_grid = [
    {"svm__kernel": ["linear"],
     "svm__C": [0.1, 1, 10, 100],
     "svm__class_weight": [None, "balanced"]},
    {"svm__kernel": ["rbf"],
     "svm__C": [0.1, 1, 10, 100],
     "svm__gamma": [0.001, 0.01, 0.1, 1],
     "svm__class_weight": [None, "balanced"]},
    {"svm__kernel": ["poly"],
     "svm__C": [0.1, 1, 10, 100],
     "svm__gamma": [0.001, 0.01, 0.1, 1],
     "svm__degree": [2, 3],
     "svm__class_weight": [None, "balanced"]},
]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(
    pipe, param_grid, cv=cv,
    scoring={"f1": "f1", "accuracy": "accuracy", "recall": "recall"},
    refit="f1", n_jobs=-1, return_train_score=False,
)
grid.fit(X_train, y_train)

# Build the results table
res = pd.DataFrame(grid.cv_results_)
cols = ["param_svm__kernel", "param_svm__C", "param_svm__gamma",
        "param_svm__degree", "param_svm__class_weight",
        "mean_test_f1", "mean_test_recall", "mean_test_accuracy"]
table = res[cols].sort_values("mean_test_f1", ascending=False)
table.columns = ["kernel", "C", "gamma", "degree", "class_weight",
                 "cv_f1", "cv_recall", "cv_accuracy"]
table["class_weight"] = table["class_weight"].fillna("none")
table.to_csv("gridsearch_results.csv", index=False)

print("Top 10 configurations (5-fold CV on training data):")
print(table.head(10).round(3).to_string(index=False))

print("\nBest parameters:", grid.best_params_)
print("Best CV F1-score:", round(grid.best_score_, 3))

# Final evaluation on the untouched test set
pred = grid.predict(X_test)
print("\nTest set evaluation of the best model:")
print(classification_report(y_test, pred,
      target_names=["Negative", "Positive"]))
print("Confusion matrix [[TN FP] [FN TP]]:")
print(confusion_matrix(y_test, pred))
