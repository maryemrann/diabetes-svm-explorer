from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from preprocess import load_data, get_splits, build_preprocessor

df = load_data("diabetes.csv")
X_train, X_test, y_train, y_test = get_splits(df)

kernels = ["linear", "rbf", "poly"]

for k in kernels:
    # Preprocessing and SVM in one pipeline to prevent data leakage
    model = Pipeline([
        ("pre", build_preprocessor()),
        ("svm", SVC(kernel=k, C=1.0, gamma="scale")),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("=" * 40)
    print("Kernel:", k.upper())
    print("Accuracy :", round(accuracy_score(y_test, pred), 3))
    print("Precision:", round(precision_score(y_test, pred), 3))
    print("Recall   :", round(recall_score(y_test, pred), 3))
    print("F1-score :", round(f1_score(y_test, pred), 3))
    print("Confusion matrix [[TN FP] [FN TP]]:")
    print(confusion_matrix(y_test, pred))
