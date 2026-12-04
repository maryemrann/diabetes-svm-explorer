import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from preprocess import load_data, get_splits, build_preprocessor

FEATURES = ["Glucose", "BMI"]
C_VALUES = [0.1, 1, 100]
GAMMA_VALUES = [0.1, 1, 10]

df = load_data("diabetes.csv")
X_train, X_test, y_train, y_test = get_splits(df)

pre = build_preprocessor()
Xs = pre.fit_transform(X_train[FEATURES])
Xt = pre.transform(X_test[FEATURES])
y = y_train.values

x_min, x_max = Xs[:, 0].min() - 0.5, Xs[:, 0].max() + 0.5
y_min, y_max = Xs[:, 1].min() - 0.5, Xs[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250),
                     np.linspace(y_min, y_max, 250))
grid = np.c_[xx.ravel(), yy.ravel()]

fig, axes = plt.subplots(len(C_VALUES), len(GAMMA_VALUES), figsize=(15, 13))
for i, c in enumerate(C_VALUES):
    for j, g in enumerate(GAMMA_VALUES):
        ax = axes[i, j]
        clf = SVC(kernel="rbf", C=c, gamma=g).fit(Xs, y)
        Z = clf.predict(grid).reshape(xx.shape)
        train_acc = clf.score(Xs, y)
        test_acc = clf.score(Xt, y_test)
        ax.contourf(xx, yy, Z, alpha=0.25, cmap="coolwarm")
        ax.scatter(Xs[:, 0], Xs[:, 1], c=y, cmap="coolwarm",
                   edgecolor="k", s=12)
        ax.set_title(f"C={c}, gamma={g}\ntrain={train_acc:.2f}, test={test_acc:.2f}")
        ax.set_xticks([])
        ax.set_yticks([])

plt.suptitle("RBF kernel: effect of C (rows) and gamma (columns)", fontsize=14, y=1.0)
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig("c_gamma_grid.png", dpi=110)
print("Saved: c_gamma_grid.png")
plt.show()
