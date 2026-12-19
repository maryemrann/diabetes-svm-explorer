import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from preprocess import load_data, get_splits, build_preprocessor

# Change these two features to explore other pairs
FEATURES = ["Glucose", "BMI"]
C = 1.0
GAMMA = "scale"

df = load_data("diabetes.csv")
X_train, X_test, y_train, y_test = get_splits(df)

pre = build_preprocessor()
Xs = pre.fit_transform(X_train[FEATURES])   # two selected features, scaled
y = y_train.values

# Build the background grid for the decision regions
x_min, x_max = Xs[:, 0].min() - 0.5, Xs[:, 0].max() + 0.5
y_min, y_max = Xs[:, 1].min() - 0.5, Xs[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                     np.linspace(y_min, y_max, 300))
grid = np.c_[xx.ravel(), yy.ravel()]

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
for ax, k in zip(axes, ["linear", "rbf", "poly"]):
    clf = SVC(kernel=k, C=C, gamma=GAMMA).fit(Xs, y)
    Z = clf.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.25, cmap="coolwarm")
    ax.scatter(Xs[:, 0], Xs[:, 1], c=y, cmap="coolwarm",
               edgecolor="k", s=18)
    ax.set_title(f"{k.upper()} kernel (C={C})")
    ax.set_xlabel(FEATURES[0] + " (scaled)")
    ax.set_ylabel(FEATURES[1] + " (scaled)")

plt.tight_layout()
plt.savefig("boundaries.png", dpi=120)
print("Saved: boundaries.png")
plt.show()
