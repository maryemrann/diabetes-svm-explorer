from preprocess import load_data, get_splits, build_preprocessor

df = load_data("diabetes.csv")

print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values per column (after converting invalid zeros to NaN):")
print(df.isna().sum())

print("\nClass distribution (0 = Negative, 1 = Positive):")
print(df["Outcome"].value_counts())

X_train, X_test, y_train, y_test = get_splits(df)
pre = build_preprocessor()
X_train_s = pre.fit_transform(X_train)   # fit on training data only
X_test_s = pre.transform(X_test)         # apply to test data without refitting

print("\nTrain shape:", X_train_s.shape, "| Test shape:", X_test_s.shape)
print("Mean of scaled training data (should be ~0):", X_train_s.mean().round(3))
