import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# In these columns, a value of 0 is physiologically invalid and means "missing"
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_data(path="diabetes.csv"):
    """Load the CSV file and convert invalid zeros to NaN."""
    df = pd.read_csv(path)
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)
    return df


def get_splits(df, test_size=0.2, seed=42):
    """Separate features from target and create a stratified train/test split."""
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]
    return train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )


def build_preprocessor():
    """Impute missing values with the median, then standardize features."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
