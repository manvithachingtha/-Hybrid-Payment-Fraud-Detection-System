
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "crypto_fraud"
    / "transaction_dataset.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "crypto"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("CRYPTO FRAUD - FEATURE LEAKAGE INVESTIGATION")
print("=" * 70)

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("\nDataset shape:", df.shape)

TARGET = "FLAG"

# Remove target and identifier columns
drop_columns = [
    "FLAG",
    "Unnamed: 0",
    "Index",
    "Address"
]

X = df.drop(
    columns=[c for c in drop_columns if c in df.columns]
)

# Keep numerical features
X = X.select_dtypes(include=[np.number])

y = df[TARGET]

print("Numerical feature count:", X.shape[1])

# --------------------------------------------------
# 2. Feature-target correlation
# --------------------------------------------------

print("\n" + "=" * 70)
print("FEATURE-TARGET CORRELATION")
print("=" * 70)

correlations = X.corrwith(y).abs().sort_values(
    ascending=False
)

correlation_df = correlations.reset_index()

correlation_df.columns = [
    "Feature",
    "Absolute_Correlation"
]

print(correlation_df.head(20).to_string(index=False))

correlation_df.to_csv(
    OUTPUT_DIR / "crypto_feature_target_correlation.csv",
    index=False
)

# --------------------------------------------------
# 3. Mutual information
# --------------------------------------------------

print("\n" + "=" * 70)
print("MUTUAL INFORMATION ANALYSIS")
print("=" * 70)

imputer = SimpleImputer(strategy="median")

X_imputed = pd.DataFrame(
    imputer.fit_transform(X),
    columns=X.columns
)

mi_scores = mutual_info_classif(
    X_imputed,
    y,
    random_state=42
)

mi_df = pd.DataFrame({
    "Feature": X.columns,
    "Mutual_Information": mi_scores
}).sort_values(
    by="Mutual_Information",
    ascending=False
)

print(mi_df.head(20).to_string(index=False))

mi_df.to_csv(
    OUTPUT_DIR / "crypto_mutual_information.csv",
    index=False
)

# --------------------------------------------------
# 4. Train a diagnostic Random Forest
# --------------------------------------------------

print("\n" + "=" * 70)
print("DIAGNOSTIC RANDOM FOREST")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("random_forest", RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

model.fit(X_train, y_train)

# --------------------------------------------------
# 5. Permutation importance
# --------------------------------------------------

print("\nCalculating permutation importance...")

importance = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="average_precision",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance_Mean": importance.importances_mean,
    "Importance_Std": importance.importances_std
}).sort_values(
    by="Importance_Mean",
    ascending=False
)

print("\nTOP 20 PERMUTATION FEATURES")
print(importance_df.head(20).to_string(index=False))

importance_df.to_csv(
    OUTPUT_DIR / "crypto_leakage_permutation_importance.csv",
    index=False
)

# --------------------------------------------------
# 6. Identify features requiring investigation
# --------------------------------------------------

print("\n" + "=" * 70)
print("FEATURES REQUIRING MANUAL INVESTIGATION")
print("=" * 70)

high_corr = correlation_df[
    correlation_df["Absolute_Correlation"] >= 0.80
]

if len(high_corr) > 0:
    print("\nFeatures with absolute correlation >= 0.80:")
    print(high_corr.to_string(index=False))
else:
    print("\nNo feature has absolute correlation >= 0.80.")

high_mi = mi_df.head(10)

print("\nTop 10 mutual-information features:")
print(high_mi.to_string(index=False))

print("\n" + "=" * 70)
print("INVESTIGATION COMPLETED")
print("=" * 70)

print("\nSaved files:")
print("1. results/crypto/crypto_feature_target_correlation.csv")
print("2. results/crypto/crypto_mutual_information.csv")
print("3. results/crypto/crypto_leakage_permutation_importance.csv")
