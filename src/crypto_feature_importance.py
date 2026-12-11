
# ============================================================
# CRYPTO FRAUD DETECTION - FEATURE IMPORTANCE ANALYSIS
# ============================================================

# 1. Import libraries

import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.inspection import permutation_importance


# 2. Define paths

DATA_DIR = Path("data/processed/crypto_numeric_no_indicators")

DATA_PATH = Path(
    "data/raw/crypto_fraud/transaction_dataset.csv"
)

MODEL_PATH = Path("models/crypto/random_forest.joblib")

RESULT_DIR = Path("results/crypto")

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# 3. Display project heading

print("=" * 65)
print("CRYPTO FRAUD - FEATURE IMPORTANCE ANALYSIS")
print("=" * 65)


# 4. Load test data

X_test = pd.read_csv(
    DATA_DIR / "X_test_numeric.csv"
)

y_test = pd.read_csv(
    DATA_DIR / "y_test.csv"
).squeeze()

print("\nTest data loaded successfully.")
print("Test data shape:", X_test.shape)


# 5. Recover original feature names

raw_data = pd.read_csv(DATA_PATH)

raw_data = raw_data.drop(
    columns=["Unnamed: 0", "Index", "Address"],
    errors="ignore"
)

feature_names = (
    raw_data
    .drop(columns=["FLAG"])
    .select_dtypes(include=["number"])
    .columns
    .tolist()
)

# Check that the feature counts match

if len(feature_names) != X_test.shape[1]:
    raise ValueError(
        f"Feature mismatch: {len(feature_names)} original names "
        f"but {X_test.shape[1]} test columns."
    )

# Keep numeric column names for model calculations.
# Use original names only when displaying results.

display_feature_names = feature_names


# 6. Load trained Random Forest model

model = joblib.load(MODEL_PATH)

print("\nRandom Forest model loaded successfully.")

print("Number of test features:", X_test.shape[1])
print("Number of model features:", model.n_features_in_)

if model.n_features_in_ != X_test.shape[1]:
    raise ValueError(
        "The model and test dataset have different feature counts."
    )


# 7. Calculate built-in feature importance

feature_importance = pd.DataFrame({
    "Feature": display_feature_names,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)


print("\nTOP 15 IMPORTANT FEATURES")
print("-" * 65)

print(
    feature_importance.head(15).to_string(index=False)
)


# 8. Save built-in feature importance

feature_importance.to_csv(
    RESULT_DIR / "crypto_feature_importance.csv",
    index=False
)

print("\nFeature importance CSV saved.")


# 9. Visualize top 15 features

top_features = (
    feature_importance
    .head(15)
    .sort_values(by="Importance", ascending=True)
)

plt.figure(figsize=(12, 8))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Wallet Features")

plt.title(
    "Top 15 Crypto Fraud Detection Features"
)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "crypto_feature_importance.png",
    dpi=300
)

plt.show()


# 10. Calculate permutation importance

print("\nCALCULATING PERMUTATION IMPORTANCE")
print("This may take a little time...")

permutation_result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="average_precision",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)


# 11. Create permutation importance report

permutation_df = pd.DataFrame({
    "Feature": display_feature_names,
    "Permutation Importance": permutation_result.importances_mean,
    "Importance Std": permutation_result.importances_std
})

permutation_df = permutation_df.sort_values(
    by="Permutation Importance",
    ascending=False
).reset_index(drop=True)


print("\nTOP 15 PERMUTATION IMPORTANT FEATURES")
print("-" * 65)

print(
    permutation_df.head(15).to_string(index=False)
)


# 12. Save permutation importance

permutation_df.to_csv(
    RESULT_DIR / "crypto_permutation_importance.csv",
    index=False
)


# 13. Final output

print("\n" + "=" * 65)
print("FEATURE IMPORTANCE ANALYSIS COMPLETED")
print("=" * 65)

print("\nSaved files:")

print("1. results/crypto/crypto_feature_importance.csv")
print("2. results/crypto/crypto_feature_importance.png")
print("3. results/crypto/crypto_permutation_importance.csv")

print("\nResults folder:", RESULT_DIR)
