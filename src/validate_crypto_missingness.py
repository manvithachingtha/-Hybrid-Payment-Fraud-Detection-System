
# ============================================================
# CRYPTO FRAUD DETECTION
# MISSING ERC20 DATA AND MODEL ROBUSTNESS VALIDATION
# ============================================================

# 1. Import libraries

import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)


# 2. Define paths

DATA_PATH = Path("data/raw/crypto_fraud/transaction_dataset.csv")

PROCESSED_DIR = Path(
    "data/processed/crypto_numeric_no_indicators"
)

MODEL_PATH = Path("models/crypto/random_forest.joblib")

RESULT_DIR = Path("results/crypto")
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# 3. Load original dataset

print("=" * 65)
print("CRYPTO FRAUD - MISSING ERC20 DATA VALIDATION")
print("=" * 65)

data = pd.read_csv(DATA_PATH)

print("\nOriginal dataset shape:", data.shape)


# 4. Remove identifier columns

data = data.drop(
    columns=["Unnamed: 0", "Index", "Address"],
    errors="ignore"
)


# 5. Separate numerical features and target

X = data.drop(columns=["FLAG"])
y = data["FLAG"]

X = X.select_dtypes(include=["number"])


# 6. Identify numerical ERC20 features

erc20_columns = [
    column for column in X.columns
    if "ERC20" in column
]

print("\nNumber of numerical features:", X.shape[1])
print("Number of numerical ERC20 features:", len(erc20_columns))

if not erc20_columns:
    raise ValueError("No numerical ERC20 columns were found.")


# 7. Identify missing ERC20 records BEFORE imputation

all_erc20_missing = X[erc20_columns].isna().all(axis=1)

partially_erc20_missing = (
    X[erc20_columns].isna().any(axis=1)
    & ~all_erc20_missing
)

complete_erc20 = ~X[erc20_columns].isna().any(axis=1)

print("\nMISSING ERC20 DATA AUDIT")
print("-" * 65)

print("Total wallets:", len(X))
print("All ERC20 features missing:", all_erc20_missing.sum())
print("Partially missing ERC20 features:", partially_erc20_missing.sum())
print("Complete ERC20 records:", complete_erc20.sum())

print("\nTarget distribution among wallets with all ERC20 missing:")
print(y[all_erc20_missing].value_counts().sort_index())

print("\nTarget distribution among wallets with complete ERC20 data:")
print(y[complete_erc20].value_counts().sort_index())


# 8. Recreate the ORIGINAL train/test split

# Keep exactly the same random state and test size
# used in prepare_crypto_numeric.py

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAIN/TEST MISSINGNESS DISTRIBUTION")
print("-" * 65)

print("Training records:", len(X_train_raw))
print("Testing records:", len(X_test_raw))

print(
    "Missing ERC20 records in training:",
    X_train_raw[erc20_columns].isna().all(axis=1).sum()
)

print(
    "Missing ERC20 records in testing:",
    X_test_raw[erc20_columns].isna().all(axis=1).sum()
)


# 9. Load the already-preprocessed test data

X_test_processed = pd.read_csv(
    PROCESSED_DIR / "X_test_numeric.csv"
)

y_test_saved = pd.read_csv(
    PROCESSED_DIR / "y_test.csv"
).squeeze()

# Verify that the saved test data matches the recreated split

if len(X_test_processed) != len(X_test_raw):
    raise ValueError("Test feature row count does not match.")

if not np.array_equal(
    y_test.to_numpy(),
    y_test_saved.to_numpy()
):
    raise ValueError(
        "Target split mismatch. Stop and investigate before evaluation."
    )

print("\nSaved test data matches the original split.")


# 10. Load trained Random Forest model

model = joblib.load(MODEL_PATH)

if model.n_features_in_ != X_test_processed.shape[1]:
    raise ValueError("Model and test feature counts do not match.")

print("Random Forest model loaded successfully.")


# 11. Generate predictions

y_pred = model.predict(X_test_processed)

y_probability = model.predict_proba(X_test_processed)[:, 1]

# Identify the groups within the test set

missing_mask = (
    X_test_raw[erc20_columns]
    .isna()
    .all(axis=1)
    .to_numpy()
)

complete_mask = (
    X_test_raw[erc20_columns]
    .notna()
    .all(axis=1)
    .to_numpy()
)


# 12. Create evaluation function

results = []


def evaluate_group(group_name, mask):

    actual = y_test.to_numpy()[mask]
    predicted = y_pred[mask]
    probability = y_probability[mask]

    print("\n" + "=" * 65)
    print("EVALUATION:", group_name)
    print("=" * 65)

    if len(actual) == 0:
        print("No records found in this group.")
        return

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual,
        predicted,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predicted,
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predicted,
        zero_division=0
    )

    # Average Precision requires both classes
    if len(np.unique(actual)) == 2:
        avg_precision = average_precision_score(
            actual,
            probability
        )
    else:
        avg_precision = np.nan

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    print("Total records:", len(actual))
    print("Legitimate wallets:", (actual == 0).sum())
    print("Fraud wallets:", (actual == 1).sum())
    print("Predicted fraud wallets:", (predicted == 1).sum())

    print("\nAccuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))

    if np.isnan(avg_precision):
        print("Average Precision: N/A (only one target class)")
    else:
        print("Average Precision:", round(avg_precision, 4))

    print("\nConfusion Matrix:")
    print(matrix)

    results.append({
        "Group": group_name,
        "Records": len(actual),
        "Legitimate": int((actual == 0).sum()),
        "Fraud": int((actual == 1).sum()),
        "Predicted Fraud": int((predicted == 1).sum()),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Average Precision": avg_precision
    })


# 13. Evaluate the complete test set

full_mask = np.ones(len(y_test), dtype=bool)

evaluate_group("FULL TEST SET", full_mask)


# 14. Evaluate wallets with all ERC20 features missing

evaluate_group(
    "ALL ERC20 FEATURES MISSING",
    missing_mask
)


# 15. Evaluate wallets with complete ERC20 features

evaluate_group(
    "COMPLETE ERC20 DATA",
    complete_mask
)


# 16. Save validation results

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_DIR / "crypto_missingness_validation.csv",
    index=False
)


# 17. Final summary

print("\n" + "=" * 65)
print("MISSING ERC20 VALIDATION COMPLETED")
print("=" * 65)

print("\nSaved report:")
print("results/crypto/crypto_missingness_validation.csv")

print("\nValidation summary:")
print(results_df.to_string(index=False))
