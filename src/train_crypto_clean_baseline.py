
# ============================================================
# CRYPTO FRAUD DETECTION
# CLEAN-DATA RANDOM FOREST ROBUSTNESS EXPERIMENT
# ============================================================

# 1. Import libraries

import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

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

ORIGINAL_MODEL_PATH = Path(
    "models/crypto/random_forest.joblib"
)

MODEL_DIR = Path("models/crypto")
RESULT_DIR = Path("results/crypto")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# 3. Load original dataset

print("=" * 70)
print("CRYPTO FRAUD - CLEAN DATA ROBUSTNESS EXPERIMENT")
print("=" * 70)

data = pd.read_csv(DATA_PATH)

print("\nOriginal dataset shape:", data.shape)


# 4. Remove identifier columns

data = data.drop(
    columns=["Unnamed: 0", "Index", "Address"],
    errors="ignore"
)


# 5. Separate features and target

X = data.drop(columns=["FLAG"])
y = data["FLAG"]

X = X.select_dtypes(include=["number"])

print("\nNumerical feature shape:", X.shape)


# 6. Identify ERC20 numerical features

erc20_columns = [
    column for column in X.columns
    if "ERC20" in column
]

print("ERC20 numerical features:", len(erc20_columns))

if len(erc20_columns) != 23:
    raise ValueError(
        "Expected 23 numerical ERC20 features. "
        "Check the source dataset."
    )


# 7. Recreate the original train/test split

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 8. Identify complete ERC20 records

train_complete_mask = (
    X_train_raw[erc20_columns]
    .notna()
    .all(axis=1)
)

test_complete_mask = (
    X_test_raw[erc20_columns]
    .notna()
    .all(axis=1)
)

X_train_clean = X_train_raw.loc[train_complete_mask]
y_train_clean = y_train.loc[train_complete_mask]

X_test_clean = X_test_raw.loc[test_complete_mask]
y_test_clean = y_test.loc[test_complete_mask]

print("\nCLEAN DATASET DISTRIBUTION")
print("-" * 70)

print("Original training records:", len(X_train_raw))
print("Clean training records:", len(X_train_clean))

print("Original testing records:", len(X_test_raw))
print("Clean testing records:", len(X_test_clean))

print("\nClean training class distribution:")
print(y_train_clean.value_counts().sort_index())

print("\nClean testing class distribution:")
print(y_test_clean.value_counts().sort_index())


# 9. Load original preprocessed test data

X_test_processed = pd.read_csv(
    PROCESSED_DIR / "X_test_numeric.csv"
)

y_test_saved = pd.read_csv(
    PROCESSED_DIR / "y_test.csv"
).squeeze()

# Confirm the original split is unchanged

if not np.array_equal(
    y_test.to_numpy(),
    y_test_saved.to_numpy()
):
    raise ValueError("Original test split does not match.")

if len(X_test_processed) != len(X_test_raw):
    raise ValueError("Processed test data row count mismatch.")

# Get positions of complete records in the test set

clean_test_positions = np.flatnonzero(
    test_complete_mask.to_numpy()
)

X_test_original_clean = X_test_processed.iloc[
    clean_test_positions
]

print("\nOriginal and clean test subsets aligned successfully.")


# 10. Evaluate the original Random Forest on clean test records

print("\n" + "=" * 70)
print("MODEL 1: ORIGINAL RANDOM FOREST")
print("Trained using all original training records")
print("=" * 70)

original_model = joblib.load(ORIGINAL_MODEL_PATH)

original_predictions = original_model.predict(
    X_test_original_clean
)

original_probabilities = original_model.predict_proba(
    X_test_original_clean
)[:, 1]


# 11. Create clean-data preprocessing pipeline

clean_preprocessor = Pipeline(steps=[
    ("imputer", SimpleImputer(
        strategy="median",
        add_indicator=False
    )),
    ("scaler", StandardScaler())
])

X_train_clean_processed = clean_preprocessor.fit_transform(
    X_train_clean
)

X_test_clean_processed = clean_preprocessor.transform(
    X_test_clean
)


# 12. Train a new Random Forest on clean data only

print("\n" + "=" * 70)
print("MODEL 2: CLEAN-DATA RANDOM FOREST")
print("Trained after excluding incomplete ERC20 records")
print("=" * 70)

clean_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

clean_model.fit(
    X_train_clean_processed,
    y_train_clean
)

print("\nClean-data Random Forest training completed.")


# 13. Generate clean model predictions

clean_predictions = clean_model.predict(
    X_test_clean_processed
)

clean_probabilities = clean_model.predict_proba(
    X_test_clean_processed
)[:, 1]


# 14. Evaluation function

def evaluate_model(
    model_name,
    actual,
    predictions,
    probabilities
):

    accuracy = accuracy_score(actual, predictions)

    precision = precision_score(
        actual,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predictions,
        zero_division=0
    )

    avg_precision = average_precision_score(
        actual,
        probabilities
    )

    matrix = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1]
    )

    print("\nMODEL:", model_name)
    print("-" * 55)

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    print(f"F1 Score:          {f1:.4f}")
    print(f"Average Precision: {avg_precision:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Average Precision": avg_precision,
        "True Negatives": matrix[0, 0],
        "False Positives": matrix[0, 1],
        "False Negatives": matrix[1, 0],
        "True Positives": matrix[1, 1]
    }


# 15. Compare both models on exactly the same test records

comparison_results = []

comparison_results.append(
    evaluate_model(
        "Original Random Forest",
        y_test_clean,
        original_predictions,
        original_probabilities
    )
)

comparison_results.append(
    evaluate_model(
        "Clean-Data Random Forest",
        y_test_clean,
        clean_predictions,
        clean_probabilities
    )
)


# 16. Save the new clean-data model and preprocessing pipeline

joblib.dump(
    clean_model,
    MODEL_DIR / "random_forest_clean_data.joblib"
)

joblib.dump(
    clean_preprocessor,
    MODEL_DIR / "crypto_clean_preprocessor.joblib"
)

print("\nClean-data model and preprocessing pipeline saved.")


# 17. Save comparison results

comparison_df = pd.DataFrame(comparison_results)

comparison_df.to_csv(
    RESULT_DIR / "crypto_clean_data_model_comparison.csv",
    index=False
)


# 18. Final summary

print("\n" + "=" * 70)
print("CLEAN DATA ROBUSTNESS EXPERIMENT COMPLETED")
print("=" * 70)

print("\nMODEL COMPARISON")
print(comparison_df.to_string(index=False))

print("\nSaved files:")
print("1. models/crypto/random_forest_clean_data.joblib")
print("2. models/crypto/crypto_clean_preprocessor.joblib")
print("3. results/crypto/crypto_clean_data_model_comparison.csv")

print("\nOriginal model remains unchanged.")
