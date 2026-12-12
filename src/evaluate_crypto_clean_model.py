
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score


# ==================================================
# 1. PATHS
# ==================================================

DATA_PATH = Path(
    "data/raw/crypto_fraud/transaction_dataset.csv"
)

MODEL_PATH = Path(
    "models/crypto/random_forest_clean_data.joblib"
)

PREPROCESSOR_PATH = Path(
    "models/crypto/crypto_clean_preprocessor.joblib"
)

OUTPUT_DIR = Path("results/risk_thresholds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD DATA
# ==================================================

print("=" * 65)
print("DEPLOYED CRYPTO MODEL - CLEAN TEST EVALUATION")
print("=" * 65)

data = pd.read_csv(DATA_PATH)

data = data.drop(
    columns=["Unnamed: 0", "Index", "Address"],
    errors="ignore"
)

X = data.drop(columns=["FLAG"])
y = data["FLAG"]

X = X.select_dtypes(include=["number"])
X = X.replace([np.inf, -np.inf], np.nan)

print("\nDataset shape:", X.shape)


# ==================================================
# 3. RECREATE ORIGINAL TRAIN/TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==================================================
# 4. KEEP COMPLETE ERC20 RECORDS
# ==================================================

erc20_columns = [
    column for column in X.columns
    if "ERC20" in column
]

if len(erc20_columns) != 23:
    raise ValueError(
        f"Expected 23 ERC20 features, found {len(erc20_columns)}"
    )

train_mask = X_train[erc20_columns].notna().all(axis=1)
test_mask = X_test[erc20_columns].notna().all(axis=1)

X_test_clean = X_test.loc[test_mask]
y_test_clean = y_test.loc[test_mask]

print("\nClean test records:", len(X_test_clean))
print("\nClean test class distribution:")
print(y_test_clean.value_counts().sort_index())


# ==================================================
# 5. LOAD THE ACTUAL DEPLOYED MODEL AND PREPROCESSOR
# ==================================================

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

if list(X_test_clean.columns) != list(
    preprocessor.feature_names_in_
):
    raise ValueError(
        "Feature names or feature order do not match "
        "the saved preprocessor."
    )

X_test_processed = preprocessor.transform(X_test_clean)


# ==================================================
# 6. GENERATE PREDICTIONS AND PROBABILITIES
# ==================================================

predictions = model.predict(X_test_processed)

fraud_class_index = list(model.classes_).index(1)

probabilities = model.predict_proba(
    X_test_processed
)[:, fraud_class_index]


# ==================================================
# 7. SAVE RESULTS
# ==================================================

results = pd.DataFrame({
    "record_index": X_test_clean.index,
    "actual_label": y_test_clean.to_numpy(),
    "predicted_label": predictions,
    "fraud_probability": probabilities
})

output_path = (
    OUTPUT_DIR / "crypto_clean_model_test_probabilities.csv"
)

results.to_csv(output_path, index=False)


# ==================================================
# 8. REPORT
# ==================================================

print("\n" + "=" * 65)
print("CLEAN CRYPTO MODEL RESULTS")
print("=" * 65)

print("Records evaluated:", len(results))

print(
    "Average Precision:",
    round(
        average_precision_score(
            results["actual_label"],
            results["fraud_probability"]
        ),
        4
    )
)

print("\nSaved:", output_path)
print("\nEvaluation completed successfully.")
