
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# --------------------------------------------------
# 1. Load original dataset
# --------------------------------------------------

DATA_PATH = Path("data/raw/crypto_fraud/transaction_dataset.csv")

data = pd.read_csv(DATA_PATH)

print("=" * 65)
print("CRYPTO FRAUD - GROUP-AWARE VALIDATION")
print("=" * 65)

# --------------------------------------------------
# 2. Prepare features and target
# --------------------------------------------------

y = data["FLAG"]

X = data.drop(
    columns=["FLAG", "Unnamed: 0", "Index", "Address"],
    errors="ignore"
)

X = X.select_dtypes(include=["number"])

# Replace infinite values with missing values
X = X.replace([np.inf, -np.inf], np.nan)

# --------------------------------------------------
# 3. Create duplicate groups
# --------------------------------------------------

groups = pd.util.hash_pandas_object(
    X,
    index=False
).to_numpy()

print("\nDataset shape:", X.shape)
print("Unique duplicate groups:", len(np.unique(groups)))
print("Total records:", len(X))

# --------------------------------------------------
# 4. Five-fold grouped validation
# --------------------------------------------------

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "Fold": fold,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "Average Precision": average_precision_score(
            y_test, probabilities
        )
    }

    results.append(metrics)

    print(f"\nFOLD {fold}")
    for key, value in metrics.items():
        if key != "Fold":
            print(f"{key}: {value:.4f}")

# --------------------------------------------------
# 5. Overall summary
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("GROUPED VALIDATION SUMMARY")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nMEAN METRICS")
print(results_df.drop(columns="Fold").mean().round(4))

print("\nSTANDARD DEVIATION")
print(results_df.drop(columns="Fold").std().round(4))

# --------------------------------------------------
# 6. Save results
# --------------------------------------------------

OUTPUT_DIR = Path("results/crypto")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    OUTPUT_DIR / "crypto_grouped_validation.csv",
    index=False
)

print("\nResults saved to:")
print(OUTPUT_DIR / "crypto_grouped_validation.csv")
