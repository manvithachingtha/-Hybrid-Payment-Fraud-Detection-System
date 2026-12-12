
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score


# ==================================================
# 1. PATHS
# ==================================================

CARD_DATA = Path("data/raw/card_fraud/creditcard.csv")
CRYPTO_DATA = Path("data/raw/crypto_fraud/transaction_dataset.csv")

CARD_MODEL = Path(
    "models/card_fraud/random_forest_smote_pipeline.joblib"
)

OUTPUT_DIR = Path("results/risk_thresholds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. DEBIT CARD PROBABILITIES
# ==================================================

print("\n" + "=" * 60)
print("DEBIT CARD RISK EVALUATION")
print("=" * 60)

card_data = pd.read_csv(CARD_DATA)

X_card = card_data.drop("Class", axis=1)
y_card = card_data["Class"]

_, X_card_test, _, y_card_test = train_test_split(
    X_card,
    y_card,
    test_size=0.2,
    random_state=42,
    stratify=y_card
)

# Load the existing trained production model
card_model = joblib.load(CARD_MODEL)

card_predictions = card_model.predict(X_card_test)
card_probabilities = card_model.predict_proba(X_card_test)[:, 1]

card_results = pd.DataFrame({
    "record_index": X_card_test.index,
    "actual_label": y_card_test.to_numpy(),
    "predicted_label": card_predictions,
    "fraud_probability": card_probabilities
})

card_output = OUTPUT_DIR / "card_test_probabilities.csv"
card_results.to_csv(card_output, index=False)

print("Card test records:", len(card_results))
print(
    "Card Average Precision:",
    round(
        average_precision_score(
            y_card_test,
            card_probabilities
        ),
        4
    )
)
print("Saved:", card_output)


# ==================================================
# 3. CRYPTO GROUPED OUT-OF-FOLD PROBABILITIES
# ==================================================

print("\n" + "=" * 60)
print("CRYPTO GROUPED RISK EVALUATION")
print("=" * 60)

crypto_data = pd.read_csv(CRYPTO_DATA)

y_crypto = crypto_data["FLAG"]

X_crypto = crypto_data.drop(
    columns=["FLAG", "Unnamed: 0", "Index", "Address"],
    errors="ignore"
)

X_crypto = X_crypto.select_dtypes(include=["number"])
X_crypto = X_crypto.replace([np.inf, -np.inf], np.nan)

# Keep duplicate feature records in the same fold
groups = pd.util.hash_pandas_object(
    X_crypto,
    index=False
).to_numpy()

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

crypto_results = []

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X_crypto, y_crypto, groups),
    start=1
):

    print(f"\nProcessing crypto fold {fold}/5...")

    X_train = X_crypto.iloc[train_idx]
    X_test = X_crypto.iloc[test_idx]

    y_train = y_crypto.iloc[train_idx]
    y_test = y_crypto.iloc[test_idx]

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

    fold_results = pd.DataFrame({
        "record_index": test_idx,
        "fold": fold,
        "actual_label": y_test.to_numpy(),
        "predicted_label": predictions,
        "fraud_probability": probabilities
    })

    crypto_results.append(fold_results)

crypto_results = pd.concat(
    crypto_results,
    ignore_index=True
)

crypto_output = (
    OUTPUT_DIR / "crypto_grouped_oof_probabilities.csv"
)

crypto_results.to_csv(crypto_output, index=False)

print("\nCrypto records evaluated:", len(crypto_results))
print(
    "Crypto Average Precision:",
    round(
        average_precision_score(
            crypto_results["actual_label"],
            crypto_results["fraud_probability"]
        ),
        4
    )
)
print("Saved:", crypto_output)


# ==================================================
# 4. COMPLETION
# ==================================================

print("\n" + "=" * 60)
print("RISK EVALUATION DATA GENERATED")
print("=" * 60)

print("\nGenerated files:")
print(card_output)
print(crypto_output)

print("\nNext: evaluate Approve / Review / Block thresholds.")
