
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import average_precision_score


RANDOM_STATE = 42
OUTPUT_DIR = Path("results/risk_thresholds")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_probabilities(name, split_name, y, probabilities):
    result = pd.DataFrame({
        "actual_label": np.asarray(y),
        "fraud_probability": probabilities
    })

    path = OUTPUT_DIR / f"{name}_{split_name}_probabilities.csv"
    result.to_csv(path, index=False)

    print(f"Saved: {path}")
    print(f"Records: {len(result)}")
    print(f"Fraud cases: {(result.actual_label == 1).sum()}")
    print(
        "Average Precision:",
        round(average_precision_score(y, probabilities), 4)
    )


# ============================================================
# 1. DEBIT CARD EVALUATION
# ============================================================

print("\n" + "=" * 65)
print("DEBIT CARD: THREE-WAY EVALUATION DATA")
print("=" * 65)

card = pd.read_csv("data/raw/card_fraud/creditcard.csv")

X = card.drop(columns=["Class"])
y = card["Class"]

# Original 80% development data and untouched 20% test data
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

# Divide development data into 60% training and 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y_dev
)

card_pipeline = ImbPipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=RANDOM_STATE)),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

print("Training separate card evaluation model...")
card_pipeline.fit(X_train, y_train)

fraud_index = list(card_pipeline.classes_).index(1)

card_val_prob = card_pipeline.predict_proba(X_val)[:, fraud_index]
card_test_prob = card_pipeline.predict_proba(X_test)[:, fraud_index]

save_probabilities("card", "validation", y_val, card_val_prob)
save_probabilities("card", "final_test", y_test, card_test_prob)


# ============================================================
# 2. CRYPTO WALLET EVALUATION
# ============================================================

print("\n" + "=" * 65)
print("CRYPTO WALLET: THREE-WAY EVALUATION DATA")
print("=" * 65)

crypto = pd.read_csv(
    "data/raw/crypto_fraud/transaction_dataset.csv"
)

crypto = crypto.drop(
    columns=["Unnamed: 0", "Index", "Address"],
    errors="ignore"
)

X = crypto.drop(columns=["FLAG"])
y = crypto["FLAG"]

X = X.select_dtypes(include=["number"])
X = X.replace([np.inf, -np.inf], np.nan)

erc20_columns = [
    col for col in X.columns if "ERC20" in col
]

if len(erc20_columns) != 23:
    raise ValueError("Expected 23 ERC20 numerical features.")

# Preserve the original 80/20 split
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

# Split development data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y_dev
)


def keep_complete_erc20(X_part, y_part):
    mask = X_part[erc20_columns].notna().all(axis=1)
    return X_part.loc[mask], y_part.loc[mask]


X_train, y_train = keep_complete_erc20(X_train, y_train)
X_val, y_val = keep_complete_erc20(X_val, y_val)
X_test, y_test = keep_complete_erc20(X_test, y_test)

if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
    raise ValueError("A crypto evaluation split is empty.")

print("Clean training records:", len(X_train))
print("Clean validation records:", len(X_val))
print("Clean final-test records:", len(X_test))

# Fit preprocessing only on training data
preprocessor = Pipeline([
    ("imputer", SimpleImputer(
        strategy="median",
        add_indicator=False
    )),
    ("scaler", StandardScaler())
])

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

crypto_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

print("Training separate crypto evaluation model...")
crypto_model.fit(X_train_processed, y_train)

fraud_index = list(crypto_model.classes_).index(1)

crypto_val_prob = crypto_model.predict_proba(
    X_val_processed
)[:, fraud_index]

crypto_test_prob = crypto_model.predict_proba(
    X_test_processed
)[:, fraud_index]

save_probabilities("crypto", "validation", y_val, crypto_val_prob)
save_probabilities("crypto", "final_test", y_test, crypto_test_prob)


print("\n" + "=" * 65)
print("THREE-WAY EVALUATION DATA PREPARATION COMPLETED")
print("=" * 65)
print("Existing deployed models were not modified.")
