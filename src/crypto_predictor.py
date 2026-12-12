
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT_DIR / "models/crypto/random_forest_clean_data.joblib"
PREPROCESSOR_PATH = ROOT_DIR / "models/crypto/crypto_clean_preprocessor.joblib"

# Load saved artifacts
model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

# Original feature names and order
FEATURE_NAMES = list(preprocessor.feature_names_in_)

# Risk thresholds selected using validation data
APPROVE_BELOW = 0.05
BLOCK_AT_OR_ABOVE = 0.90


def get_risk_decision(fraud_probability):
    """
    Assign Approve, Review, or Block based on fraud probability.
    """

    if fraud_probability < APPROVE_BELOW:
        return "Approve"

    elif fraud_probability >= BLOCK_AT_OR_ABOVE:
        return "Block"

    else:
        return "Review"


def predict_crypto_account(account_features: dict) -> dict:
    """
    Predict whether an Ethereum account is potentially fraudulent.
    """

    if not isinstance(account_features, dict):
        raise TypeError(
            "Account features must be provided as a dictionary."
        )

    # Check required features
    missing_features = [
        feature for feature in FEATURE_NAMES
        if feature not in account_features
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Check unexpected features
    extra_features = [
        feature for feature in account_features
        if feature not in FEATURE_NAMES
    ]

    if extra_features:
        raise ValueError(
            f"Unexpected features: {extra_features}"
        )

    # Build input in the exact training feature order
    input_df = pd.DataFrame(
        [account_features],
        columns=FEATURE_NAMES
    )

    # Validate numerical values
    input_df = input_df.apply(
        pd.to_numeric,
        errors="coerce"
    )

    if input_df.isna().any().any():
        raise ValueError(
            "Missing or non-numeric feature values are not accepted."
        )

    if not np.isfinite(input_df.to_numpy(dtype=float)).all():
        raise ValueError(
            "Infinite feature values are not accepted."
        )

    # Apply saved preprocessing
    processed_data = preprocessor.transform(input_df)

    # Predict original model classification
    prediction = int(model.predict(processed_data)[0])

    probabilities = model.predict_proba(processed_data)[0]

    fraud_probability = float(
        probabilities[list(model.classes_).index(1)]
    )

    # Assign three-way risk decision
    risk_decision = get_risk_decision(fraud_probability)

    # Prepare response
    return {
        "engine": "crypto_wallet_fraud",
        "predicted_label": (
            "fraudulent" if prediction == 1 else "legitimate"
        ),
        "fraud_probability": round(fraud_probability, 6),
        "prediction": prediction,
        "risk_decision": risk_decision
    }


# Basic local test
if __name__ == "__main__":

    data_path = (
        ROOT_DIR / "data/raw/crypto_fraud/transaction_dataset.csv"
    )

    data = pd.read_csv(data_path)

    # Select one account with complete ERC20 features
    erc20_columns = [
        column for column in FEATURE_NAMES
        if "ERC20" in column
    ]

    clean_data = data.dropna(subset=erc20_columns)

    sample = clean_data.iloc[0]

    account_features = sample[FEATURE_NAMES].to_dict()

    result = predict_crypto_account(account_features)

    print("=" * 55)
    print("CRYPTO WALLET FRAUD PREDICTION")
    print("=" * 55)

    print("\nPrediction result:")
    for key, value in result.items():
        print(f"{key}: {value}")
