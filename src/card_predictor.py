
import joblib
import pandas as pd

# Load the saved debit-card fraud pipeline
MODEL_PATH = "models/card_fraud/random_forest_smote_pipeline.joblib"

model = joblib.load(MODEL_PATH)

# Expected input features
FEATURE_NAMES = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount"
]


def predict_card_fraud(transaction):
    """
    Predict whether a debit-card transaction is fraudulent.

    transaction: dictionary containing 30 features.
    """

    # Check for missing features
    missing_features = [
        feature for feature in FEATURE_NAMES
        if feature not in transaction
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Check for extra features
    extra_features = [
        feature for feature in transaction
        if feature not in FEATURE_NAMES
    ]

    if extra_features:
        raise ValueError(
            f"Unexpected features: {extra_features}"
        )

    # Convert input into a DataFrame in the correct order
    input_data = pd.DataFrame(
        [[transaction[feature] for feature in FEATURE_NAMES]],
        columns=FEATURE_NAMES
    )

    # Validate numeric and finite values
    input_data = input_data.apply(
        pd.to_numeric,
        errors="raise"
    )

    if input_data.isna().any().any():
        raise ValueError("Transaction contains missing values.")

    import numpy as np

    if not np.isfinite(input_data.to_numpy()).all():
        raise ValueError("Transaction contains infinite values.")

    # Predict fraud label and probability
    predicted_label = int(model.predict(input_data)[0])

    fraud_probability = float(
        model.predict_proba(input_data)[0][1]
    )

    # Prepare response
    return {
        "engine": "debit_card_fraud",
        "predicted_label": predicted_label,
        "fraud_probability": round(fraud_probability, 6),
        "prediction": (
            "Fraudulent"
            if predicted_label == 1
            else "Legitimate"
        )
    }
if __name__ == "__main__":

    print("DEBIT CARD FRAUD PREDICTOR")
    print("Model loaded successfully!")

    # Create a sample transaction with all 30 features
    sample_transaction = {
        "Time": 1000,
        **{f"V{i}": 0.1 for i in range(1, 29)},
        "Amount": 150.0
    }

    result = predict_card_fraud(sample_transaction)

    print("\nPREDICTION RESULT")

    for key, value in result.items():
        print(f"{key}: {value}")