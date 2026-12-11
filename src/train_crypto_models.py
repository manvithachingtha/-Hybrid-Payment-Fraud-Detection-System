
# 1. Import libraries

import pandas as pd
from pathlib import Path
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# 2. Define paths

DATA_DIR = Path("data/processed/crypto_numeric_no_indicators")
MODEL_DIR = Path("models/crypto")
RESULT_DIR = Path("results/crypto")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# 3. Load preprocessed data

print("=" * 65)
print("CRYPTO WALLET FRAUD DETECTION - MODEL TRAINING")
print("=" * 65)

X_train = pd.read_csv(DATA_DIR / "X_train_numeric.csv")
X_test = pd.read_csv(DATA_DIR / "X_test_numeric.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nOriginal training class distribution:")
print(y_train.value_counts())

# 4. Define models

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Random Forest + SMOTE": ImbPipeline(steps=[
        ("smote", SMOTE(random_state=42)),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ))
    ])
}

# 5. Train and evaluate models

results = []

for model_name, model in models.items():

    print("\n" + "=" * 65)
    print("TRAINING:", model_name)
    print("=" * 65)

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    avg_precision = average_precision_score(y_test, y_prob)

    # Display performance
    print("\nMODEL PERFORMANCE")
    print("-" * 45)

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    print(f"F1 Score:          {f1:.4f}")
    print(f"Average Precision: {avg_precision:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Save trained model
    model_filename = model_name.lower().replace(" ", "_").replace("+", "smote") + ".joblib"

    joblib.dump(model, MODEL_DIR / model_filename)

    print("\nModel saved:", MODEL_DIR / model_filename)

    # Store metrics
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Average Precision": avg_precision
    })

# 6. Compare models

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Average Precision",
    ascending=False
)

print("\n" + "=" * 65)
print("FINAL CRYPTO MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

# 7. Save comparison

results_df.to_csv(
    RESULT_DIR / "crypto_model_comparison.csv",
    index=False
)

print("\nComparison saved successfully!")
print("Results folder:", RESULT_DIR)

print("\nCRYPTO MODEL TRAINING COMPLETED")
