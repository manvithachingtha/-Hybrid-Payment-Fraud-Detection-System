
from pathlib import Path
import numpy as np
import pandas as pd

INPUT_DIR = Path("results/risk_thresholds")
OUTPUT_DIR = INPUT_DIR

THRESHOLDS = [
    0.001, 0.0025, 0.005, 0.01, 0.02,
    0.03, 0.05, 0.075, 0.10, 0.15,
    0.20, 0.30, 0.40, 0.50, 0.60,
    0.70, 0.80, 0.90
]


def analyze_dataset(file_name, output_name, dataset_name):

    data = pd.read_csv(INPUT_DIR / file_name)

    actual = data["actual_label"].to_numpy()
    probability = data["fraud_probability"].to_numpy()

    total_fraud = int((actual == 1).sum())
    total_records = len(data)

    results = []

    for approve_limit in THRESHOLDS:
        for block_limit in THRESHOLDS:

            if approve_limit >= block_limit:
                continue

            approve = probability < approve_limit
            block = probability >= block_limit
            review = ~(approve | block)

            fraud_approved = int(((actual == 1) & approve).sum())
            fraud_review = int(((actual == 1) & review).sum())
            fraud_blocked = int(((actual == 1) & block).sum())

            legitimate_blocked = int(
                ((actual == 0) & block).sum()
            )

            review_count = int(review.sum())
            block_count = int(block.sum())
            approve_count = int(approve.sum())

            results.append({
                "Approve_Below": approve_limit,
                "Block_At_Or_Above": block_limit,
                "Approve_Count": approve_count,
                "Review_Count": review_count,
                "Block_Count": block_count,
                "Fraud_Approved": fraud_approved,
                "Fraud_Reviewed": fraud_review,
                "Fraud_Blocked": fraud_blocked,
                "Legitimate_Blocked": legitimate_blocked,
                "Fraud_Escape_Rate": (
                    fraud_approved / total_fraud
                    if total_fraud else 0
                ),
                "Fraud_Captured_Rate": (
                    (fraud_review + fraud_blocked) / total_fraud
                    if total_fraud else 0
                ),
                "Fraud_Precision_In_Blocked": (
                    fraud_blocked / block_count
                    if block_count else 0
                ),
                "Review_Fraud_Rate": (
                    fraud_review / review_count
                    if review_count else 0
                ),
                "Approval_Rate": approve_count / total_records,
                "Review_Rate": review_count / total_records,
                "Block_Rate": block_count / total_records
            })

    report = pd.DataFrame(results)

    output_path = OUTPUT_DIR / output_name
    report.to_csv(output_path, index=False)

    print("\n" + "=" * 65)
    print(dataset_name)
    print("=" * 65)

    print("Total records:", total_records)
    print("Actual fraud records:", total_fraud)
    print("Threshold combinations:", len(report))
    print("Saved report:", output_path)

    print("\nLowest fraud escape rates (first 10):")

    display = report.sort_values(
        ["Fraud_Escape_Rate", "Review_Rate"],
        ascending=[True, True]
    )

    print(
        display[
            [
                "Approve_Below",
                "Block_At_Or_Above",
                "Fraud_Approved",
                "Fraud_Reviewed",
                "Fraud_Blocked",
                "Legitimate_Blocked",
                "Fraud_Escape_Rate",
                "Review_Rate",
                "Block_Rate"
            ]
        ].head(10).to_string(index=False)
    )


analyze_dataset(
    "card_test_probabilities.csv",
    "card_threshold_analysis.csv",
    "DEBIT CARD"
)

analyze_dataset(
    "crypto_clean_model_test_probabilities.csv",
    "crypto_clean_threshold_analysis.csv",
    "CRYPTO WALLET - DEPLOYED MODEL"
)

print("\nBoth threshold analyses completed.")
