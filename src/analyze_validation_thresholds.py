
from pathlib import Path
import pandas as pd

INPUT_DIR = Path("results/risk_thresholds")

THRESHOLDS = [
    0.001, 0.0025, 0.005, 0.01, 0.02,
    0.03, 0.05, 0.075, 0.10, 0.15,
    0.20, 0.30, 0.40, 0.50, 0.60,
    0.70, 0.80, 0.90
]


def analyze_validation(file_name, output_name, name):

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

            fraud_approved = int(
                ((actual == 1) & approve).sum()
            )

            fraud_reviewed = int(
                ((actual == 1) & review).sum()
            )

            fraud_blocked = int(
                ((actual == 1) & block).sum()
            )

            legitimate_blocked = int(
                ((actual == 0) & block).sum()
            )

            results.append({
                "Approve_Below": approve_limit,
                "Block_At_Or_Above": block_limit,
                "Fraud_Approved": fraud_approved,
                "Fraud_Reviewed": fraud_reviewed,
                "Fraud_Blocked": fraud_blocked,
                "Legitimate_Blocked": legitimate_blocked,
                "Fraud_Escape_Rate": (
                    fraud_approved / total_fraud
                    if total_fraud else 0
                ),
                "Review_Rate": review.sum() / total_records,
                "Block_Rate": block.sum() / total_records,
                "Approval_Rate": approve.sum() / total_records
            })

    report = pd.DataFrame(results)

    output_path = INPUT_DIR / output_name
    report.to_csv(output_path, index=False)

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print("Validation records:", total_records)
    print("Actual fraud:", total_fraud)
    print("Threshold combinations:", len(report))
    print("Saved:", output_path)

    # Show options with zero fraud approved
    zero_escape = report[
        report["Fraud_Approved"] == 0
    ].sort_values(
        ["Legitimate_Blocked", "Review_Rate"]
    )

    print("\nZERO-FRAUD-ESCAPE OPTIONS")

    if zero_escape.empty:
        print("No tested combination achieved zero fraud escapes.")
    else:
        print(
            zero_escape.head(15).to_string(index=False)
        )

    # Show options with the lowest fraud escape
    print("\nLOWEST FRAUD ESCAPE OPTIONS")

    lowest_escape = report.sort_values(
        ["Fraud_Escape_Rate", "Legitimate_Blocked", "Review_Rate"]
    )

    print(
        lowest_escape.head(10).to_string(index=False)
    )


analyze_validation(
    "card_validation_probabilities.csv",
    "card_validation_threshold_analysis.csv",
    "DEBIT CARD VALIDATION"
)

analyze_validation(
    "crypto_validation_probabilities.csv",
    "crypto_validation_threshold_analysis.csv",
    "CRYPTO WALLET VALIDATION"
)

print("\nVALIDATION THRESHOLD ANALYSIS COMPLETED")
