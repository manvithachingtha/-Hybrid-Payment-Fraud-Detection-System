
from pathlib import Path
import pandas as pd

INPUT_DIR = Path("results/risk_thresholds")

# Frozen using validation results only
CANDIDATES = {
    "CARD": {
        "file": "card_final_test_probabilities.csv",
        "approve": 0.01,
        "block": 0.80
    },
    "CRYPTO": {
        "file": "crypto_final_test_probabilities.csv",
        "approve": 0.05,
        "block": 0.90
    }
}


def evaluate(name, settings):

    data = pd.read_csv(INPUT_DIR / settings["file"])

    actual = data["actual_label"]
    probability = data["fraud_probability"]

    approve = probability < settings["approve"]
    block = probability >= settings["block"]
    review = ~(approve | block)

    fraud = actual == 1
    legitimate = actual == 0

    total_fraud = int(fraud.sum())
    total_records = len(data)

    fraud_approved = int((fraud & approve).sum())
    fraud_reviewed = int((fraud & review).sum())
    fraud_blocked = int((fraud & block).sum())

    legitimate_blocked = int((legitimate & block).sum())

    approved_count = int(approve.sum())
    review_count = int(review.sum())
    blocked_count = int(block.sum())

    print("\n" + "=" * 65)
    print(name, "FINAL TEST")
    print("=" * 65)

    print("Approve below:", settings["approve"])
    print("Block at or above:", settings["block"])

    print("\nDECISION COUNTS")
    print("Approved:", approved_count)
    print("Reviewed:", review_count)
    print("Blocked:", blocked_count)

    print("\nFRAUD RESULTS")
    print("Actual fraud:", total_fraud)
    print("Fraud approved:", fraud_approved)
    print("Fraud reviewed:", fraud_reviewed)
    print("Fraud blocked:", fraud_blocked)
    print("Legitimate blocked:", legitimate_blocked)

    print("\nRATES")
    print(
        "Fraud escape rate:",
        round(fraud_approved / total_fraud, 4)
    )
    print(
        "Fraud captured rate:",
        round(
            (fraud_reviewed + fraud_blocked) / total_fraud,
            4
        )
    )
    print("Approval rate:", round(approved_count / total_records, 4))
    print("Review rate:", round(review_count / total_records, 4))
    print("Block rate:", round(blocked_count / total_records, 4))

    print(
        "Fraud precision among blocked:",
        round(fraud_blocked / blocked_count, 4)
        if blocked_count else 0
    )


for name, settings in CANDIDATES.items():
    evaluate(name, settings)

print("\nFINAL THRESHOLD EVALUATION COMPLETED")
