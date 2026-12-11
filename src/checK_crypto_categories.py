
# 1. Import required library

import pandas as pd
from pathlib import Path

# 2. Load original dataset

DATA_PATH = Path("data/raw/crypto_fraud/transaction_dataset.csv")
data = pd.read_csv(DATA_PATH)

print("CRYPTO FRAUD CATEGORICAL FEATURE INVESTIGATION")
print("=" * 55)

# 3. Identify categorical columns

categorical_columns = [
    " ERC20 most sent token type",
    " ERC20_most_rec_token_type"
]

# 4. Investigate each categorical feature

for col in categorical_columns:

    print("\nColumn:", col)
    print("-" * 45)

    # Convert values to strings and remove extra spaces
    cleaned = data[col].astype("string").str.strip()

    # Group missing, blank and zero values
    categories = cleaned.fillna("<MISSING>")
    categories = categories.replace("", "<BLANK>")

    # Identify suspicious or missing categories
    suspicious_mask = categories.isin([
        "0",
        "<BLANK>",
        "<MISSING>"
    ])

    print("\nCategory distribution:")
    print(categories.value_counts().head(10))

    print("\nCategory distribution by fraud label:")
    print(pd.crosstab(
        data["FLAG"],
        categories,
        margins=True
    ))

    print("\nFraud labels for suspicious categories:")
    print(pd.crosstab(
        data.loc[suspicious_mask, "FLAG"],
        categories[suspicious_mask],
        margins=True
    ))

# 5. Finish

print("\nCATEGORICAL INVESTIGATION COMPLETE")
