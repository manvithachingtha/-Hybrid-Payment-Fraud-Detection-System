
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "raw" / "crypto_fraud"
    / "transaction_dataset.csv"
)

OUTPUT_DIR = ROOT / "results" / "crypto"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("CRYPTO DATASET ARTIFACT AUDIT")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

print("\nDataset shape:", df.shape)

# --------------------------------------------------
# 1. Check duplicate records
# --------------------------------------------------

print("\n1. DUPLICATE RECORD INVESTIGATION")
print("-" * 65)

print("Completely duplicated rows:", df.duplicated().sum())

# Compare wallet features without identifiers or target
excluded = ["FLAG", "Unnamed: 0", "Index", "Address"]

feature_columns = [
    col for col in df.columns if col not in excluded
]

duplicate_features = df.duplicated(
    subset=feature_columns,
    keep=False
)

print(
    "Records sharing identical feature values:",
    duplicate_features.sum()
)

# Check whether identical features have conflicting labels
duplicate_groups = (
    df.loc[duplicate_features]
    .groupby(feature_columns, dropna=False)["FLAG"]
    .nunique()
)

conflicting_groups = (duplicate_groups > 1).sum()

print(
    "Duplicate feature groups with conflicting labels:",
    conflicting_groups
)

# --------------------------------------------------
# 2. Check identifier columns
# --------------------------------------------------

print("\n2. IDENTIFIER COLUMN INVESTIGATION")
print("-" * 65)

identifier_columns = [
    col for col in ["Unnamed: 0", "Index", "Address"]
    if col in df.columns
]

identifier_results = []

for col in identifier_columns:

    print(f"\nColumn: {col}")

    print("Unique values:", df[col].nunique(dropna=False))
    print("Missing values:", df[col].isna().sum())

    if pd.api.types.is_numeric_dtype(df[col]):

        correlation = df[col].corr(df["FLAG"])

        print("Correlation with FLAG:", correlation)

        bins = pd.qcut(
            df[col],
            q=5,
            duplicates="drop"
        )

        fraud_rates = df.groupby(
            bins,
            observed=False
        )["FLAG"].mean()

        print("\nFraud rate across value groups:")
        print(fraud_rates)

        identifier_results.append({
            "Column": col,
            "Unique_Values": df[col].nunique(),
            "Missing_Values": df[col].isna().sum(),
            "Correlation_With_FLAG": correlation
        })

    else:

        print("Duplicate values:", df[col].duplicated().sum())

        identifier_results.append({
            "Column": col,
            "Unique_Values": df[col].nunique(),
            "Missing_Values": df[col].isna().sum(),
            "Correlation_With_FLAG": np.nan
        })

# --------------------------------------------------
# 3. Check repeated wallet addresses
# --------------------------------------------------

print("\n3. WALLET ADDRESS INVESTIGATION")
print("-" * 65)

if "Address" in df.columns:

    repeated = df["Address"].duplicated(keep=False)

    print("Repeated address records:", repeated.sum())

    if repeated.any():

        repeated_labels = (
            df.loc[repeated]
            .groupby("Address")["FLAG"]
            .nunique()
        )

        print(
            "Repeated addresses with conflicting labels:",
            (repeated_labels > 1).sum()
        )

# --------------------------------------------------
# 4. Save audit results
# --------------------------------------------------

results = pd.DataFrame(identifier_results)

results.to_csv(
    OUTPUT_DIR / "crypto_identifier_audit.csv",
    index=False
)

print("\n" + "=" * 65)
print("AUDIT COMPLETED")
print("=" * 65)

print(
    "Saved: results/crypto/crypto_identifier_audit.csv"
)
