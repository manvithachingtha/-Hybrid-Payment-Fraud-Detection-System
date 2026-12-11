
import pandas as pd
from pathlib import Path

# 1. Define the dataset path
DATA_PATH = Path("data/raw/crypto_fraud/transaction_dataset.csv")

# 2. Load the dataset
data = pd.read_csv(DATA_PATH)

# 3. Display basic information
print("CRYPTO FRAUD DATASET")
print("-" * 40)

print("Original shape:", data.shape)

print("\nFirst five rows:")
print(data.head())

print("\nColumn names:")
print(data.columns.tolist())

print("\nTarget distribution:")
print(data["FLAG"].value_counts())
# 5. Check whether ERC20 missing values occur together
print("\nERC20 MISSING VALUE PATTERN")
print("-" * 40)

erc20_numeric = data.select_dtypes(include="number").filter(
    like="ERC20"
)

missing_pattern = erc20_numeric.isnull().sum(axis=1)

print("Wallets with all ERC20 numeric values missing:",
      (missing_pattern == erc20_numeric.shape[1]).sum())

print("Wallets with some ERC20 numeric values missing:",
      ((missing_pattern > 0) &
       (missing_pattern < erc20_numeric.shape[1])).sum())
# 6. Check fraud distribution in wallets with missing ERC20 data

print("\nFRAUD DISTRIBUTION: MISSING ERC20 WALLETS")
print("-" * 45)

no_erc20 = missing_pattern == erc20_numeric.shape[1]

print(data.loc[no_erc20, "FLAG"].value_counts())

print("\nFraud percentage:")
print(data.loc[no_erc20, "FLAG"].value_counts(normalize=True) * 100)
# 7. Check categorical missing values by fraud label

print("\nTOKEN TYPE MISSING VALUES BY FRAUD LABEL")
print("-" * 45)

token_columns = [
    " ERC20 most sent token type",
    " ERC20_most_rec_token_type"
]

for col in token_columns:
    print(f"\n{col}")
    print(pd.crosstab(
        data["FLAG"],
        data[col].isnull(),
        margins=True
    ))
# 8. Check identifier columns

print("\nIDENTIFIER COLUMN CHECK")
print("-" * 40)

for col in ["Unnamed: 0", "Index"]:
    print(f"\n{col}")
    print("Unique values:", data[col].nunique())
    print("First 10 values:", data[col].head(10).tolist())
    print("Matches row number:",
          (data[col] == range(len(data))).all())

# 9. Investigate Index column

print("\nINDEX COLUMN INVESTIGATION")
print("-" * 40)

print("Minimum Index:", data["Index"].min())
print("Maximum Index:", data["Index"].max())

print("\nIndex values by fraud label:")
print(data.groupby("FLAG")["Index"].describe())

print("\nFraud distribution by Index:")
print(pd.crosstab(
    data["Index"],
    data["FLAG"]
).head(10))
# 10. Remove identifier columns and separate features

print("\nREMOVING IDENTIFIER COLUMNS")
print("-" * 40)

identifier_columns = [
    "Unnamed: 0",
    "Index",
    "Address"
]

X = data.drop(columns=identifier_columns + ["FLAG"])
y = data["FLAG"]

print("Original dataset shape:", data.shape)
print("Feature dataset shape:", X.shape)
print("Target dataset shape:", y.shape)

print("\nRemaining feature columns:")
print(X.columns.tolist())

# 11. Identify numeric and categorical features

print("\nFEATURE DATA TYPES")
print("-" * 40)

numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("Number of numeric features:", len(numeric_columns))
print("Number of categorical features:", len(categorical_columns))

print("\nCategorical columns:")
print(categorical_columns)

print("\nNumeric columns:")
print(numeric_columns)

# 12. Investigate missing numeric values

print("\nNUMERIC FEATURE MISSING VALUES")
print("-" * 40)

numeric_missing = X[numeric_columns].isnull().sum()

numeric_missing = numeric_missing[
    numeric_missing > 0
].sort_values(ascending=False)

print(numeric_missing)

print("\nTotal missing numeric values:",
      X[numeric_columns].isnull().sum().sum())
# 13. Verify ERC20 missing values occur in the same rows

print("\nERC20 MISSING ROW VERIFICATION")
print("-" * 40)

erc20_missing_rows = X[erc20_numeric.columns].isnull()

print("Rows with missing ERC20 values:",
      erc20_missing_rows.any(axis=1).sum())

print("Rows where all ERC20 numeric features are missing:",
      erc20_missing_rows.all(axis=1).sum())

print("Rows with partially missing ERC20 features:",
      (erc20_missing_rows.any(axis=1) &
       ~erc20_missing_rows.all(axis=1)).sum())

print("\nFraud labels of affected wallets:")
print(y[erc20_missing_rows.any(axis=1)].value_counts())
# 14. Compare dataset after excluding incomplete ERC20 records

print("\nDATASET COMPARISON")
print("-" * 40)

complete_erc20_mask = ~X[erc20_numeric.columns].isnull().all(axis=1)

X_complete = X.loc[complete_erc20_mask].copy()
y_complete = y.loc[complete_erc20_mask].copy()

print("Original dataset:", X.shape)
print("Dataset with complete ERC20 data:", X_complete.shape)

print("\nOriginal fraud distribution:")
print(y.value_counts())

print("\nFraud distribution after filtering:")
print(y_complete.value_counts())

print("\nFraud percentages after filtering:")
print(y_complete.value_counts(normalize=True) * 100)
# 15. Check missing values after filtering

print("\nMISSING VALUES AFTER FILTERING")
print("-" * 40)

remaining_missing = X_complete.isnull().sum()

remaining_missing = remaining_missing[
    remaining_missing > 0
]

print(remaining_missing)

print("\nTotal remaining missing values:",
      X_complete.isnull().sum().sum())

print("\nMissing categorical values:")

print(X_complete[categorical_columns].isnull().sum())
# 16. Investigate token categories

print("\nTOKEN CATEGORY INVESTIGATION")
print("-" * 40)

for col in categorical_columns:
    print(f"\nColumn: {col}")

    print("Unique categories:",
          X_complete[col].nunique())

    print("\nTop 10 token categories:")
    print(X_complete[col].value_counts().head(10))

    print("\nMissing values by fraud label:")
    print(pd.crosstab(
        y_complete,
        X_complete[col].isnull(),
        margins=True
    ))
# 17. Investigate suspicious categorical values

print("\nSUSPICIOUS TOKEN CATEGORY VALUES")
print("-" * 40)

for col in categorical_columns:

    print(f"\nColumn: {col}")

    print("Blank strings:",
          (X[col].astype("string").str.strip() == "").sum())

    print("Values equal to '0':",
          (X[col].astype("string").str.strip() == "0").sum())

    print("\nSample values:")
    print(X[col].dropna().unique()[:20])
# 18. Compare token categories with fraud labels

print("\nTOKEN VALUES VS FRAUD LABEL")
print("-" * 40)

for col in categorical_columns:

    cleaned = X[col].astype("string").str.strip()

    category_group = cleaned.replace("", "<BLANK>")
    category_group = category_group.fillna("<MISSING>")

    suspicious_mask = category_group.isin(
        ["0", "<BLANK>", "<MISSING>"]
    )

    print(f"\nColumn: {col}")

    print(pd.crosstab(
        y[suspicious_mask],
        category_group[suspicious_mask]
    ))
