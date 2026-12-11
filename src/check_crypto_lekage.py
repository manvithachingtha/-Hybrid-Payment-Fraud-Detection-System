
# 1. Import required library

import pandas as pd
from pathlib import Path

# 2. Define dataset path

DATA_PATH = Path("data/raw/crypto_fraud/transaction_dataset.csv")

# 3. Load original dataset

data = pd.read_csv(DATA_PATH)

print("CRYPTO FRAUD DATA LEAKAGE INVESTIGATION")
print("=" * 50)

# 4. Identify numeric ERC20 columns

erc20_numeric = data.select_dtypes(include=["number"]).filter(
    like="ERC20"
)

print("\nTotal numeric ERC20 features:")
print(len(erc20_numeric.columns))

# 5. Find wallets with all ERC20 numeric values missing

all_erc20_missing = erc20_numeric.isnull().all(axis=1)

print("\nWallets with all ERC20 numeric values missing:")
print(all_erc20_missing.sum())

# 6. Check fraud labels among these wallets

print("\nFraud labels among wallets with all ERC20 values missing:")
print(data.loc[all_erc20_missing, "FLAG"].value_counts())

# 7. Check fraud labels among remaining wallets

print("\nFraud labels among wallets with ERC20 data available:")
print(data.loc[~all_erc20_missing, "FLAG"].value_counts())

# 8. Compare fraud percentages

missing_fraud_rate = (
    data.loc[all_erc20_missing, "FLAG"].mean() * 100
)

available_fraud_rate = (
    data.loc[~all_erc20_missing, "FLAG"].mean() * 100
)

print("\nFRAUD RATE COMPARISON")
print("-" * 40)

print(f"All ERC20 values missing: {missing_fraud_rate:.2f}%")
print(f"ERC20 data available: {available_fraud_rate:.2f}%")

# 9. Final message

print("\nINVESTIGATION COMPLETE")
