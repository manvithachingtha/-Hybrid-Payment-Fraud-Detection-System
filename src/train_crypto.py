
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Dataset path
file_path = "data/raw/crypto_fraud/transaction_dataset.csv"

# 2. Load dataset
data = pd.read_csv(file_path)

# 3. Display first five records
print("\nFIRST FIVE WALLETS")
print(data.head())

# 4. Dataset dimensions
print("\nDATASET SHAPE")
print(data.shape)

# 5. Column names
print("\nCOLUMN NAMES")
print(data.columns.tolist())

# 6. Dataset information
print("\nDATASET INFORMATION")
data.info()

# 7. Statistical summary
print("\nSTATISTICAL SUMMARY")
print(data.describe())

# 8. Missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# 9. Duplicate records
print("\nDUPLICATE RECORDS")
print(data.duplicated().sum())

# 10. Fraud distribution
print("\nFRAUD CLASS DISTRIBUTION")
print(data["FLAG"].value_counts())

print("\nFRAUD PERCENTAGE")
print(data["FLAG"].value_counts(normalize=True) * 100)
