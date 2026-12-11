
# Import pandas library
import pandas as pd

# 1. Load the dataset
file_path = "data/raw/card_fraud/creditcard.csv"

data = pd.read_csv(file_path)

# 2. Display first five transactions
print("\n FIRST FIVE TRANSACTIONS")
print(data.head())

# 3. Display dataset dimensions
print("\n DATASET SHAPE")
print(data.shape)

# 4. Display column names
print("\n COLUMN NAMES")
print(data.columns.tolist())

# 5. Display dataset information
print("\n DATASET INFORMATION")
data.info()

# 6. Display statistical summary
print("\n STATISTICAL SUMMARY")
print(data.describe())

# 7. Count legitimate and fraudulent transactions

print("\n FRAUD CLASS DISTRIBUTION")

class_counts = data["Class"].value_counts()

print(class_counts)

# 8. Calculate percentage distribution

print("\n FRAUD PERCENTAGE")

class_percentage = data["Class"].value_counts(normalize=True) * 100

print(class_percentage)

# 9. Display fraud and legitimate transaction counts

fraud_count = (data["Class"] == 1).sum()
legitimate_count = (data["Class"] == 0).sum()

print("\n LEGITIMATE TRANSACTIONS:", legitimate_count)
print(" FRAUDULENT TRANSACTIONS:", fraud_count)
