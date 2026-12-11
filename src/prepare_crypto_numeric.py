
# 1. Import libraries

import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# 2. Load dataset

DATA_PATH = Path("data/raw/crypto_fraud/transaction_dataset.csv")
data = pd.read_csv(DATA_PATH)

print("NUMERICAL CRYPTO FRAUD BASELINE")
print("=" * 50)

# 3. Remove identifier columns

data = data.drop(
    columns=["Unnamed: 0", "Index", "Address"],
    errors="ignore"
)

# 4. Separate features and target

X = data.drop(columns=["FLAG"])
y = data["FLAG"]

# 5. Keep numerical features only

X = X.select_dtypes(include=["number"])

print("\nOriginal numerical feature shape:", X.shape)

# 6. Split into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# 7. Create numerical preprocessing pipeline
# No missingness indicators in this baseline

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median", add_indicator=False)),
    ("scaler", StandardScaler())
])

# 8. Fit on training data and transform both sets

X_train_processed = numeric_pipeline.fit_transform(X_train)
X_test_processed = numeric_pipeline.transform(X_test)

# 9. Display results

print("\nPROCESSED NUMERICAL DATA")
print("-" * 40)

print("Training processed shape:", X_train_processed.shape)
print("Testing processed shape:", X_test_processed.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

# 10. Save processed data separately

OUTPUT_DIR = Path("data/processed/crypto_numeric_no_indicators")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

pd.DataFrame(X_train_processed).to_csv(
    OUTPUT_DIR / "X_train_numeric.csv",
    index=False
)

pd.DataFrame(X_test_processed).to_csv(
    OUTPUT_DIR / "X_test_numeric.csv",
    index=False
)

y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)

print("\nNUMERICAL DATA SAVED SUCCESSFULLY")
print("Output folder:", OUTPUT_DIR)
