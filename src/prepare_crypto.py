
# 1. Import required libraries

import pandas as pd
import numpy as np
from pathlib import Path

# 2. Define dataset path

DATA_PATH = Path("data/raw/crypto_fraud/transaction_dataset.csv")

# 3. Load original dataset

data = pd.read_csv(DATA_PATH)

# 4. Display basic information

print("CRYPTO FRAUD PREPROCESSING")
print("-" * 40)

print("Original dataset shape:", data.shape)

print("\nFirst five rows:")
print(data.head())

print("\nTarget distribution:")
print(data["FLAG"].value_counts())


# 5. Remove identifier columns

identifier_columns = [
    "Unnamed: 0",
    "Index",
    "Address"
]

data = data.drop(columns=identifier_columns)

print("\nAFTER REMOVING IDENTIFIERS")
print("-" * 40)

print("New dataset shape:", data.shape)

print("\nRemaining columns:")
print(data.columns.tolist())


# 6. Separate input features and target

X = data.drop(columns=["FLAG"])
y = data["FLAG"]

print("\nFEATURE AND TARGET SEPARATION")
print("-" * 40)

print("Features shape:", X.shape)
print("Target shape:", y.shape)

print("\nTarget distribution:")
print(y.value_counts())


# 7. Identify numerical and categorical features

numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()

categorical_columns = X.select_dtypes(include=["object", "str"]).columns.tolist()

print("\nFEATURE TYPE IDENTIFICATION")
print("-" * 40)

print("Number of numerical features:", len(numeric_columns))
print("Number of categorical features:", len(categorical_columns))

print("\nNumerical features:")
print(numeric_columns)

print("\nCategorical features:")
print(categorical_columns)


# 8. Clean categorical features

print("\nCATEGORICAL DATA CLEANING")
print("-" * 40)

for col in categorical_columns:

    # Convert values to strings and remove extra spaces
    X[col] = X[col].astype(str).str.strip()

    # Convert empty and missing-value strings to NumPy NaN
    X[col] = X[col].replace(["", "nan", "<NA>"], np.nan)

    print(f"\nColumn: {col}")
    print("Missing values:", X[col].isna().sum())
    print("Unique categories:", X[col].nunique())
    print("Top 5 categories:")
    print(X[col].value_counts().head())


# 9. Split data into training and testing sets

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAIN-TEST SPLIT")
print("-" * 40)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())


# 10. Import preprocessing tools

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# 11. Numerical preprocessing

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# 12. Categorical preprocessing

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# 13. Combine both pipelines

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ]
)

print("\nPREPROCESSING PIPELINE CREATED")
print("-" * 40)

print(preprocessor)


# 14. Fit preprocessing pipeline on training data

X_train_processed = preprocessor.fit_transform(X_train)


# 15. Transform testing data

X_test_processed = preprocessor.transform(X_test)


# 16. Display processed data information

print("\nPROCESSED DATA INFORMATION")
print("-" * 40)

print("Original training shape:", X_train.shape)
print("Processed training shape:", X_train_processed.shape)

print("\nOriginal testing shape:", X_test.shape)
print("Processed testing shape:", X_test_processed.shape)


# 17. Check missing values in processed data

from scipy import sparse

if sparse.issparse(X_train_processed):
    train_missing = np.isnan(X_train_processed.data).sum()
else:
    train_missing = np.isnan(X_train_processed).sum()

if sparse.issparse(X_test_processed):
    test_missing = np.isnan(X_test_processed.data).sum()
else:
    test_missing = np.isnan(X_test_processed).sum()

print("\nMISSING VALUE CHECK")
print("-" * 40)

print("Training missing values:", train_missing)
print("Testing missing values:", test_missing)
# 18. Save processed datasets

from scipy import sparse

OUTPUT_DIR = Path("data/processed/crypto_fraud")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sparse.save_npz(
    OUTPUT_DIR / "X_train.npz",
    X_train_processed
)

sparse.save_npz(
    OUTPUT_DIR / "X_test.npz",
    X_test_processed
)

y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)

print("\nPROCESSED DATA SAVED SUCCESSFULLY")
print("-" * 40)
print("Files saved in:", OUTPUT_DIR)
