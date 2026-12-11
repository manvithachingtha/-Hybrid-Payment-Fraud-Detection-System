
# 1. Import libraries

import pandas as pd
import numpy as np
from pathlib import Path

# 2. Load dataset

DATA_PATH = Path("data/raw/crypto_fraud/transaction_dataset.csv")
data = pd.read_csv(DATA_PATH)

print("CRYPTO FRAUD FEATURE ANALYSIS")
print("=" * 55)

# 3. Separate numerical features

numeric_data = data.select_dtypes(include=["number"]).drop(
    columns=["Unnamed: 0", "Index", "FLAG"],
    errors="ignore"
)

target = data["FLAG"]

# 4. Calculate correlation with fraud label

correlations = numeric_data.corrwith(target)

correlation_results = pd.DataFrame({
    "Feature": correlations.index,
    "Correlation": correlations.values
})

correlation_results["Absolute Correlation"] = (
    correlation_results["Correlation"].abs()
)

correlation_results = correlation_results.sort_values(
    by="Absolute Correlation",
    ascending=False
)

print("\nTOP 15 NUMERICAL FEATURES RELATED TO FRAUD")
print("-" * 55)

print(correlation_results.head(15).to_string(index=False))

# 5. Check missing-value percentages

missing_percentage = (
    numeric_data.isnull().mean() * 100
).sort_values(ascending=False)

print("\nNUMERICAL FEATURES WITH MISSING VALUES")
print("-" * 55)

print(missing_percentage[missing_percentage > 0].to_string())

# 6. Compare average feature values by fraud label

print("\nAVERAGE NUMERICAL FEATURE VALUES BY CLASS")
print("-" * 55)

class_means = numeric_data.groupby(target).mean().T

class_means.columns = ["Legitimate (0)", "Fraud (1)"]

print(class_means.head(15).to_string())

# 7. Save analysis results

OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

correlation_results.to_csv(
    OUTPUT_DIR / "crypto_feature_correlations.csv",
    index=False
)

missing_percentage.to_csv(
    OUTPUT_DIR / "crypto_missing_percentage.csv"
)

print("\nANALYSIS RESULTS SAVED")
print("Results folder:", OUTPUT_DIR)

print("\nFEATURE ANALYSIS COMPLETE")
