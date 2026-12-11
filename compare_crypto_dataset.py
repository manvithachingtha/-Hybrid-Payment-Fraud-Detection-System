import pandas as pd
from pathlib import Path

original_path = Path(r"C:\Users\Hp\Downloads\archive (4)\transaction_dataset.csv")
project_path = Path(r"data/raw/crypto_fraud/transaction_dataset.csv")

original = pd.read_csv(original_path)
project = pd.read_csv(project_path)

def audit(name, df):
    print(f"\n--- {name} ---")
    print("Shape:", df.shape)
    print("Fraud distribution:")
    print(df["FLAG"].value_counts().sort_index())
    print("First 5 labels:", df["FLAG"].head().tolist())
    print("Last 5 labels:", df["FLAG"].tail().tolist())
    print("Label transitions:", (df["FLAG"].diff().fillna(0) != 0).sum())

    if "Unnamed: 0" in df.columns:
        print("Unnamed: 0 sequential:",
              df["Unnamed: 0"].reset_index(drop=True).equals(
                  pd.Series(range(len(df)), name="Unnamed: 0")
              ))

audit("ORIGINAL KAGGLE FILE", original)
audit("PROJECT FILE", project)

print("\n--- COMPARISON ---")
print("Same shape:", original.shape == project.shape)
print("Same columns:", original.columns.tolist() == project.columns.tolist())
print("Exactly identical:", original.equals(project))
