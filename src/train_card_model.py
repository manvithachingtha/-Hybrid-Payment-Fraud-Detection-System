
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.pipeline import Pipeline as SklearnPipeline
from imblearn.pipeline import Pipeline as ImbPipeline

# 1. Load dataset
data = pd.read_csv("data/raw/card_fraud/creditcard.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

# 2. Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Create training pipeline
pipeline = ImbPipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# 4. Train
print("Training debit-card fraud model...")
pipeline.fit(X_train, y_train)

# 5. Evaluate
from sklearn.metrics import classification_report, average_precision_score

predictions = pipeline.predict(X_test)
probabilities = pipeline.predict_proba(X_test)[:, 1]

print("\nDEBIT CARD MODEL RESULTS")
print(classification_report(y_test, predictions, digits=4))
print("Average Precision:", average_precision_score(y_test, probabilities))

# 6. Save model
os.makedirs("models/card_fraud", exist_ok=True)

joblib.dump(
    pipeline,
    "models/card_fraud/random_forest_smote_pipeline.joblib"
)

print("\nModel saved successfully!")
