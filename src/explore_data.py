import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt

# 1. Load the dataset
file_path = "data/raw/card_fraud/creditcard.csv"
data = pd.read_csv(file_path)

# 2. Display first five transactions
print("\nFIRST FIVE TRANSACTIONS")
print(data.head())

# 3. Dataset shape
print("\nDATASET SHAPE")
print(data.shape)

# 4. Column names
print("\nCOLUMN NAMES")
print(data.columns.tolist())

# 5. Dataset information
print("\nDATASET INFORMATION")
data.info()

# 6. Statistical summary
print("\nSTATISTICAL SUMMARY")
print(data.describe())

# 7. Count legitimate and fraudulent transactions
print("\nFRAUD CLASS DISTRIBUTION")
class_counts = data["Class"].value_counts()
print(class_counts)

# 8. Calculate percentage distribution
print("\nFRAUD PERCENTAGE")
class_percentage = data["Class"].value_counts(normalize=True) * 100
print(class_percentage)

# 9. Display transaction counts
fraud_count = (data["Class"] == 1).sum()
legitimate_count = (data["Class"] == 0).sum()

print("\nLEGITIMATE TRANSACTIONS:", legitimate_count)
print("FRAUDULENT TRANSACTIONS:", fraud_count)

## Visualize transaction distribution

class_counts = data["Class"].value_counts().sort_index()

plt.figure(figsize=(8, 5))

plt.bar(
    ["Legitimate", "Fraudulent"],
    class_counts.values,
    color=["green", "red"]
)

plt.title("Legitimate vs Fraudulent Transactions")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")

# Apply logarithmic scale
plt.yscale("log")

plt.tight_layout()
plt.show()

# 11. Separate features and target

X = data.drop("Class", axis=1)
y = data["Class"]

print("\nFEATURES SHAPE:")
print(X.shape)

print("\nTARGET SHAPE:")
print(y.shape)

print("\nFEATURE COLUMNS:")
print(X.columns.tolist())

# 12. Split data into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAINING FEATURES:", X_train.shape)
print("TESTING FEATURES:", X_test.shape)

print("TRAINING TARGET:", y_train.shape)
print("TESTING TARGET:", y_test.shape)

# 13. Feature Scaling

scaler = StandardScaler()

# Fit on training data and transform it
X_train_scaled = scaler.fit_transform(X_train)

# Transform testing data using the same scaler
X_test_scaled = scaler.transform(X_test)

print("\nSCALED TRAINING DATA:", X_train_scaled.shape)
print("SCALED TESTING DATA:", X_test_scaled.shape)

print("\nFIRST 5 SCALED VALUES:")
print(X_train_scaled[:5])

# 14. Train Logistic Regression Model

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

# Train the model
model.fit(X_train_scaled, y_train)

print("\nMODEL TRAINING COMPLETED!")
# 15. Make Predictions on Test Data

y_pred = model.predict(X_test_scaled)

print("\nPREDICTIONS COMPLETED!")
print("Total predictions:", len(y_pred))
# 16. Model Evaluation

print("\nCONFUSION MATRIX")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred, digits=4))
# Save Logistic Regression results

lr_cm = confusion_matrix(y_test, y_pred)

print("\nLOGISTIC REGRESSION BASELINE SAVED")

# 17. Train Random Forest Model

rf_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train the Random Forest
rf_model.fit(X_train_scaled, y_train)

print("\nRANDOM FOREST TRAINING COMPLETED!")
# 18. Make Random Forest Predictions

rf_pred = rf_model.predict(X_test_scaled)

print("\nRANDOM FOREST PREDICTIONS COMPLETED!")
print("Total predictions:", len(rf_pred))


# 19. Evaluate Random Forest

print("\nRANDOM FOREST CONFUSION MATRIX")

rf_cm = confusion_matrix(y_test, rf_pred)
print(rf_cm)


print("\nRANDOM FOREST CLASSIFICATION REPORT")

print(classification_report(y_test, rf_pred, digits=4))

# 20. Handle Class Imbalance Using SMOTE

print("\nBEFORE SMOTE")
print(y_train.value_counts())

# Create SMOTE object
smote = SMOTE(random_state=42)

# Apply SMOTE only to training data
X_train_smote, y_train_smote = smote.fit_resample(
    X_train_scaled,
    y_train
)

print("\nAFTER SMOTE")
print(y_train_smote.value_counts())

print("\nSMOTE COMPLETED!")

print("Original training shape:", X_train_scaled.shape)
print("SMOTE training shape:", X_train_smote.shape)

# 21. Train Random Forest with SMOTE Data

rf_smote_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_smote_model.fit(
    X_train_smote,
    y_train_smote
)

print("\nSMOTE RANDOM FOREST TRAINING COMPLETED!")

# 22. Predict Using SMOTE Random Forest

rf_smote_pred = rf_smote_model.predict(X_test_scaled)

print("\nSMOTE RANDOM FOREST PREDICTIONS COMPLETED!")


# 23. Evaluate SMOTE Random Forest

print("\nSMOTE RANDOM FOREST CONFUSION MATRIX")

rf_smote_cm = confusion_matrix(y_test, rf_smote_pred)
print(rf_smote_cm)


print("\nSMOTE RANDOM FOREST CLASSIFICATION REPORT")

print(classification_report(
    y_test,
    rf_smote_pred,
    digits=4
))
# 24. Precision-Recall Curve Comparison

# Get fraud probabilities from all three models

lr_probs = model.predict_proba(X_test_scaled)[:, 1]

rf_probs = rf_model.predict_proba(X_test_scaled)[:, 1]

smote_probs = rf_smote_model.predict_proba(X_test_scaled)[:, 1]


# Calculate precision and recall

lr_precision, lr_recall, _ = precision_recall_curve(y_test, lr_probs)

rf_precision, rf_recall, _ = precision_recall_curve(y_test, rf_probs)

smote_precision, smote_recall, _ = precision_recall_curve(y_test, smote_probs)


# Calculate Average Precision

lr_ap = average_precision_score(y_test, lr_probs)

rf_ap = average_precision_score(y_test, rf_probs)

smote_ap = average_precision_score(y_test, smote_probs)


print("\nAVERAGE PRECISION SCORES")

print("Logistic Regression:", round(lr_ap, 4))
print("Random Forest:", round(rf_ap, 4))
print("SMOTE Random Forest:", round(smote_ap, 4))


# Plot the Precision-Recall Curve

plt.figure(figsize=(10, 7))

plt.plot(lr_recall, lr_precision, label=f"Logistic Regression (AP={lr_ap:.4f})")

plt.plot(rf_recall, rf_precision, label=f"Random Forest (AP={rf_ap:.4f})")

plt.plot(smote_recall, smote_precision, label=f"SMOTE Random Forest (AP={smote_ap:.4f})")

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title("Precision-Recall Curve Comparison")

plt.legend()
plt.grid()

plt.savefig("precision_recall_comparison.png", dpi=300)

plt.show()
# 25. All-Zero Prediction Baseline

# Predict every transaction as legitimate
baseline_pred = [0] * len(y_test)

print("\nALL-ZERO BASELINE RESULTS")

# Calculate accuracy
baseline_accuracy = (y_test == 0).mean()

print("Baseline Accuracy:", round(baseline_accuracy * 100, 4), "%")

# Confusion Matrix
print("\nBASELINE CONFUSION MATRIX")

baseline_cm = confusion_matrix(y_test, baseline_pred)
print(baseline_cm)

# Classification Report
print("\nBASELINE CLASSIFICATION REPORT")

print(classification_report(
    y_test,
    baseline_pred,
    digits=4,
    zero_division=0
))