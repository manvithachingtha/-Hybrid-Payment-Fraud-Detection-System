# Hybrid Payment Fraud Detection System

A machine learning-based fraud detection system that identifies potentially fraudulent transactions across two payment domains: **debit card transactions and cryptocurrency wallets**.

The project integrates two independent machine learning engines into a single REST API using FastAPI. Each engine processes its respective input features and returns a fraud prediction with an associated probability.

## Project Overview

The system consists of two fraud detection modules:

1. **Debit Card Fraud Detection:** Uses a Random Forest classifier with SMOTE to address class imbalance.
2. **Crypto Wallet Fraud Detection:** Uses a clean-data Random Forest classifier trained after investigating and filtering records with incomplete ERC20 transaction information.

Both models are integrated into a unified FastAPI application with separate prediction endpoints.

## System Architecture

```text
                 Client Request
                       |
                       v
                FastAPI Application
                       |
              Request Validation
                       |
             +---------+---------+
             |                   |
             v                   v
       Debit Card API       Crypto Wallet API
       /predict/card        /predict/crypto
             |                   |
             v                   v
       Card Predictor       Crypto Predictor
             |                   |
             v                   v
       Random Forest        Clean-Data
          + SMOTE           Random Forest
             |                   |
             v                   v
       Fraud Prediction    Fraud Prediction
             |                   |
             +---------+---------+
                       |
                       v
                JSON Response
```

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Imbalanced Learning | Imbalanced-learn, SMOTE |
| Data Processing Utilities | SciPy |
| Model Serialization | Joblib |
| Visualization | Matplotlib |
| API Development | FastAPI |
| Request Validation | Pydantic |
| API Server | Uvicorn |

## Datasets

### 1. Debit Card Fraud Dataset

- Dataset: European Credit Card Fraud Detection
- Records: 284,807
- Features: 30
- Target column: `Class`
- Fraud records: 492
- Legitimate records: 284,315

The dataset contains anonymized transaction features, including `Time`, `Amount`, and PCA-transformed features (`V1` to `V28`).

### 2. Cryptocurrency Fraud Dataset

- Dataset: Ethereum Fraud Detection
- Records: 9,841
- Original columns: 51
- Target column: `FLAG`
- Identifier columns removed: `Unnamed: 0`, `Index`, and `Address`
- Final numerical feature set: 45 features

The crypto dataset was investigated for duplicate records, identifier-related patterns, missing ERC20 transaction features, and categorical token information.

## Machine Learning Methodology

### Debit Card Fraud Detection

**Algorithm:** Random Forest Classifier

The debit card dataset contains a highly imbalanced target distribution. SMOTE (Synthetic Minority Over-sampling Technique) was applied to the training data to improve minority-class representation.

Preprocessing and training:

1. Separate features and target.
2. Perform stratified 80:20 train-test split.
3. Apply StandardScaler.
4. Apply SMOTE to the training data.
5. Train a Random Forest classifier.
6. Evaluate using fraud-focused classification metrics.

**Model configuration:**
- Algorithm: Random Forest
- Number of estimators: 100
- Random state: 42
- SMOTE applied within the training pipeline

**Held-out test results:**

| Metric | Score |
|---|---:|
| Precision | 0.8710 |
| Recall | 0.8265 |
| F1-score | 0.8482 |
| Average Precision | 0.8723 |

### Crypto Wallet Fraud Detection

**Final Algorithm:** Clean-Data Random Forest Classifier

The crypto dataset required additional investigation because several ERC20 numerical features contained missing values.

The analysis identified records with all numerical ERC20 features missing. These records were investigated separately before developing a clean-data model.

Preprocessing and training:

1. Remove identifier columns.
2. Separate numerical features and target.
3. Investigate missing ERC20 transaction information.
4. Recreate the stratified train-test split.
5. Exclude records with incomplete ERC20 numerical features for the clean-data experiment.
6. Apply median imputation.
7. Apply StandardScaler.
8. Train a Random Forest classifier with class weighting.
9. Evaluate model performance and compare it against the original Random Forest.

**Final model configuration:**
- Algorithm: Random Forest
- Number of estimators: 200
- Class weighting: Balanced
- Random state: 42
- Preprocessing: Median imputation and StandardScaler
- SMOTE: Not used in the final clean-data model

### Additional Model Experiments

The crypto development process also included comparisons involving:

- Logistic Regression
- Random Forest
- Random Forest + SMOTE
- Original Random Forest vs. clean-data Random Forest

These were experimental models. The final FastAPI crypto predictor loads the clean-data Random Forest and its corresponding preprocessing pipeline.

## Data Analysis and Robustness Experiments

The project includes additional investigations beyond model training:

- Dataset structure and statistical analysis
- Duplicate record detection
- Identifier-column investigation
- Numerical and categorical feature analysis
- ERC20 missing-value pattern investigation
- Fraud distribution among wallets with missing ERC20 data
- Token category and missing-category analysis
- Random Forest feature importance
- Permutation feature importance
- Five-fold Stratified Group K-Fold validation
- Model comparison using classification metrics
- Performance analysis across complete and incomplete ERC20 records

These experiments helped investigate potential data-quality issues and assess model reliability.

## Model Evaluation

The models were evaluated using:

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Reliability of fraud predictions |
| Recall | Ability to identify actual fraud cases |
| F1-score | Balance between precision and recall |
| Average Precision | Precision-recall performance |
| Confusion Matrix | Breakdown of classification outcomes |

Average Precision is particularly useful for evaluating fraud detection because fraud datasets are often highly imbalanced.

## FastAPI Integration

Both machine learning models are integrated into one FastAPI application.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API status and available engines |
| POST | `/predict/card` | Debit card fraud prediction |
| POST | `/predict/crypto` | Crypto wallet fraud prediction |

### API Features

- Separate prediction endpoints for debit cards and crypto wallets.
- Pydantic request validation.
- Explicit feature schemas generated using `create_model`.
- Strict validation that rejects unexpected fields.
- Input validation for required transaction features.
- Centralized prediction handling.
- Logging for internal prediction errors.
- Structured JSON responses.

### Example Response: Debit Card

```json
{
  "engine": "debit_card_fraud",
  "predicted_label": 0,
  "fraud_probability": 0.01,
  "prediction": "Legitimate"
}
```

### Example Response: Crypto Wallet

```json
{
  "engine": "crypto_wallet_fraud",
  "predicted_label": "legitimate",
  "fraud_probability": 0.110087,
  "prediction": 0
}
```

*These are illustrative API response examples, not guaranteed predictions for real transactions.*

## Running the Project Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Credit-Card-Fraud-Detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the FastAPI server

```bash
python -m uvicorn app:app --reload
```

### 6. Open the API documentation

Visit:

```text
http://127.0.0.1:8000/docs
```

Use the interactive Swagger documentation to test both prediction endpoints.

## Model Artifacts

The trained models are saved using Joblib.

**Debit Card:**

```text
models/card_fraud/
    random_forest_smote_pipeline.joblib
```

**Crypto Wallet:**

```text
models/crypto/
    random_forest_clean_data.joblib
    crypto_clean_preprocessor.joblib
```

The crypto model and its preprocessing pipeline must be used together during prediction.

## Project Structure

```text
Credit-Card-Fraud-Detection/
│
├── app.py
│
├── src/
│   ├── card_predictor.py
│   └── crypto_predictor.py
│
├── models/
│   ├── card_fraud/
│   │   └── random_forest_smote_pipeline.joblib
│   │
│   └── crypto/
│       ├── random_forest_clean_data.joblib
│       └── crypto_clean_preprocessor.joblib
│
├── data/
│   ├── raw/
│   │   ├── card_fraud/
│   │   └── crypto_fraud/
│   │
│   └── processed/
│
├── results/
│   ├── card_fraud/
│   └── crypto/
│
├── requirements.txt
├── .gitignore
└── README.md
```

*The structure above describes the intended repository organization. Adjust it to match the actual files included in your GitHub repository.*

## Limitations and Future Improvements

- The models were developed using publicly available datasets and have not been validated on live payment-provider transaction streams.
- Dataset-specific patterns and missing-value relationships may affect crypto model generalization.
- The API is a local prototype and is not production-hardened.
- Authentication, authorization, HTTPS, rate limiting, monitoring, and deployment security need to be implemented before production use.
- Further validation on independent and real-world transaction data is required.

Potential future improvements:

- Real-time transaction ingestion.
- Model monitoring and drift detection.
- Threshold optimization for fraud detection.
- Improved generalization using independent datasets.
- API authentication and secure deployment.
- Explainable AI for transaction-level predictions.

## Disclaimer

This project is developed for educational and portfolio purposes. Predictions are based on models trained on public datasets and should not be treated as verified financial fraud decisions.

---

**Developed by Manvitha Chintha**

B.Tech, Information Technology  
National Institute of Technology Srinagar
