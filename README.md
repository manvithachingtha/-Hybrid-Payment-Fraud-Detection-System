# Hybrid Payment Fraud Detection System

An end-to-end machine learning application for detecting potentially fraudulent debit card transactions and cryptocurrency wallet activity using two independent fraud detection engines integrated through a unified FastAPI application.

## Project Overview

The Hybrid Payment Fraud Detection System combines two machine learning models into a single API:

1. **Debit Card Fraud Detection:** Uses Random Forest with SMOTE to address class imbalance.
2. **Cryptocurrency Wallet Fraud Detection:** Uses a Random Forest model trained on cleaned Ethereum transaction data.

The system predicts whether a transaction or wallet is potentially fraudulent, calculates its fraud probability, and assigns one of three risk decisions:

- **Approve:** Low estimated fraud risk.
- **Review:** Medium estimated fraud risk requiring further investigation.
- **Block:** High estimated fraud risk.

## System Architecture

```text
             User / Client
                   |
                   v
             FastAPI Application
                   |
             Input Validation
                   |
             Request Routing
                   |
          +--------+--------+
          |                 |
          v                 v
    Debit Card Engine   Crypto Wallet Engine
          |                 |
    Random Forest       Random Forest
      + SMOTE          + Preprocessing
          |                 |
          +--------+--------+
                   |
                   v
            Fraud Probability
                   |
                   v
           Risk Decision Engine
                   |
          +--------+--------+
          |        |        |
          v        v        v
       Approve   Review   Block
                   |
                   v
             JSON Response
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Class Imbalance Handling | Imbalanced-learn, SMOTE |
| Data Processing | Pandas, NumPy |
| Model Persistence | Joblib |
| API Development | FastAPI |
| API Validation | Pydantic |
| API Server | Uvicorn |
| Deployment | Render |
| Version Control | Git, GitHub |

## 1. Debit Card Fraud Detection

**Dataset:** Credit Card Fraud Detection

Dataset characteristics:

- Total transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Features: 30 input features

### Data Processing and Model Training

The dataset contains a highly imbalanced class distribution. Fraudulent transactions represent only a small fraction of the total records.

The training pipeline includes:

1. Train-test splitting using stratification.
2. Feature scaling using StandardScaler.
3. SMOTE applied to training data to address class imbalance.
4. Random Forest classifier training.
5. Model evaluation using fraud-focused metrics.

### Model Performance

Original holdout evaluation:

| Metric | Score |
|---|---:|
| Precision | 87.10% |
| Recall | 82.65% |
| F1-score | 84.82% |
| Average Precision | 87.23% |

**Saved model:**

`models/card_fraud/random_forest_smote_pipeline.joblib`

## 2. Cryptocurrency Wallet Fraud Detection

**Dataset:** Ethereum Transaction Dataset

Original dataset characteristics:

- Total records: 9,841
- Original columns: 51
- Target variable: FLAG

### Data Preprocessing

The preprocessing workflow includes:

1. Removing unnecessary columns such as `Unnamed: 0`, `Index`, and `Address`.
2. Selecting 45 numerical features.
3. Identifying records with incomplete ERC20 feature information.
4. Training the clean-data model using records with complete ERC20 features.
5. Applying median imputation and StandardScaler through a saved preprocessing pipeline.
6. Training a Random Forest classifier.

An important dataset observation was that 829 records with all ERC20 numerical features missing were labelled fraudulent. The clean-data experiment excluded these records to avoid allowing that missingness pattern to dominate the model's learned patterns.

### Model Performance

Original clean-data evaluation:

| Metric | Score |
|---|---:|
| Accuracy | 98.07% |
| Precision | 97.30% |
| Recall | 90.00% |
| F1-score | 93.51% |
| Average Precision | 98.16% |

**Saved artifacts:**

- `models/crypto/random_forest_clean_data.joblib`
- `models/crypto/crypto_clean_preprocessor.joblib`

## 3. Three-Way Risk Decision System

The system extends traditional binary fraud classification with a probability-based risk decision mechanism.

Instead of returning only a fraudulent or legitimate prediction, the application assigns an operational risk category.

### Risk Decision Thresholds

| Risk Decision | Debit Card | Crypto Wallet |
|---|---:|---:|
| Approve | Below 0.01 | Below 0.05 |
| Review | 0.01 to below 0.80 | 0.05 to below 0.90 |
| Block | 0.80 or above | 0.90 or above |

The thresholds were selected separately for each model using validation data.

### Threshold Evaluation Methodology

The evaluation workflow used:

- 60% training data.
- 20% validation data.
- 20% final test data.

Separate evaluation-only models were trained for threshold selection and testing.

Threshold combinations were explored using validation probabilities. The selected thresholds were then evaluated on the untouched final test probabilities.

The evaluation scripts do not overwrite the production model artifacts.

### Final Test Results

**Debit Card**

| Metric | Result |
|---|---:|
| Total test transactions | 56,962 |
| Approved | 49,077 |
| Reviewed | 7,814 |
| Blocked | 71 |
| Fraud blocked | 68 |
| Fraud reviewed | 26 |
| Fraud approved | 4 |
| Legitimate blocked | 3 |
| Fraud captured rate | 95.92% |
| Fraud escape rate | 4.08% |

**Crypto Wallet**

| Metric | Result |
|---|---:|
| Total clean test records | 1,813 |
| Approved | 1,245 |
| Reviewed | 378 |
| Blocked | 190 |
| Fraud blocked | 190 |
| Fraud reviewed | 90 |
| Fraud approved | 0 |
| Legitimate blocked | 0 |
| Fraud captured rate | 100% |
| Fraud escape rate | 0% |

**Important evaluation note:** These threshold results come from separate evaluation-only models trained on the designated training subsets. They are not direct measurements of the deployed model artifacts. The cryptocurrency test set contains only records with complete ERC20 features. The results should not be interpreted as guarantees of future fraud detection performance.

## 4. FastAPI Integration

Both machine learning engines are integrated into a single FastAPI application.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API health and information |
| POST | `/predict/card` | Debit card fraud prediction |
| POST | `/predict/crypto` | Crypto wallet fraud prediction |

### API Request Validation

The application uses Pydantic to validate incoming transaction data.

- Debit card endpoint expects 30 numerical features.
- Crypto endpoint expects 45 numerical features.
- Missing required fields are rejected.
- Unexpected fields are rejected.
- Non-numeric, missing, and infinite values are checked in the predictor modules.

### Example Response

```json
{
  "engine": "debit_card_fraud",
  "predicted_label": 0,
  "fraud_probability": 0.01,
  "prediction": "Legitimate",
  "risk_decision": "Review"
}
```

The response contains:

| Field | Description |
|---|---|
| engine | Identifies the prediction engine |
| predicted_label | Original model classification |
| fraud_probability | Estimated probability of fraud |
| prediction | Human-readable or numerical classification |
| risk_decision | Approve, Review, or Block |

The example is illustrative. Actual predictions depend on the supplied transaction features.

## 5. Project Structure

```text
Hybrid-Payment-Fraud-Detection-System/
│
├── app.py
├── requirements.txt
├── .python-version
├── README.md
│
├── src/
│   ├── card_predictor.py
│   ├── crypto_predictor.py
│   ├── analyze_risk_thresholds.py
│   ├── analyze_validation_thresholds.py
│   ├── evaluate_crypto_clean_model.py
│   ├── evaluate_final_thresholds.py
│   ├── evaluate_risk_thresholds.py
│   └── evaluate_three_way_decisions.py
│
├── models/
│   ├── card_fraud/
│   │   └── random_forest_smote_pipeline.joblib
│   │
│   └── crypto/
│       ├── random_forest_clean_data.joblib
│       └── crypto_clean_preprocessor.joblib
│
├── results/
│   └── risk_thresholds/
│       ├── card_validation_probabilities.csv
│       ├── card_final_test_probabilities.csv
│       ├── card_validation_threshold_analysis.csv
│       ├── crypto_validation_probabilities.csv
│       ├── crypto_final_test_probabilities.csv
│       └── ...
│
└── data/
    ├── raw/
    └── processed/
```

## 6. Installation and Local Execution

### Prerequisites

- Python 3.14.2
- Git
- pip

### Step 1: Clone the Repository

```bash
git clone https://github.com/manvithachingtha/-Hybrid-Payment-Fraud-Detection-System.git
```

### Step 2: Navigate to the Project

```bash
cd -Hybrid-Payment-Fraud-Detection-System
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Start the FastAPI Application

```bash
python -m uvicorn app:app --reload
```

### Step 6: Open Swagger Documentation

Visit:

http://127.0.0.1:8000/docs

Use Swagger UI to submit test requests to the debit card and crypto wallet endpoints.

**Dataset note:** The raw datasets are not included in the repository. The saved model artifacts are used for inference. The evaluation and training scripts require the corresponding datasets to be available locally.

## 7. Deployment

The application is hosted using Render.

**Application URL:**

https://hybrid-payment-fraud-detection-system-1.onrender.com

**Swagger API Documentation:**

https://hybrid-payment-fraud-detection-system-1.onrender.com/docs

Deployment configuration:

- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
- Source: GitHub repository
- Branch: `main`

Note: The latest three-way risk decision changes have been pushed to GitHub. The public deployment must complete its corresponding redeployment before those changes are available on the live API.

## 8. Future Improvements

- SHAP-based explainable AI for identifying important fraud prediction features.
- Time-based model validation.
- More extensive data leakage checks.
- Improved handling of incomplete cryptocurrency transaction data.
- Monitoring model performance and data drift.
- Further testing on representative real-world transaction samples.
- Improved API response documentation and automated tests.

## 9. Key Learning Outcomes

Through this project, I worked on:

- Building machine learning classification models.
- Handling highly imbalanced datasets using SMOTE.
- Feature preprocessing and data cleaning.
- Fraud-focused model evaluation.
- Probability-based threshold selection.
- Developing a three-way risk decision mechanism.
- Saving and loading trained machine learning artifacts.
- Integrating multiple models into a FastAPI application.
- Building and testing REST API endpoints.
- Version control using Git and GitHub.
- Deploying a machine learning API using Render.

## Author

**Manvitha Chintha**

B.Tech Information Technology

GitHub: https://github.com/manvithachingtha

---

*This project is an educational machine learning application. Its predictions and risk decisions should not be treated as guaranteed fraud determinations or used as the sole basis for real financial transactions.*
