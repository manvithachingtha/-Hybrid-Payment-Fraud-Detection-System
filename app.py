
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, create_model

from src.card_predictor import predict_card_fraud
from src.crypto_predictor import (
    predict_crypto_account,
    FEATURE_NAMES
)

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="Hybrid Payment Fraud Detection System",
    description="Fraud detection API for debit cards and crypto wallets",
    version="1.0.0"
)

# Reject unexpected fields
STRICT_CONFIG = ConfigDict(extra="forbid")

# Debit card features
CARD_FEATURE_NAMES = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount"
]

# Create explicit card feature schema
CardFeatures = create_model(
    "CardFeatures",
    __config__=STRICT_CONFIG,
    **{
        name: (float, ...)
        for name in CARD_FEATURE_NAMES
    }
)

# Create explicit crypto feature schema
CryptoFeatures = create_model(
    "CryptoFeatures",
    __config__=STRICT_CONFIG,
    **{
        name: (float, ...)
        for name in FEATURE_NAMES
    }
)

# Request models
class CardTransactionRequest(BaseModel):
    model_config = STRICT_CONFIG
    transaction: CardFeatures


class CryptoTransactionRequest(BaseModel):
    model_config = STRICT_CONFIG
    transaction: CryptoFeatures


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Hybrid Payment Fraud Detection API is running",
        "engines": [
            "Debit Card Fraud Engine",
            "Crypto Wallet Fraud Engine"
        ],
        "endpoints": [
            "/predict/card",
            "/predict/crypto"
        ]
    }


# Common prediction handler
def run_prediction(predictor, transaction):
    try:
        return predictor(transaction.model_dump())

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Internal prediction error. Check server logs."
        )


# Debit card prediction
@app.post("/predict/card")
def predict_card(request: CardTransactionRequest):
    return run_prediction(
        predict_card_fraud,
        request.transaction
    )


# Crypto wallet prediction
@app.post("/predict/crypto")
def predict_crypto(request: CryptoTransactionRequest):
    return run_prediction(
        predict_crypto_account,
        request.transaction
    )
