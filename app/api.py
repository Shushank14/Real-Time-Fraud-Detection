from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict

from app.predictor import predict_transaction

app = FastAPI(
    title="Real-Time Fraud Detection API",
    description="Machine Learning API for detecting fraudulent transactions.",
    version="1.0.0"
)


class TransactionRequest(BaseModel):
    features: Dict[str, float]


@app.get("/")
def home():
    return {"message": "Fraud Detection API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(request: TransactionRequest):
    try:
        return predict_transaction(request.features)
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error))