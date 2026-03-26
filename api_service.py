"""
REST API Service
================
Provides a FastAPI endpoint for the Multimodal Deep Learning Predictor.
Endpoint: POST /predict accepts {"protein_id": "P...", "mutation": "R273H"}
Outputs JSON with prediction probability and classification.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import os

# Import the core prediction logic from our inference system
# To avoid running CLI sys.argv logic, we import the predict function natively.
try:
    from inference_system import predict as run_prediction
except ImportError:
    pass

app = FastAPI(
    title="Mutation Impact Predictor API",
    description="Multimodal deep learning API combining ESM2, AlphaFold GNNs, and Physicochemical properties.",
    version="1.0.0"
)

# Request Schema
class MutationRequest(BaseModel):
    protein_id: str
    mutation: str  # e.g., 'R273H'

# Response Schema
class PredictionResponse(BaseModel):
    protein_id: str
    mutation: str
    probability: float
    classification: str

@app.get("/")
def read_root():
    return {"status": "Active", "service": "Multimodal Mutation Predictor Server"}

@app.post("/predict", response_model=PredictionResponse)
def predict_mutation(request: MutationRequest):
    try:
        # Re-use our robust inference logic
        prob = run_prediction(request.protein_id, request.mutation)
        
        classification = "Pathogenic" if prob > 0.50 else "Benign"
        
        return PredictionResponse(
            protein_id=request.protein_id,
            mutation=request.mutation,
            probability=prob,
            classification=classification
        )
    except ValueError as e:
        # E.g. sequence bounds mismatch
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        # GNN/PDB load failure, etc.
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

# To run locally: uvicorn api_service:app --reload
