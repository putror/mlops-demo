import mlflow.pyfunc
from fastapi import FastAPI
import pandas as pd
import os

app = FastAPI()

# By default use a placeholder. Edit this after training.
# Option A (use a specific run's model):
# MODEL_URI = "runs:/<RUN_ID>/model"
# Option B (use a registered model): "models:/mlops-demo/1"
MODEL_URI = "runs:/969209f8988946519db5d3415c24242b/model"

model = None

@app.on_event("startup")
def load_model():
    global model
    if "REPLACE_WITH_RUN_ID" in MODEL_URI:
        print("Please set MODEL_URI in src/api.py to point to a trained model (runs:/<RUN_ID>/model).")
        return
    model = mlflow.pyfunc.load_model(MODEL_URI)
    print("Model loaded from", MODEL_URI)

@app.post("/predict")
def predict(payload: dict):
    if model is None:
        return {"error": "Model not loaded. Set MODEL_URI to a valid runs:/<RUN_ID>/model or models:/<name>/<version>."}
    # Expect payload with keys matching feature names
    df = pd.DataFrame([payload])
    preds = model.predict(df)
    return {"prediction": int(preds[0])}
