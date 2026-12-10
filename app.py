# app.py
import os
import json
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

APP_TITLE = "5G NIDD Low-Resource AI API"
APP_VERSION = "0.1.0"
DESCRIPTION = "Serve ML/DL/AutoML models with 1-CPU friendly preprocessing.\n" \
              "Send **raw features**; the model pipelines handle impute/scale/encode."

# ---------------------------------------------------------------------
# Where to load models from
# ---------------------------------------------------------------------
MODEL_DIRS = [
    "artifacts2/ml",           # sklearn pipelines (LogReg.joblib, XGB.joblib, etc.)
    "artifacts2/automl",       # optional FLAML model
]
# Optional: pick a pipeline to introspect schemas from (first one found)
PREFERRED_SCHEMA_MODEL = ["LogReg.joblib", "XGB.joblib", "RF.joblib", "GBT.joblib", "LinearSVM.joblib"]

# ---------------------------------------------------------------------
# FastAPI
# ---------------------------------------------------------------------
app = FastAPI(title=APP_TITLE, version=APP_VERSION, description=DESCRIPTION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)

# ---------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------
class PredictRequest(BaseModel):
    model_name: str = Field(..., description="Which loaded model to use (see /models)")
    features: Dict[str, Any] = Field(..., description="Raw input features by original column name")

class PredictResponse(BaseModel):
    model_name: str
    label: int
    proba: Optional[float] = None
    detail: Dict[str, Any]

# ---------------------------------------------------------------------
# Model registry + schema helpers
# ---------------------------------------------------------------------
REGISTRY: Dict[str, Any] = {}
RAW_FEATURES: List[str] = []              # original input feature names
TRANSFORMED_FEATURES: List[str] = []      # post-encoding feature names
CATEGORICAL_CHOICES: Dict[str, List[str]] = {}  # discovered categories (if available)

def _find_column_transformer(pipeline) -> Optional[Any]:
    """Return the ColumnTransformer inside a sklearn Pipeline (if any)."""
    try:
        from sklearn.compose import ColumnTransformer
        for name, step in getattr(pipeline, "steps", []):
            if isinstance(step, ColumnTransformer):
                return step
            # common pattern: ("pre", ColumnTransformer(...))
            # or nested Pipeline
            if hasattr(step, "steps"):
                for _, nested in step.steps:
                    if isinstance(nested, ColumnTransformer):
                        return nested
    except Exception:
        pass
    return None

def _introspect_schema_from_pipeline(pipe) -> None:
    """Populate RAW_FEATURES, TRANSFORMED_FEATURES, and CATEGORICAL_CHOICES."""
    global RAW_FEATURES, TRANSFORMED_FEATURES, CATEGORICAL_CHOICES
    ct = _find_column_transformer(pipe)
    RAW_FEATURES = []
    TRANSFORMED_FEATURES = []
    CATEGORICAL_CHOICES = {}

    if ct is None:
        # No ColumnTransformer; try feature_names_in_
        RAW_FEATURES = list(getattr(pipe, "feature_names_in_", []))
        return

    # Original feature names
    if hasattr(ct, "feature_names_in_"):
        RAW_FEATURES = list(ct.feature_names_in_)
    else:
        # Fallback: concatenate columns from transformers spec
        RAW_FEATURES = []
        for _, trans, cols in ct.transformers_:
            if cols is not None and not isinstance(cols, str):
                RAW_FEATURES.extend([str(c) for c in cols])

    # Transformed feature names (after OHE, etc.)
    try:
        TRANSFORMED_FEATURES = list(ct.get_feature_names_out())
    except Exception:
        TRANSFORMED_FEATURES = []

    # Try to discover categorical choices from any OneHotEncoder in the CT
    try:
        from sklearn.preprocessing import OneHotEncoder
        for name, trans, cols in ct.transformers_:
            if hasattr(trans, "named_steps"):  # e.g., Pipeline(imp -> ohe)
                for st_name, st in trans.named_steps.items():
                    if isinstance(st, OneHotEncoder):
                        cats = st.categories_
                        col_names = cols if isinstance(cols, list) else list(cols)
                        for c_name, choices in zip(col_names, cats):
                            CATEGORICAL_CHOICES[str(c_name)] = [None if pd.isna(v) else str(v) for v in choices]
            elif hasattr(trans, "categories_"):  # raw OneHotEncoder
                cats = trans.categories_
                col_names = cols if isinstance(cols, list) else list(cols)
                for c_name, choices in zip(col_names, cats):
                    CATEGORICAL_CHOICES[str(c_name)] = [None if pd.isna(v) else str(v) for v in choices]
    except Exception:
        pass

def load_models() -> None:
    """Scan MODEL_DIRS and load .joblib models into REGISTRY."""
    REGISTRY.clear()
    for d in MODEL_DIRS:
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if fn.lower().endswith(".joblib"):
                path = os.path.join(d, fn)
                try:
                    model = joblib.load(path)
                    name = os.path.splitext(fn)[0]
                    REGISTRY[name] = model
                except Exception as e:
                    print(f"[WARN] Failed loading {path}: {e}")

    # Choose one pipeline to derive schemas
    pipe_for_schema = None
    for want in PREFERRED_SCHEMA_MODEL:
        key = os.path.splitext(want)[0]
        if key in REGISTRY:
            pipe_for_schema = REGISTRY[key]
            break
    # else, pick any pipeline-looking model
    if pipe_for_schema is None:
        for m in REGISTRY.values():
            if hasattr(m, "predict"):
                pipe_for_schema = m
                break

    if pipe_for_schema is not None:
        _introspect_schema_from_pipeline(pipe_for_schema)

# Load on import
load_models()

# ---------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "models": list(REGISTRY.keys()), "raw_features": len(RAW_FEATURES)}

@app.get("/models")
def list_models():
    return {
        "count": len(REGISTRY),
        "models": sorted(REGISTRY.keys()),
        "raw_features_count": len(RAW_FEATURES),
        "transformed_features_count": len(TRANSFORMED_FEATURES),
    }

@app.get("/schema/raw")
def schema_raw():
    return {
        "count": len(RAW_FEATURES),
        "features": RAW_FEATURES,
        "categorical_choices": CATEGORICAL_CHOICES,  # may be empty if undiscoverable
    }

@app.get("/schema/transformed")
def schema_transformed():
    return {"count": len(TRANSFORMED_FEATURES), "features": TRANSFORMED_FEATURES}

@app.get("/", response_class=HTMLResponse)
def ui_index():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model = REGISTRY.get(req.model_name)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model '{req.model_name}' not found. See /models")

    # Build single-row DataFrame aligned to RAW_FEATURES (fallback: use provided keys order)
    if RAW_FEATURES:
        row = {k: req.features.get(k, None) for k in RAW_FEATURES}
        X = pd.DataFrame([row], columns=RAW_FEATURES)
    else:
        # If we couldn't infer schema, just trust the provided mapping
        X = pd.DataFrame([req.features])

    try:
        # Predict label
        y_pred = model.predict(X)
        label = int(np.asarray(y_pred).ravel()[0])

        # Optional probability
        proba = None
        if hasattr(model, "predict_proba"):
            try:
                proba = float(model.predict_proba(X)[:, 1][0])
            except Exception:
                proba = None
                
        # If predict_proba missing — force probability fallback
        if proba is None:
            try:
                # Try decision_function (SVM / some FLAML models)
                if hasattr(model, "decision_function"):
                    score = float(model.decision_function(X)[0])
                    # Convert decision score to pseudo probability
                    proba = 1 / (1 + np.exp(-score))
                else:
                    # Final fallback
                    proba = 1.0 if label == 1 else 0.0
            except Exception:
                proba = 1.0 if label == 1 else 0.0
                
        return PredictResponse(
            model_name=req.model_name,
            label=label,
            proba=proba,
            detail={"n_features_seen": X.shape[1]}
        )
    except Exception as e:
        # 500 = server/inference error (400 would imply bad client request)
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")

# ---------------------------------------------------------------------
# Optional: run with `python app.py` (use uvicorn in practice)
# ---------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
