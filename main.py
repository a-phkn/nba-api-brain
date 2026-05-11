from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="NBA Game Oracle ML API")

# Allow your frontend Replit to talk to this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the winning Logistic Regression model
try:
    model = joblib.load('nba_fatigue_model.joblib')
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")

# Define the expected payload from the React frontend
class GameFeatures(BaseModel):
    home_last5_winpct: float
    home_last10_avg_pts: float
    home_last10_avg_tov: float
    home_is_b2b: int
    away_last5_winpct: float
    away_last10_avg_pts: float
    away_last10_avg_tov: float
    away_is_b2b: int
    fatigue_delta: int

# Create the Prediction Endpoint
@app.post("/predict")
def predict_outcome(features: GameFeatures):
    try:
        input_data = pd.DataFrame([features.dict()])
        probabilities = model.predict_proba(input_data)[0]
        home_win_prob = round(probabilities[1] * 100, 1)
        
        return {
            "status": "success",
            "home_win_probability": home_win_prob,
            "away_win_probability": round(100.0 - home_win_prob, 1)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def health_check():
    return {"status": "Brain is online!"}