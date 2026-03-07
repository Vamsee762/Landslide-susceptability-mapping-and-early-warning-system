from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from predictor import predict_landslide

app = FastAPI(title="Kodagu Landslide Early Warning System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/predict")
def predict(lat: float, lon: float):
    return predict_landslide(lat, lon)
