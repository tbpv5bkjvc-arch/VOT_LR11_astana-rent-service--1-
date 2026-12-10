"""HTTP-сервис оценки вероятности сдачи квартиры за 14 дней."""

from contextlib import asynccontextmanager
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request

from app.predictor import RentalPredictor
from app.schemas import FlatFeatures, PredictResponse

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.getenv("MODEL_PATH", "models/model.joblib")
    app.state.predictor = RentalPredictor(model_path)
    yield


app = FastAPI(title="Astana Rent Service", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: FlatFeatures, request: Request) -> PredictResponse:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    prob = predictor.predict(payload.model_dump())
    return PredictResponse(probability=prob)