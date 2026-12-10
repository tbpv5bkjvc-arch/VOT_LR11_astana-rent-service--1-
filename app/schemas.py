"""Схемы запросов и ответов для сервиса оценки аренды."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class FlatFeatures(BaseModel):
    """Признаки квартиры в Астане для оценки вероятности сдачи за 14 дней."""

    model_config = ConfigDict(extra="forbid")

    district: str = Field(..., min_length=1, examples=["Есиль"])
    rooms: int = Field(..., ge=1, le=10, examples=[1])
    area: float = Field(..., gt=5, le=500, examples=[33.1])
    floor: int = Field(..., ge=1, le=60, examples=[2])
    floors: int = Field(..., ge=1, le=60, examples=[16])
    year: int | None = Field(default=None, ge=1900, le=2026, examples=[1994])
    furniture: Literal["yes", "no"] | None = Field(default=None, examples=["yes"])
    dist_center: float = Field(..., ge=0, le=100, examples=[3.3])
    price: float = Field(..., gt=0, examples=[165000])
    photos: int = Field(..., ge=0, le=200, examples=[1])

    @model_validator(mode="after")
    def check_floor_le_floors(self) -> "FlatFeatures":
        if self.floor > self.floors:
            raise ValueError("floor не может быть больше floors")
        return self


class PredictResponse(BaseModel):
    """Ответ модели с вероятностью сдачи за 14 дней."""

    probability: float = Field(..., ge=0.0, le=1.0)