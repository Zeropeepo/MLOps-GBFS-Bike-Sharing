"""Pydantic schemas for GBFS Bike-Sharing Model Inference API."""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class StationFeatureInput(BaseModel):
    """Input observasi stasiun GBFS berisi 14 fitur sesuai signature model."""

    station_id: str = Field(..., description="ID unik stasiun GBFS Citi Bike")
    capacity: float = Field(..., description="Total kapasitas dok di stasiun")
    num_bikes_available: float = Field(..., description="Jumlah sepeda tersedia saat ini")
    num_docks_available: float = Field(..., description="Jumlah dok kosong saat ini")

    is_installed: float = Field(1.0, description="Status stasiun terpasang (1 atau 0)")
    is_renting: float = Field(1.0, description="Status stasiun menyewakan sepeda (1 atau 0)")
    is_returning: float = Field(1.0, description="Status stasiun menerima pengembalian (1 atau 0)")

    collected_hour_utc: float = Field(..., description="Jam observasi dalam UTC (0-23)")
    collected_day_of_week_utc: float = Field(..., description="Hari observasi (0=Senin, 6=Minggu)")
    is_weekend_utc: float = Field(0.0, description="Apakah akhir pekan (1 atau 0)")

    bike_availability_ratio: float = Field(..., description="Rasio sepeda terhadap kapasitas")
    dock_availability_ratio: float = Field(..., description="Rasio dok terhadap kapasitas")
    previous_num_bikes_available: float = Field(..., description="Jumlah sepeda observasi sebelumnya")
    previous_num_docks_available: float = Field(..., description="Jumlah dok observasi sebelumnya")


class PredictionItem(BaseModel):
    station_id: str
    predicted_num_bikes_30m: float
    predicted_num_docks_30m: float


class PredictRequest(BaseModel):
    stations: List[StationFeatureInput]


class PredictResponse(BaseModel):
    model_uri: str
    model_name: str
    model_version: Optional[str] = None
    predictions: List[PredictionItem]


class HealthResponse(BaseModel):
    status: str
    service: str
    model_loaded: bool
    mlflow_tracking_uri: str
    model_uri: str


class ModelInfoResponse(BaseModel):
    status: str
    model_name: str
    model_uri: str
    model_version: Optional[str] = None
    run_id: Optional[str] = None
    flavor: Optional[str] = None
    features: List[str]
    targets: List[str]
