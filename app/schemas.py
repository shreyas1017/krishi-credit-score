# app/schemas.py
from pydantic import BaseModel, Field
from typing import Union
import datetime

class ScoreRequest(BaseModel):
    farmer_name: str = Field(..., example="Ravi Kumar")
    phone_number: str = Field(..., example="9876543210")
    latitude: Union[float, str] = Field(..., example=12.9716)
    longitude: Union[float, str] = Field(..., example=77.5946)
    land_acres: float = Field(..., example=5.5)
    age: int = Field(..., example=42)
    education_level: str = Field(..., example="Graduate")
    land_ownership: str = Field(..., example="Owned")
    crop_type: str = Field(..., example="Wheat")
    annual_farm_income: int = Field(..., example=600000)
    off_farm_income: int = Field(..., example=50000)
    existing_loans_amount: int = Field(..., example=100000)
    household_size: int = Field(..., example=4)

class ScoreResponse(BaseModel):
    farmer_id: int
    krishi_score: float
    generated_at: datetime.datetime
    score_type: str = Field(..., example="ml_generated")
    class Config:
        from_attributes = True